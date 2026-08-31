#!/usr/bin/env python3
"""AdonisLLM matrix bench — multi-model x multi-engine combos on one A770.

Safety first (this box froze before under parallel GPU load):
- serial loads, one child at a time, health-gated with hard timeouts
- VRAM budget: sum(weights)+overhead per combo must be <= BUDGET_GB, else the
  combo is recorded as 'infeasible' and skipped — never attempted
- ctx 2048, children killed + cooldown between combos
Results appended to logs/matrix_results.txt as they land.
"""
import itertools, json, os, signal, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYCL = ROOT / "vendor/llama.cpp/build/bin/llama-server"
VULK = ROOT / "vendor/llama.cpp/build-vulkan/bin/llama-server"
OUT = ROOT / "logs/matrix_results.txt"
BUDGET_GB = 14.5
OVERHEAD_GB = float(os.environ.get("ADONIS_BENCH_OVERHEAD", "0.9"))
CTX = os.environ.get("ADONIS_BENCH_CTX", "2048")
BASE_PORT = 11600

LM = Path.home() / ".cache/lm-studio/models"
MODELS = {  # name: (path, GiB)
    "big20b":  (LM / "lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf", 12.1),
    "med8b":   (LM / "lmstudio-community/DeepSeek-R1-0528-Qwen3-8B-GGUF/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf", 5.0),
    "even_a":  (Path.home() / "Downloads/Dolphin3.0-Llama3.2-3B.Q8_0.gguf", 3.8),
    "even_b":  (LM / "Manojb/Qwen3-4B-toolcalling-gguf-codex/Qwen3-4B-Function-Calling-Pro.gguf", 4.2),
    "even_c":  (LM / "mradermacher/Luna-SRSA-Uncensored-gguf/Luna-SRSA-Uncensored.Q8_0.gguf", 4.3),
    "small_a": (Path.home() / "Downloads/llama_3.2_1b_intruct_tool_calling_v2.Q8_0.gguf", 1.3),
    "small_b": (Path.home() / "Downloads/Dolphin3.0-Llama3.2-3B.Q8_0.gguf", 3.8),
    "small_c": (LM / "Manojb/Qwen3-4B-toolcalling-gguf-codex/Qwen3-4B-Function-Calling-Pro.gguf", 4.2),
}
ENGINES = {"sycl": SYCL, "vulkan": VULK}

# The matrix: (label, [model names]) x engine assignment product
if os.environ.get("ADONIS_BENCH_PASS") == "2":
    GROUPS = [
        ("big solo", ["big20b"]),
        ("big+small", ["big20b", "small_a"]),
        ("even x3", ["even_a", "even_b", "even_c"]),
    ]
else:
    GROUPS = [
    ("big+small", ["big20b", "small_a"]),
    ("big+medium", ["big20b", "med8b"]),          # expected infeasible — recorded
    ("medium+even", ["med8b", "even_b"]),
    ("even x3", ["even_a", "even_b", "even_c"]),
    ("small x3", ["small_a", "small_b", "small_c"]),
    ]

def log(line):
    with open(OUT, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)

def env_for(engine):
    e = os.environ.copy()
    e["ZES_ENABLE_SYSMAN"] = "1"
    e["SYCL_CACHE_PERSISTENT"] = "0"
    if engine == "sycl":
        e["ONEAPI_DEVICE_SELECTOR"] = "level_zero:0"
    return e

def wait_health(port, proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return True
        except Exception:
            time.sleep(1)
    return False

def start_child(engine, model_path, port):
    binp = ENGINES[engine]
    cmd = [str(binp), "-m", str(model_path), "--host", "127.0.0.1", "--port",
           str(port), "-ngl", "99", "-sm", "none", "-fa", "auto",
           "-ctk", "q8_0", "-ctv", "q8_0", "-c", CTX, "-np", "1"]
    lf = open(ROOT / f"logs/matrix_child_{port}.log", "w")
    return subprocess.Popen(cmd, env=env_for(engine), stdout=lf, stderr=subprocess.STDOUT)

def gen(port, n=120):
    body = json.dumps({"messages": [{"role": "user",
            "content": "Write ten short lines about mountains."}],
            "max_tokens": n}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    dt = time.time() - t0
    toks = d.get("usage", {}).get("completion_tokens", 0)
    return toks, dt, (toks / dt if dt > 0 else 0)

def run_combo(label, names, engines_assign):
    total = sum(MODELS[n][1] for n in names) + OVERHEAD_GB * len(names)
    tag = f"{label} [" + ", ".join(f"{n}@{e}" for n, e in zip(names, engines_assign)) + "]"
    if total > BUDGET_GB:
        log(f"INFEASIBLE {tag}  (~{total:.1f}GB > {BUDGET_GB}GB budget)")
        return
    procs = []
    try:
        for i, (n, e) in enumerate(zip(names, engines_assign)):
            p = start_child(e, MODELS[n][0], BASE_PORT + i)
            if not wait_health(BASE_PORT + i, p):
                log(f"LOADFAIL {tag} at {n}@{e}")
                return
            procs.append(p)
        solo = []
        for i, n in enumerate(names):          # warm + solo, serial
            try:
                gen(BASE_PORT + i, 30)
                solo.append(gen(BASE_PORT + i))
            except Exception as ex:            # child crashed serving — record, move on
                log(f"GENFAIL {tag} :: {n}@{engines_assign[i]} solo ({type(ex).__name__}: {ex})")
                return
        # simultaneous: fire all via threads
        import threading
        res = [None] * len(names)
        def worker(i):
            try: res[i] = gen(BASE_PORT + i)
            except Exception as ex: res[i] = ("ERR", str(ex), 0)
        ts = [threading.Thread(target=worker, args=(i,)) for i in range(len(names))]
        [t.start() for t in ts]; [t.join(timeout=360) for t in ts]
        for i, n in enumerate(names):
            s, m = solo[i], res[i]
            log(f"RESULT {tag} :: {n}@{engines_assign[i]} solo={s[2]:.1f}t/s "
                f"simul={(m[2] if m and m[0] != 'ERR' else 0):.1f}t/s")
    finally:
        for p in procs:
            try:
                p.terminate(); p.wait(timeout=10)
            except Exception:
                try: p.kill()
                except Exception: pass
        time.sleep(5)                          # GPU cooldown between combos

def main():
    log(f"=== MATRIX BENCH start {time.strftime('%F %T')} ===")
    for label, names in GROUPS:
        for assign in itertools.product(ENGINES, repeat=len(names)):
            run_combo(label, names, list(assign))
    log("=== MATRIX BENCH done ===")

if __name__ == "__main__":
    main()
