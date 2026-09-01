#!/usr/bin/env python3
"""AdonisLLM hardening + tuning battery, wave 1.

H1 load/unload cycling (leaks, zombies)     H2 crash recovery honesty
H3 concurrent-request scaling (-np slots)   H4 VRAM guard vs xpu-smi reality
T1 ubatch sweep both backends               T2 KV-quant tradeoffs
T3 flash-attention on/off both backends
Results -> logs/harden_results.txt. Serial, health-gated, budget-safe.
"""
import json, os, signal, subprocess, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "logs/harden_results.txt"
API = "http://127.0.0.1:11500"
SYCL = ROOT / "vendor/llama.cpp/build/bin/llama-server"
VULK = ROOT / "vendor/llama.cpp/build-vulkan/bin/llama-server"
M4B = str(Path.home() / ".cache/lm-studio/models/Manojb/Qwen3-4B-toolcalling-gguf-codex/Qwen3-4B-Function-Calling-Pro.gguf")
M4B_ID = "Qwen3-4B-Function-Calling-Pro"
PORT = 11720


def log(line):
    with open(OUT, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def post(path, body, timeout=600):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def child_env(engine):
    e = os.environ.copy()
    e["ZES_ENABLE_SYSMAN"] = "1"
    e["SYCL_CACHE_PERSISTENT"] = "0"
    if engine == "sycl":
        e["ONEAPI_DEVICE_SELECTOR"] = "level_zero:0"
    return e


def start(engine, extra, port=PORT):
    binp = SYCL if engine == "sycl" else VULK
    cmd = [str(binp), "-m", M4B, "--host", "127.0.0.1", "--port", str(port),
           "-ngl", "99", "-sm", "none", "-c", "2048"] + extra
    lf = open(ROOT / f"logs/harden_child_{port}.log", "w")
    return subprocess.Popen(cmd, env=child_env(engine), stdout=lf,
                            stderr=subprocess.STDOUT)


def healthy(port, proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return True
        except Exception:
            time.sleep(0.5)
    return False


def kill(p):
    try:
        p.terminate(); p.wait(timeout=10)
    except Exception:
        try: p.kill()
        except Exception: pass
    time.sleep(3)


def gen_direct(port, n=80, prompt="Write six lines about the desert."):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": n}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=420) as r:
        d = json.load(r)
    dt = time.time() - t0
    ct = d.get("usage", {}).get("completion_tokens", 0)
    return ct, dt


def vram_used_mb():
    """Free VRAM per llama-server's own view is complex; use xpu-smi mem util."""
    try:
        out = subprocess.run(["xpu-smi", "dump", "-d", "0", "-m", "5", "-n", "1"],
                             capture_output=True, text=True, timeout=15).stdout
        for line in out.splitlines()[::-1]:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[-1].replace(".", "", 1).isdigit():
                return float(parts[-1])
    except Exception:
        pass
    return None


def h1_cycle(n=30):
    log(f"== H1: load/unload cycling x{n} via server API ==")
    base_vram = vram_used_mb()
    fails = 0
    t0 = time.time()
    for i in range(n):
        try:
            post("/admin/models/load", {"model_id": M4B_ID,
                                        "engine": "llamacpp_vulkan", "ctx": 1024},
                 timeout=600)
            post("/admin/models/unload", {"engine": "llamacpp_vulkan"})
        except Exception as ex:
            fails += 1
            log(f"H1 cycle {i}: FAIL {type(ex).__name__}")
    time.sleep(5)
    end_vram = vram_used_mb()
    zombies = subprocess.run(["bash", "-c",
                              "ps aux | grep llama-server | grep -v grep | wc -l"],
                             capture_output=True, text=True).stdout.strip()
    log(f"H1 RESULT: {n} cycles in {time.time()-t0:.0f}s, fails={fails}, "
        f"vram_used before={base_vram} after={end_vram} (MB or util%), "
        f"lingering llama-server procs={zombies}")


def h2_crash_recovery():
    log("== H2: kill child mid-generation; server honesty + recovery ==")
    try:
        post("/admin/models/load", {"model_id": M4B_ID,
                                    "engine": "llamacpp_vulkan", "ctx": 1024},
             timeout=600)
        err_holder = {}

        def kill_soon():
            time.sleep(2)
            subprocess.run(["bash", "-c",
                            "pkill -9 -f 'port 11511' || pkill -9 -f 'port,11511' || "
                            "kill -9 $(lsof -ti:11511) 2>/dev/null"], check=False)
        threading.Thread(target=kill_soon).start()
        try:
            post("/v1/chat/completions", {
                "model": M4B_ID, "max_tokens": 400,
                "messages": [{"role": "user",
                              "content": "Count slowly from 1 to 200."}]},
                 timeout=120)
            log("H2: request completed despite kill (kill may have missed window)")
        except Exception as ex:
            log(f"H2: in-flight request failed as expected ({type(ex).__name__})")
        # server should still be alive and report engine state honestly
        eng = post("/admin/engines", {}) if False else json.load(
            urllib.request.urlopen(API + "/admin/engines", timeout=10))
        vulk = next(e for e in eng["engines"] if e["name"] == "llamacpp_vulkan")
        log(f"H2 engine state after kill: loaded={vulk['loaded_model']} "
            f"err={vulk['last_error']}")
        # recovery: reload and generate
        post("/admin/models/load", {"model_id": M4B_ID,
                                    "engine": "llamacpp_vulkan", "ctx": 1024},
             timeout=600)
        d = post("/v1/chat/completions", {
            "model": M4B_ID, "max_tokens": 10,
            "messages": [{"role": "user", "content": "Say OK."}]}, timeout=120)
        ok = bool(d.get("choices"))
        log(f"H2 RESULT: recovery reload+generate ok={ok}")
        post("/admin/models/unload", {})
    except Exception as ex:
        log(f"H2 FAILED: {type(ex).__name__}: {ex}")


def h3_concurrency():
    log("== H3: concurrent requests to ONE model, -np 1/2/4, both backends ==")
    for eng in ("vulkan", "sycl"):
        for np_ in (1, 2, 4):
            p = start(eng, ["-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                            "-np", str(np_), "-cb"])
            try:
                if not healthy(PORT, p):
                    log(f"H3 {eng} np={np_}: LOADFAIL")
                    continue
                gen_direct(PORT, 20)               # warm
                res = [None] * 4                    # always fire 4 clients
                def w(i):
                    try: res[i] = gen_direct(PORT)
                    except Exception: res[i] = (0, 0)
                t0 = time.time()
                ts = [threading.Thread(target=w, args=(i,)) for i in range(4)]
                [t.start() for t in ts]; [t.join(timeout=420) for t in ts]
                wall = time.time() - t0
                toks = sum(r[0] for r in res if r)
                log(f"H3 {eng} np={np_}: 4 clients, {toks} toks in {wall:.1f}s "
                    f"= {toks/wall:.1f} t/s aggregate")
            finally:
                kill(p)


def h4_guard_accuracy():
    log("== H4: VRAM guard estimate vs loaded reality ==")
    try:
        before = vram_used_mb()
        post("/admin/models/load", {"model_id": M4B_ID,
                                    "engine": "llamacpp_vulkan", "ctx": 2048},
             timeout=600)
        time.sleep(3)
        after = vram_used_mb()
        log(f"H4 RESULT: xpu-smi mem before={before} after={after} "
            f"(guard assumes weights 4.3GB + 0.9-1.0GB overhead)")
        post("/admin/models/unload", {})
    except Exception as ex:
        log(f"H4 FAILED: {type(ex).__name__}: {ex}")


def t1_ubatch():
    log("== T1: ubatch sweep (decode + 500-tok prefill), both backends ==")
    long_prompt = "The quick brown fox jumps over the lazy dog. " * 60 + "Summarize."
    for eng in ("sycl", "vulkan"):
        for ub in (256, 512, 1024, 2048):
            p = start(eng, ["-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                            "-b", "2048", "-ub", str(ub)])
            try:
                if not healthy(PORT, p):
                    log(f"T1 {eng} ub={ub}: LOADFAIL")
                    continue
                gen_direct(PORT, 15)
                ct, dt = gen_direct(PORT, 80, long_prompt)
                log(f"T1 {eng} ub={ub}: long-prompt e2e {dt:.2f}s ({ct} toks)")
            finally:
                kill(p)


def t2_kv_quant():
    log("== T2: KV-cache quant f16/q8_0/q4_0 (vulkan, 4B) ==")
    for kv in ("f16", "q8_0", "q4_0"):
        p = start("vulkan", ["-fa", "auto", "-ctk", kv, "-ctv", kv])
        try:
            if not healthy(PORT, p):
                log(f"T2 kv={kv}: LOADFAIL")
                continue
            gen_direct(PORT, 15)
            ct, dt = gen_direct(PORT)
            log(f"T2 kv={kv}: {ct} toks in {dt:.2f}s = {ct/dt:.1f} t/s")
        finally:
            kill(p)


def t3_flash_attn():
    log("== T3: flash-attention on/off, both backends (4B) ==")
    long_prompt = "The quick brown fox jumps over the lazy dog. " * 60 + "Summarize."
    for eng in ("sycl", "vulkan"):
        for fa in ("on", "off"):
            p = start(eng, ["-fa", fa, "-ctk", "q8_0" if fa == "on" else "f16",
                            "-ctv", "q8_0" if fa == "on" else "f16"])
            try:
                if not healthy(PORT, p):
                    log(f"T3 {eng} fa={fa}: LOADFAIL")
                    continue
                gen_direct(PORT, 15)
                ct, dt = gen_direct(PORT, 80, long_prompt)
                log(f"T3 {eng} fa={fa}: long-prompt e2e {dt:.2f}s ({ct} toks)")
            finally:
                kill(p)


def main():
    log(f"=== HARDEN WAVE 1 start {time.strftime('%F %T')} ===")
    for fn in (h1_cycle, h2_crash_recovery, h3_concurrency, h4_guard_accuracy,
               t1_ubatch, t2_kv_quant, t3_flash_attn):
        try:
            fn()
        except Exception as ex:
            log(f"{fn.__name__} CRASHED: {type(ex).__name__}: {ex}")
    log("=== HARDEN WAVE 1 done ===")


if __name__ == "__main__":
    main()
