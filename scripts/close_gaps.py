#!/usr/bin/env python3
"""Close the two data gaps: (1) token-normalized Kaimera A/B at 8B,
(2) pp512/tg128 gate bench on both backends (4B + 8B).

Kaimera A/B protocol: temperature=0, fixed seed -> greedy decoding -> all arms
generate IDENTICAL tokens for the same model, so wall times compare directly.
Token counts captured from usage; runs marked invalid if counts differ.
Results -> logs/gap_results.txt
"""
import json, os, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "logs/gap_results.txt"
API = "http://127.0.0.1:11500"
MED = "DeepSeek-R1-0528-Qwen3-8B-GGUF/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M"
MED_PATH = str(Path.home() / ".cache/lm-studio/models/lmstudio-community/DeepSeek-R1-0528-Qwen3-8B-GGUF/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf")
Q4B_PATH = str(Path.home() / ".cache/lm-studio/models/Manojb/Qwen3-4B-toolcalling-gguf-codex/Qwen3-4B-Function-Calling-Pro.gguf")
SYCL_BENCH = ROOT / "vendor/llama.cpp/build/bin/llama-bench"
VULK_BENCH = ROOT / "vendor/llama.cpp/build-vulkan/bin/llama-bench"


def log(line):
    with open(OUT, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def post(path, body, timeout=600):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def kaimera_ab():
    log("== GAP 1: Kaimera A/B at 8B, token-normalized (temp=0, seed=7) ==")
    long_prompt = ("The quick brown fox jumps over the lazy dog. " * 80
                   + " Summarize the above in one line.")
    body = {"model": MED, "max_tokens": 80, "temperature": 0.0, "seed": 7,
            "top_k": 1,
            "messages": [{"role": "user", "content": long_prompt}]}
    for eng in ("llamacpp_vulkan", "llamacpp_sycl", "kaimera"):
        try:
            post("/admin/models/unload", {})
            time.sleep(4)
            post("/admin/models/load", {"model_id": MED, "engine": eng,
                                        "ctx": 2048}, timeout=900)
            runs = []
            for i in range(3):                     # run0 = cold/JIT, run1-2 warm
                t0 = time.time()
                d = post("/v1/chat/completions", body)
                dt = time.time() - t0
                u = d.get("usage", {})
                runs.append((dt, u.get("prompt_tokens", 0),
                             u.get("completion_tokens", 0)))
            for i, (dt, pt, ct) in enumerate(runs):
                log(f"AB {eng} run{i}: wall={dt:.2f}s prompt_toks={pt} "
                    f"completion_toks={ct} "
                    f"({'cold' if i == 0 else 'warm'})")
            warm = runs[1:]
            cts = {r[2] for r in warm}
            if len(cts) == 1:
                avg = sum(r[0] for r in warm) / len(warm)
                log(f"AB {eng} VERDICT: warm avg={avg:.2f}s for {warm[0][2]} "
                    f"completion tokens (comparable)")
            else:
                log(f"AB {eng} VERDICT: token counts varied {cts} — flag")
        except Exception as ex:
            log(f"AB {eng} FAILED: {type(ex).__name__}: {ex}")
    try:
        post("/admin/models/unload", {})
    except Exception:
        pass


def gate_bench():
    log("== GAP 2: llama-bench pp512/tg128, both backends, 4B + 8B ==")
    for label, path in (("4B-Q8", Q4B_PATH), ("8B-Q4", MED_PATH)):
        for eng, binp in (("sycl", SYCL_BENCH), ("vulkan", VULK_BENCH)):
            env = os.environ.copy()
            env["ZES_ENABLE_SYSMAN"] = "1"
            env["SYCL_CACHE_PERSISTENT"] = "0"
            if eng == "sycl":
                env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:0"
            try:
                r = subprocess.run(
                    [str(binp), "-m", path, "-ngl", "99", "-p", "512",
                     "-n", "128", "-r", "3", "-o", "json"],
                    capture_output=True, text=True, timeout=900, env=env)
                if r.returncode != 0:
                    log(f"BENCH {label}@{eng} FAILED rc={r.returncode}: "
                        f"{(r.stderr or r.stdout)[-200:].strip()}")
                    continue
                data = json.loads(r.stdout)
                for row in data:
                    kind = ("pp512" if row.get("n_prompt") else
                            f"tg{row.get('n_gen', '')}")
                    log(f"BENCH {label}@{eng} {kind}: "
                        f"{row.get('avg_ts', 0):.1f} t/s")
            except Exception as ex:
                log(f"BENCH {label}@{eng} FAILED: {type(ex).__name__}: {ex}")
            time.sleep(4)


def main():
    phases = os.environ.get("ADONIS_GAPS", "AB,BENCH")
    log(f"=== GAP CLOSE start {time.strftime('%F %T')} (phases={phases}) ===")
    if "AB" in phases:
        kaimera_ab()
    if "BENCH" in phases:
        gate_bench()
    log("=== GAP CLOSE done ===")


if __name__ == "__main__":
    main()
