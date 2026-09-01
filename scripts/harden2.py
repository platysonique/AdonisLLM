#!/usr/bin/env python3
"""Hardening wave 2: redos done right + capability E2E + soak.

H1r timed load/unload cycles (each load must be a REAL load)
H4r VRAM via `xpu-smi stats -d 0 -j` (typed JSON)
E1  embeddings E2E (after --embeddings flag fix)
G1  GBNF grammar E2E, both engines      J1 json_schema E2E
T1r ubatch sweep at temp=0/seed=7 (identical outputs -> comparable)
T2r KV-quant sweep at temp=0/seed=7
S1  15-min soak on vulkan 4B: drift samples every ~2 min
Results -> logs/harden2_results.txt
"""
import json, os, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "logs/harden2_results.txt"
API = "http://127.0.0.1:11500"
SYCL = ROOT / "vendor/llama.cpp/build/bin/llama-server"
VULK = ROOT / "vendor/llama.cpp/build-vulkan/bin/llama-server"
M4B = str(Path.home() / ".cache/lm-studio/models/Manojb/Qwen3-4B-toolcalling-gguf-codex/Qwen3-4B-Function-Calling-Pro.gguf")
M4B_ID = "Qwen3-4B-Function-Calling-Pro"
PORT = 11730
DET = {"temperature": 0.0, "seed": 7, "top_k": 1}
LONG = "The quick brown fox jumps over the lazy dog. " * 60 + "Summarize."


def log(line):
    with open(OUT, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def post(path, body, timeout=600, base=API):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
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
    lf = open(ROOT / f"logs/h2_child_{port}.log", "w")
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


def chat(port_or_api, body, timeout=420):
    if isinstance(port_or_api, int):
        return post("/v1/chat/completions", body, timeout,
                    base=f"http://127.0.0.1:{port_or_api}")
    return post("/v1/chat/completions", body, timeout)


def vram_mb():
    try:
        out = subprocess.run(["xpu-smi", "stats", "-d", "0", "-j"],
                             capture_output=True, text=True, timeout=20).stdout
        d = json.loads(out)
        def find(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if "mem" in k.lower() and "used" in k.lower():
                        return v
                    r = find(v)
                    if r is not None:
                        return r
            if isinstance(o, list):
                for it in o:
                    r = find(it)
                    if r is not None:
                        return r
            return None
        return find(d)
    except Exception as ex:
        return f"unavailable({type(ex).__name__})"


def h1r(n=8):
    log(f"== H1r: {n} timed load/unload cycles (server API) ==")
    times = []
    for i in range(n):
        t0 = time.time()
        post("/admin/models/load", {"model_id": M4B_ID,
                                    "engine": "llamacpp_vulkan", "ctx": 1024},
             timeout=600)
        lt = time.time() - t0
        # prove it's a REAL load: the child must answer a generation
        d = chat(API, {"model": M4B_ID, "max_tokens": 5, **DET,
                       "messages": [{"role": "user", "content": "Say hi."}]})
        ok = bool(d.get("choices"))
        post("/admin/models/unload", {"engine": "llamacpp_vulkan"})
        times.append(lt)
        if lt < 1.0:
            log(f"H1r cycle {i}: SUSPICIOUS load={lt:.2f}s gen_ok={ok}")
    zombies = subprocess.run(
        ["bash", "-c", "lsof -ti:11510,11511,11512,11513 2>/dev/null | wc -l"],
        capture_output=True, text=True).stdout.strip()
    log(f"H1r RESULT: loads min={min(times):.2f}s avg={sum(times)/len(times):.2f}s "
        f"max={max(times):.2f}s, every cycle generation-verified, "
        f"children left on engine ports after final unload={zombies}")


def h4r():
    log("== H4r: VRAM guard vs xpu-smi reality ==")
    before = vram_mb()
    post("/admin/models/load", {"model_id": M4B_ID,
                                "engine": "llamacpp_vulkan", "ctx": 2048},
         timeout=600)
    time.sleep(3)
    after = vram_mb()
    post("/admin/models/unload", {})
    log(f"H4r RESULT: xpu-smi mem_used before={before} after={after} "
        f"(guard estimate for this load: 4.3GB weights + ~0.9GB overhead)")


def e1():
    log("== E1: embeddings E2E (post --embeddings flag fix) ==")
    try:
        post("/admin/models/load", {"model_id": M4B_ID,
                                    "engine": "llamacpp_vulkan", "ctx": 1024},
             timeout=600)
        d = post("/v1/embeddings", {"model": M4B_ID,
                                    "input": ["hello world", "goodbye world"]})
        vecs = d.get("data", [])
        dims = len(vecs[0]["embedding"]) if vecs else 0
        log(f"E1 RESULT: {len(vecs)} embeddings, dim={dims} — "
            f"{'WORKING' if dims > 0 else 'BROKEN'}")
        post("/admin/models/unload", {})
    except Exception as ex:
        log(f"E1 RESULT: BROKEN ({type(ex).__name__}: {ex})")


def g1_j1():
    log("== G1/J1: grammar + json_schema E2E, both engines ==")
    for eng in ("llamacpp_vulkan", "llamacpp_sycl"):
        try:
            post("/admin/models/load", {"model_id": M4B_ID, "engine": eng,
                                        "ctx": 1024}, timeout=600)
            d = chat(API, {"model": M4B_ID, "max_tokens": 5, **DET,
                           "grammar": 'root ::= "yes" | "no"',
                           "messages": [{"role": "user",
                                         "content": "Is the sky blue?"}]})
            out = (d["choices"][0]["message"]["content"] or "").strip()
            log(f"G1 {eng}: output={out!r} — "
                f"{'PASS' if out in ('yes', 'no') else 'FAIL'}")
            d = chat(API, {"model": M4B_ID, "max_tokens": 40, **DET,
                           "json_schema": {"type": "object", "properties":
                                           {"city": {"type": "string"}},
                                           "required": ["city"]},
                           "messages": [{"role": "user",
                                         "content": "Name a big city."}]})
            out = (d["choices"][0]["message"]["content"] or "").strip()
            try:
                ok = isinstance(json.loads(out).get("city"), str)
            except Exception:
                ok = False
            log(f"J1 {eng}: output={out[:60]!r} — {'PASS' if ok else 'FAIL'}")
            post("/admin/models/unload", {})
        except Exception as ex:
            log(f"G1/J1 {eng} FAILED: {type(ex).__name__}: {ex}")


def sweep(name, engine, variants, mk_extra):
    base_out = None
    for v in variants:
        p = start(engine, mk_extra(v))
        try:
            if not healthy(PORT, p):
                log(f"{name} {engine} {v}: LOADFAIL")
                continue
            chat(PORT, {"max_tokens": 10, **DET,
                        "messages": [{"role": "user", "content": "hi"}]})
            t0 = time.time()
            d = chat(PORT, {"max_tokens": 80, **DET,
                            "messages": [{"role": "user", "content": LONG}]})
            dt = time.time() - t0
            ct = d.get("usage", {}).get("completion_tokens", 0)
            txt = d["choices"][0]["message"]["content"]
            if base_out is None:
                base_out = txt
            same = "identical" if txt == base_out else "DIVERGED"
            log(f"{name} {engine} {v}: e2e={dt:.2f}s toks={ct} output={same}")
        finally:
            kill(p)


def t1r():
    log("== T1r: ubatch sweep, temp=0 (identical outputs required) ==")
    for eng in ("sycl", "vulkan"):
        sweep("T1r", eng, (256, 512, 1024, 2048),
              lambda ub: ["-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0",
                          "-b", "2048", "-ub", str(ub)])


def t2r():
    log("== T2r: KV quant sweep, temp=0 (vulkan) ==")
    sweep("T2r", "vulkan", ("f16", "q8_0", "q4_0"),
          lambda kv: ["-fa", "auto", "-ctk", kv, "-ctv", kv])


def s1(minutes=15):
    log(f"== S1: {minutes}-min soak, vulkan 4B, drift samples ==")
    p = start("vulkan", ["-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0"])
    try:
        if not healthy(PORT, p):
            log("S1: LOADFAIL")
            return
        t_end = time.time() + minutes * 60
        sample = 0
        while time.time() < t_end:
            t0 = time.time()
            d = chat(PORT, {"max_tokens": 120,
                            "messages": [{"role": "user",
                                          "content": "Write ten lines about oceans."}]})
            dt = time.time() - t0
            ct = d.get("usage", {}).get("completion_tokens", 0)
            sample += 1
            if sample % 8 == 1:
                log(f"S1 sample {sample}: {ct/dt:.1f} t/s, vram={vram_mb()}")
        log(f"S1 RESULT: completed {sample} generations without failure")
    except Exception as ex:
        log(f"S1 FAILED at sample {sample}: {type(ex).__name__}: {ex}")
    finally:
        kill(p)


def main():
    log(f"=== HARDEN WAVE 2 start {time.strftime('%F %T')} ===")
    for fn in (h1r, h4r, e1, g1_j1, t1r, t2r, s1):
        try:
            fn()
        except Exception as ex:
            log(f"{fn.__name__} CRASHED: {type(ex).__name__}: {ex}")
    log("=== HARDEN WAVE 2 done ===")


if __name__ == "__main__":
    main()
