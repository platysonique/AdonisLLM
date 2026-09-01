#!/usr/bin/env python3
"""The homecoming gauntlet: Qwen3.6-27B Fable-Fusion (Gated-DeltaNet) on the
engine built for it, plus first exercise of the reranker lane.

Waits for the downloads, then:
  P1 registry: what does the GGUF's typed arch field say? VRAM fit?
  P2 solo census: load on vulkan, measure decode + long-prompt e2e (temp=0);
     unload; same on SYCL. A crash on either backend = capability-edge data.
  P3 reranker: raw llama-server --rerank child, /v1/rerank smoke (informs the
     future first-class rerank lane; engine support not yet built).
  KAIMERA note: 27B x2 children cannot fit 16GB (v0 two-copy design) — the
  shared-weights v2 argument, recorded, not attempted.
Results -> logs/qwen36_results.txt
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "logs/qwen36_results.txt"
API = "http://127.0.0.1:11500"
MID = "Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-IQ3_M"
RERANK_GGUF = ROOT / "models/gpustack__bge-reranker-v2-m3-GGUF/bge-reranker-v2-m3-Q8_0.gguf"
VULK = ROOT / "vendor/llama.cpp/build-vulkan/bin/llama-server"
LONG = "The quick brown fox jumps over the lazy dog. " * 80 + " Summarize in one line."
DET = {"temperature": 0.0, "seed": 7, "top_k": 1}


def log(line):
    with open(OUT, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def post(path, body, timeout=900):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(path):
    with urllib.request.urlopen(API + path, timeout=30) as r:
        return json.load(r)


def wait_downloads(max_min=120):
    t0 = time.time()
    while time.time() - t0 < max_min * 60:
        jobs = get("/admin/models/downloads")["jobs"]
        live = [j for j in jobs if j["status"] in ("queued", "downloading")]
        bad = [j for j in jobs if j["status"] == "error"]
        for j in bad:
            log(f"DOWNLOAD ERROR: {j['repo_id']}: {j['error'][:120]}")
        if not live:
            return not bad
        time.sleep(30)
    log("DOWNLOAD TIMEOUT after %d min" % max_min)
    return False


def timed_chat(body, timeout=900):
    t0 = time.time()
    d = post("/v1/chat/completions", body, timeout)
    dt = time.time() - t0
    u = d.get("usage", {})
    return dt, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def p1_registry():
    log("== P1: registry sees the mission model ==")
    for m in get("/admin/models")["models"]:
        if MID in m["id"]:
            log(f"P1: arch={m['architecture']!r} family={m['family']} quant={m['quant']} "
                f"size={m['size_bytes']/1e9:.1f}GB ctx={m['context_length']} "
                f"fits={m['fits_vram']} router_says={m['recommended_engine']}")
            return m
    log("P1: NOT FOUND in registry")
    return None


def p2_census():
    log("== P2: solo census, both backends (GDN capability + speed) ==")
    for eng in ("llamacpp_vulkan", "llamacpp_sycl"):
        try:
            post("/admin/models/unload", {})
            time.sleep(4)
            t0 = time.time()
            post("/admin/models/load", {"model_id": MID, "engine": eng,
                                        "ctx": 1024}, timeout=1200)
            log(f"P2 {eng}: loaded in {time.time()-t0:.0f}s")
        except Exception as ex:
            log(f"P2 {eng}: LOADFAIL {type(ex).__name__}: {ex}")
            continue
        try:
            # warm, short decode, long-prompt e2e — token-verified
            timed_chat({"model": MID, "max_tokens": 16, **DET,
                        "messages": [{"role": "user", "content": "Say hi."}]})
            dt, pt, ct = timed_chat({"model": MID, "max_tokens": 80, **DET,
                                     "messages": [{"role": "user",
                                                   "content": "Write eight lines about rivers."}]})
            log(f"P2 {eng} decode: {ct} toks in {dt:.2f}s = {ct/dt:.1f} t/s")
            dt, pt, ct = timed_chat({"model": MID, "max_tokens": 60, **DET,
                                     "messages": [{"role": "user", "content": LONG}]})
            log(f"P2 {eng} long-prompt: prompt={pt} toks, e2e={dt:.2f}s, out={ct}")
        except Exception as ex:
            log(f"P2 {eng}: GENFAIL {type(ex).__name__}: {ex} (capability-edge data)")
    try:
        post("/admin/models/unload", {})
    except Exception:
        pass
    log("P2 note: Kaimera at 27B not attempted — v0 needs 2x14.1GB (physics; "
        "the shared-weights v2 argument).")


def p3_rerank():
    log("== P3: reranker lane smoke (raw child; engine lane not yet built) ==")
    if not RERANK_GGUF.exists():
        log(f"P3: reranker gguf missing at {RERANK_GGUF}")
        return
    env = os.environ.copy(); env["ZES_ENABLE_SYSMAN"] = "1"
    lf = open(ROOT / "logs/rerank_child.log", "w")
    p = subprocess.Popen([str(VULK), "-m", str(RERANK_GGUF), "--host", "127.0.0.1",
                          "--port", "11740", "-ngl", "99", "--rerank", "-c", "512"],
                         env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time(); ok = False
        while time.time() - t0 < 120:
            if p.poll() is not None:
                break
            try:
                urllib.request.urlopen("http://127.0.0.1:11740/health", timeout=2)
                ok = True; break
            except Exception:
                time.sleep(1)
        if not ok:
            log("P3: reranker child failed to start"); return
        body = json.dumps({"model": "bge-reranker-v2-m3",
                           "query": "what is the capital of France",
                           "documents": ["Paris is the capital of France.",
                                          "Bananas are yellow.",
                                          "The Eiffel Tower is in Paris."]}).encode()
        req = urllib.request.Request("http://127.0.0.1:11740/v1/rerank", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)
        res = d.get("results", [])
        top = max(res, key=lambda x: x.get("relevance_score", 0)) if res else None
        log(f"P3: rerank returned {len(res)} scores; top index={top and top.get('index')} "
            f"(expect 0=Paris doc) score={top and round(top.get('relevance_score',0),3)}")
    except Exception as ex:
        log(f"P3: FAILED {type(ex).__name__}: {ex}")
    finally:
        try: p.terminate(); p.wait(timeout=10)
        except Exception: p.kill()


def main():
    log(f"=== QWEN3.6 GAUNTLET start {time.strftime('%F %T')} ===")
    log("waiting for downloads…")
    if wait_downloads():
        log("downloads complete")
    p1_registry()
    p2_census()
    p3_rerank()
    log("=== QWEN3.6 GAUNTLET done ===")


if __name__ == "__main__":
    main()
