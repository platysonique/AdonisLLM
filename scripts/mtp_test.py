#!/usr/bin/env python3
"""MTP A/B: the founding model's MTP variant, spec-decode on vs off (SYCL,
per the I-quant rule), temp=0 so outputs are identical and comparable.
Results -> logs/mtp_results.txt"""
import json, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "logs/mtp_results.txt"
API = "http://127.0.0.1:11500"
MID = "Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-IQ3_M"
DET = {"temperature": 0.0, "seed": 7, "top_k": 1}

def log(s):
    with open(OUT, "a") as f: f.write(s + "\n")
    print(s, flush=True)

def post(p, b, t=1200):
    r = urllib.request.Request(API + p, data=json.dumps(b).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as x: return json.load(x)

def wait_download(max_min=120):
    t0 = time.time()
    while time.time() - t0 < max_min * 60:
        jobs = post("/admin/models/downloads", {}) if False else None
        with urllib.request.urlopen(API + "/admin/models/downloads", timeout=30) as r:
            jobs = json.load(r)["jobs"]
        mine = [j for j in jobs if "MTP-IQ3_M" in (j.get("filename") or "")]
        if mine and mine[0]["status"] == "done": return True
        if mine and mine[0]["status"] == "error":
            log(f"DOWNLOAD ERROR: {mine[0]['error'][:150]}"); return False
        time.sleep(30)
    log("DOWNLOAD TIMEOUT"); return False

def run(label, opts):
    post("/admin/models/unload", {}); time.sleep(4)
    body = {"model_id": MID, "engine": "llamacpp_sycl", "ctx": 1024}
    body.update(opts)
    t0 = time.time(); post("/admin/models/load", body, 1800)
    log(f"{label}: loaded in {time.time()-t0:.0f}s")
    post("/v1/chat/completions", {"model": MID, "max_tokens": 16, **DET,
         "messages": [{"role": "user", "content": "Say hi."}]})
    t0 = time.time()
    d = post("/v1/chat/completions", {"model": MID, "max_tokens": 100, **DET,
             "messages": [{"role": "user", "content": "Write ten lines about rivers."}]})
    dt = time.time() - t0
    ct = d.get("usage", {}).get("completion_tokens", 0)
    log(f"{label}: {ct} toks in {dt:.2f}s = {ct/dt:.2f} t/s")
    return ct

def main():
    log(f"=== MTP A/B start {time.strftime('%F %T')} ===")
    if not wait_download(): return
    log("MTP file down; forcing registry refresh")
    urllib.request.urlopen(API + "/admin/models?refresh=true", timeout=60).read()
    a = run("MTP-OFF (plain decode)", {})
    b = run("MTP-ON  (--spec-type draft-mtp, draft 2)",
            {"spec_type": "draft-mtp", "draft_max": 2})
    if a != b:
        log(f"NOTE: completion counts differ ({a} vs {b}) — compare per-token, not wall")
    # acceptance stats, if the child printed them
    import subprocess
    st = subprocess.run(["grep", "-iE", "draft|accept", str(ROOT / "run/llamacpp_sycl.log")],
                        capture_output=True, text=True).stdout.strip().splitlines()[-3:]
    for l in st: log("child: " + l[:150])
    post("/admin/models/unload", {})
    log("=== MTP A/B done ===")

main()
