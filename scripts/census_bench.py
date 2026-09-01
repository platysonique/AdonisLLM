#!/usr/bin/env python3
"""AdonisLLM census bench — examine EVERY model on the box, both engines.

Phases (all serial, health-gated, LOADFAIL/GENFAIL recorded, cooldowns):
  A. Full census: every discovered GGUF chat model that fits solo -> load on
     SYCL, measure decode; load on Vulkan, measure. => per-model backend table.
  B. Trio from variety: three smallest distinct models summing <=11.5GB
     weights -> best-first assignment + all-vulkan.
  C. Border attempt: big20b + smallest model at ctx 512 (clean-fail proven).
  D. Kaimera A/B at 8B: med8b on kaimera (2x5GB fits) vs plain vulkan,
     long-prompt end-to-end (via the AdonisLLM server on :11500).
Results -> logs/census_results.txt
"""
import json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adonisllm.models import registry  # noqa: E402

SYCL = ROOT / "vendor/llama.cpp/build/bin/llama-server"
VULK = ROOT / "vendor/llama.cpp/build-vulkan/bin/llama-server"
ENGINES = {"sycl": SYCL, "vulkan": VULK}
OUT = ROOT / "logs/census_results.txt"
SCAN = ["~/.cache/lm-studio/models", "~/.config/anythingllm-desktop/storage/models",
        "~/Downloads"]
PORT = 11700
SOLO_CAP_GB = 13.5
CTX = "1024"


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


def start(engine, path, port, ctx=CTX):
    cmd = [str(ENGINES[engine]), "-m", str(path), "--host", "127.0.0.1",
           "--port", str(port), "-ngl", "99", "-sm", "none", "-fa", "auto",
           "-ctk", "q8_0", "-ctv", "q8_0", "-c", ctx, "-np", "1"]
    lf = open(ROOT / f"logs/census_child_{port}.log", "w")
    return subprocess.Popen(cmd, env=env_for(engine), stdout=lf,
                            stderr=subprocess.STDOUT)


def healthy(port, proc, timeout=300):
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


def kill(procs):
    for p in procs:
        try:
            p.terminate(); p.wait(timeout=10)
        except Exception:
            try: p.kill()
            except Exception: pass
    time.sleep(4)


def gen(port, n=100, prompt="Write eight short lines about rivers."):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": n}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=420) as r:
        d = json.load(r)
    dt = time.time() - t0
    toks = d.get("usage", {}).get("completion_tokens", 0)
    return toks, dt, (toks / dt if dt > 0 else 0)


def measure_solo(m, engine):
    """Load one model on one engine, warm, measure. Returns t/s or reason str."""
    p = start(engine, m.path, PORT)
    try:
        if not healthy(PORT, p):
            return "LOADFAIL"
        try:
            gen(PORT, 25)                      # warm/JIT
            _, _, tps = gen(PORT)
            return round(tps, 1)
        except Exception as ex:
            return f"GENFAIL:{type(ex).__name__}"
    finally:
        kill([p])


def phase_a(models):
    log("== PHASE A: full census, every model x both engines ==")
    table = {}
    for m in models:
        gb = m.size_bytes / 1e9
        if gb > SOLO_CAP_GB:
            log(f"CENSUS {m.id} ({m.architecture or m.family}/{m.quant}/{gb:.1f}GB) SKIP >cap")
            continue
        row = {}
        for e in ENGINES:
            row[e] = measure_solo(m, e)
            log(f"CENSUS {m.id} ({m.architecture or m.family}/{m.quant}/{gb:.1f}GB) {e}={row[e]}")
        table[m.id] = (m, row)
    return table


def phase_b(table):
    log("== PHASE B: variety trio (3 smallest distinct, <=11.5GB weights) ==")
    ok = [(m, r) for m, r in
          ((mm, rr) for mm, rr in (v for v in table.values()))
          if any(isinstance(x, float) for x in r.values())]
    ok = [(m, r) for m, r in ok]
    ok.sort(key=lambda t: t[0].size_bytes)
    trio, seen, tot = [], set(), 0.0
    for m, r in ok:
        if m.path in seen:
            continue
        gb = m.size_bytes / 1e9
        if tot + gb <= 11.5 and len(trio) < 3:
            trio.append((m, r)); seen.add(m.path); tot += gb
    if len(trio) < 3:
        log("TRIO skipped: not enough distinct fitting models")
        return
    def working(r, prefer):
        if isinstance(r.get(prefer), float):
            return prefer
        return max(r, key=lambda e: r[e] if isinstance(r[e], float) else 0)
    for label, assign in [
        ("best-first", [working(r, max(r, key=lambda e: r[e] if isinstance(r[e], float) else 0))
                        for _, r in trio]),
        ("vulkan-pref", [working(r, "vulkan") for _, r in trio]),
    ]:
        procs = []
        try:
            failed = False
            for i, ((m, _), e) in enumerate(zip(trio, assign)):
                p = start(e, m.path, PORT + i)
                if not healthy(PORT + i, p):
                    log(f"TRIO {label} LOADFAIL at {m.id}@{e}")
                    failed = True
                    break
                procs.append(p)
            if failed:
                continue
            warm_fail = False
            for i in range(3):
                try:
                    gen(PORT + i, 25)
                except Exception as ex:
                    log(f"TRIO {label} GENFAIL warm at #{i} ({type(ex).__name__})")
                    warm_fail = True
                    break
            if warm_fail:
                continue
            res = [None] * 3
            def w(i):
                try: res[i] = gen(PORT + i)
                except Exception as ex: res[i] = (0, 0, 0)
            ts = [threading.Thread(target=w, args=(i,)) for i in range(3)]
            [t.start() for t in ts]; [t.join(timeout=420) for t in ts]
            tot_tps = sum(r[2] for r in res if r)
            parts = ", ".join(f"{m.id.split('/')[-1][:22]}@{e}={res[i][2]:.1f}"
                              for i, ((m, _), e) in enumerate(zip(trio, assign)))
            log(f"TRIO {label} combined={tot_tps:.1f}t/s :: {parts}")
        finally:
            kill(procs)


def phase_c(models):
    log("== PHASE C: border attempt big+smallest at ctx 512 (clean-fail OK) ==")
    big = next((m for m in models if m.size_bytes / 1e9 > 11), None)
    small = min(models, key=lambda m: m.size_bytes)
    if not big:
        log("BORDER skipped: no big model")
        return
    for eb, es in [("sycl", "vulkan"), ("sycl", "sycl")]:
        procs = []
        try:
            p1 = start(eb, big.path, PORT, ctx="512")
            if not healthy(PORT, p1):
                log(f"BORDER LOADFAIL {big.id}@{eb}")
                kill([p1]); continue
            procs.append(p1)
            p2 = start(es, small.path, PORT + 1, ctx="512")
            if not healthy(PORT + 1, p2):
                log(f"BORDER {big.id}@{eb} OK but +{small.id}@{es} LOADFAIL (border confirmed)")
                continue
            procs.append(p2)
            try:
                gen(PORT, 25); gen(PORT + 1, 25)
            except Exception as ex:
                log(f"BORDER GENFAIL warm ({type(ex).__name__})")
                continue
            res = [None, None]
            def w(i):
                try: res[i] = gen(PORT + i)
                except Exception: res[i] = (0, 0, 0)
            ts = [threading.Thread(target=w, args=(i,)) for i in (0, 1)]
            [t.start() for t in ts]; [t.join(timeout=420) for t in ts]
            log(f"BORDER RESULT big@{eb}={res[0][2]:.1f}t/s + small@{es}={res[1][2]:.1f}t/s "
                f"combined={res[0][2]+res[1][2]:.1f}")
        finally:
            kill(procs)


def phase_d():
    log("== PHASE D: Kaimera A/B at 8B (long prompt, via :11500) ==")
    api = "http://127.0.0.1:11500"
    def post(path, body):
        req = urllib.request.Request(api + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    long_prompt = ("The quick brown fox jumps over the lazy dog. " * 80
                   + " Summarize in one line.")
    model_id = "DeepSeek-R1-0528-Qwen3-8B-GGUF/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M"
    try:
        for eng in ("kaimera", "llamacpp_vulkan", "llamacpp_sycl"):
            post("/admin/models/unload", {})
            time.sleep(3)
            post("/admin/models/load", {"model_id": model_id, "engine": eng, "ctx": 2048})
            body = {"model": model_id, "max_tokens": 60,
                    "messages": [{"role": "user", "content": long_prompt}]}
            t0 = time.time(); post("/v1/chat/completions", body)  # cold/warm
            t1 = time.time(); post("/v1/chat/completions", body)
            t2 = time.time()
            log(f"KAIMERA-AB {eng}: cold={t1-t0:.2f}s warm={t2-t1:.2f}s")
        post("/admin/models/unload", {})
    except Exception as ex:
        log(f"KAIMERA-AB failed: {type(ex).__name__}: {ex}")


def rebuild_table(models):
    """Reparse prior CENSUS lines so phases B+ can rerun without repeating A."""
    table = {}
    bymid = {m.id: m for m in models}
    for line in OUT.read_text().splitlines():
        if not line.startswith("CENSUS ") or " SKIP" in line:
            continue
        try:
            rest = line[len("CENSUS "):]
            mid = rest.split(" (", 1)[0]
            kv = rest.rsplit(") ", 1)[1]
            eng, val = kv.split("=", 1)
            m = bymid.get(mid)
            if not m:
                continue
            row = table.setdefault(mid, (m, {}))[1]
            try:
                row[eng] = float(val)
            except ValueError:
                row[eng] = val
        except (IndexError, ValueError):
            continue
    return table


def main():
    log(f"=== CENSUS BENCH start {time.strftime('%F %T')} ===")
    models = registry.scan(SCAN)
    # chat models only: exclude embedders/encoders by known ids
    models = [m for m in models
              if "embed" not in m.id.lower() and "mimi" not in m.id.lower()
              and "csm" not in m.id.lower()]
    log(f"discovered {len(models)} chat-capable GGUFs")
    phases = os.environ.get("ADONIS_CENSUS_PHASES", "ABCD")
    table = phase_a(models) if "A" in phases else rebuild_table(models)
    if "B" in phases: phase_b(table)
    if "C" in phases: phase_c(models)
    if "D" in phases: phase_d()
    log("=== CENSUS BENCH done ===")


if __name__ == "__main__":
    main()
