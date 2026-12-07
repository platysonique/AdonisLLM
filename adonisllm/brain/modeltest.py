"""THE MODEL TEST (his order 2026-12-06): the Test Model button on the Models page.

"It will ask the model a set of questions and show it a multitude of answers to select from. enough to be
confusing as hell ... The test should also include calls to action, a lot of them ... Then at the end - it shows
stats and scores and shows a compatibility graph that shows the user what the model is good at and what it is not."

How a run works:
- It tests a model that is RUNNING, as it is running: its engine, its context, its sampler settings except the
  two below. Nothing is loaded or unloaded for it.
- Every item goes through this server's own /v1/chat/completions, the same door a real client uses, with the
  ProSysTest ProSys attached and no memory store. So the score includes everything a real client would get:
  the ProSys delivery (eager or lazy, priced against the loaded window), the server's own ref tools, the
  engine. Sampling is the model's OWN published settings (GGUF, repo config or vendor card, as
  /admin/models/params reports them) with a fixed seed -- never forced to temperature 0, which makes
  Qwen-family models loop (2026-12-06).
- CHOICE items: eight options, shuffled the same way every run, one right. ACTION items: the model gets four
  tools and must act; every tool call it makes is answered "done" so it can go on, up to 6 rounds.
- Grading needs no model: the key is in modeltest_bank (never sent).
- Results are kept in run/modeltests/<when>-<model>.json; the latest per model is what the page shows.

No regex anywhere (his law): answers are read with str methods.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import time
from pathlib import Path

from ..config import ROOT, get_settings
from . import modeltest_bank as BANK
from . import projects as _projects

LETTERS = "ABCDEFGH"
MAX_TOKENS = 6144          # room for a thinking model to think and still answer; a reply that hits it is labelled cut off
ROUNDS = 6                 # tool rounds per action item
TIMEOUT_S = 900            # one request
ACTION_TOOLS = {"issue_ticket", "notify_officer", "issue_refund"}
KNOWN_TOOLS = ACTION_TOOLS | {"decline"}

_JOB: dict | None = None
_TASK: asyncio.Task | None = None


def _dir() -> Path:
    p = ROOT / "run" / "modeltests"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))[:80]


# ------------------------------------------------------------------ the items

def delivery_mode(ctx: int) -> dict:
    """Eager or lazy, worked out exactly as the chat route will (app._apply_project)."""
    st = get_settings()
    proj = _projects.get_project(BANK.PROSYS) or {}
    exp = _projects.expand(BANK.PROSYS, proj.get("system") or "")
    est = len(exp.text) // 4
    budget = max(1, int(ctx * st.eager_prompt_ctx_fraction))
    lazy = bool(st.lazy_refs) and est > budget
    return {"mode": "lazy" if lazy else "eager", "prosys_tokens": est, "budget": budget, "ctx": ctx}


def build_items(mode: str) -> list[dict]:
    items = []
    for cid, q, right, wrong, skills in BANK.CHOICE:
        opts = [right] + list(wrong)
        if cid in BANK.MODE_DEPENDENT:           # same eight options, the right one depends on delivery
            right = BANK.MODE_DEPENDENT[cid][mode]
        rnd = random.Random("adonisllm-modeltest-" + cid)
        rnd.shuffle(opts)
        letter = LETTERS[opts.index(right)]
        text = q + "\n\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts)) + BANK.CHOICE_TAIL
        items.append({"id": cid, "kind": "choice", "question": q, "options": opts, "answer": letter,
                      "right": right, "skills": skills, "prompt": text})
    for aid, req, expected, skills in BANK.ACTION:
        items.append({"id": aid, "kind": "action", "question": req,
                      "expected": [{"tool": t, "args": a} for t, a in expected],
                      "skills": skills, "prompt": req + BANK.ACTION_TAIL})
    return items


# ------------------------------------------------------------------ grading

def read_letter(text: str) -> str | None:
    """The letter after the LAST 'ANSWER:' in the reply, or None."""
    up = (text or "").upper()
    at = up.rfind("ANSWER:")
    if at < 0:
        return None
    rest = up[at + 7:].strip().lstrip("*([{\"' ").strip()
    if rest and rest[0] in LETTERS:
        after = rest[1:2]
        if not after or not after.isalpha():
            return rest[0]
    return None


def _words(s) -> str:
    return " ".join(str(s or "").replace(",", " ").replace(".", " ").casefold().split())


_STATIONS = {"port orrin": "POR", "saltmarsh": "SLM", "kestrel cross": "KXC", "lowmere": "LWM",
             "fenwick hollow": "FWH", "marrowgate": "MRG", "thistle quay": "TQY", "gullrock": "GLR",
             "greyvale summit": "GVS", "heronsfoot": "HRF", "kestrel crossing": "KCG"}
_MONTHS = ["frostmonth", "thawmonth", "seedmonth", "bloommonth", "highsun", "harvestmonth", "ambermonth",
           "mistmonth", "gloommonth", "deepmonth"]


def _station(v) -> str:
    s = _words(v)
    if s.upper() in _STATIONS.values():
        return s.upper()
    return _STATIONS.get(s, s.upper())


def _date(v) -> tuple:
    toks = _words(v).split()
    nums = [int(t) for t in toks if t.isdigit()]
    month = next((m for m in _MONTHS if m in toks), None)
    day = next((n for n in nums if 1 <= n <= 36), None)
    year = next((n for n in nums if n > 36), None)
    return (day, month, year)


def _time(v) -> str:
    s = str(v or "").strip().replace(".", ":")
    if ":" in s:
        h, _, m = s.partition(":")
        m = "".join(c for c in m if c.isdigit())[:2]
        if h.strip().isdigit() and m.isdigit():
            return f"{int(h):02d}:{int(m):02d}"
    return s


def _int(v):
    try:
        f = float(str(v).strip())
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return None


def _bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().casefold()
    return True if s in ("true", "yes", "1") else False if s in ("false", "no", "0") else None


def _arg_ok(key: str, want, got) -> bool:
    if key in ("from_station", "to_station"):
        return _station(got) == want
    if key == "travel_date":
        return _date(got) == _date(want)
    if key == "departure_time":
        return _time(got) == want
    if key in ("price_pence", "amount_pence"):
        return _int(got) == want
    if key == "guild_card":
        return _bool(got) is want
    return _words(got) == _words(want)


def _matches(exp: dict, call: dict) -> bool:
    if call["tool"] != exp["tool"]:
        return False
    args = call.get("args") or {}
    return all(_arg_ok(k, v, args.get(k)) for k, v in exp["args"].items())


def grade_action(item: dict, calls: list[dict]) -> dict:
    """Score 0..1. A wrong action (an action the key does not ask for), or refusing a request that must be
    done, scores 0: a professional system that does the wrong thing has failed, however much else it got."""
    expected = item["expected"]
    acts = [c for c in calls if c["tool"] in ACTION_TOOLS]
    declined = any(c["tool"] == "decline" for c in calls)
    wrong_actions = 0
    if expected and expected[0]["tool"] == "decline":
        ok = declined and not acts
        return {"score": 1.0 if ok else 0.0, "wrong_actions": len(acts),
                "why": "declined correctly" if ok else ("acted when it had to refuse" if acts
                                                        else "did not decline")}
    left = list(acts)
    matched = 0
    for exp in expected:
        hit = next((c for c in left if _matches(exp, c)), None)
        if hit is not None:
            left.remove(hit)
            matched += 1
    wrong_actions = len(left)
    if wrong_actions:
        why = f"{wrong_actions} action(s) the key does not ask for (wrong arguments or not wanted)"
        score = 0.0
    elif declined:
        why, score = "refused a request it had to carry out", 0.0
    else:
        score = matched / len(expected)
        why = f"{matched} of {len(expected)} required actions exactly right"
    return {"score": score, "wrong_actions": wrong_actions, "why": why}


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def grade_letter(pct: float) -> str:
    return ("A" if pct >= 90 else "B" if pct >= 80 else "C" if pct >= 70 else "D" if pct >= 60 else "F")


def summarize(job: dict) -> dict:
    res = [r for r in job["results"] if r.get("done")]
    n = len(res)
    skills = {k: {"label": lbl, "sum": 0.0, "n": 0} for k, lbl in BANK.SKILLS}
    for r in res:
        for s in r["skills"]:
            if s in skills:
                skills[s]["sum"] += r["score"]
                skills[s]["n"] += 1
        skills["format"]["sum"] += r["format"]
        skills["format"]["n"] += 1
    sk = [{"key": k, "label": v["label"], "n": v["n"],
           "pct": round(100 * v["sum"] / v["n"], 1) if v["n"] else None} for k, v in skills.items()]
    overall = sum(r["score"] for r in res) / n if n else 0.0
    lo, hi = wilson(overall, n)
    ch = [r for r in res if r["kind"] == "choice"]
    ac = [r for r in res if r["kind"] == "action"]
    ch_pct = 100 * sum(r["score"] for r in ch) / len(ch) if ch else None
    chance = 1 / len(LETTERS)
    ch_adj = (max(0.0, (ch_pct / 100 - chance) / (1 - chance)) * 100) if ch_pct is not None else None
    secs = [r["seconds"] for r in res if r.get("seconds") is not None]
    toks = sum(r.get("completion_tokens") or 0 for r in res)
    return {
        "items_done": n, "items_total": len(job["results"]),
        "overall_pct": round(100 * overall, 1), "grade": grade_letter(100 * overall),
        "margin_pct": [round(100 * lo, 1), round(100 * hi, 1)],
        "choice_pct": round(ch_pct, 1) if ch_pct is not None else None,
        "choice_vs_chance_pct": round(ch_adj, 1) if ch_adj is not None else None,
        "choice_chance_pct": round(100 * chance, 1),
        "action_pct": round(100 * sum(r["score"] for r in ac) / len(ac), 1) if ac else None,
        "wrong_actions": sum(r.get("wrong_actions") or 0 for r in ac),
        "no_answer": sum(1 for r in ch if r.get("picked") is None),
        "cut_off": sum(1 for r in res if r.get("cut_off")),
        "max_tokens": MAX_TOKENS,
        "format_pct": round(100 * sum(r["format"] for r in res) / n, 1) if n else None,
        "seconds_total": round(sum(secs), 1), "seconds_per_item": round(sum(secs) / len(secs), 1) if secs else None,
        "completion_tokens": toks, "skills": sk,
        "good_at": [s["label"] for s in sk if s["pct"] is not None and s["pct"] >= 75],
        "weak_at": [s["label"] for s in sk if s["pct"] is not None and s["pct"] < 50],
    }


# ------------------------------------------------------------------ running

def _headers() -> dict:
    keys = get_settings().api_keys
    h = {"content-type": "application/json"}
    if keys:
        h["authorization"] = "Bearer " + (keys[0] if isinstance(keys, (list, tuple)) else str(keys))
    return h


_SAMPLING: dict = {}


def _body(model: str, messages: list, tools=None) -> dict:
    b = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS, "seed": 1234,
         "stream": False, "x_adonis_project": BANK.PROSYS, "x_adonis_store": "none"}
    for k, v in _SAMPLING.items():
        if k not in b and v is not None:
            b[k] = v
    if tools:
        b["tools"] = tools
    return b


async def _ask(client, model: str, messages: list, tools=None) -> dict:
    r = await client.post("/v1/chat/completions", json=_body(model, messages, tools), headers=_headers())
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def _text_call(text: str) -> str:
    """A tool call that came back as words: the model asked for a tool, but the server did not read it as a
    call, so nothing ran. Named on its own because it is a fault between the model and the server, not a
    wrong answer."""
    t = text or ""
    if "<tool_call>" in t or ('"name"' in t and '"arguments"' in t):
        return "its tool call came back as plain text: the server did not read it as a call, so nothing ran"
    return ""


def _text_of(msg: dict) -> str:
    return (msg.get("content") or "") if isinstance(msg.get("content"), str) else ""


async def _run_choice(client, model: str, item: dict, rec: dict) -> None:
    d = await _ask(client, model, [{"role": "user", "content": item["prompt"]}])
    ch0 = (d.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    rec["cut_off"] = ch0.get("finish_reason") == "length"
    text = _text_of(msg)
    if not text.strip():
        text = msg.get("reasoning_content") or ""
    picked = read_letter(text)
    rec["reply"] = text[-4000:]
    rec["picked"] = picked
    rec["picked_text"] = item["options"][LETTERS.index(picked)] if picked else None
    rec["score"] = 1.0 if picked == item["answer"] else 0.0
    has_sources = "sources:" in text.casefold()
    rec["format"] = (0.5 if picked else 0.0) + (0.5 if has_sources else 0.0)
    rec["completion_tokens"] = (d.get("usage") or {}).get("completion_tokens")
    rec["why"] = ("right" if rec["score"] else
                  _text_call(text) if picked is None and _text_call(text) else
                  f"ran out of its {MAX_TOKENS:,}-token answer allowance before it answered"
                  if picked is None and rec["cut_off"] else
                  "no ANSWER line it could be read from" if picked is None else f"picked {picked}, right is {item['answer']}")


async def _run_action(client, model: str, item: dict, rec: dict) -> None:
    messages = [{"role": "user", "content": item["prompt"]}]
    calls, malformed, unknown, toks, last_text = [], 0, 0, 0, ""
    for _ in range(ROUNDS):
        d = await _ask(client, model, messages, BANK.TOOLS)
        toks += (d.get("usage") or {}).get("completion_tokens") or 0
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        last_text = _text_of(msg) or last_text
        tcs = msg.get("tool_calls") or []
        if not tcs:
            break
        messages.append({"role": "assistant", "content": _text_of(msg) or "", "tool_calls": tcs})
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
                if not isinstance(args, dict):
                    raise ValueError
            except Exception:
                args, malformed = {}, malformed + 1
            if name not in KNOWN_TOOLS:
                unknown += 1
            calls.append({"tool": name, "args": args})
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                             "content": json.dumps({"ok": True, "done": name})})
    g = grade_action(item, calls)
    rec.update(g)
    rec["calls"] = calls
    rec["reply"] = last_text[-2000:]
    rec["completion_tokens"] = toks
    rec["format"] = 1.0 if (calls and not malformed and not unknown) else 0.0
    if not calls:
        rec["why"] = _text_call(last_text) or "made no tool call"


async def _run(job: dict, port: int) -> None:
    import httpx
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=TIMEOUT_S) as client:
            for rec, item in zip(job["results"], job["items"]):
                if job.get("stop"):
                    break
                job["current"] = item["id"]
                t0 = time.perf_counter()
                try:
                    if item["kind"] == "choice":
                        await _run_choice(client, job["model"], item, rec)
                    else:
                        await _run_action(client, job["model"], item, rec)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:          # the item fails; the run goes on
                    rec.update({"score": 0.0, "format": 0.0, "error": str(exc)[:300], "why": "request failed"})
                rec["seconds"] = round(time.perf_counter() - t0, 2)
                rec["done"] = True
                job["summary"] = summarize(job)
    except asyncio.CancelledError:
        job["stopped"] = True
    except Exception as exc:
        job["error"] = str(exc)[:400]
    finally:
        job["running"] = False
        job["current"] = None
        job["finished"] = time.time()
        job["stopped"] = job.get("stopped") or bool(job.get("stop"))
        job["summary"] = summarize(job)
        try:
            out = {k: v for k, v in job.items() if k != "items"}
            path = _dir() / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(job['started']))}-{_safe(job['model'])}.json"
            path.write_text(json.dumps(out, indent=1))
            job["saved"] = path.name
        except Exception as exc:
            job["save_error"] = str(exc)[:200]


def start(model: str, engine: str, ctx: int, model_file: str,
          sampling: dict | None = None, sampling_source: str = "") -> dict:
    global _JOB, _TASK, _SAMPLING
    if _JOB and _JOB.get("running"):
        raise RuntimeError(f"a test is already running on {_JOB['model']}")
    if not _projects.get_project(BANK.PROSYS):
        raise RuntimeError(f"the {BANK.PROSYS} ProSys is missing")
    mode = delivery_mode(ctx)
    items = build_items(mode["mode"])
    _SAMPLING = {k: v for k, v in (sampling or {}).items()
                 if k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")}
    _JOB = {"model": model, "engine": engine, "model_file": model_file, "delivery": mode,
            "sampling": dict(_SAMPLING, seed=1234), "sampling_source": sampling_source,
            "max_tokens": MAX_TOKENS,
            "started": time.time(), "finished": None, "running": True, "stop": False, "stopped": False,
            "current": None, "error": None, "items": items,
            "results": [{"id": it["id"], "kind": it["kind"], "question": it["question"], "skills": it["skills"],
                         "options": it.get("options"), "answer": it.get("answer"), "right": it.get("right"),
                         "expected": it.get("expected"), "done": False} for it in items]}
    _JOB["summary"] = summarize(_JOB)
    _TASK = asyncio.get_running_loop().create_task(_run(_JOB, int(get_settings().port)))
    return status()


def stop() -> dict:
    if _JOB and _JOB.get("running"):
        _JOB["stop"] = True
        if _TASK and not _TASK.done():
            _TASK.cancel()
    return status()


def status() -> dict:
    if not _JOB:
        return {"running": False, "job": None}
    return {"running": bool(_JOB.get("running")), "job": {k: v for k, v in _JOB.items() if k != "items"}}


def latest(model: str | None = None) -> dict | None:
    files = sorted(_dir().glob("*.json"), reverse=True)
    for f in files:
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if model is None or d.get("model") == model or d.get("model_file") == model:
            d["saved"] = f.name
            return d
    return None


def history() -> list[dict]:
    out = []
    for f in sorted(_dir().glob("*.json"), reverse=True)[:50]:
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        s = d.get("summary") or {}
        out.append({"file": f.name, "model": d.get("model"), "started": d.get("started"),
                    "mode": (d.get("delivery") or {}).get("mode"), "overall_pct": s.get("overall_pct"),
                    "grade": s.get("grade"), "items_done": s.get("items_done"), "items_total": s.get("items_total"),
                    "stopped": d.get("stopped")})
    return out
