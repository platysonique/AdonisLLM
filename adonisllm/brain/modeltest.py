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
import hashlib
import json
import math
import random
import time
from pathlib import Path

from ..config import ROOT, get_settings
from . import modeltest_bank as BANK
from . import modeltest_code as K
from . import modeltest_desk as D
from . import modeltest_extra as X
from . import projects as _projects
from . import prompt_tools as _notes

LETTERS = "ABCDEFGH"
MAX_TOKENS = 6144          # room for a thinking model to think and still answer; a reply that hits it is labelled cut off
ROUNDS = 6                 # tool rounds per action item
# A railway job that ends with words and no tool call is REFUSED and sent back, as his real strict system
# does («shouldnt the real test on this be a refusal if no tool call, so the model can try again? ... if the
# model just plainly doesn't call a tool then it actually sucks.», 2026-12-20). These refusals have their
# own budget and do not use up ROUNDS. A no-call is a normal ending once a graded action (ticket, refund,
# radio or decline) has been accepted.
NO_CALL_REFUSALS = 3
NO_CALL_REFUSAL = ("Refused: you made no tool call, so nothing was done. Words alone do nothing. If money is "
                   "involved, work the sum in the calculator first. Then make the call: issue_ticket, "
                   "issue_refund or notify_officer, or decline with the reason.")
UNREADABLE_CALL = {"ok": False, "error": "this call's arguments could not be read (cut short, or not JSON), so "
                                         "nothing was done. Make the call again, whole."}
TIMEOUT_S = 900            # one request
ACTION_TOOLS = {"issue_ticket", "notify_officer", "issue_refund"}
# Helper tools: the calculator and the two note-reading tools. They are really carried out, they are never
# a graded action, and a round made only of them does not use up ROUNDS. Seen 2026-12-20 19:31-20:13 in his
# log: a return ticket needed six calculator sums and the six rounds were gone before a ticket could be
# issued; and read_prompt_ref was answered {"done"} with no note, so the model guessed a callsign.
HELPERS = {"calculator"} | set(_notes.TOOL_NAMES)
HELPER_ROUNDS = 24         # rounds made only of helper calls, per item, before the item is stopped
KNOWN_TOOLS = ACTION_TOOLS | {"decline"} | HELPERS
OFFICE_ROUNDS = 8          # tool rounds for the office, marker and puzzle items
LIVE_CHARS = 12000         # how much of the live thinking/words the page is sent

# His suites (2026-12-20): «there should be a "full suite" "vision" "tool use" etc». Each part can run alone;
# results are kept per item, so a part run later adds to what the model already has (compound()).
# Each section stands on its own (his order 2026-12-25: «each section needs to be properly separated in the
# testing page. there's still "grouped together" in the categories»). Before, the sums sat inside Questions,
# the railway jobs and the office tools shared Tool use, and the marker items sat inside Vision.
PARTS = ("questions", "arithmetic", "coding", "tools", "actions") + D.PARTS + ("vision", "markers", "puzzles")
SUITES = dict({"full": set(PARTS), "amend": set(PARTS)}, **{p: {p} for p in PARTS})
SUITE_LABELS = {"amend": "Brought up to date", "full": "Full suite", "questions": "Questions", "arithmetic": "Arithmetic", "coding": "Coding",
                "tools": "Tool use", "actions": "Railway actions", "vision": "Vision", "markers": "Markers",
                **D.PART_LABELS,
                "puzzles": "Puzzles"}
ALL_SKILLS = ([s for s in BANK.SKILLS if s[0] != "format"] + X.EXTRA_SKILLS + [K.SKILL] + D.SKILLS
              + [s for s in BANK.SKILLS if s[0] == "format"])
_KIND_PART = {"desk": "actions", "action": "actions", "tool": "tools", "sight": "vision", "marker": "markers", "puzzle": "puzzles",
              "code": "coding"}


def part_of(r: dict) -> str:
    """The section an item belongs to, read from what the item is. A run saved before the sections were split
    is sorted the same way, so its old results land in the right section too."""
    if r.get("kind") == "choice":
        return "arithmetic" if "math" in (r.get("skills") or []) else "questions"
    if r.get("kind") == "desk":
        return r.get("part") if r.get("part") in D.PARTS else "chains"
    return _KIND_PART.get(r.get("kind"), "tools")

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
    # the same decision the chat route makes, so a ProSys's own lazy-load switch is counted here too
    plan = _projects.delivery_plan(BANK.PROSYS, ctx, st.eager_prompt_ctx_fraction, bool(st.lazy_refs))
    return {"mode": "lazy" if plan["mode"] == "lazy" else "eager", "prosys_tokens": plan["est"],
            "budget": plan["budget"], "ctx": ctx}


def build_items(mode: str, parts: set[str] | None = None, vision: bool = False) -> list[dict]:
    parts = set(PARTS) if parts is None else parts
    items = []
    for cid, q, right, wrong, skills in BANK.CHOICE:
        part = part_of({"kind": "choice", "skills": skills})
        if part not in parts:
            continue
        opts = [right] + list(wrong)
        if cid in BANK.MODE_DEPENDENT:           # same eight options, the right one depends on delivery
            right = BANK.MODE_DEPENDENT[cid][mode]
        rnd = random.Random("adonisllm-modeltest-" + cid)
        rnd.shuffle(opts)
        letter = LETTERS[opts.index(right)]
        offered = cid not in BANK.CHOICE_BY_HAND
        text = (q + "\n\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts)) + BANK.CHOICE_TAIL
                + (BANK.CALC_OFFERED if offered else BANK.CALC_WITHHELD))
        items.append({"id": cid, "kind": "choice", "part": part, "question": q, "options": opts,
                      "answer": letter, "right": right, "skills": skills, "prompt": text,
                      "calculator": offered, "mode_dependent": cid in BANK.MODE_DEPENDENT})
    for aid, req, expected, skills in (BANK.ACTION if "actions" in parts else []):
        items.append({"id": aid, "kind": "action", "part": "actions", "question": req,
                      "expected": [{"tool": t, "args": a} for t, a in expected],
                      "skills": skills, "prompt": req + BANK.ACTION_TAIL, "level": D.RAIL_LEVEL.get(aid, 3)})
    if "actions" in parts:
        # his order 2026-12-25: ascending difficulty
        acts = sorted((it for it in items if it["part"] == "actions"), key=lambda it: it["level"])
        items = [it for it in items if it["part"] != "actions"] + acts
    items += D.build_items(parts)
    code = K.build_items() if "coding" in parts else []
    every = items + code + X.build_items(parts, vision)
    every.sort(key=lambda it: PARTS.index(it["part"]))        # a run goes section by section (the sort keeps each section's own order)
    out = [_with_limit(it) for it in every]
    for it in out:
        it["fp"] = item_print(it)
    return out


# His words 2026-12-20: «SO HOW THE FUCK IS IT SUPPOSED TO KNOW THAT IT NEEDS URGENC?» — the model was never
# told its reply is cut off at MAX_TOKENS. Every item's first message now says so, with the number.
LIMIT_LINE = (f"\n\nLimit: each reply, thinking included, is cut off at {MAX_TOKENS:,} tokens. What comes after "
              f"the cut scores nothing, so answer well before it.")


def context_needed(ctx: int | None = None) -> dict:
    """How much context a model needs to take the test (his order 2026-12-25: «There also needs to be a Notice
    on the test page that lets you know how much context you need to be able to take the test.»). Worked out
    from the ProSys as it stands on disk and the server's own rule for handing notes over whole; no model call.
    whole: the smallest window in which every linked note is in front of the model. Under it the notes come
    as a list and the model must open what it needs."""
    st = get_settings()
    frac = float(st.eager_prompt_ctx_fraction)
    est = _projects.delivery_plan(BANK.PROSYS, 10 ** 9, frac, bool(st.lazy_refs))["est"]
    whole = int(math.ceil(est / frac)) if frac > 0 else None
    out = {"prosys_tokens": est, "fraction": frac, "whole": whole, "answer_tokens": MAX_TOKENS,
           "one_reply": est + MAX_TOKENS, "ctx": ctx}
    if ctx:
        out["mode"] = delivery_mode(ctx)["mode"]
        out["enough_for_whole"] = bool(whole) and ctx >= whole
        out["enough_for_reply"] = ctx >= out["one_reply"]
    return out


# ---------------------------------------------------------------- amending a model's earlier test
# His order 2026-12-25: «plus the ability to automatically amend to a previous test taken by the model as long
# as the exact model is matched. you'll have to find a fast clever way to do that.»
# Two prints, both made without a model call:
#   the model's print: its file's size and a hash of its first and last mebibyte. The same file matches
#       wherever it sits and whatever it is called; another quantization or another build does not.
#   an item's print: a hash of what the model is asked and what counts as right. An item that is new, or
#       whose wording or key changed, has a print the model's saved results do not hold.
# An amending run asks only the items whose print is missing; compound() then reads the whole test together.

_PRINT_BYTES = 1 << 20


def model_print(path: str) -> str | None:
    try:
        p = Path(path)
        size = p.stat().st_size
        hsh = hashlib.sha1(str(size).encode())
        with p.open("rb") as f:
            hsh.update(f.read(_PRINT_BYTES))
            if size > 2 * _PRINT_BYTES:
                f.seek(size - _PRINT_BYTES)
                hsh.update(f.read(_PRINT_BYTES))
        return hsh.hexdigest()[:20]
    except OSError:
        return None


def item_print(it: dict) -> str:
    fields = [it.get("kind"),
              it.get("prompt") if isinstance(it.get("prompt"), str) else it.get("question"),
              it.get("answer"), it.get("expected"), it.get("key"), it.get("keys"),
              it.get("check"), it.get("interrupt"), it.get("target"), it.get("picture")]
    # A MODE_DEPENDENT item (C19) keeps the same eight options and the same question words whichever way the
    # ProSys is delivered -- only WHICH option is right moves. The correct letter already captures today's
    # change, but two keys could shuffle to the same letter; hashing the resolved right-answer TEXT as well
    # makes any key change seen as changed. Added ONLY for mode-dependent items, so every other item's print
    # is byte-identical to before and no other saved result is disturbed.
    if it.get("mode_dependent"):
        fields.append(it.get("right"))
    body = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha1(body.encode()).hexdigest()[:16]


def _same_model(d: dict, model_file: str | None, mprint: str | None) -> bool:
    """A saved run is of this exact model: its print matches. A run saved before prints were kept is matched
    by its file path, the only thing it recorded."""
    if d.get("model_print"):
        return bool(mprint) and d["model_print"] == mprint
    return bool(model_file) and d.get("model_file") == model_file


def owed(model_file: str, mode: str, vision: bool, mprint: str | None = None) -> dict:
    """What this exact model's saved test is missing against the test as it stands now."""
    mprint = mprint or model_print(model_file)
    items = build_items(mode, None, vision)
    c = compound(model_file, mprint=mprint, keep_retired=True)
    have = {r["id"]: r for r in (c or {}).get("results") or []}
    new, changed = [], []
    for it in items:
        r = have.get(it["id"])
        if r is None:
            new.append(it["id"])
        elif (r.get("fp") or "") != it["fp"] and (r.get("fp") or r.get("question") != it["question"]
                                                  or r.get("kind") != it["kind"]
                                                  or (it["kind"] == "choice" and "calculator" not in r)
                                                  or it["id"] in BANK.MODE_DEPENDENT):
            # a result with no print is compared by its question's words; an eight-option question answered
            # before the calculator was offered on it (2026-12-25) was asked differently, so it is asked again.
            # A MODE_DEPENDENT item's words don't change when its key does, so a saved result with no print can't
            # be trusted by words alone -- re-ask it, so a key change is never missed on a pre-print run.
            changed.append(it["id"])
    now = {it["id"] for it in build_items(mode, None, True)}
    return {"tested_before": bool(c), "runs": (c or {}).get("runs", 0), "have": len(have), "new": new,
            "changed": changed, "retired": sorted(i for i in have if i not in now),
            "owed": new + changed, "model_print": mprint}


def _with_limit(it: dict) -> dict:
    if isinstance(it.get("prompt"), str):
        it["prompt"] += LIMIT_LINE
    if isinstance(it.get("content"), str):
        it["content"] += LIMIT_LINE
    elif isinstance(it.get("content"), list):
        it["content"] = list(it["content"]) + [{"type": "text", "text": LIMIT_LINE.strip()}]
    return it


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
    skills = {k: {"label": lbl, "sum": 0.0, "n": 0} for k, lbl in ALL_SKILLS}
    for r in res:
        for s in r["skills"]:
            if s in skills:
                skills[s]["sum"] += r["score"]
                skills[s]["n"] += 1
        skills["format"]["sum"] += r.get("format", 0.0)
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
    parts = {}
    for p in PARTS:
        pr = [r for r in res if part_of(r) == p]
        tot = sum(1 for r in job["results"] if part_of(r) == p)
        if tot:
            parts[p] = {"label": SUITE_LABELS[p], "n": len(pr), "total": tot,
                        "pct": round(100 * sum(r["score"] for r in pr) / len(pr), 1) if pr else None}
    # Arithmetic, read two ways (his order 2026-12-25): the sums asked with the calculator offered, and the
    # few asked by hand. A run saved before the calculator was offered counts as by hand, which it was.
    ar = [r for r in ch if part_of(r) == "arithmetic"]
    hand = [r for r in ar if not r.get("calculator")]
    calc = [r for r in ar if r.get("calculator")]
    code = [r for r in res if r["kind"] == "code"]
    sight = [r for r in res if r["kind"] == "sight"]
    toolish = [r for r in res if r["kind"] in ("tool", "marker", "puzzle")]
    secs = [r["seconds"] for r in res if r.get("seconds") is not None]
    toks = sum(r.get("completion_tokens") or 0 for r in res)
    w_tok = sum(r.get("write_tokens") or 0 for r in res)
    w_sec = sum(r.get("write_seconds") or 0 for r in res)
    return {
        # the model's writing speed over the run: all tokens written / all time spent writing them
        "tokens_per_second": round(w_tok / w_sec, 1) if w_sec > 0 else None,
        "speed_tokens": w_tok, "speed_seconds": round(w_sec, 1),
        "speed_replies": sum(r.get("write_replies") or 0 for r in res),
        "speed_unmeasured": sum(r.get("write_unmeasured") or 0 for r in res),
        "items_done": n, "items_total": len(job["results"]),
        "overall_pct": round(100 * overall, 1), "grade": grade_letter(100 * overall),
        "margin_pct": [round(100 * lo, 1), round(100 * hi, 1)],
        "choice_pct": round(ch_pct, 1) if ch_pct is not None else None,
        "choice_vs_chance_pct": round(ch_adj, 1) if ch_adj is not None else None,
        "choice_chance_pct": round(100 * chance, 1),
        "action_pct": round(100 * sum(r["score"] for r in ac) / len(ac), 1) if ac else None,
        "action_first_try_pct": (round(100 * sum(r.get("first_try_score", r["score"]) for r in ac) / len(ac), 1)
                                 if ac else None),
        "first_try_pct": (round(100 * sum(r.get("first_try_score", r["score"]) for r in res) / n, 1) if n else None),
        "no_call_refusals": sum(r.get("no_call_refusals") or 0 for r in ac),
        "wrong_actions": sum(r.get("wrong_actions") or 0 for r in ac),
        "no_answer": sum(1 for r in ch if r.get("picked") is None),
        "cut_off": sum(1 for r in res if r.get("cut_off")),
        "max_tokens": MAX_TOKENS,
        "format_pct": round(100 * sum(r.get("format", 0.0) for r in res) / n, 1) if n else None,
        "parts": parts,
        "by_hand_pct": round(100 * sum(r["score"] for r in hand) / len(hand), 1) if hand else None,
        "by_hand_items": len(hand),
        "with_calculator_pct": round(100 * sum(r["score"] for r in calc) / len(calc), 1) if calc else None,
        "with_calculator_items": len(calc),
        "calculator_used": sum(1 for r in ch if [x for x in (r.get("sums") or []) if not x.get("refused")]),
        "calculator_offered": sum(1 for r in ch if r.get("calculator")),
        "code_checks_passed": sum(r.get("passed") or 0 for r in code),
        "code_checks_total": sum(r.get("checks_total") or 0 for r in code),
        "sight_points": [{"id": r["id"], "picture": r.get("picture"), "points": r.get("points"),
                          "main_seen": r.get("main_seen"), "flag": r.get("main_missed_but_saw")} for r in sight],
        "tools_reached": sum(1 for r in toolish if r.get("reached")), "tools_items": len(toolish),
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


def _body(model: str, messages: list, tools=None, project: str = BANK.PROSYS) -> dict:
    # Streamed (his order 2026-12-20: «i want to see the models responses streaming in real time. Even its
    # thought process.»). The railway items carry the ProSysTest notes; the new parts carry none.
    # The dice move with each reply inside one job: 1234 for the first, 1235 after one reply, and so on. With
    # one seed for every request a model that was refused wrote the same reply again word for word (seen
    # 2026-12-26 05:36-05:37: 567 tokens three times, 249 tokens four times), so three tries were one try.
    # The first reply of every job is drawn exactly as before.
    turn = sum(1 for m in messages if m.get("role") == "assistant")
    b = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS, "seed": 1234 + turn,
         "stream": True, "stream_options": {"include_usage": True},
         "x_adonis_project": project, "x_adonis_store": "none"}
    for k, v in _SAMPLING.items():
        if k not in b and v is not None:
            b[k] = v
    if tools:
        b["tools"] = tools
    return b


_LIVE: dict | None = None      # the item being answered right now: what the page shows as it arrives

# The model's speed, averaged over the run (his order 2026-12-21: «the tester should also average out
# the speed of the model»). After each reply the engine says how many tokens it wrote and how long the
# writing took (llama-server's own "timings"); the tester adds them up per item and over the run, and
# the average is all tokens written divided by all time spent writing. Not counted: the wait before the
# first word, the time a tool takes, and a reply the engine gave no figures for.
_CLOCK: dict | None = None     # the item being answered right now: tokens written, milliseconds writing
_ENGINE: str | None = None     # the engine this run is on


def _engine_timings():
    """The engine's figures for the last reply it wrote. The both-halves engine (kaimera) writes with
    its second half, so the figures are kept there."""
    if not _ENGINE:
        return None
    try:
        from ..engines.router import get_engine
        eng = get_engine(_ENGINE)
    except Exception:
        return None
    for holder in (eng, getattr(eng, "_decode", None)):
        t = getattr(holder, "last_timings", None) if holder is not None else None
        if t:
            return t
    return None


def _clock_add(before) -> None:
    """Add the reply just written to the item's count. `before` is what the engine held before the
    request: the same figures still there means this reply brought none, and nothing is added."""
    if _CLOCK is None:
        return
    t = _engine_timings()
    if not t or t is before:
        _CLOCK["unmeasured"] += 1
        return
    n, ms = t.get("predicted_n") or 0, t.get("predicted_ms") or 0
    if n > 0 and ms > 0:
        _CLOCK["tokens"] += int(n)
        _CLOCK["ms"] += float(ms)
        _CLOCK["replies"] += 1
    else:
        _CLOCK["unmeasured"] += 1


def _live_add(key: str, text: str) -> None:
    if _LIVE is not None and text:
        _LIVE[key] = (_LIVE.get(key, "") + text)[-LIVE_CHARS:]


async def _ask(client, model: str, messages: list, tools=None, project: str = BANK.PROSYS) -> dict:
    """One streamed request, read as it arrives into the live view, then handed back in the shape of a
    plain (non-streamed) reply so the graders read it exactly as before."""
    content, reasoning, calls, finish, usage = [], [], {}, None, None
    held = _engine_timings()
    async with client.stream("POST", "/v1/chat/completions", json=_body(model, messages, tools, project),
                             headers=_headers()) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread()).decode(errors='replace')[:300]}")
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                ch = json.loads(data)
            except ValueError:
                continue
            if ch.get("error"):
                raise RuntimeError(str((ch["error"] or {}).get("message") or ch["error"])[:300])
            if ch.get("usage"):
                usage = ch["usage"]
            for c in ch.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    _live_add("thinking", d["reasoning_content"])
                if d.get("content"):
                    content.append(d["content"])
                    _live_add("said", d["content"])
                for tc in d.get("tool_calls") or []:
                    idx = tc.get("index")
                    if idx is None:
                        idx = len(calls) if (tc.get("id") or not calls) else max(calls)
                    cur = calls.setdefault(idx, {"id": tc.get("id") or "", "type": "function",
                                                 "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["function"]["name"] = fn["name"]
                    arg = fn.get("arguments")
                    if isinstance(arg, dict):
                        cur["function"]["arguments"] = json.dumps(arg)
                    elif arg:
                        cur["function"]["arguments"] += arg
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
    _clock_add(held)
    tcs = [calls[k] for k in sorted(calls)]
    for tc in tcs:
        _live_add("said", f"\n[calls {tc['function']['name']}({tc['function']['arguments']})]\n")
    msg = {"role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning) or None}
    if tcs:
        msg["tool_calls"] = tcs
    return {"choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage or {}}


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
    messages = [{"role": "user", "content": item["prompt"]}]
    # The calculator is offered on the questions, all but the few asked by hand (his order 2026-12-25). It is
    # the same calculator, under the same rule, as on the railway jobs: a number typed into a sum must be a
    # figure from the notes or the question, or an earlier result.
    offered = bool(item.get("calculator"))
    allowed = set(_notes.TOOL_NAMES) | ({"calculator"} if offered else set())
    calc, sums = {"calc": []}, []
    figures = X.note_figures(BANK.PROSYS) | X.figures_in(item["question"]) if offered else set()
    for _ in range(HELPER_ROUNDS + 1):
        d = await _ask(client, model, messages, [X.CALCULATOR] if offered else None)
        ch0 = (d.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        tcs = [tc for tc in (msg.get("tool_calls") or [])
               if ((tc.get("function") or {}).get("name") or "") in allowed]
        if not tcs:
            break
        # A note read or a sum that reaches the tester is really carried out, and the question goes on with it.
        messages.append({"role": "assistant", "content": _text_of(msg) or "", "tool_calls": tcs})
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or {})
                if not isinstance(args, dict):
                    args = {}
            except Exception:
                args = {}
                fn["arguments"] = "{}"                  # never sent back to the engine broken (see _run_action)
                messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                                 "content": json.dumps(UNREADABLE_CALL)})
                continue
            if name == "calculator":
                typed = X.unknown_figures(args.get("expression", ""), figures, calc["calc"])
                out = X.refused_figures(typed) if typed else X.run_office_tool(calc, "calculator", args)
                sums.append({"expression": str(args.get("expression", "")), "result": out.get("result"),
                             "refused": bool(out.get("refused")), "error": out.get("error")})
            else:
                out = _notes.run(BANK.PROSYS, name, args)
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                             "content": json.dumps(out)})
    rec["calculator"] = offered
    rec["sums"] = sums
    rec["cut_off"] = ch0.get("finish_reason") == "length"
    text = _text_of(msg)
    if not text.strip():
        text = msg.get("reasoning_content") or ""
    picked = read_letter(text)
    rec["reply"] = text[-4000:]
    rec["thinking"] = (msg.get("reasoning_content") or "")[-4000:]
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
    thinking, calc, refused = "", {"calc": []}, []
    no_call, first_try = 0, None
    rounds = helper_rounds = 0
    figures = X.note_figures(BANK.PROSYS) | X.figures_in(item["question"])
    while rounds < ROUNDS and helper_rounds < HELPER_ROUNDS:
        d = await _ask(client, model, messages, BANK.TOOLS + [X.CALCULATOR])
        toks += (d.get("usage") or {}).get("completion_tokens") or 0
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        last_text = _text_of(msg) or last_text
        thinking += msg.get("reasoning_content") or ""
        tcs = msg.get("tool_calls") or []
        if not tcs:
            if [c for c in calls if c["tool"] not in HELPERS]:
                break                                   # a graded action has landed: a normal ending
            if first_try is None:
                first_try = grade_action(item, list(calls))
            if no_call >= NO_CALL_REFUSALS:
                break
            no_call += 1
            messages.append({"role": "assistant", "content": _text_of(msg) or ""})
            messages.append({"role": "user", "content": NO_CALL_REFUSAL})
            continue
        if all(((tc.get("function") or {}).get("name") or "") in HELPERS for tc in tcs):
            helper_rounds += 1                          # sums and note reads do not use up ROUNDS
        else:
            rounds += 1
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
                # Seen 2026-12-26: a call cut short went back to the engine as it was, the engine answered
                # 500 and the whole job was marked "request failed". Now the call is answered: say so, go on.
                args, malformed = {}, malformed + 1
                fn["arguments"] = "{}"
                messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                                 "content": json.dumps(UNREADABLE_CALL)})
                continue
            if name not in KNOWN_TOOLS:
                unknown += 1
            # The calculator really works (his order 2026-12-20); the railway actions are answered "done".
            # A price or refund not worked out with the calculator is REFUSED, as his real system refuses a
            # figure done by hand («we have a strict system that doesn't allow you to do that. why aren't
            # testing like that?», 2026-12-20). A refused call is not an action: it never reaches the grader.
            money = {"issue_ticket": "price_pence", "issue_refund": "amount_pence"}.get(name)
            if name == "calculator":
                # A number typed into a sum must be a figure from the notes or the request, or an earlier
                # result: a figure worked out by hand is refused here too.
                typed = X.unknown_figures(args.get("expression", ""), figures, calc["calc"])
                out = X.refused_figures(typed) if typed else X.run_office_tool(calc, "calculator", args)
            elif name in _notes.TOOL_NAMES:             # the note is really read, as the server reads it
                out = _notes.run(BANK.PROSYS, name, args)
            elif money and X._num(args.get(money)) == 0:
                # Seen 2026-12-26 05:59 (A14, 10 minutes late): the model worked out that nothing was owed and
                # sent a refund of 0. The gate answered "0 is not a calculator result ... send its last
                # result", and it then paid out the calculator's last result, the whole fare. The gate says
                # what it needs: nothing to pay is not a payment.
                out = {"ok": False, "refused": True,
                       "error": f"refused: {name} with 0 pence pays or sells nothing. When nothing is to be paid "
                                f"or charged, the request is not carried out: call decline with the reason "
                                f"from the notes."}
            elif money and not X.from_calculator(args.get(money), calc["calc"], exact=True):
                out = X.refused_by_hand(money, args.get(money), calc["calc"])
            else:
                out = {"ok": True, "done": name}
            if out.get("refused"):
                refused.append({"tool": name, "args": args})
            else:
                calls.append({"tool": name, "args": args})
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                             "content": json.dumps(out)})
    g = grade_action(item, calls)
    rec.update(g)
    rec["calls"] = calls
    rec["refused_by_hand"] = refused
    rec["no_call_refusals"] = no_call
    rec["first_try_score"] = (first_try or g)["score"]
    rec["first_try_why"] = (first_try or g).get("why")
    rec["reply"] = last_text[-2000:]
    rec["thinking"] = thinking[-4000:]
    rec["completion_tokens"] = toks
    rec["format"] = 1.0 if (calls and not malformed and not unknown) else 0.0
    if not calls:
        rec["why"] = _text_call(last_text) or "made no tool call"
    elif not [c for c in calls if c["tool"] not in HELPERS] and not refused:
        rec["why"] = (f"used the calculator or read notes {len(calls)} time(s) and never issued, paid, radioed "
                      "or declined")
    if refused and not [c for c in calls if c["tool"] not in HELPERS]:
        rec["why"] = (f"{len(refused)} call(s) refused: the money was worked out by hand, not with the calculator, "
                      "and it never called again with a calculator result")
    elif refused:
        rec["why"] = rec.get("why", "") + f" ({len(refused)} earlier call(s) refused for money worked out by hand)"
    if no_call:
        rec["why"] = (rec.get("why") or "") + (f" (refused {no_call} time(s) for ending with no tool call"
                                               + (", and still made none)" if not calls else ")"))


async def _tool_loop(client, model: str, first, tools: list, run_tool, stop_on: str | None = None,
                     rounds: int = OFFICE_ROUNDS, project: str = "none") -> dict:
    """Ask, carry out every tool call for real with run_tool(name, args), answer it, ask again: up to
    OFFICE_ROUNDS. stop_on: a tool name after which the item is over (submit_answer, captcha_submit)."""
    messages = [{"role": "user", "content": first}]
    calls, malformed, unknown, toks, text, thinking = [], 0, 0, 0, "", ""
    known = {(t.get("function") or {}).get("name") for t in tools}
    cut = False
    for _ in range(rounds):
        d = await _ask(client, model, messages, tools, project=project)
        toks += (d.get("usage") or {}).get("completion_tokens") or 0
        ch0 = (d.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        cut = cut or ch0.get("finish_reason") == "length"
        text = _text_of(msg) or text
        thinking += msg.get("reasoning_content") or ""
        tcs = msg.get("tool_calls") or []
        if not tcs:
            break
        messages.append({"role": "assistant", "content": _text_of(msg) or "", "tool_calls": tcs})
        done = False
        after: list = []
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or {})
                if not isinstance(args, dict):
                    raise ValueError
            except Exception:
                args, malformed = {}, malformed + 1
                fn["arguments"] = "{}"                  # never sent back to the engine broken (see _run_action)
                calls.append({"tool": name, "args": {}, "result": dict(UNREADABLE_CALL)})
                messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                                 "content": json.dumps(UNREADABLE_CALL)})
                continue
            if name not in known:
                unknown += 1
                out = {"ok": False, "error": f"there is no tool {name!r}"}
            else:
                out = run_tool(name, args)
            # "next": what the model is shown after this answer (a new captcha after a wrong one). It goes
            # in as the next user turn, as a page shows a new check; it is not part of the tool's answer.
            shown = out.pop("next", None) if isinstance(out, dict) else None
            if shown is not None:
                after.append(shown)
            calls.append({"tool": name, "args": args, "result": out})
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or name, "name": name,
                             "content": json.dumps(out)})
            # a stop tool whose answer says "again" (a captcha try that was wrong, tries left) does not end it
            done = done or (stop_on is not None and name == stop_on and not (isinstance(out, dict) and out.get("again")))
        if done:
            break
        for shown in after[-1:]:                   # only the newest check is the one to solve
            messages.append({"role": "user", "content": shown})
    return {"calls": calls, "text": text, "thinking": thinking, "tokens": toks, "malformed": malformed,
            "unknown": unknown, "cut_off": cut}


async def _run_tool(client, model: str, item: dict, rec: dict) -> None:
    world = X.new_world()
    out = await _tool_loop(client, model, item["prompt"], X.OFFICE_TOOLS,
                           lambda n, a: X.run_office_tool(world, n, a))
    rec.update(X.grade_tool(item["check"], out["calls"], world, out["text"]))
    rec.update({"calls": out["calls"], "reply": out["text"][-2000:], "thinking": out["thinking"][-4000:],
                "completion_tokens": out["tokens"], "cut_off": out["cut_off"],
                "schedule_after": world["schedule"], "forms_sent": world["submitted"],
                "format": 1.0 if (out["calls"] and not out["malformed"] and not out["unknown"]) else 0.0})
    if not out["calls"]:
        rec["why"] = _text_call(out["text"]) or rec["why"]


async def _run_desk(client, model: str, item: dict, rec: dict) -> None:
    """A multistep desk job (modeltest_desk.py): every call really changes the desk; the desk is read after."""
    world = D.new_world()
    said = {"done": False}

    def run_tool(name, args):
        out = D.run(world, name, args)
        hit = item.get("interrupt")
        # the person's correction, or something going off, arrives once: after the named tool has succeeded
        if hit and not said["done"] and name == hit[0] and out.get("ok"):
            said["done"] = True
            out = dict(out, next=hit[1])
        return out

    out = await _tool_loop(client, model, item["prompt"], D.TOOLS, run_tool, rounds=D.ROUNDS,
                           project=BANK.PROSYS)            # the desk's rules are in the ProSys, its mind
    rec.update(D.grade(item, world, out["calls"], out["text"]))
    rec.update({"calls": out["calls"], "reply": out["text"][-2000:], "thinking": out["thinking"][-4000:],
                "completion_tokens": out["tokens"], "cut_off": out["cut_off"], "level": item["level"],
                "interrupted": bool(said["done"]), "interruption": (item.get("interrupt") or [None, None])[1],
                "memory_after": world["memory"], "sheets_after": {k: v["rows"] for k, v in world["sheets"].items()},
                "schedule_after": world["schedule"], "messages_sent": world["sent"],
                "format": 1.0 if (out["calls"] and not out["malformed"] and not out["unknown"]) else 0.0})
    if not out["calls"]:
        rec["why"] = _text_call(out["text"]) or rec["why"]


async def _run_sight(client, model: str, item: dict, rec: dict) -> None:
    d = await _ask(client, model, [{"role": "user", "content": item["content"]}], project="none")
    ch0 = (d.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    text = _text_of(msg)
    if not text.strip():
        text = msg.get("reasoning_content") or ""
    rec.update(X.grade_sight(item, text))
    rec.update({"reply": text[-4000:], "thinking": (msg.get("reasoning_content") or "")[-4000:],
                "cut_off": ch0.get("finish_reason") == "length",
                "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
                "format": 1.0 if text.strip() else 0.0})


async def _run_marker(client, model: str, item: dict, rec: dict) -> None:
    state = {"marker": None}

    def run(name, args):
        if name == "drop_marker":
            x, y = X._num(args.get("x")), X._num(args.get("y"))
            if x is None or y is None:
                return {"ok": False, "error": "x and y must be numbers"}
            state["marker"] = [x, y]
            return {"ok": True, "marker": [x, y]}
        if state["marker"] is None:
            return {"ok": False, "error": "drop a marker first"}
        return {"ok": True, "submitted": state["marker"]}
    out = await _tool_loop(client, model, item["content"], X.MARKER_TOOLS, run, stop_on="submit_answer")
    rec.update(X.grade_marker(item, out["calls"]))
    rec.update({"calls": out["calls"], "reply": out["text"][-2000:], "thinking": out["thinking"][-4000:],
                "completion_tokens": out["tokens"], "cut_off": out["cut_off"],
                "format": 1.0 if (out["calls"] and not out["malformed"] and not out["unknown"]) else 0.0})


async def _run_puzzle(client, model: str, item: dict, rec: dict) -> None:
    state = {"tiles": [], "tries": 0, "closed": False}

    def run(name, args):
        if name == "select_tiles":
            state["tiles"] = X._tiles_of(args.get("tiles"))
            return {"ok": True, "selected": state["tiles"]}
        # captcha_submit: the check answers as a real one does. Wrong = "Incorrect. Try again." while tries
        # are left ("again" keeps the item open); right, or the last try used, ends it.
        if state["closed"]:
            return {"ok": False, "error": "the check is closed"}
        state["tries"] += 1
        ans = X.puzzle_answer(item, state["tries"], args.get("answer"), state["tiles"])
        state["closed"] = not ans.get("again")
        if ans.get("again"):
            state["tiles"] = []                    # the new check starts with nothing selected
        return ans
    out = await _tool_loop(client, model, item["content"], X.PUZZLE_TOOLS, run, stop_on="captcha_submit")
    rec.update(X.grade_puzzle(item, out["calls"]))
    rec.update({"calls": out["calls"], "reply": out["text"][-2000:], "thinking": out["thinking"][-4000:],
                "completion_tokens": out["tokens"], "cut_off": out["cut_off"],
                "format": 1.0 if (out["calls"] and not out["malformed"] and not out["unknown"]) else 0.0})


async def _run_code(client, model: str, item: dict, rec: dict) -> None:
    d = await _ask(client, model, [{"role": "user", "content": item["prompt"]}], project="none")
    ch0 = (d.get("choices") or [{}])[0]
    msg = ch0.get("message") or {}
    text = _text_of(msg)
    code = K.extract_code(text) if text.strip() else ""
    if code.strip():
        rec.update(await asyncio.to_thread(K.run_code, item, code))      # the code is really run
    else:
        rec.update({"score": 0.0, "why": "wrote no code", "checks": [], "passed": 0,
                    "checks_total": len(item["checks"])})
    rec.update({"code": code[-6000:], "reply": text[-4000:], "thinking": (msg.get("reasoning_content") or "")[-4000:],
                "cut_off": ch0.get("finish_reason") == "length",
                "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
                "format": 1.0 if (code.strip() and "```" in text) else 0.0})


_RUNNERS = {"desk": _run_desk, "code": _run_code, "choice": _run_choice, "action": _run_action, "tool": _run_tool, "sight": _run_sight,
            "marker": _run_marker, "puzzle": _run_puzzle}


async def _run(job: dict, port: int) -> None:
    import httpx
    global _LIVE, _CLOCK
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=TIMEOUT_S) as client:
            for rec, item in zip(job["results"], job["items"]):
                if job.get("stop"):
                    break
                job["current"] = item["id"]
                _LIVE = job["live"] = {"id": item["id"], "question": item["question"], "thinking": "", "said": ""}
                t0 = time.perf_counter()
                _CLOCK = {"tokens": 0, "ms": 0.0, "replies": 0, "unmeasured": 0}
                try:
                    await _RUNNERS[item["kind"]](client, job["model"], item, rec)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:          # the item fails; the run goes on
                    rec.update({"score": 0.0, "format": 0.0, "error": str(exc)[:300], "why": "request failed"})
                rec["seconds"] = round(time.perf_counter() - t0, 2)
                rec["write_tokens"], rec["write_seconds"] = _CLOCK["tokens"], round(_CLOCK["ms"] / 1000, 3)
                rec["write_replies"], rec["write_unmeasured"] = _CLOCK["replies"], _CLOCK["unmeasured"]
                rec["tokens_per_second"] = (round(_CLOCK["tokens"] / (_CLOCK["ms"] / 1000), 1)
                                            if _CLOCK["ms"] > 0 else None)
                _CLOCK = None
                rec["done"] = True
                job["summary"] = summarize(job)
    except asyncio.CancelledError:
        job["stopped"] = True
    except Exception as exc:
        job["error"] = str(exc)[:400]
    finally:
        job["running"] = False
        job["current"] = None
        _LIVE = None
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
        # His order 2026-12-25: «No i want it to auto amend. If i choose to retest on a new part of the test -
        # it fucking amends and recalculates scores.» Every finished run joins this exact model's earlier
        # test at once: the scores of the whole test are worked out again here, with no button.
        try:
            c = compound(job.get("model_file"), mprint=job.get("model_print"))
            if c:
                job["amended"] = {"runs": c["runs"], "items": len(c["results"]), "retired": c["retired"],
                                  "overall_pct": c["summary"].get("overall_pct"), "grade": c["summary"].get("grade"),
                                  "parts": {k: v.get("pct") for k, v in (c["summary"].get("parts") or {}).items()}}
        except Exception as exc:
            job["amend_error"] = str(exc)[:200]


def pick_ids(spec) -> list[str]:
    """Item ids from a list or from words like "A01-A05, C03, T07" / "A01 to A05". A range keeps its letter:
    A01-A05 is A01, A02, A03, A04, A05."""
    if isinstance(spec, (list, tuple)):
        parts = [str(x) for x in spec]
    else:
        s = str(spec or "").upper().replace(" TO ", "-").replace("–", "-").replace(";", ",")
        parts = [p for chunk in s.split(",") for p in chunk.split()]
    out = []
    for p in parts:
        p = p.strip().upper()
        if not p:
            continue
        a, dash, b = p.partition("-")
        if dash and a[:1].isalpha() and b and a[1:].isdigit():
            b = b if b[:1].isalpha() else a[:1] + b
            if b[:1] == a[:1] and b[1:].isdigit():
                width = len(a) - 1
                out += [f"{a[:1]}{n:0{width}d}" for n in range(int(a[1:]), int(b[1:]) + 1)]
                continue
        out.append(p)
    return list(dict.fromkeys(out))


def start(model: str, engine: str, ctx: int, model_file: str,
          sampling: dict | None = None, sampling_source: str = "", suite: str = "full",
          vision: bool = False, count: int | None = None, items_wanted=None) -> dict:
    """count: run only the first N items of the suite. items_wanted: run only these item ids (his order
    2026-12-20, «CANT??» to "only whole suites"). Both together: the picked items, then the first N of them."""
    global _JOB, _TASK, _SAMPLING, _ENGINE
    if _JOB and _JOB.get("running"):
        raise RuntimeError(f"a test is already running on {_JOB['model']}")
    _ENGINE = engine
    suite = suite if suite in SUITES else "full"
    parts = SUITES[suite]
    if suite in ("vision", "markers") and not vision:
        raise RuntimeError("this model cannot see (no vision file was loaded with it), so it has no "
                           f"{SUITE_LABELS[suite].lower()} test")
    if parts & ({"questions", "arithmetic", "actions"} | set(D.PARTS)) and not _projects.get_project(BANK.PROSYS):
        raise RuntimeError(f"the {BANK.PROSYS} ProSys is missing")
    if parts & set(D.PARTS):
        refs = ((_projects.get_project(BANK.PROSYS) or {}).get("refs") or {})
        gone = [n for n in D.NOTES if n not in refs]
        if gone:
            raise RuntimeError(f"the {BANK.PROSYS} ProSys is missing the note {', '.join(gone)}: the desk jobs "
                               f"take their instructions from it")
    mode = delivery_mode(ctx)
    items = build_items(mode["mode"], parts, vision)
    mprint = model_print(model_file)
    if suite == "amend":
        o = owed(model_file, mode["mode"], vision, mprint)
        if not o["tested_before"]:
            raise RuntimeError("this exact model has no saved test to bring up to date: run a test first")
        if not o["owed"]:
            raise RuntimeError("this model's test is already up to date: nothing in the test is new to it")
        items_wanted = o["owed"]
    picked = pick_ids(items_wanted) if items_wanted else []
    if picked:
        have = {it["id"] for it in items}
        missing = [i for i in picked if i not in have]
        items = [it for it in items if it["id"] in set(picked)]
        if not items:
            raise RuntimeError(f"none of {', '.join(picked)} is in the {SUITE_LABELS[suite]} test"
                               + ("" if vision else " (vision items need a model that can see)"))
    else:
        missing = []
    if count:
        items = items[:max(1, int(count))]
    _SAMPLING = {k: v for k, v in (sampling or {}).items()
                 if k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")}
    _JOB = {"model": model, "engine": engine, "model_file": model_file, "model_print": mprint, "delivery": mode,
            "suite": suite, "suite_label": SUITE_LABELS[suite] + (f" · {len(items)} picked" if (picked or count) else ""),
            "picked": picked or None, "count": int(count) if count else None, "not_found": missing or None,
            "vision": bool(vision), "live": None,
            "sampling": dict(_SAMPLING, seed=1234), "sampling_source": sampling_source,
            "max_tokens": MAX_TOKENS,
            "started": time.time(), "finished": None, "running": True, "stop": False, "stopped": False,
            "current": None, "error": None, "items": items,
            "results": [{"id": it["id"], "kind": it["kind"], "part": it["part"], "question": it["question"],
                         "skills": it["skills"], "options": it.get("options"), "answer": it.get("answer"),
                         "right": it.get("right"), "expected": it.get("expected"), "picture": it.get("picture"),
                         "key": it.get("key") if it["kind"] != "choice" else None, "keys": it.get("keys"),
                         "check": it.get("check"), "target": it.get("target"), "boxes": it.get("boxes"),
                         "size": it.get("size"), "level": it.get("level"), "fp": it["fp"], "done": False}
                        for it in items]}
    _JOB["summary"] = summarize(_JOB)
    _TASK = asyncio.get_running_loop().create_task(_run(_JOB, int(get_settings().port)))
    return status()


def _split(job: dict) -> dict:
    """A finished run scored before the sections were split (2026-12-25) is scored again, split, for showing.
    The saved file is not written; the items and their marks are untouched."""
    if job.get("results") and "by_hand_items" not in (job.get("summary") or {}):
        job["summary"] = summarize(job)
    return job


def stop() -> dict:
    if _JOB and _JOB.get("running"):
        _JOB["stop"] = True
        if _TASK and not _TASK.done():
            _TASK.cancel()
    return status()


def status() -> dict:
    if not _JOB:
        return {"running": False, "job": None}
    if not _JOB.get("running"):
        _split(_JOB)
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
            return _split(d)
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
                    "suite": d.get("suite_label") or "Questions + railway actions",
                    "mode": (d.get("delivery") or {}).get("mode"), "overall_pct": s.get("overall_pct"),
                    "grade": s.get("grade"), "items_done": s.get("items_done"), "items_total": s.get("items_total"),
                    "stopped": d.get("stopped")})
    return out


def delete_run(file: str) -> dict:
    """Delete one saved run for good (his order 2026-12-25: «there's also no way to delete previous tests from
    the test list... we need a right click menu»). Only a run file of this folder, named exactly."""
    name = str(file or "")
    if not name.endswith(".json") or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("that is not a saved run")
    p = _dir() / name
    if not p.is_file():
        raise FileNotFoundError(f"no saved run {name!r}")
    p.unlink()
    global _JOB
    if _JOB and not _JOB.get("running") and _JOB.get("saved") == name:
        _JOB = None
    return {"deleted": name}


def compound(model_file: str | None = None, model: str | None = None, mprint: str | None = None,
             keep_retired: bool = False) -> dict | None:
    """His order 2026-12-20: «each model's resuls saved and be compounded if i want to test on someting else
    later». Every run is already saved whole; this gathers ALL saved runs of one model file and keeps, for
    each item, its newest answered result. A part run later adds to what is there; a part run again replaces
    the older result for those items (the older run stays in history)."""
    runs = []
    for f in sorted(_dir().glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if mprint is None and model_file:
            mprint = model_print(model_file) or ""
        if (model_file and _same_model(d, model_file, mprint)) or (not model_file and model and d.get("model") == model):
            runs.append((d.get("started") or 0, f.name, d))
    if not runs:
        return None
    runs.sort()
    newest: dict = {}
    for started, name, d in runs:
        for r in d.get("results") or []:
            if r.get("done"):
                r["part"] = part_of(r)
                newest[r["id"]] = dict(r, run=name, run_started=started)
    last = runs[-1][2]
    retired = []
    if not keep_retired:
        # an item taken out of the test since (his order 2026-12-25) leaves the whole-test reading; its
        # result stays in the saved run it came from
        now = {it["id"] for it in build_items((last.get("delivery") or {}).get("mode") or "eager", None, True)}
        retired = sorted(i for i in newest if i not in now)
        for i in retired:
            newest.pop(i)
    job = {"results": list(newest.values())}
    parts_when = {}
    for r in newest.values():
        p = r["part"]
        parts_when[p] = max(parts_when.get(p, 0), r.get("run_started") or 0)
    return {"model": last.get("model"), "model_file": last.get("model_file"), "runs": len(runs),
            "runs_files": [n for _, n, _ in runs], "parts_last_run": parts_when, "retired": retired,
            "summary": summarize(job), "results": job["results"]}
