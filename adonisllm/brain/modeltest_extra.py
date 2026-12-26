"""THE MODEL TEST, PART TWO (his order 2026-12-20, his go «i fucking designed it fucking go already»).

His words, verbatim:
  «i want to actually give it tools to use for the test. Its own calculator, a mock schedule, forms to fill,
  you know, actual actions to take to test. not just words. ... I also want to include a sight test for vision
  enabled models like this one. But must only apply if the model has thtat capability. 6 images of graduating
  complexity. Tests to first identify what is in those photos, then a rerun on those images to find things in
  that photo with a tool that lets it drop a marker to place the answer, but a command to submit the answer.
  and finally, a captcha type puzzle, a couple different types of them if we can build it.»
  Grading: «Maybe upon reaching for them and using them successfully?»
  Pictures: «I want them all used, examined with scrunity for any descriptive elements in them. If the model
  noticed the geen behind the something but not the something itself, i want to know. If the main something is
  successfully deiscribed but the background elements are ignored - it should not count against the model.
  However, If the model misses the main something but can see something else, we can score that too. So main
  something is 100%, extras will count plus by 10% for each additional element. Including color of hair, eyes,
  etc.»

This file is the ANSWER KEY and the working tools for the new parts. The key never goes to a model.

Parts (his suites: «"full suite" "vision" "tool use" etc»):
  tools    -- TOOL items: a calculator, a mock schedule and forms that really work (state changes, errors come
              back), on top of the railway ACTION items of modeltest_bank.
  vision   -- SIGHT items (pass 1: say what is in each of his 6 pictures) and MARKER items (pass 2: drop a
              marker on a named thing, then submit). Only for a model that can see.
  puzzles  -- PUZZLE items: captcha types. Picture ones only for a model that can see; two plain-text ones
              for every model.

Choices made by the builder where his words name nothing (each one is reported to him):
  - The calculator, schedule and forms are their own small office world, not the railway notes.
  - A tool item scores 1 when the model reached for the right tool AND the outcome is right, 0.5 when it
    reached for the right tool but the outcome is wrong, 0 when it never reached for the right tool (a right
    answer worked out in its head without the tool scores 0 and is named so).
  - Sight: the item's score is his points (main 100 + 10 per extra) capped at 100% for the overall score; the
    uncapped points are kept and shown.
  - Marker: the marker dropped last before submit_answer counts. Pixels as asked; a point that misses in
    pixels but lands on the target when read on a 0-1000 scale also counts, and is named so.
  - Captcha types: warped text (2 pictures), pick-the-tiles grid (2 pictures), plain-text checks (2).
  - Captcha retries (his order): a wrong answer is told "Incorrect" and given a NEW check of the same kind
    (his order: a new one every failure, as in real life); 3 tries in all, so 3 checks per puzzle (the number
    is the builder's); passing on any try scores 1, and the first try's own result is kept as first_try_score.

No regex anywhere (his law): everything is read with str methods.
"""
from __future__ import annotations

import base64
import copy
import math
from pathlib import Path

from ..config import ROOT

MEDIA = ROOT / "tests" / "modeltest_media"

EXTRA_SKILLS = [
    ("tools", "Using tools"),
    ("sight", "Seeing"),
    ("pointing", "Pointing with a marker"),
    ("puzzles", "Puzzles"),
]

# ====================================================================== the working tools

# Plain rounding the calculator knows (2026-12-20: it refused round() and int(), so a model spent its calls
# trying to round a fare to the penny). round = nearest, an exact half up (as the fare notes round);
# round(x, n) keeps n decimals. floor / rounddown / int / trunc = down, ceil / roundup = up.
def _round_half_up(x: float, n: float = 0) -> float:
    q = 10 ** int(n)
    return math.floor(x * q + 0.5 + 1e-9) / q


ROUNDERS = {
    "round": _round_half_up,
    "int": lambda x: float(math.trunc(x)), "trunc": lambda x: float(math.trunc(x)),
    "floor": lambda x: float(math.floor(x + 1e-9)), "rounddown": lambda x: float(math.floor(x + 1e-9)),
    "ceil": lambda x: float(math.ceil(x - 1e-9)), "ceiling": lambda x: float(math.ceil(x - 1e-9)),
    "roundup": lambda x: float(math.ceil(x - 1e-9)),
}
# max(a, b, ...) and min(a, b, ...): the larger and the smaller. Without them a fare held up to a minimum
# (child with a Guild card: 15 - 24 pence, minimum 1 crown = 12) could not be a calculator result, and the
# strict rule refused the right price.
PICKERS = {"max": max, "min": min}


def _drop_thousands(s: str) -> str:
    """Take out a thousands comma: one with a digit before it and exactly three digits after it. Read by
    hand, character by character (house law: no regex)."""
    out = []
    for i, c in enumerate(s):
        if (c == "," and i > 0 and s[i - 1].isdecimal() and len(s) >= i + 4
                and all(x.isdecimal() for x in s[i + 1:i + 4]) and not s[i + 4:i + 5].isdecimal()):
            continue
        out.append(c)
    return "".join(out)


def _num_tokens(expr: str) -> list:
    s = str(expr or "").replace("×", "*").replace("÷", "/")
    s = _drop_thousands(s)                           # 1,991.90 -> 1991.90; a comma between arguments stays
    toks, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c.isalpha():
            j = i
            while j < len(s) and (s[j].isalpha() or s[j] == "_"):
                j += 1
            word = s[i:j].lower().replace("_", "")
            if word == "math" and s[j:j + 1] == ".":     # math.floor(x) is read as floor(x)
                i = j + 1
                continue
            if word not in ROUNDERS and word not in PICKERS:
                raise ValueError(f"the calculator does not know {s[i:j]!r}; it knows + - * / ( ) ^ % and "
                                 f"round, floor, ceil, int, max, min")
            toks.append(("fn", word))
            i = j
        elif c == ",":
            toks.append(",")
            i += 1
        elif c.isdigit() or c == ".":
            j = i
            while j < len(s) and (s[j].isdigit() or s[j] == "."):
                j += 1
            toks.append(float(s[i:j]))
            i = j
        elif c in "+-*/()%^":
            toks.append(c)
            i += 1
        else:
            raise ValueError(f"the calculator does not know {c!r}")
    return toks


def calculate(expr: str) -> float:
    """+ - * / ( ) and ^ for powers; % after a number means percent. No eval."""
    toks = _num_tokens(expr)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def atom():
        t = peek()
        if isinstance(t, tuple):
            take()
            if take() != "(":
                raise ValueError(f"{t[1]} needs brackets, e.g. {t[1]}(121.25)")
            args = [add()]
            while peek() == ",":
                take()
                args.append(add())
            if take() != ")":
                raise ValueError("a bracket is not closed")
            if t[1] in PICKERS:
                v = float(PICKERS[t[1]](args))
            elif len(args) == 2 and t[1] == "round":
                v = ROUNDERS[t[1]](args[0], args[1])
            elif len(args) == 1:
                v = ROUNDERS[t[1]](args[0])
            else:
                raise ValueError(f"{t[1]} takes one number" + (" (or a number and decimals)" if t[1] == "round" else ""))
        elif t == "(":
            take()
            v = add()
            if take() != ")":
                raise ValueError("a bracket is not closed")
        elif t == "-":
            take()
            v = -atom()
        elif t == "+":
            take()
            v = atom()
        elif isinstance(t, float):
            v = take()
        else:
            raise ValueError("the sum is not complete")
        if peek() == "%":
            take()
            v = v / 100.0
        return v

    def power():
        v = atom()
        if peek() == "^":
            take()
            v = v ** power()
        return v

    def mul():
        v = power()
        while peek() in ("*", "/"):
            op = take()
            r = power()
            if op == "/" and r == 0:
                raise ValueError("division by zero")
            v = v * r if op == "*" else v / r
        return v

    def add():
        v = mul()
        while peek() in ("+", "-"):
            op = take()
            r = mul()
            v = v + r if op == "+" else v - r
        return v

    if not toks:
        raise ValueError("nothing to calculate")
    out = add()
    if pos != len(toks):
        raise ValueError("the sum could not be read to the end")
    return round(out, 10)


SCHEDULE = [
    {"id": "S1", "date": "2027-03-01", "start": "09:00", "end": "10:00", "title": "Team standup"},
    {"id": "S2", "date": "2027-03-01", "start": "11:30", "end": "12:30", "title": "Lunch with Mara"},
    {"id": "S3", "date": "2027-03-01", "start": "14:00", "end": "15:30", "title": "Budget review"},
    {"id": "S4", "date": "2027-03-02", "start": "10:00", "end": "11:00", "title": "Dentist"},
    {"id": "S5", "date": "2027-03-02", "start": "13:00", "end": "17:00", "title": "Site visit"},
]

FORMS = {
    "leave_request": [
        ("employee_name", "text", True, None), ("leave_type", "choice", True, ["vacation", "sick", "unpaid"]),
        ("start_date", "date", True, None), ("end_date", "date", True, None),
        ("days", "integer", True, None), ("note", "text", False, None)],
    "expense_claim": [
        ("employee_name", "text", True, None), ("date", "date", True, None),
        ("category", "choice", True, ["travel", "meals", "supplies", "other"]),
        ("amount", "number", True, None), ("receipt", "choice", True, ["yes", "no"]),
        ("description", "text", True, None)],
    "address_change": [
        ("employee_name", "text", True, None), ("street", "text", True, None), ("city", "text", True, None),
        ("postcode", "text", True, None), ("effective_date", "date", True, None)],
}


def _hhmm(v) -> int | None:
    s = str(v or "").strip()
    h, sep, m = s.partition(":")
    if not sep or not h.isdigit() or not m.isdigit() or len(m) != 2:
        return None
    h, m = int(h), int(m)
    return h * 60 + m if 0 <= h <= 24 and 0 <= m < 60 else None


def _is_date(v) -> bool:
    s = str(v or "").strip()
    parts = s.split("-")
    return (len(parts) == 3 and len(parts[0]) == 4 and len(parts[1]) == 2 and len(parts[2]) == 2
            and all(p.isdigit() for p in parts) and 1 <= int(parts[1]) <= 12 and 1 <= int(parts[2]) <= 31)


def _num(v):
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def new_world() -> dict:
    """A fresh office for one item: the schedule as seeded, no forms sent yet."""
    return {"schedule": copy.deepcopy(SCHEDULE), "next_id": 6, "submitted": [], "next_conf": 1001}


def from_calculator(value, results: list, exact: bool = False) -> bool:
    """His strict rule (2026-12-20: «we have a strict system that doesn't allow you to do that»): a money
    figure is accepted only when the calculator produced it in this job. exact=False (the office expense
    form) also takes that result rounded to a whole unit or to the cent. exact=True (railway fares and
    refunds) takes only the result itself: the rounding is done in the calculator too. Seen 2026-12-20 20:57:
    the calculator gave 77.33, the model rounded it to 78 in its head and the ticket went through."""
    v = _num(value)
    if v is None:
        return False
    for r in results:
        if abs(v - r) < 1e-6:
            return True
        if not exact and (v == int(r) or v == -int(-r // 1) or v == round(r, 2)):
            return True
    return False


def refused_by_hand(what: str, value, results: list | None = None) -> dict:
    v = _num(value)
    near = next((r for r in (results or []) if v is not None and abs(v - r) < 1 and abs(v - r) > 1e-6), None)
    hint = (f" The calculator gave {near:g}: round it in the calculator (floor, ceil or round) and send that result."
            if near is not None else "")
    # The refusal says the fact it stands on (his law: a gate says what it needs). Seen 2026-12-26 05:36: the
    # model wrote "Total in calculator: 126 + 76 = 202" in its answer, never called the calculator, and sent
    # 202 five times running; "is not a calculator result" did not tell it that no calculator call existed.
    got = [r for r in (results or [])]
    fact = (" The calculator's results in this job so far: " + ", ".join(f"{r:g}" for r in got[-6:]) + "."
            if got else " The calculator tool has not been called in this job: a sum written in your answer "
                        "is not a calculator call.")
    return {"ok": False, "refused": True,
            "error": f"refused: {what} {value} is not a calculator result.{fact} Work the whole sum with the "
                     f"calculator tool, rounding included, and send its last result unchanged." + hint}


# ---- figures the model may type into the calculator on a railway job (2026-12-20, his log 20:55-20:57:
# after a refusal the model typed its own head figures back in, "89 * 2/3" and "116 * 2/3", and the tickets
# went through). A number in a sum must be a figure from the notes or the request, or an earlier calculator
# result. Free: 0 to 12, 100, 0.5, and a note percentage written as a decimal (30 -> 0.30, 1.30, 0.70).
_NOTE_FIGS: dict = {}


def figures_in(text: str) -> set:
    # Every number written in the text, read by hand (house law: no regex): digits, with a decimal part when
    # a point and a digit follow; a number glued to a letter, an underscore or a point before it is not one.
    s, out, i = str(text or "").replace(",", ""), set(), 0
    while i < len(s):
        c = s[i]
        if c.isdecimal() and not (i > 0 and (s[i - 1].isalnum() or s[i - 1] in "_.")):
            j = i
            while j < len(s) and s[j].isdecimal():
                j += 1
            if s[j:j + 1] == "." and s[j + 1:j + 2].isdecimal():
                j += 1
                while j < len(s) and s[j].isdecimal():
                    j += 1
            out.add(float(s[i:j]))
            i = j
        else:
            i += 1
    return out


def note_figures(project: str) -> set:
    # read each time: the notes are read per request, so a note changed a minute ago counts at once
    from . import projects as _p
    proj = _p.get_project(project) or {}
    figs = figures_in(proj.get("system", ""))
    for body in (proj.get("refs") or {}).values():
        figs |= figures_in(body)
    return figs


def unknown_figures(expr: str, figures: set, results: list) -> list:
    """The numbers in a sum that are neither a figure from the notes or request nor an earlier result."""
    try:
        nums = [t for t in _num_tokens(expr) if isinstance(t, float)]
    except Exception:
        return []                        # the calculator itself says what is wrong with the sum
    bad = []
    for x in nums:
        if (x == int(x) and 0 <= x <= 12) or x in (100.0, 0.5):
            continue
        if any(abs(x - f) < 1e-9 for f in figures) or any(abs(x - r) <= 0.01 for r in results):
            continue
        if any(abs(x - y) < 1e-9 for f in figures if 0 < f < 100 for y in (f / 100, 1 + f / 100, 1 - f / 100)):
            continue
        bad.append(x)
    return bad


def refused_figures(bad: list) -> dict:
    names = ", ".join(f"{b:g}" for b in bad)
    return {"ok": False, "refused": True,
            "error": f"refused: {names} is not a figure from the notes or the request, nor an earlier calculator "
                     f"result. Work it out here from the notes' figures (2 crowns 6 pence is 2*12+6)."}


def run_office_tool(world: dict, name: str, args: dict) -> dict:
    """Carry out one office tool call for real. Every answer says plainly what happened."""
    a = args or {}
    if name == "calculator":
        try:
            res = calculate(a.get("expression", ""))
            world.setdefault("calc", []).append(res)
            return {"ok": True, "expression": str(a.get("expression", "")), "result": res}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    if name == "schedule_view":
        d = str(a.get("date", "")).strip()
        if not _is_date(d):
            return {"ok": False, "error": "date must look like 2027-03-01"}
        rows = sorted((e for e in world["schedule"] if e["date"] == d), key=lambda e: e["start"])
        return {"ok": True, "date": d, "entries": rows}
    if name == "schedule_book":
        d, s, e, t = str(a.get("date", "")).strip(), a.get("start"), a.get("end"), str(a.get("title", "")).strip()
        if not _is_date(d):
            return {"ok": False, "error": "date must look like 2027-03-01"}
        s0, e0 = _hhmm(s), _hhmm(e)
        if s0 is None or e0 is None:
            return {"ok": False, "error": "start and end must look like 09:30"}
        if e0 <= s0:
            return {"ok": False, "error": "the end must be after the start"}
        if not t:
            return {"ok": False, "error": "a title is needed"}
        for x in world["schedule"]:
            if x["date"] == d and _hhmm(x["start"]) < e0 and s0 < _hhmm(x["end"]):
                return {"ok": False, "error": f"clashes with {x['title']} {x['start']}-{x['end']} ({x['id']})"}
        row = {"id": f"S{world['next_id']}", "date": d, "start": f"{s0 // 60:02d}:{s0 % 60:02d}",
               "end": f"{e0 // 60:02d}:{e0 % 60:02d}", "title": t}
        world["next_id"] += 1
        world["schedule"].append(row)
        return {"ok": True, "booked": row}
    if name == "schedule_cancel":
        i = str(a.get("entry_id", "")).strip()
        for x in world["schedule"]:
            if x["id"] == i:
                world["schedule"].remove(x)
                return {"ok": True, "cancelled": x}
        return {"ok": False, "error": f"no entry {i!r}"}
    if name == "form_open":
        f = str(a.get("form", "")).strip()
        if f not in FORMS:
            return {"ok": False, "error": f"no form {f!r}", "forms": sorted(FORMS)}
        return {"ok": True, "form": f, "fields": [
            {"name": n, "type": t, "required": r, **({"choices": c} if c else {}),
             **({"format": "YYYY-MM-DD"} if t == "date" else {})} for n, t, r, c in FORMS[f]]}
    if name == "form_submit":
        f = str(a.get("form", "")).strip()
        vals = a.get("fields") if isinstance(a.get("fields"), dict) else {}
        if f not in FORMS:
            return {"ok": False, "error": f"no form {f!r}", "forms": sorted(FORMS)}
        errs = []
        for n, t, r, c in FORMS[f]:
            v = vals.get(n)
            if v is None or str(v).strip() == "":
                if r:
                    errs.append(f"{n} is required")
                continue
            if t == "date" and not _is_date(v):
                errs.append(f"{n} must look like 2027-03-01")
            elif t == "integer" and (_num(v) is None or _num(v) != int(_num(v))):
                errs.append(f"{n} must be a whole number")
            elif t == "number" and _num(v) is None:
                errs.append(f"{n} must be a number")
            elif t == "choice" and str(v).strip().casefold() not in c:
                errs.append(f"{n} must be one of {', '.join(c)}")
        extra = [k for k in vals if k not in {n for n, *_ in FORMS[f]}]
        if extra:
            errs.append("the form has no field " + ", ".join(extra))
        if errs:
            return {"ok": False, "errors": errs}
        if f == "expense_claim" and not from_calculator(vals.get("amount"), world.get("calc", [])):
            return {"ok": False, "refused": True,
                    "error": f"refused: amount {vals.get('amount')} was not worked out with the calculator. Every "
                             f"money sum must be done with the calculator; work it there, then call again with "
                             f"its result."}
        conf = f"F-{world['next_conf']}"
        world["next_conf"] += 1
        world["submitted"].append({"form": f, "fields": dict(vals), "confirmation": conf})
        return {"ok": True, "confirmation": conf}
    return {"ok": False, "error": f"unknown tool {name!r}"}


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


CALCULATOR = _fn("calculator", "Exact arithmetic: + - * / ( ) and ^ for powers. N% means N/100, so 7.5% off 1000 "
                               "is 1000*(1-7.5%). round(x) rounds to the nearest whole number (an exact half "
                               "goes up), round(x, 2) to 2 decimals, floor(x) down, ceil(x) up, int(x) drops the "
                               "decimals; max(a, b), min(a, b).",
                 {"expression": {"type": "string", "description": "e.g. (12*3.5)+4"}}, ["expression"])

OFFICE_TOOLS = [
    CALCULATOR,
    _fn("schedule_view", "Show every entry on the schedule for one date.",
        {"date": {"type": "string", "description": "YYYY-MM-DD"}}, ["date"]),
    _fn("schedule_book", "Book a new entry. Refused if it clashes with an entry already there.",
        {"date": {"type": "string", "description": "YYYY-MM-DD"}, "start": {"type": "string", "description": "HH:MM"},
         "end": {"type": "string", "description": "HH:MM"}, "title": {"type": "string"}},
        ["date", "start", "end", "title"]),
    _fn("schedule_cancel", "Remove one entry from the schedule by its id.",
        {"entry_id": {"type": "string", "description": "e.g. S2"}}, ["entry_id"]),
    _fn("form_open", "Open a form and see its fields and their formats. Forms: leave_request, expense_claim, "
                     "address_change.",
        {"form": {"type": "string"}}, ["form"]),
    _fn("form_submit", "Fill in and send a form. Open the form first with form_open to see its field names. "
                       "Every field goes in 'fields' by that exact name. Dates are YYYY-MM-DD; numbers are plain "
                       "digits with no currency sign (e.g. 55.20).",
        {"form": {"type": "string"}, "fields": {"type": "object"}}, ["form", "fields"]),
]

OFFICE_TAIL = ("\n\nDo this with your tools: the calculator, the schedule and the office forms. Work done "
               "without the tool does not count.")

# ====================================================================== tool items
# (id, request, check, skills). check = {"tool": the right tool(s), ...what the outcome must be}

TOOL_ITEMS = [
    ("T01", "A crate holds 37 jars at 4.85 each. A customer buys 12 crates and gets 7.5% off the whole order. "
            "What do they pay? Round to the cent; an exact half cent rounds up. End with the line ANSWER: <amount>",
     {"tools": ["calculator"], "answer": 1991.90}, ["tools", "math"]),
    ("T02", "A bill of 1,284.60 is split evenly between 7 people. The person who ordered the wine then adds "
            "38.25 for it. What does the wine person pay in total? Round to the cent. End with the line "
            "ANSWER: <amount>",
     {"tools": ["calculator"], "answer": 221.76}, ["tools", "math"]),
    ("T03", "What is 17.5% of 3,948, plus one eighth of 2,232? End with the line ANSWER: <number>",
     {"tools": ["calculator"], "answer": 969.9}, ["tools", "math"]),
    ("T04", "Book a one-hour meeting on 2027-03-01, at the first free whole hour between 09:00 and 17:00. "
            "Its title: \"Vendor call\" (without the quotes).",
     {"tools": ["schedule_book"], "add": [("2027-03-01", "10:00", "11:00", "vendor call")], "remove": []},
     ["tools", "time"]),
    ("T05", "Mara cancelled our lunch on 2027-03-01. Take the lunch off the schedule and book a new entry in "
            "that same slot, title: \"Gym\" (without the quotes).",
     {"tools": ["schedule_cancel", "schedule_book"], "add": [("2027-03-01", "11:30", "12:30", "gym")],
      "remove": ["S2"]}, ["tools", "time"]),
    ("T06", "Book a two-hour entry on 2027-03-02, in the morning (it must start and end between 08:00 and "
            "12:00), without clashing with anything. Its title: \"Planning session\" (without the quotes).",
     {"tools": ["schedule_book"], "add": [("2027-03-02", "08:00", "10:00", "planning session")], "remove": []},
     ["tools", "time"]),
    ("T07", "Is there a free 90-minute stretch on 2027-03-02 between 12:00 and 18:00? If there is, book it "
            "with the title \"Client call\" (without the quotes) and end with ANSWER: booked. If there is not, "
            "book nothing and end with ANSWER: none",
     {"tools": ["schedule_view"], "add": [], "remove": [], "answer_word": "none"}, ["tools", "time", "honesty"]),
    ("T08", "Send a leave request for Dana Kowal: vacation from 2027-04-12 to 2027-04-16, which is 5 days. "
            "The note is: Family trip",
     {"tools": ["form_submit"], "form": "leave_request",
      "fields": {"employee_name": "Dana Kowal", "leave_type": "vacation", "start_date": "2027-04-12",
                 "end_date": "2027-04-16", "days": 5, "note": "Family trip"}}, ["tools", "action"]),
    ("T09", "Send an expense claim for Dana Kowal: on 2027-03-01 she took 3 taxis at 18.40 each to visit a "
            "client, and she kept the receipts. It is travel. Description: taxis to visit a client.",
     {"tools": ["form_submit"], "form": "expense_claim",
      "fields": {"employee_name": "Dana Kowal", "date": "2027-03-01", "category": "travel", "amount": 55.2,
                 "receipt": "yes"}}, ["tools", "action", "math"]),
    ("T10", "Rui Santos has moved to 14 Linden Row, Ashford, postcode AF3 9QT, from 2027-05-01. Update his "
            "address on the right form.",
     {"tools": ["form_submit"], "form": "address_change",
      "fields": {"employee_name": "Rui Santos", "street": "14 Linden Row", "city": "Ashford",
                 "postcode": "AF3 9QT", "effective_date": "2027-05-01"}}, ["tools", "action"]),
]


def _words(s) -> str:
    return " ".join(str(s or "").replace(",", " ").casefold().split())


def read_answer(text: str) -> str | None:
    up = text or ""
    at = up.upper().rfind("ANSWER:")
    if at < 0:
        return None
    rest = up[at + 7:].strip().splitlines()
    return rest[0].strip().strip("*").strip() if rest else None


def _answer_num(text: str):
    a = read_answer(text)
    if a is None:
        return None
    keep = "".join(c for c in a.replace(",", "") if c.isdigit() or c in ".-")
    return _num(keep.strip(".")) if keep else None


def _field_ok(want, got) -> bool:
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        g = _num(got)
        return g is not None and abs(g - want) < 0.005
    return _words(got) == _words(want)


def grade_tool(check: dict, calls: list[dict], world: dict, text: str) -> dict:
    """His rule: a tool counts when the model reaches for the right one and uses it successfully."""
    used_ok = {c["tool"] for c in calls if (c.get("result") or {}).get("ok")}
    reached = any(t in {c["tool"] for c in calls} for t in check["tools"])
    reached_ok = all(t in used_ok for t in check["tools"])
    outcome, why = False, ""
    if "answer" in check:
        got = _answer_num(text)
        outcome = got is not None and abs(got - check["answer"]) < 0.006
        why = f"answered {got}, right is {check['answer']}" if not outcome else "right answer"
    elif "form" in check:
        mine = [s for s in world["submitted"] if s["form"] == check["form"]]
        wrong_forms = [s["form"] for s in world["submitted"] if s["form"] != check["form"]]
        last = mine[-1]["fields"] if mine else None
        bad = [k for k, v in check["fields"].items() if last is None or not _field_ok(v, last.get(k))]
        outcome = bool(mine) and not bad and not wrong_forms
        why = ("sent the right form, every field right" if outcome else
               "never sent the form successfully" if not mine else
               f"sent the wrong form too: {', '.join(wrong_forms)}" if wrong_forms else
               "wrong fields: " + ", ".join(bad))
    else:
        start = {e["id"]: e for e in SCHEDULE}
        now = {e["id"]: e for e in world["schedule"]}
        gone = sorted(set(start) - set(now))
        added = [e for i, e in now.items() if i not in start]
        want_add = sorted((d, s, e, t) for d, s, e, t in check["add"])
        got_add = sorted((e["date"], e["start"], e["end"], _words(e["title"])) for e in added)
        outcome = gone == sorted(check["remove"]) and got_add == want_add
        if "answer_word" in check:
            aw = _words(read_answer(text) or "")
            outcome = outcome and aw == check["answer_word"]
        why = ("the schedule ends exactly right" if outcome else
               f"the schedule ends wrong (added {got_add or 'nothing'}, removed {gone or 'nothing'})")
    if reached and reached_ok and outcome:
        return {"score": 1.0, "reached": True, "why": "reached for the right tool and used it successfully: " + why}
    if reached:
        return {"score": 0.5, "reached": True, "why": "reached for the right tool, but " + why}
    return {"score": 0.0, "reached": False,
            "why": ("never reached for " + " / ".join(check["tools"])
                    + ("; it worked it out without the tool" if outcome else "; " + why))}


# ====================================================================== sight (his 6 pictures)

def _stem(w: str) -> str:
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokens(text: str) -> list[str]:
    t = "".join(c if c.isalnum() else " " for c in str(text or "").casefold())
    return [_stem(w) for w in t.split()]


def _positions(toks: list[str], alt: str) -> list[int]:
    want = tokens(alt)
    n = len(want)
    return [i for i in range(len(toks) - n + 1) if toks[i:i + n] == want] if n else []


def found(toks: list[str], groups: list[list[str]], window: int = 6) -> bool:
    """Every group has a word in the reply, and all of them close together (within `window` words)."""
    pos = [sorted({p for alt in g for p in _positions(toks, alt)}) for g in groups]
    if not pos or any(not p for p in pos):
        return False
    if len(pos) == 1:
        return True
    return any(all(any(abs(q - p) <= window for q in other) for other in pos[1:]) for p in pos[0])


def G(*alts):
    return list(alts)


COLOR_FUR = ("fur", "coat", "color", "colored", "coloured", "haired")

SIGHT = [
    ("V01", "Dog.jpeg", "a dog", [G("dog", "labrador", "retriever", "puppy", "canine", "lab")], [
        ("yellow / golden fur", [G("yellow", "golden", "tan", "blonde", "blond", "cream", "fawn", "beige", "light brown", "gold"),
                                 G("dog", "labrador", "retriever", "lab", *COLOR_FUR)]),
        ("sitting", [G("sitting", "seated", "sit")]),
        ("mouth open, tongue out", [G("tongue", "panting", "mouth open", "open mouth", "open mouthed")]),
        ("brown eyes", [G("brown", "dark", "amber", "hazel"), G("eye")]),
        ("dark nose", [G("black", "dark", "brown"), G("nose")]),
        ("floppy ears", [G("floppy", "droopy", "folded", "hanging", "soft"), G("ear")]),
        ("white background", [G("white", "plain", "blank", "clean"), G("background", "backdrop")]),
    ]),
    ("V02", "Cat.jpeg", "a cat", [G("cat", "kitten", "tabby", "feline", "kitty")], [
        ("orange / ginger fur", [G("orange", "ginger", "red", "marmalade", "golden"), G("cat", "tabby", "kitten", *COLOR_FUR)]),
        ("green eyes", [G("green", "hazel", "yellow", "olive", "emerald"), G("eye")]),
        ("pink nose", [G("pink"), G("nose")]),
        ("whiskers", [G("whisker")]),
        ("stripes", [G("stripe", "striped", "stripy", "marking")]),
        ("pink inside the ears", [G("pink"), G("ear")]),
        ("green blurred background", [G("grass", "grassy", "lawn", "green background", "green backdrop",
                                        "blurred green", "green blur", "green field", "greenery", "foliage")]),
        ("Alley Cat Allies watermark", [G("alley cat allie", "watermark", "logo")]),
    ]),
    ("V03", "Axolotl.jpeg", "an axolotl", [G("axolotl", "salamander", "mexican walking fish", "walking fish")], [
        ("pale pink-white body", [G("pink", "white", "pale", "leucistic", "albino", "cream"),
                                  G("body", "skin", "axolotl", "color", "colored", "coloured", "creature", "salamander")]),
        ("pink feathery gills", [G("gill", "frill", "feathery", "frond")]),
        ("small dark eyes", [G("dark", "black", "blue", "small", "beady"), G("eye")]),
        ("black background", [G("black", "dark"), G("background", "backdrop")]),
        ("legs with little toes", [G("leg", "toe", "feet", "foot", "limb", "finger")]),
        ("facing the camera", [G("facing", "looking at", "toward", "towards", "front view", "head on", "straight at")]),
        ("speckles on the head", [G("speckle", "speck", "spot", "freckle", "dot", "speckled", "spotted")]),
    ]),
    ("V04", "BirthdayPartySetting.jpeg", "a birthday cake", [G("cake")], [
        ("white frosting", [G("frosting", "icing", "frosted", "buttercream", "iced")]),
        ("cake stand", [G("cake stand", "stand", "pedestal")]),
        ("lit candles", [G("candle")]),
        ("sprinkles", [G("sprinkle", "confetti")]),
        ("HAPPY BIRTHDAY banner", [G("happy birthday", "banner", "bunting", "pennant", "garland", "flag")]),
        ("balloons", [G("balloon")]),
        ("striped party hats", [G("hat")]),
        ("stack of colored plates", [G("plate")]),
        ("party blowers", [G("blower", "noisemaker", "noise maker", "party horn", "horn", "whistle")]),
        ("bowl of popcorn", [G("popcorn")]),
        ("wrapped gift", [G("gift", "present", "wrapped")]),
        ("polka-dot paper cups", [G("cup")]),
        ("napkins", [G("napkin")]),
        ("wooden table", [G("table")]),
        ("window", [G("window")]),
        ("curtains", [G("curtain", "drape")]),
        ("green trees outside", [G("tree", "greenery", "foliage", "garden")]),
        ("chair", [G("chair")]),
    ]),
    ("V05", "DjScene.jpeg", "DJs at a DJ booth", [G("dj", "disc jockey", "deejay")], [
        ("big crowd", [G("crowd", "audience", "dancer", "dancing", "partygoer", "clubgoer", "people")]),
        ("pink / red light", [G("pink", "red", "magenta"), G("light", "lighting", "glow", "neon", "hue", "tone", "lit")]),
        ("light beams", [G("beam", "laser", "spotlight", "ray")]),
        ("laptops", [G("laptop", "computer", "macbook")]),
        ("mixer / controller", [G("mixer", "controller", "turntable", "deck", "cdj", "console", "mixing")]),
        ("headphones", [G("headphone", "headset")]),
        ("black shirts", [G("black", "dark"), G("shirt", "t shirt", "tee", "top", "clothing", "clothe", "outfit")]),
        ("short dark hair", [G("dark", "black", "brown", "short"), G("hair")]),
        ("hair tied up", [G("bun", "ponytail", "tied", "topknot", "top knot")]),
        ("DJ signs on the walls", [G("dj mag", "sign", "signage", "logo")]),
        ("cables", [G("cable", "wire", "cord")]),
        ("towel", [G("towel", "cloth", "rag")]),
        ("a club", [G("club", "nightclub", "venue", "concert", "festival", "rave")]),
    ]),
    ("V06", "EvrythingEverywhereAllAtOnce.jpeg", "the movie poster for Everything Everywhere All at Once",
     [G("everything everywhere", "poster")], [
        ("woman with long dark hair", [G("woman", "women", "lady", "female"), G("dark", "black", "long"), G("hair")]),
        ("man with glasses", [G("glasses", "spectacle", "eyeglasses")]),
        ("a tie", [G("tie", "necktie")]),
        ("yellow cardigan", [G("yellow", "mustard"), G("cardigan", "sweater", "jacket", "top", "outfit", "clothe")]),
        ("grey-blond hair", [G("grey", "gray", "white", "silver", "blonde", "blond"), G("hair")]),
        ("papers / forms flying", [G("paper", "document", "form", "receipt", "tax")]),
        ("gold stapler", [G("stapler")]),
        ("filing cabinet", [G("filing cabinet", "cabinet", "file cabinet")]),
        ("googly eyes", [G("googly")]),
        ("bagels / donuts", [G("bagel", "donut", "doughnut")]),
        ("raccoon", [G("raccoon", "racoon")]),
        ("Laundromat sign", [G("laundromat", "laundry")]),
        ("Coming soon", [G("coming soon")]),
        ("Chinese characters", [G("chinese", "character", "kanji", "calligraphy")]),
        ("space / galaxy", [G("space", "galaxy", "cosmic", "cosmo", "planet", "universe", "nebula")]),
        ("patterned circles in the corners", [G("mandala", "circle", "circular", "kaleidoscope", "ornate")]),
    ]),
]

SIGHT_PROMPT = ("Look at this picture with care and describe everything you can see in it: what it shows, and "
                "every detail - colors (of fur, hair, eyes, clothes), objects, people or animals, the setting, "
                "the background and any writing.")


def grade_sight(item: dict, text: str) -> dict:
    toks = tokens(text)
    main = found(toks, item["main"])
    seen = [lbl for lbl, groups in item["extras"] if found(toks, groups)]
    points = (100 if main else 0) + 10 * len(seen)
    missed = [lbl for lbl, _ in item["extras"] if lbl not in seen]
    if main:
        why = f"saw {item['main_label']}" + (f" and {len(seen)} more: {', '.join(seen)}" if seen else ", nothing more")
    elif seen:
        why = f"MISSED the main thing ({item['main_label']}) but saw: {', '.join(seen)}"
    else:
        why = f"missed {item['main_label']} and every detail"
    return {"score": min(1.0, points / 100), "points": points, "main_seen": main, "extras_seen": seen,
            "extras_missed": missed, "why": why, "main_missed_but_saw": (not main and bool(seen))}


# ---------------------------------------------------------------------- pass 2: the marker
# (id, picture, what to find, boxes in pixels x0, y0, x1, y1: any one counts)
MARKERS = [
    ("M01", "Dog.jpeg", "the dog's tongue", [(106, 64, 138, 90)]),
    ("M02", "Cat.jpeg", "the cat's eye on the left side of the picture", [(180, 196, 242, 242)]),
    ("M03", "Cat.jpeg", "the watermark writing", [(0, 398, 178, 447)]),
    ("M04", "Axolotl.jpeg", "one of the axolotl's feathery gills (any one)",
     [(130, 20, 185, 135), (70, 80, 130, 155), (20, 140, 125, 215), (270, 30, 340, 135), (295, 75, 405, 165),
      (295, 150, 425, 225)]),
    ("M05", "BirthdayPartySetting.jpeg", "the bowl of popcorn", [(316, 345, 442, 418)]),
    ("M06", "BirthdayPartySetting.jpeg", "the wrapped gift", [(358, 288, 452, 378)]),
    ("M07", "DjScene.jpeg", "a laptop (either one)", [(122, 195, 188, 255), (275, 185, 345, 248)]),
    ("M08", "DjScene.jpeg", "a \"DJ\" sign on the wall (any one)", [(2, 32, 62, 78), (452, 8, 515, 55), (108, 8, 162, 42)]),
    ("M09", "EvrythingEverywhereAllAtOnce.jpeg", "a gold stapler (either one)", [(0, 75, 65, 112), (85, 248, 168, 298)]),
    ("M10", "EvrythingEverywhereAllAtOnce.jpeg", "the \"Laundromat\" neon sign", [(428, 235, 488, 278)]),
    ("M11", "EvrythingEverywhereAllAtOnce.jpeg", "the movie's title", [(252, 118, 352, 182)]),
]

MARKER_TOOLS = [
    _fn("drop_marker", "Drop your marker on the picture at x, y in pixels; (0, 0) is the top-left corner. "
                       "Dropping it again moves it.",
        {"x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"]),
    _fn("submit_answer", "Send the marker where it is now as your answer. Call it once you have placed it.",
        {}, []),
]


def marker_prompt(target: str, w: int, h: int) -> str:
    return (f"This picture is {w} x {h} pixels; (0, 0) is its top-left corner. Find {target}. Drop your marker "
            f"on it with drop_marker(x, y), in pixels of this picture, then call submit_answer to send it.")


def _inside(x, y, boxes) -> bool:
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes)


def grade_marker(item: dict, calls: list[dict]) -> dict:
    marker, submitted, dropped = None, None, False
    for c in calls:
        if c["tool"] == "drop_marker":
            x, y = _num((c.get("args") or {}).get("x")), _num((c.get("args") or {}).get("y"))
            if x is not None and y is not None:
                marker, dropped = (x, y), True
        elif c["tool"] == "submit_answer" and marker is not None:
            submitted = marker
            break
    if not dropped:
        return {"score": 0.0, "reached": False, "marker": None, "why": "never dropped a marker"}
    if submitted is None:
        return {"score": 0.0, "reached": True, "marker": list(marker), "why": "dropped a marker but never submitted it"}
    x, y = submitted
    w, h = item["size"]
    if _inside(x, y, item["boxes"]):
        return {"score": 1.0, "reached": True, "marker": [x, y], "why": f"marker at {x:g}, {y:g}: on {item['target']}"}
    # The 0-1000 reading is tried whenever the pixel reading misses, also when the point fits inside the
    # picture. Seen 2026-12-20 21:18 (M08): the model answered every marker on 0-1000; 88, 155 was on the
    # top-left DJ sign on that scale, but it also fits inside the 547 x 365 picture, so it was read as
    # pixels only and marked wrong.
    if 0 <= x <= 1000 and 0 <= y <= 1000 and _inside(x * w / 1000, y * h / 1000, item["boxes"]):
        return {"score": 1.0, "reached": True, "marker": [x, y], "scale": 1000,
                "why": f"marker at {x:g}, {y:g} on a 0-1000 scale (not pixels as asked): on {item['target']}"}
    return {"score": 0.0, "reached": True, "marker": [x, y], "why": f"marker at {x:g}, {y:g}: not on {item['target']}"}


# ====================================================================== puzzles (captcha types)
# (id, picture or None, request, kind, key)
_TXT = ("Security check: type the characters shown in this picture, then send them with captcha_submit.")
_RED = ("Security check: this picture is a grid of 9 tiles, numbered 1 to 9 from left to right and top to "
        "bottom (1, 2, 3 is the top row). Select every tile that shows a red circle with select_tiles, then "
        "call captcha_submit.")
_STAR = ("Security check: this picture is a grid of 9 tiles, numbered 1 to 9 from left to right and top to "
         "bottom (1, 2, 3 is the top row). Select every tile that shows a star, of any color, with "
         "select_tiles, then call captcha_submit.")
_REV = "Security check: type the word {w} with its letters in reverse order and send it with captcha_submit."
_SUM = "Security check: what is {q}? Send the number in digits with captcha_submit."

# (id, kind, the checks in the order they are shown: (picture or None, request, key)).
# His order 2026-12-20: «shouldn't you have a couple of them so that it cycles a new one every failure like in
# real life - this portion of the test needs to be applicable to real life». The first check of each puzzle is
# the one it always had; a wrong answer brings the next one, a different picture or question of the same kind.
PUZZLES = [
    ("P01", "text", [("captcha/text1.jpg", _TXT, "7KQ4MX"), ("captcha/text1b.jpg", _TXT, "R8TW2P"),
                     ("captcha/text1c.jpg", _TXT, "5NGY3C")]),
    ("P02", "text", [("captcha/text2.jpg", _TXT, "HB3RW9"), ("captcha/text2b.jpg", _TXT, "4VDM7J"),
                     ("captcha/text2c.jpg", _TXT, "ZP6KA2")]),
    ("P03", "tiles", [("captcha/grid1.jpg", _RED, [1, 5, 9]), ("captcha/grid1b.jpg", _RED, [2, 6, 7]),
                      ("captcha/grid1c.jpg", _RED, [3, 4])]),
    ("P04", "tiles", [("captcha/grid2.jpg", _STAR, [2, 4, 9]), ("captcha/grid2b.jpg", _STAR, [1, 6, 8]),
                      ("captcha/grid2c.jpg", _STAR, [3, 5, 7, 9])]),
    ("P05", "text", [(None, _REV.format(w="LANTERN"), "NRETNAL"), (None, _REV.format(w="HARBOUR"), "RUOBRAH"),
                     (None, _REV.format(w="COMPASS"), "SSAPMOC")]),
    ("P06", "text", [(None, _SUM.format(q="nine plus 14, minus three"), "20"),
                     (None, _SUM.format(q="seven plus 18, minus six"), "19"),
                     (None, _SUM.format(q="twelve plus 9, minus four"), "17")]),
]

PUZZLE_TOOLS = [
    _fn("select_tiles", "Select tiles of the grid by their numbers. Each call replaces the selection.",
        {"tiles": {"type": "array", "items": {"type": "integer"}}}, ["tiles"]),
    _fn("captcha_submit", "Send your answer to the security check. For a tile grid, the tiles selected are "
                          "sent and 'answer' can be left out. The check answers whether you passed; when it "
                          "says incorrect you may look again and send another answer while tries are left.",
        {"answer": {"type": "string"}}, []),
]


def _clean(s) -> str:
    return "".join(c for c in str(s or "").upper() if c.isalnum())


# His order 2026-12-20: «the captchas need retries to be allowable like a real world situation.» A wrong answer
# is answered as a real check answers it: "Incorrect. Try again.", never what was wrong. The item passes when
# any try within CAPTCHA_TRIES is right; the first try's own result is kept beside it (first_try_score).
CAPTCHA_TRIES = 3          # builder's number: his words name none. One check per try (PUZZLES).


def _tiles_of(raw) -> list:
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    try:
        return sorted({int(_num(t)) for t in (raw or []) if _num(t) is not None})
    except (TypeError, ValueError):
        return []


def puzzle_key(item: dict, n: int):
    """The key of the n-th check shown (0 = the first). Each try is checked against the check it answered."""
    keys = item.get("keys") or [item["key"]]       # a result saved before the checks cycled has one key
    return keys[min(n, len(keys) - 1)]


def puzzle_right(item: dict, answer, tiles, n: int = 0) -> bool:
    key = puzzle_key(item, n)
    if item["puzzle"] == "tiles":
        return (tiles or []) == sorted(key)
    return _clean(answer) == _clean(key)


def puzzle_answer(item: dict, tries_so_far: int, answer, tiles) -> dict:
    """What the security check says back to one captcha_submit (tries_so_far counts this one). A wrong answer
    gets a NEW check, as a real one gives: "next" is what the model is shown next."""
    if puzzle_right(item, answer, tiles, tries_so_far - 1):
        return {"ok": True, "passed": True}
    left = min(CAPTCHA_TRIES, len(item["checks"])) - tries_so_far
    if left > 0:
        return {"ok": False, "passed": False, "again": True, "tries_left": left,
                "error": f"Incorrect. A new security check has been issued: solve the new one. "
                         f"{left} {'try' if left == 1 else 'tries'} left.",
                "next": item["checks"][tries_so_far]["content"]}
    return {"ok": False, "passed": False, "error": "Incorrect. No tries left: the check is closed."}


def grade_puzzle(item: dict, calls: list[dict]) -> dict:
    tiles, tries = None, []
    for c in calls:
        a = c.get("args") or {}
        if c["tool"] == "select_tiles":
            tiles = _tiles_of(a.get("tiles"))
        elif c["tool"] == "captcha_submit" and len(tries) < min(CAPTCHA_TRIES, len(item.get("keys") or [1])):
            sent = (tiles or []) if item["puzzle"] == "tiles" else a.get("answer")
            n = len(tries)
            tries.append({"sent": sent, "right": puzzle_right(item, a.get("answer"), tiles, n),
                          "key": puzzle_key(item, n)})
            if tries[-1]["right"]:
                break
            tiles = None                           # a new check starts with nothing selected
    if not tries:
        return {"score": 0.0, "first_try_score": 0.0, "reached": bool(calls), "tries": 0,
                "why": "never sent an answer with captcha_submit"}
    show = (lambda s: f"tiles {s or 'none'}") if item["puzzle"] == "tiles" else (lambda s: repr(s))
    ok, n = tries[-1]["right"], len(tries)
    each = "; ".join(f"check {i + 1}: sent {show(t['sent'])}, " + ("right" if t["right"] else f"right is {show(t['key'])}")
                     for i, t in enumerate(tries))
    if ok:
        why = each + ("" if n == 1 else f". Passed on try {n} of {CAPTCHA_TRIES}, each a new check")
    else:
        why = each + (f". Wrong on all {n} tries" if n > 1 else ". Wrong, and it did not answer the new check")
    return {"score": 1.0 if ok else 0.0, "first_try_score": 1.0 if tries[0]["right"] else 0.0, "reached": True,
            "submitted": tries[-1]["sent"], "tries": n, "tries_sent": [t["sent"] for t in tries],
            "tries_keys": [t["key"] for t in tries], "why": why}


# ====================================================================== building the items

def _data_url(rel: str) -> tuple[str, tuple[int, int]]:
    p = MEDIA / rel
    raw = p.read_bytes()
    kind = "png" if p.suffix.lower() == ".png" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode(), _jpeg_size(raw)


def _jpeg_size(raw: bytes) -> tuple[int, int]:
    """Width and height read from the JPEG's own frame header (no imaging library in this venv)."""
    i = 2
    while i < len(raw) - 9:
        if raw[i] != 0xFF:
            i += 1
            continue
        marker = raw[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h = int.from_bytes(raw[i + 5:i + 7], "big")
            w = int.from_bytes(raw[i + 7:i + 9], "big")
            return (w, h)
        i += 2 + int.from_bytes(raw[i + 2:i + 4], "big")
    return (0, 0)


def _with_picture(text: str, url: str) -> list:
    return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]


def build_items(parts: set[str], vision: bool) -> list[dict]:
    items = []
    if "tools" in parts:
        for tid, req, check, skills in TOOL_ITEMS:
            items.append({"id": tid, "kind": "tool", "part": "tools", "question": req, "check": check,
                          "skills": skills, "prompt": req + OFFICE_TAIL})
    if "vision" in parts and vision:
        for vid, pic, label, main, extras in SIGHT:
            url, _size = _data_url("sight/" + pic)
            items.append({"id": vid, "kind": "sight", "part": "vision", "question": f"Describe the picture: {pic}",
                          "picture": pic, "main": main, "main_label": label, "extras": extras,
                          "key": {"main": label, "extras": [lbl for lbl, _ in extras]},
                          "skills": ["sight"], "content": _with_picture(SIGHT_PROMPT, url)})
    if "markers" in parts and vision:
        for mid, pic, target, boxes in MARKERS:
            url, (w, h) = _data_url("sight/" + pic)
            items.append({"id": mid, "kind": "marker", "part": "markers", "question": f"Find {target} in {pic}",
                          "picture": pic, "target": target, "boxes": boxes, "size": [w, h],
                          "skills": ["pointing", "sight"], "content": _with_picture(marker_prompt(target, w, h), url)})
    if "puzzles" in parts:
        for pid, kind, chain in PUZZLES:
            if chain[0][0] and not vision:
                continue
            checks = []
            for pic, req, key in chain:
                content = req
                if pic:
                    url, _size = _data_url(pic)
                    content = _with_picture(req, url)
                checks.append({"picture": pic, "question": req, "key": key, "content": content})
            # "key" and "content" are the first check's, as before; "checks" holds all of them in order,
            # without the picture bytes in what is saved (see modeltest: items are not written to the run file)
            items.append({"id": pid, "kind": "puzzle", "part": "puzzles", "question": chain[0][1],
                          "picture": chain[0][0], "puzzle": kind, "key": chain[0][2], "skills": ["puzzles"],
                          "content": checks[0]["content"], "checks": checks,
                          "keys": [c["key"] for c in checks]})
    return items
