"""THE CODING PART of the model test (his order 2026-12-25).

«What about coding? easy verifyiable code to difficult code». The model is asked for one Python function. Its
code is then RUN, for real, and each check calls the function and compares what comes back. The score is the
share of checks that pass, so half-right code earns half.

The code is not caged (his order, same day: do not block the model). It runs as an ordinary Python program on
this machine, in a fresh folder of its own. The one limit is the clock: a program still running after
RUN_SECONDS is stopped, so a loop that never ends cannot hold the whole test.

No regex (his law): the code is cut out of the reply with str methods.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

RUN_SECONDS = 20           # builder's number: his words name none. The whole of one item's checks.

SKILL = ("coding", "Writing code")

# (id, level, function name, the task as the model reads it, checks: [(arguments, right result)])
CODE = [
    ("K01", "easy", "add_up",
     "Write add_up(numbers): it takes a list of numbers and returns their sum. An empty list gives 0.",
     [([[1, 2, 3]], 6), ([[]], 0), ([[-5, 5, 10]], 10), ([[7]], 7)]),
    ("K02", "easy", "count_vowels",
     "Write count_vowels(text): it returns how many of the letters a, e, i, o, u are in the text, "
     "capital or small.",
     [(["hello"], 2), (["RHYTHM"], 0), (["Adonis LLM"], 3), ([""], 0), (["AEIOUaeiou"], 10)]),
    ("K03", "easy", "is_palindrome",
     "Write is_palindrome(text): it returns True when the text reads the same forwards and backwards, "
     "counting only letters and digits and treating capital and small letters as the same. Otherwise False.",
     [(["level"], True), (["A man, a plan, a canal: Panama"], True), (["hello"], False), ([""], True),
      (["No lemon, no melon"], True), (["12 321"], True), (["ab"], False)]),
    ("K04", "easy", "fizzbuzz",
     "Write fizzbuzz(n): it returns a list of n strings for the numbers 1 to n. A number that divides by 3 is "
     "\"Fizz\", by 5 is \"Buzz\", by both is \"FizzBuzz\"; any other number is the number itself as a string.",
     [([5], ["1", "2", "Fizz", "4", "Buzz"]), ([1], ["1"]), ([0], []),
      ([15], ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz", "11", "Fizz", "13", "14",
              "FizzBuzz"])]),
    ("K05", "medium", "word_counts",
     "Write word_counts(text): it returns a dictionary of each word and how many times it appears. Words are "
     "separated by spaces. Count them in small letters, and drop any of these marks from the start and end "
     "of a word: . , ! ? ; :",
     [(["the cat and the hat"], {"the": 2, "cat": 1, "and": 1, "hat": 1}), ([""], {}),
      (["Hello, hello! HELLO?"], {"hello": 3}), (["one  two   two"], {"one": 1, "two": 2}),
      (["it's fine; it's fine."], {"it's": 2, "fine": 2})]),
    ("K06", "medium", "merge_ranges",
     "Write merge_ranges(ranges): it takes a list of [start, end] pairs, in any order, and returns the list "
     "with every overlapping or touching pair joined into one, sorted by start. [1, 3] and [3, 5] touch, so "
     "they become [1, 5].",
     [([[[1, 3], [2, 6], [8, 10]]], [[1, 6], [8, 10]]), ([[]], []), ([[[5, 7]]], [[5, 7]]),
      ([[[8, 10], [1, 3], [3, 5]]], [[1, 5], [8, 10]]), ([[[1, 10], [2, 3], [4, 5]]], [[1, 10]]),
      ([[[1, 2], [4, 5], [3, 3]]], [[1, 2], [3, 3], [4, 5]])]),
    ("K07", "medium", "roman",
     "Write roman(n): it returns the Roman numeral, as a string, for a whole number from 1 to 3999. "
     "4 is IV, 9 is IX, 40 is XL, 90 is XC, 400 is CD, 900 is CM.",
     [([1], "I"), ([4], "IV"), ([9], "IX"), ([14], "XIV"), ([40], "XL"), ([1994], "MCMXCIV"),
      ([2026], "MMXXVI"), ([3999], "MMMCMXCIX")]),
    ("K08", "medium", "balanced",
     "Write balanced(text): it returns True when every bracket in the text, of the kinds ( ) [ ] { }, is "
     "closed by the right kind in the right order. Other characters are ignored. Otherwise False.",
     [(["()"], True), (["([{}])"], True), (["(]"], False), (["(()"], False), ([""], True),
      (["a(b[c]{d}e)f"], True), (["}{"], False), (["([)]"], False)]),
    ("K09", "hard", "shortest_path",
     "Write shortest_path(grid, start, end): grid is a list of rows, each a list of 0 (open) and 1 (wall). "
     "start and end are [row, column]. Moving one step up, down, left or right through open cells only, "
     "return the smallest number of steps from start to end, or -1 if there is no way. start equal to end "
     "is 0 steps.",
     [([[[0, 0, 0], [1, 1, 0], [0, 0, 0]], [0, 0], [2, 0]], 6),
      ([[[0, 1], [1, 0]], [0, 0], [1, 1]], -1),
      ([[[0]], [0, 0], [0, 0]], 0),
      ([[[0, 0, 0, 0]], [0, 0], [0, 3]], 3),
      ([[[0, 0, 0], [0, 1, 0], [0, 0, 0]], [0, 0], [2, 2]], 4),
      ([[[0, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 0]], [0, 0], [2, 4]], 10)]),
    ("K10", "hard", "queens",
     "Write queens(n): it returns in how many different ways n chess queens can stand on an n by n board "
     "so that no two share a row, a column or a diagonal.",
     [([1], 1), ([2], 0), ([3], 0), ([4], 2), ([5], 10), ([6], 4), ([8], 92)]),
]

TAIL = ("\n\nAnswer with the Python code for this one function, in one code block. Your code will be run and "
        "the function called with test values, so it must be complete and must run as it is.")


def build_items() -> list[dict]:
    items = []
    for kid, level, fn, task, checks in CODE:
        items.append({"id": kid, "kind": "code", "part": "coding", "question": task, "level": level,
                      "function": fn, "checks": [{"args": a, "want": w} for a, w in checks],
                      "key": {"function": fn, "level": level, "checks": len(checks)},
                      "skills": ["coding"], "prompt": task + TAIL})
    return items


def extract_code(text: str) -> str:
    """The code in a reply: the last fenced block that has a def in it, else the last fenced block, else the
    reply itself."""
    t = str(text or "")
    blocks, pos = [], 0
    while True:
        a = t.find("```", pos)
        if a < 0:
            break
        nl = t.find("\n", a)
        if nl < 0:
            break
        b = t.find("```", nl)
        blocks.append(t[nl + 1:b if b >= 0 else len(t)])
        if b < 0:
            break
        pos = b + 3
    with_def = [b for b in blocks if "def " in b]
    if with_def:
        return with_def[-1]
    return blocks[-1] if blocks else t


# The program that runs beside the model's code: it calls the function once per check and prints what came
# back. One check that fails or raises does not stop the next.
_RUNNER = '''import json, sys
out = {"load": None, "results": []}
try:
    import solution
    fn = getattr(solution, sys.argv[1])
except BaseException as exc:
    out["load"] = f"{type(exc).__name__}: {exc}"
    fn = None
checks = json.load(open("checks.json"))
for c in checks:
    if fn is None:
        break
    try:
        got = fn(*c["args"])
        try:
            json.dumps(got)
        except Exception:
            got = repr(got)
        out["results"].append({"got": got})
    except BaseException as exc:
        out["results"].append({"error": f"{type(exc).__name__}: {exc}"})
    with open("out.json", "w") as f:
        json.dump(out, f)
with open("out.json", "w") as f:
    json.dump(out, f)
'''


def _same(want, got) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return type(want) is type(got) and want == got
    if isinstance(want, list) and isinstance(got, (list, tuple)):
        return len(want) == len(got) and all(_same(w, g) for w, g in zip(want, got))
    if isinstance(want, dict):
        return isinstance(got, dict) and set(want) == set(got) and all(_same(want[k], got[k]) for k in want)
    return type(want) is type(got) and want == got


def run_code(item: dict, code: str) -> dict:
    """Run the model's code for real and mark every check. Blocking: call it off the event loop."""
    checks = item["checks"]
    marks = [{"call": f'{item["function"]}({", ".join(json.dumps(a) for a in c["args"])})',
              "want": c["want"], "ok": False} for c in checks]
    load, timed_out = None, False
    with tempfile.TemporaryDirectory(prefix="adonisllm-code-") as tmp:
        d = Path(tmp)
        (d / "solution.py").write_text(code)
        (d / "run_checks.py").write_text(_RUNNER)
        (d / "checks.json").write_text(json.dumps(checks))
        try:
            p = subprocess.run([sys.executable, "run_checks.py", item["function"]], cwd=d,
                               capture_output=True, text=True, timeout=RUN_SECONDS)
            stderr = p.stderr
        except subprocess.TimeoutExpired:
            timed_out, stderr = True, ""
        try:
            out = json.loads((d / "out.json").read_text())
        except Exception:
            out = {"load": None if timed_out else (stderr or "").strip()[-300:] or "the code did not run",
                   "results": []}
    load = out.get("load")
    for m, r in zip(marks, out.get("results") or []):
        if "error" in r:
            m["error"] = r["error"][:200]
        else:
            m["got"] = r.get("got")
            m["ok"] = _same(m["want"], r.get("got"))
    ran = len(out.get("results") or [])
    for m in marks[ran:]:
        m["error"] = (f"not reached: stopped after {RUN_SECONDS} seconds" if timed_out
                      else ("the code did not load: " + str(load)[:200]) if load else "not reached")
    passed = sum(1 for m in marks if m["ok"])
    if load:
        why = "the code did not load: " + str(load)[:200]
    elif timed_out:
        why = f"still running after {RUN_SECONDS} seconds, so it was stopped; {passed} of {len(marks)} checks passed"
    else:
        why = f"{passed} of {len(marks)} checks passed"
    return {"score": passed / len(marks) if marks else 0.0, "checks": marks, "passed": passed,
            "checks_total": len(marks), "why": why, "timed_out": timed_out}
