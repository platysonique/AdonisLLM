"""A PDF of a model test's results.

His order 2026-12-21: «I need you to build an exporter that creates a pdf of the test results.»

The PDF carries what the Test model sheet of the console shows for the same run: which model, when, how the
notes were delivered, the scores, the skills, and every item with its question, the key and what the model
did. It is written as one plain page of HTML and turned into a PDF by LibreOffice, which is already on the
machine (the chat file reader uses it too); nothing is installed for it. No model is asked anything.

  job_for(...)   which results: one saved run, every saved run of one model together, or the run in memory
  make(job)      the PDF bytes
  file_name(job) the name the download gets
"""
from __future__ import annotations

import html
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

RUN_SECONDS = 90                   # LibreOffice that has not answered by then is stopped (a full run takes 2)
RESULT_CHARS = 600                 # of one tool's answer shown beside its call (the sheet shows 240)

GREEN, AMBER, RED, FAINT, LINE, PALE = "#1B7F45", "#A86A00", "#B3261E", "#667085", "#C9D0DA", "#EEF1F5"
KINDS = {"desk": "desk job", "choice": "question", "action": "action", "tool": "tool", "sight": "sight", "marker": "marker",
         "puzzle": "puzzle", "code": "code"}
# each section on its own (his order 2026-12-25), in the same order as the Tests page
PART_ORDER = ("questions", "arithmetic", "coding", "tools", "actions", "memory", "sheets", "corrections", "chains",
              "events", "vision", "markers", "puzzles")
PART_LABELS = {"questions": "Questions", "arithmetic": "Arithmetic", "coding": "Coding", "tools": "Tool use",
               "actions": "Railway actions", "memory": "Memory", "sheets": "Spreadsheets",
               "corrections": "Corrections", "chains": "Multistep chains", "events": "Events",
               "vision": "Vision", "markers": "Markers", "puzzles": "Puzzles"}
_KIND_PART = {"desk": "actions", "action": "actions", "tool": "tools", "sight": "vision", "marker": "markers", "puzzle": "puzzles",
              "code": "coding"}


_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def _plain_name(name: str) -> str:
    """A file-safe name: every run of other characters becomes one underscore (by hand: no regex)."""
    out, gap = [], False
    for c in name:
        if c in _NAME_OK:
            out.append(c)
            gap = False
        elif not gap:
            out.append("_")
            gap = True
    return "".join(out)


def _part(r: dict) -> str:
    # the same sorting as modeltest.part_of, so a run saved before the split is reported split too
    if r.get("kind") == "choice":
        return "arithmetic" if "math" in (r.get("skills") or []) else "questions"
    if r.get("kind") == "desk":
        return r.get("part") if r.get("part") in PART_ORDER else "chains"
    return _KIND_PART.get(r.get("kind"), "tools")


def _by_part(results: list[dict]) -> list[tuple[str, list[dict]]]:
    return [(k, rs) for k in PART_ORDER for rs in [[r for r in results if _part(r) == k]] if rs]


class PdfError(RuntimeError):
    pass


# ------------------------------------------------------------------ which results

def job_for(mt, file: str | None = None, model_file: str | None = None, model: str | None = None):
    """(job, why not). `file` = one saved run by its file name; `model_file` or `model` = every saved run of
    that model together (the sheet's "all saved runs" view); none of them = the run in memory, else the
    newest saved one."""
    if file:
        name = Path(file).name                         # a name only: never a path out of the results folder
        path = mt._dir() / name
        if name != file or not name.endswith(".json") or not path.is_file():
            return None, "there is no saved run with that name"
        try:
            job = json.loads(path.read_text())
        except Exception:
            return None, "that saved run cannot be read"
        job["saved"] = name
        return mt._split(job), None
    if model_file or model:
        c = mt.compound(model_file, model)
        if not c:
            return None, "there are no saved results for that model"
        return {"model": c.get("model"), "model_file": c.get("model_file"), "engine": "all saved runs",
                "summary": c["summary"], "results": c["results"], "compound": {"runs": c.get("runs")}}, None
    st = mt.status()
    if st.get("job"):
        return json.loads(json.dumps(st["job"], default=str)), None     # a copy: the run may still be writing
    job = mt.latest()
    return (job, None) if job else (None, "no test has been run yet")


def file_name(job: dict) -> str:
    model = _plain_name(Path(str(job.get("model") or "model")).name)[:80].strip("_") or "model"
    if job.get("compound"):
        return f"modeltest-{model}-all-runs.pdf"
    when = time.strftime("%Y%m%d-%H%M%S", time.localtime(job.get("started") or time.time()))
    return f"modeltest-{model}-{when}.pdf"


# ------------------------------------------------------------------ small pieces

def h(s) -> str:
    s = "" if s is None else str(s)
    s = "".join(c for c in s if c in "\n\t" or ord(c) >= 32)            # control characters break the reader
    return html.escape(s, quote=True)


def _color(p) -> str:
    return FAINT if p is None else GREEN if p >= 75 else AMBER if p >= 50 else RED


def _pct(p) -> str:
    return "–" if p is None else f"{p:g}%"


def _n(v) -> str:
    try:
        return f"{int(v):,}"
    except Exception:
        return "0"


def _when(t) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else "–"


def _mark(r: dict) -> tuple[str, str]:
    if not r.get("done"):
        return "–", FAINT
    s = r.get("score") or 0
    return ("✓", GREEN) if s >= 1 else ("½", AMBER) if s > 0 else ("✗", RED)


def _args(a) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in (a or {}).items())


def _mono(text, limit: int | None = None) -> str:
    """Text kept as written (its line breaks and indents) in the fixed-width face. A <pre> does not wrap in
    LibreOffice and runs off the page, so this is a paragraph with its own breaks."""
    t = "" if text is None else str(text)
    cut = bool(limit) and len(t) > limit
    if cut:
        t = t[:limit]
    lines = []
    for line in h(t).replace("\t", "    ").split("\n"):
        body = line.lstrip(" ")
        lines.append("&nbsp;" * (len(line) - len(body)) + body)
    return f'<p class="mono">{"<br>".join(lines)}{" … (cut here)" if cut else ""}</p>'


def _bar(p, color: str | None = None, cells: int = 16) -> str:
    """A bar drawn with block characters (a table inside a table cell came out the wrong width)."""
    if p is None:
        return ""
    p = max(0.0, min(100.0, float(p)))
    full = int(round(cells * p / 100))
    return (f'<span style="font-size:6pt;color:{color or _color(p)}">{"█" * full}</span>'
            f'<span style="font-size:6pt;color:{PALE}">{"█" * (cells - full)}</span>')


def radar_svg(skills: list[dict]) -> str | None:
    """The sheet's Compatibility drawing, in print colors. None when fewer than three skills were tested."""
    ax = [s for s in skills if s.get("pct") is not None]
    if len(ax) < 3:
        return None
    W, R, n = 360, 128, len(ax)
    c = W / 2

    def pt(i, r):
        t = -math.pi / 2 + 2 * math.pi * i / n
        return c + r * math.cos(t), c + r * math.sin(t)

    g = ""
    for f in (.25, .5, .75, 1):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * f) for i in range(n)))
        g += f'<polygon points="{pts}" fill="none" stroke="{LINE}" stroke-width="1"/>'
    for i, s in enumerate(ax):
        x, y = pt(i, R)
        g += f'<line x1="{c}" y1="{c}" x2="{x:.1f}" y2="{y:.1f}" stroke="{LINE}"/>'
        lx, ly = pt(i, R + 22)
        anc = "middle" if abs(lx - c) < 8 else "end" if lx < c else "start"
        g += (f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anc}" fill="#344054" font-size="11.5" '
              f'font-family="DejaVu Sans">{h(s["label"])}</text>'
              f'<text x="{lx:.1f}" y="{ly + 14:.1f}" text-anchor="{anc}" fill="{_color(s["pct"])}" font-size="11" '
              f'font-weight="bold" font-family="DejaVu Sans">{round(s["pct"])}%</text>')
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * max(.02, s["pct"] / 100)) for i, s in enumerate(ax)))
    g += f'<polygon points="{poly}" fill="#5AA9FF" fill-opacity="0.25" stroke="#2F7FD6" stroke-width="2"/>'
    for i, s in enumerate(ax):
        x, y = pt(i, R * max(.02, s["pct"] / 100))
        g += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{_color(s["pct"])}"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W + 200}" height="{W + 50}" '
            f'viewBox="-100 -20 {W + 200} {W + 50}"><rect x="-100" y="-20" width="{W + 200}" height="{W + 50}" '
            f'fill="#FFFFFF"/>{g}</svg>')


# ------------------------------------------------------------------ the report's parts

def _head(job: dict, s: dict) -> str:
    done, tot = s.get("items_done") or 0, s.get("items_total") or 0
    title = h(Path(str(job.get("model") or "model")).name)
    if job.get("compound"):
        runs = job["compound"].get("runs") or 0
        return (f'<h1>Model test results</h1><p class="big">{title}</p>'
                f'<p>All {runs} saved run{"" if runs == 1 else "s"} of this model together: for every item, its '
                f'newest result. {done} items answered.</p>'
                f'<p class="faint">Model file: {h(job.get("model_file") or "–")}<br>'
                f'This PDF was made {_when(time.time())}.</p>')
    dl = job.get("delivery") or {}
    state = (f'Still running: {done} of {tot} items done when this PDF was made' if job.get("running") else
             f'Stopped after {done} of {tot} items' if job.get("stopped") else
             f'Failed: {h(job.get("error"))}' if job.get("error") else f'Finished: {done} of {tot} items')
    took = ""
    if job.get("started"):
        mins = ((job.get("finished") or time.time()) - job["started"]) / 60
        took = f' · {mins:.0f} min' if mins >= 1 else f' · {mins * 60:.0f} s'
    samp = ", ".join(f"{k} {v}" for k, v in (job.get("sampling") or {}).items()) or "server defaults"
    out = (f'<h1>Model test results</h1><p class="big">{title}</p>'
           f'<p><b>{h(job.get("suite_label") or "Questions + railway actions")}</b> · engine {h(job.get("engine") or "–")}'
           f' · {state}{took}</p>'
           f'<p class="faint">Started {_when(job.get("started"))} · ended {_when(job.get("finished"))}<br>'
           f'Model file: {h(job.get("model_file") or "–")}<br>')
    if dl:
        out += (f'Notes delivery: {h(dl.get("mode") or "?")} (the test notes are about {_n(dl.get("prosys_tokens"))} '
                f'tokens, the window is {_n(dl.get("ctx"))}; they are put in whole only up to {_n(dl.get("budget"))}). '
                + ("The model had to open the notes itself with the note tools."
                   if dl.get("mode") == "lazy" else
                   "Every linked note was in front of it; the 5 hidden notes still had to be opened.") + "<br>")
    out += (f'Sampling: {h(samp)}' + (f' ({h(job.get("sampling_source"))})' if job.get("sampling_source") else "")
            + f' · answers up to {_n(job.get("max_tokens"))} tokens<br>'
            + (f'Saved as {h(job.get("saved"))} · ' if job.get("saved") else "")
            + f'This PDF was made {_when(time.time())}.</p>')
    if job.get("not_found"):
        out += f'<p style="color:{RED}">Not in this test, so not run: {h(", ".join(job["not_found"]))}</p>'
    return out


def _tile(label: str, value: str, sub: str = "", color: str = "#101828") -> str:
    return (f'<td valign="top" bgcolor="#F3F5F8"><p class="tl">{h(label)}</p>'
            f'<p class="tv" style="color:{color}">{value}</p><p class="ts">{sub}</p></td>')


def _scores(s: dict) -> str:
    done = s.get("items_done") or 0
    if not done:
        return '<p class="faint">No item was answered, so there are no scores.</p>'
    P = s.get("parts") or {}
    out = "<h2>Scores by section</h2>"
    parts = [k for k in PART_ORDER if k in P]
    more = {}
    if s.get("with_calculator_items") or s.get("by_hand_items"):
        more["arithmetic"] = " · ".join(x for x in (
            f'calculator offered {_pct(s.get("with_calculator_pct"))} ({s["with_calculator_items"]})'
            if s.get("with_calculator_items") else "",
            f'by hand {_pct(s.get("by_hand_pct"))} ({s["by_hand_items"]})' if s.get("by_hand_items") else "") if x)
    if s.get("code_checks_total"):
        more["coding"] = f'{s.get("code_checks_passed") or 0} of {s["code_checks_total"]} checks passed'
    for i in range(0, len(parts), 4):                # four to a row, so eight sections stay readable
        out += ('<table width="100%" cellspacing="6" cellpadding="6" border="0"><tr>'
                + "".join(_tile(P[k]["label"], _pct(P[k]["pct"]),
                                f'{P[k]["n"]} of {P[k]["total"]} items'
                                + (f' · {h(more[k])}' if more.get(k) else ""),
                                _color(P[k]["pct"])) for k in parts[i:i + 4]) + "</tr></table>")
    out += "<h2>The whole run</h2>"
    margin = s.get("margin_pct") or [0, 0]
    first = "" if s.get("first_try_pct") is None else f' · first try {s["first_try_pct"]:g}%'
    cut = f' · {s["cut_off"]} cut off at {_n(s.get("max_tokens"))} tokens' if s.get("cut_off") else ""
    wrong = s.get("wrong_actions") or 0
    tiles = [_tile("Overall", f'{_pct(s.get("overall_pct"))} · {h(s.get("grade"))}',
                   f'95% range {margin[0]:g}–{margin[1]:g}% over {done} items{first}', _color(s.get("overall_pct")))]
    if s.get("choice_pct") is not None:
        used = (f'calculator used on {s.get("calculator_used") or 0} of the {s["calculator_offered"]} that '
                f'offered it · ' if s.get("calculator_offered") else "")
        tiles.append(_tile("All eight-option items", _pct(s["choice_pct"]),
                           f'questions and arithmetic together · {used}'
                           f'{s.get("choice_vs_chance_pct"):g}% above guessing (guessing = '
                           f'{s.get("choice_chance_pct"):g}%) · {s.get("no_answer") or 0} unreadable{cut}'))
    if s.get("action_pct") is not None:
        aft = ("" if s.get("action_first_try_pct") is None else
               f' · first try {s["action_first_try_pct"]:g}% · {s.get("no_call_refusals") or 0} refused for no tool call')
        tiles.append(_tile("Actions", _pct(s["action_pct"]),
                           f'{wrong} wrong action{"" if wrong == 1 else "s"} taken{aft}'))
    tiles.append(_tile("Format kept", _pct(s.get("format_pct")), "answer line, sources, clean tool calls"))
    per = s.get("seconds_per_item")
    tiles.append(_tile("Time", "–" if per is None else f"{per:g} s",
                       f'per item · {_n(s.get("completion_tokens"))} tokens written'))
    tps = s.get("tokens_per_second")      # his order 2026-12-21: the model's speed, averaged over the run
    tiles.append(_tile("Speed", "–" if tps is None else f"{tps:g}",
                       "not measured in this run" if tps is None else
                       f'tokens a second, averaged · {_n(s.get("speed_tokens"))} tokens in {s.get("speed_seconds"):g} s of writing'))
    out += f'<table width="100%" cellspacing="6" cellpadding="6" border="0"><tr>{"".join(tiles)}</tr></table>'
    return out


def _skills(s: dict, radar: bool) -> str:
    sk = s.get("skills") or []
    if not (s.get("items_done") and sk):
        return ""
    rows = ""
    for k in sk:
        n = k.get("n") or 0
        rows += (f'<tr><td width="46%">{h(k["label"])}</td>'
                 f'<td width="16%" class="faint" align="right">{n} item{"" if n == 1 else "s"}</td>'
                 f'<td width="12%" align="right"><b style="color:{_color(k.get("pct"))}">{_pct(k.get("pct"))}</b></td>'
                 f'<td width="26%" class="bar">&nbsp;{_bar(k.get("pct"))}</td></tr>')
    out = "<h2>By skill</h2>"
    out += f'<table width="100%" cellspacing="0" cellpadding="3" border="0">{rows}</table>'
    out += (f'<p><b style="color:{GREEN}">Good at:</b> {h(", ".join(s.get("good_at") or []) or "nothing yet at 75% or more")}<br>'
            f'<b style="color:{RED}">Not good at:</b> {h(", ".join(s.get("weak_at") or []) or "nothing under 50%")}</p>')
    sp = s.get("sight_points") or []
    if sp:
        out += "<h3>Pictures (main thing 100 + 10 for each detail)</h3>" \
               '<table width="100%" cellspacing="0" cellpadding="3" border="0">'
        for x in sp:
            flag = f' <span style="color:{AMBER}">missed the main thing, saw others</span>' if x.get("flag") else ""
            pts = "–" if x.get("points") is None else x["points"]
            out += (f'<tr><td>{h(x.get("id"))} · {h(x.get("picture"))}{flag}</td><td align="right">'
                    f'<b style="color:{GREEN if x.get("main_seen") else RED}">{pts}</b></td></tr>')
        out += "</table>"
    if s.get("tools_items"):
        out += (f'<p>Reached for a tool on {s.get("tools_reached") or 0} of {s["tools_items"]} tool, marker and '
                f'puzzle items.</p>')
    if radar:
        out += ('<h3>Compatibility</h3>'
                '<p align="center"><img src="radar.svg" width="430" height="315" alt="Compatibility"></p>')
    return out


def _table(results: list[dict]) -> str:
    rows = ""
    for part, rs in _by_part(results):
        rows += (f'<tr><td colspan="5" class="cell" bgcolor="#EEF2F7"><b>{h(PART_LABELS[part])}</b> '
                 f'<span class="faint">· {sum(1 for r in rs if r.get("done"))} of {len(rs)} done</span></td></tr>')
        for r in rs:
            m, col = _mark(r)
            ft = ""
            if r.get("done") and r.get("first_try_score") is not None and r["first_try_score"] != r.get("score"):
                ft = f' <span class="faint">(first try {"✓" if r["first_try_score"] >= 1 else "✗"})</span>'
            what = h(r.get("why") or "") if r.get("done") else '<span class="faint">not run</span>'
            if r.get("error"):
                what += f' <span style="color:{RED}">{h(r["error"])}</span>'
            secs = "" if r.get("seconds") is None else f'{r["seconds"]:g} s'
            rows += (f'<tr><td width="7%" valign="top" class="cell"><b>{h(r.get("id"))}</b></td>'
                     f'<td width="9%" valign="top" class="cell faint">{h(KINDS.get(r.get("kind"), r.get("kind")))}</td>'
                     f'<td width="5%" valign="top" class="cell" align="center"><b style="color:{col}">{m}</b></td>'
                     f'<td width="70%" valign="top" class="cell">{what}{ft}</td>'
                     f'<td width="9%" valign="top" class="cell faint" align="right">{secs}</td></tr>')
    return ('<h2 style="page-break-before:always">Every item</h2>'
            '<p class="faint">✓ right · ½ partly right · ✗ wrong · – not run. The next section has each item\'s '
            'question, the key and what the model did.</p>'
            f'<table width="100%" cellspacing="0" cellpadding="3" border="0">'
            f'<tr><td class="th">Item</td><td class="th">Kind</td><td class="th" align="center">Result</td>'
            f'<td class="th">What happened</td><td class="th" align="right">Time</td></tr>{rows}</table>')


def _calls(r: dict, results: bool = True) -> str:
    calls = r.get("calls") or []
    if not calls:
        return '<p class="faint">no tool call</p>'
    out = ""
    for x in calls:
        line = f'{h(x.get("tool"))}({h(_args(x.get("args")))})'
        res = x.get("result")
        if results and res:
            t = json.dumps(res, ensure_ascii=False)
            line += f' <span class="faint">→ {h(t[:RESULT_CHARS])}{" …" if len(t) > RESULT_CHARS else ""}</span>'
        out += f'<p class="mono">{line}</p>'
    return out


def _said(r: dict, thinking: bool, label: str = "Its words") -> str:
    out = ""
    if r.get("reply"):
        out += f'<p class="lbl">{label}</p>{_mono(r["reply"])}'
    if thinking and r.get("thinking"):
        out += f'<p class="lbl">Its thinking</p>{_mono(r["thinking"])}'
    return out


def _detail(r: dict, thinking: bool) -> str:
    q = f'<p>{h(r.get("question"))}</p>'
    if not r.get("done"):
        return q + '<p class="faint">Not run.</p>'
    why = f'<p>{h(r.get("why"))}</p>' if r.get("why") else ""
    if r.get("error"):
        why += f'<p style="color:{RED}">{h(r["error"])}</p>'
    kind = r.get("kind")
    if kind == "sight":
        k = r.get("key") if isinstance(r.get("key"), dict) else {}
        seen = (f'<b style="color:{GREEN}">seen</b>' if r.get("main_seen") else f'<b style="color:{RED}">missed</b>')
        pts = "–" if r.get("points") is None else r["points"]
        out = (q + f'<p>Picture: {h(r.get("picture"))}<br>Main thing: <b>{h(k.get("main") or "")}</b> — {seen} · '
               f'points <b>{pts}</b> (main 100 + 10 for each detail)</p>')
        if r.get("main_missed_but_saw"):
            out += f'<p style="color:{AMBER}">It missed the main thing but saw other things in the picture.</p>'
        out += (f'<p><b style="color:{GREEN}">Seen:</b> {h(", ".join(r.get("extras_seen") or []) or "none")}<br>'
                f'<span class="faint">Not mentioned: {h(", ".join(r.get("extras_missed") or []) or "none")}</span></p>')
        return out + _said(r, thinking)
    if kind == "desk":
        out = q + why
        if r.get("interruption"):
            out += (f'<p class="faint">Part-way through it was then told: {h(r["interruption"])}'
                    f'{"" if r.get("interrupted") else " (it never got that far)"}</p>')
        out += "".join(f'<p><b style="color:{GREEN if s.get("ok") else RED}">{"✓" if s.get("ok") else "✗"}</b> '
                       f'{h(s.get("step"))}</p>' for s in r.get("steps") or [])
        return out + _calls(r) + _said(r, thinking)
    if kind in ("marker", "puzzle", "tool"):
        out = q
        if r.get("picture"):
            out += f'<p class="faint">Picture: {h(r["picture"])}</p>'
        out += why
        if kind == "marker" and r.get("regraded"):
            out += f'<p class="faint">Graded again later: {h(json.dumps(r["regraded"], ensure_ascii=False))}</p>'
        if kind == "puzzle":
            keys = r.get("keys") or []
            if len(keys) > 1:
                out += ('<p class="faint">Right answers, one per check in the order shown (a wrong answer brings '
                        f'the next check): {h(" · ".join(json.dumps(k, ensure_ascii=False) for k in keys))}</p>')
            else:
                out += f'<p class="faint">Right answer: {h(json.dumps(r.get("key"), ensure_ascii=False))}</p>'
        return out + '<p class="lbl">What it did</p>' + _calls(r) + _said(r, thinking)
    if kind == "code":
        out = q + f'<p class="faint">Level: {h(r.get("level") or "")}</p>' + why + '<p class="lbl">The checks</p>'
        for c in r.get("checks") or []:
            tail = ("" if c.get("ok") else f' · {h(c["error"])}' if c.get("error")
                    else f' · got {h(json.dumps(c.get("got"), ensure_ascii=False))}')
            out += (f'<p class="mono"><b style="color:{GREEN if c.get("ok") else RED}">{"✓" if c.get("ok") else "✗"}'
                    f'</b> {h(c.get("call"))} → wanted {h(json.dumps(c.get("want"), ensure_ascii=False))}{tail}</p>')
        out += '<p class="lbl">Its code</p>' + (_mono(r.get("code")) if r.get("code") else '<p class="faint">none</p>')
        return out + _said(r, thinking)
    if kind == "choice":
        out = q
        if r.get("calculator"):
            sums = " · ".join(f'{x.get("expression")} = '
                              f'{"refused" if x.get("refused") else x.get("result") if x.get("result") is not None else x.get("error")}'
                              for x in r.get("sums") or [])
            out += f'<p class="faint">Calculator offered{": " + h(sums) if sums else " · not used"}</p>'
        elif "math" in (r.get("skills") or []):
            out += '<p class="faint">Asked by hand: no calculator offered.</p>'
        for i, o in enumerate(r.get("options") or []):
            L = "ABCDEFGH"[i] if i < 8 else "?"
            right, picked = L == r.get("answer"), L == r.get("picked")
            note = ("✓ right" + (" · its pick" if picked else "")) if right else ("✗ its pick" if picked else "")
            col = GREEN if right else RED if picked else "#101828"
            out += (f'<p class="opt" style="color:{col}">{"<b>" if right or picked else ""}{L}) {h(o)} {note}'
                    f'{"</b>" if right or picked else ""}</p>')
        if r.get("picked") is None:
            out += f'<p style="color:{RED}">No answer line could be read in its reply.</p>'
        if r.get("cut_off"):
            out += f'<p style="color:{AMBER}">Its answer was cut off at the token limit.</p>'
        return out + _said(r, thinking, "Its reply")
    # a railway action
    exp = "".join(f'<p class="mono">{h(x.get("tool"))}({h(_args(x.get("args")))})</p>' for x in r.get("expected") or [])
    out = q + why
    if r.get("first_try_why") and r.get("first_try_score") != r.get("score"):
        out += f'<p class="faint">First try: {h(r["first_try_why"])}</p>'
    out += '<p class="lbl">The key</p>' + (exp or '<p class="faint">decline</p>')
    out += '<p class="lbl">What it did</p>' + _calls(r, results=False)
    return out + _said(r, thinking)


def _items(results: list[dict], thinking: bool) -> str:
    out = '<h2 style="page-break-before:always">Item by item</h2>'
    for r in [r for _part_key, rs in _by_part(results) for r in [{"_head": _part_key}] + rs]:
        if "_head" in r:
            out += f'<p class="big" style="margin-top:14pt">{h(PART_LABELS[r["_head"]])}</p>'
            continue
        m, col = _mark(r)
        secs = "" if r.get("seconds") is None else f' · {r["seconds"]:g} s'
        ft = ""
        if r.get("done") and r.get("first_try_score") is not None and r["first_try_score"] != r.get("score"):
            ft = f' · first try {"✓" if r["first_try_score"] >= 1 else "✗"}'
        run = f' · from {h(r["run"])}' if r.get("run") else ""
        out += (f'<h3><span style="color:{col}">{m}</span> {h(r.get("id"))} · '
                f'{h(KINDS.get(r.get("kind"), r.get("kind")))}<span class="hfaint">{ft}{secs}{run}</span></h3>'
                + _detail(r, thinking))
    return out


CSS = f"""
@page {{ size: 8.5in 11in; margin: 0.6in 0.65in 0.65in 0.65in }}
body {{ font-family: 'DejaVu Sans', 'Liberation Sans', sans-serif; font-size: 9.5pt; color: #101828 }}
h1, h2, h3 {{ font-family: 'DejaVu Sans', 'Liberation Sans', sans-serif }}
h1 {{ font-size: 20pt; margin: 0 0 2pt 0 }}
h2 {{ font-size: 13.5pt; margin: 14pt 0 5pt 0; border-bottom: 1px solid {LINE} }}
h3 {{ font-size: 10.5pt; margin: 11pt 0 3pt 0; border-top: 1px solid {LINE}; padding-top: 5pt }}
p {{ margin: 2pt 0 3pt 0 }}
p.big {{ font-size: 13pt; font-weight: bold; margin-bottom: 4pt }}
p.mono {{ font-family: 'DejaVu Sans Mono', 'Liberation Mono', monospace; font-size: 8pt; margin: 1pt 0 2pt 8pt }}
p.lbl {{ font-size: 8pt; font-weight: bold; color: {FAINT}; margin-top: 5pt }}
p.opt {{ margin: 1pt 0 1pt 8pt }}
p.tl {{ font-size: 8pt; color: {FAINT}; margin: 0 }}
p.tv {{ font-size: 15pt; font-weight: bold; margin: 1pt 0 }}
p.ts {{ font-size: 7.5pt; color: {FAINT}; margin: 0 }}
td {{ font-size: 9pt }}
td.bar {{ font-size: 6pt }}
td.th {{ font-size: 8pt; font-weight: bold; color: {FAINT}; border-bottom: 1px solid {LINE} }}
td.cell {{ border-bottom: 1px solid {PALE} }}
.faint {{ color: {FAINT} }}
.hfaint {{ color: {FAINT}; font-weight: normal; font-size: 9pt }}
"""


def report_html(job: dict, thinking: bool = False, drawing: bool = True) -> tuple[str, dict]:
    """The report as one HTML page, and the files it points at ({name: bytes})."""
    s = job.get("summary") or {}
    results = job.get("results") or []
    files = {}
    svg = radar_svg(s.get("skills") or []) if (drawing and s.get("items_done")) else None
    if svg:
        files["radar.svg"] = svg.encode("utf-8")
    title = f'Model test results - {Path(str(job.get("model") or "model")).name}'
    left_out = ("" if drawing else '<p class="faint">The skills drawing is left out of this PDF: LibreOffice '
                'did not finish the page with it in. The same numbers are in the skill list below.</p>')
    body = (_head(job, s) + _scores(s) + left_out + _skills(s, bool(svg)) + _table(results)
            + _items(results, thinking))
    page = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{h(title)}</title>'
            f'<style>{CSS}</style></head><body>{body}</body></html>')
    return page, files


def _stop(proc) -> None:
    """Stop LibreOffice and everything it started, and wait until it is gone."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.communicate(timeout=10)
    except Exception:
        pass


def to_pdf(page: str, files: dict | None = None, seconds: int = RUN_SECONDS) -> bytes:
    prog = shutil.which("soffice") or shutil.which("libreoffice")
    if not prog:
        raise PdfError("LibreOffice is not on this machine, and it is what writes the PDF")
    with tempfile.TemporaryDirectory(prefix="adonis-mtpdf-") as tmp:
        src = Path(tmp) / "report.html"
        src.write_text(page, encoding="utf-8")
        for name, data in (files or {}).items():
            (Path(tmp) / Path(name).name).write_bytes(data)
        out = Path(tmp) / "out"
        out.mkdir()
        # Read as a normal text document, not as a web page: in web-page mode LibreOffice never finished a
        # full 86-item report that had the skills drawing in it (measured 2026-12-21), in this mode it takes
        # two seconds.
        # its own throwaway profile: never the one of a LibreOffice he has open. Its own process group, so
        # that stopping it stops LibreOffice itself and not only the small program that starts it.
        proc = subprocess.Popen([prog, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--norestore",
                                 "--infilter=HTML (StarWriter)", "--convert-to", "pdf:writer_pdf_Export",
                                 "--outdir", str(out), str(src)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            so, se = proc.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            _stop(proc)
            raise PdfError(f"LibreOffice did not finish the PDF in {seconds} seconds and was stopped") from None
        except BaseException:
            _stop(proc)
            raise
        made = out / "report.pdf"
        if not made.is_file() or made.stat().st_size < 200:
            said = (se or so or b"").decode("utf-8", "replace").strip()[-300:]
            raise PdfError("LibreOffice did not write the PDF" + (f": {said}" if said else ""))
        return made.read_bytes()


def make(job: dict, thinking: bool = False) -> bytes:
    """The PDF. A = the results asked for; B = their PDF. C: the skills drawing is the one part LibreOffice
    has been seen to hang on, so when the report with it does not come, it is made again without the
    drawing and says so on its first page. If that does not come either, the error says why."""
    page, files = report_html(job, thinking)
    try:
        return to_pdf(page, files)
    except PdfError:
        if not files:
            raise
    page, _ = report_html(job, thinking, drawing=False)
    return to_pdf(page, None)
