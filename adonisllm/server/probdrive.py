"""Read the probability drive's live output for the Tests page.

THE PROBABILITY DRIVE IS THE INVENTION OF ADONIS CARCAMO AND BELONGS TO HIM.
Copyright (c) 2026 Adonis Carcamo. All rights reserved. AdonisLLM only READS its
output to display it; it does not own, run, or modify the drive.

The probability drive (his invention, 2026-12-21) is a separate tool in the
our-engine repo: a CPU-only calculator model of Kaimera on his A770 that rotates
formula variants and settings and ranks them by predicted tok/s, every number
tagged MEASURED / MODEL / PAPER. It writes results/probdrive-live.json every round.

AdonisLLM only READS that file to show it on the Tests page — it never runs the
drive, never touches the card. The path is overridable; when the file is not on
this machine the panel says so honestly instead of breaking (the drive is not part
of AdonisLLM's own repo, so a plain install will not have it).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_DEFAULT = Path.home() / "Projects" / "our-engine" / "results" / "probdrive-live.json"
_KINDS = ("machine", "prose", "note", "plan")
_TOP = 10                                   # leaderboard rows shown per text kind


def _path() -> Path:
    return Path(os.environ.get("ADONIS_PROBDRIVE_LIVE", str(_DEFAULT))).expanduser()


def _row(r: dict) -> dict:
    """Trim one leaderboard row to what the panel shows — no card internals."""
    return {
        "label": r.get("label", ""),
        "tok_s": r.get("tok_s"),
        "card_corrected_tok_s": r.get("card_corrected_tok_s"),
        "measured_tok_s": r.get("measured_tok_s"),
        "measured_on_card": bool(r.get("measured_on_card")),
        "words_a_pass": r.get("words_a_pass"),
        "error_vs_card": r.get("error_vs_card"),
        "rests_on": r.get("rests_on", ""),
    }


def read_live() -> dict:
    """The drive's live state, trimmed for the Tests panel. available=False (with a
    reason) when the file is missing or unreadable — never an exception to the UI."""
    p = _path()
    if not p.exists():
        return {"available": False, "path": str(p),
                "note": "the probability drive is not on this machine "
                        "(it lives in the our-engine repo and runs as the probdrive service)"}
    try:
        d = json.loads(p.read_text("utf-8"))
    except (OSError, ValueError) as e:
        return {"available": False, "path": str(p),
                "note": f"could not read the live file: {type(e).__name__}"}

    lb = d.get("leaderboard") or {}
    best = d.get("best_so_far") or {}
    cf = (d.get("card_factor") or {}).get("machine") or {}
    head = (lb.get("machine") or [{}])[0]           # the top variant carries the back-test error
    return {
        "available": True,
        "path": str(p),
        "round": d.get("round"),
        "updated": d.get("updated"),
        "started": d.get("started"),
        "round_seconds": d.get("round_seconds"),
        "variants_tried": d.get("variants_tried"),
        "settings_tried": d.get("settings_tried"),
        "card_factor": {"median": cf.get("median"), "n": cf.get("n")},
        "backtest": {"mean_err": head.get("backtest_out_mean_err"),
                     "max_err": head.get("backtest_out_max_err")},
        "card_measured": len((d.get("card_measured") or {}).get("rows") or []),
        "kinds": list(_KINDS),
        "leaderboard": {k: [_row(r) for r in (lb.get(k) or [])[:_TOP]] for k in _KINDS},
        "best_so_far": {k: {"label": (best.get(k) or {}).get("label"),
                            "tok_s": (best.get(k) or {}).get("tok_s"),
                            "since": (best.get(k) or {}).get("since")} for k in _KINDS},
    }


# --- the on and off switch (his order 2026-12-25: «the probability core needs an on and off switch») ---
# The drive runs as a systemd user service of its own. AdonisLLM still does not run it or change it: the
# switch only asks systemd to start or stop that service, and says what state it is in.
_UNIT = os.environ.get("ADONIS_PROBDRIVE_UNIT", "probdrive")


def _systemctl(*args: str) -> tuple[int, str]:
    import subprocess
    try:
        r = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=15)
        return r.returncode, (r.stdout or r.stderr or "").strip()
    except Exception as exc:                      # no systemd here, or it did not answer
        return 1, type(exc).__name__


def service_state() -> dict:
    """Is the drive's service on this machine, and is it running?"""
    _, load = _systemctl("show", _UNIT, "-p", "LoadState", "--value")
    if load != "loaded":
        return {"present": False, "running": False, "unit": _UNIT}
    _, active = _systemctl("is-active", _UNIT)
    return {"present": True, "running": active == "active", "state": active, "unit": _UNIT}


def switch(on: bool) -> dict:
    """Start or stop the drive's service, then say what state it is in."""
    st = service_state()
    if not st["present"]:
        return {**st, "ok": False, "note": "the probability drive's service is not on this machine"}
    code, out = _systemctl("start" if on else "stop", _UNIT)
    st = service_state()
    return {**st, "ok": code == 0 and st["running"] == bool(on), "note": out if code else ""}

