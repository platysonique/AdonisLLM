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
