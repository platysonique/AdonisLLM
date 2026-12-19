"""PER-MODEL PREFERENCES — what a model comes back with next time you start it.

Copyright (c) 2026 Adonis Carcamo. All rights reserved. PRIVATE / proprietary.

OPERATOR LAW (2026-09-19): "No binding. No more of that bullshit. It saves to
whatever i save it to."

This REPLACES the binding tables (projects/bindings.json, stores/bindings.json,
alias-as-binding). There is no map from names to things any more. A model
carries its own preferences, the operator sets them in the load dialog before
it starts, and each one has its own "Remember for next load" tick.

  model_id_as  the name apps ask for. Blank = the model's own file id. It must
               be unique among CURRENTLY LOADED models, and only then -- the
               same id may be saved on several models and reused over time.
  prosys       the prompt system this model answers with. A ProSys is owned by
               nothing: two models may use the same one at once.
  memory       the memory store it reads from and records into.
  manage_context  "1" when this model keeps itself inside its window instead of
               refusing a full one (operator spec 2026-09-22). Stored as a
               string like every other pref so the file stays one flat shape.
  reserve_tokens  how much of the window is pinned for the instructions:
               "auto" (measure the rendered head) or a number the operator
               chose. Never 0 by accident -- absent means auto.

PRESENCE IS THE REMEMBER FLAG. A key is written when the operator ticks the box
and removed when he unticks it -- so an unticked preference resets to None on
the next start, which is the behaviour he asked for. There is no separate
"remembered: true" field to drift out of sync with the value.

Storage: model_prefs.json in the project root, atomic writes, plain JSON so it
is greppable and backup-friendly like aliases.json beside it.
"""
from __future__ import annotations

import json
import threading

from ..config import ROOT

_PATH = ROOT / "model_prefs.json"
_LOCK = threading.Lock()

# the only keys a model may carry. Anything else is dropped rather than stored.
KEYS = ("model_id_as", "prosys", "memory", "manage_context",
        "reserve_tokens")


def _read() -> dict:
    try:
        d = json.loads(_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(d: dict) -> None:
    tmp = _PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(_PATH)          # atomic — never a half-written preference file


def all_prefs() -> dict[str, dict]:
    with _LOCK:
        return _read()


def get(model_id: str) -> dict:
    """What this model has asked to be remembered ({} when nothing)."""
    with _LOCK:
        row = _read().get(str(model_id or ""), {})
    return {k: v for k, v in row.items() if k in KEYS and v not in (None, "")}


def remember(model_id: str, values: dict, keep: dict) -> dict:
    """Write the preferences whose box is ticked; remove the ones that are not.

    values: what the load dialog had in each field.
    keep:   {"prosys": True, ...} -- the state of each "Remember for next load".
    Returns what is now stored for this model.
    """
    mid = str(model_id or "")
    if not mid:
        return {}
    with _LOCK:
        d = _read()
        row = dict(d.get(mid, {}))
        for k in KEYS:
            if keep.get(k):
                v = values.get(k)
                if v in (None, ""):
                    row.pop(k, None)        # "remember nothing" is a real answer
                else:
                    row[k] = v
            else:
                row.pop(k, None)            # unticked -> resets next start
        if row:
            d[mid] = row
        else:
            d.pop(mid, None)
        _write(d)
        return row


def forget(model_id: str) -> bool:
    with _LOCK:
        d = _read()
        if str(model_id) in d:
            del d[str(model_id)]
            _write(d)
            return True
    return False


# --------------------------------------------------------------------------
# Model ID uniqueness — enforced among what is LOADED, nowhere else.
# --------------------------------------------------------------------------
CLASH_MESSAGE = ("Unique ID already loaded. Please choose another ID or leave "
                 "blank to load.")


def names(text) -> list[str]:
    """The names in a Model ID box: comma-separated, a trailing comma after the last one is fine
    (his order 2026-12-19: «i want the system to accept it in the model name when you first load
    the model, each name sparated by commas including the last name»). Order kept, repeats dropped."""
    out: list[str] = []
    for n in str(text or "").split(","):
        n = n.strip()
        if n and n not in out:
            out.append(n)
    return out


def id_clash(wanted: str, serving: dict[str, str], exclude_engine: str = "") -> str:
    """Which engine is already serving `wanted`, or "" when it is free.

    `serving` is {engine_name: model_id_as} for engines currently holding a
    model. Uniqueness is deliberately scoped to the loaded set: the same id may
    be SAVED on several models, and reused over time, because the collision only
    matters while two of them are answering at once.
    """
    want = set(names(wanted))
    if not want:
        return ""                    # blank is always allowed — it means "use the file id"
    for engine, sid in (serving or {}).items():
        if engine != exclude_engine and want & set(names(sid)):    # any one name already answering
            return engine
    return ""
