"""Last-used load settings — the server remembers how each model was last
brought up, and which model was loaded last.

Two jobs:
  * for_model(id)  -> what this model was last loaded WITH (engine, ctx, KV
                      types, template choices...). load_model fills a request's
                      unset fields from this, after the nickname's pinned
                      settings, so a reload comes back the way it was instead
                      of falling to default_ctx.
  * last()         -> the last model loaded + its settings. Powers
                      model_id="last": one explicit call restores the previous
                      session after a restart.

Explicit-load law intact: nothing here loads anything. It only remembers, so
an explicit load repeats the operator's last choice rather than guessing.
Storage: run/last_load.json (runtime state, git-ignored), atomic writes.
"""
from __future__ import annotations

import json
import threading

from ..config import ROOT

_LOCK = threading.Lock()
# The load knobs worth remembering — exactly the LoadRequest fields.
_FIELDS = ("engine", "ctx", "gpu_layers", "cache_type_k", "cache_type_v",
           "draft_model", "pooling", "reasoning_format", "reasoning",
           # effort and budget are load-time child flags exactly like `reasoning`.
           # Leaving them out meant the console offered both, applied both on
           # Load, and then silently dropped them on the next reload / "last".
           "reasoning_effort", "reasoning_budget",
           "chat_template", "chat_template_file", "chat_template_kwargs")


def _path():
    p = ROOT / "run"
    p.mkdir(parents=True, exist_ok=True)
    return p / "last_load.json"


def _read() -> dict:
    try:
        d = json.loads(_path().read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(model_id: str, engine: str, opts: dict) -> None:
    """Record the settings a model was just successfully loaded with."""
    entry = {"engine": engine}
    entry.update({k: opts[k] for k in _FIELDS
                  if k in opts and opts[k] is not None and k != "engine"})
    with _LOCK:
        d = _read()
        d.setdefault("per_model", {})[model_id] = entry
        d["last"] = {"model_id": model_id, **entry}
        tmp = _path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(_path())          # atomic — never a half-written memory


def for_model(model_id: str) -> dict:
    """Settings this model was last loaded with ({} if never loaded)."""
    with _LOCK:
        return dict(_read().get("per_model", {}).get(model_id) or {})


def last() -> dict:
    """The last model loaded + its settings ({} if nothing recorded)."""
    with _LOCK:
        return dict(_read().get("last") or {})
