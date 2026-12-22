"""Model nicknames — stable, purpose-driven names for models.

An alias maps a name you choose ("coder", "rozi-main", "scout") to a concrete
model id, so external software can request a *role* and the operator can repoint
that role at any model — before or after it's loaded — without touching the
caller. Persisted to aliases.json in the project root (gitignored user data).

Nothing is reserved (operator law 2026-09-15): a nickname is an anchor, so any
name may be assigned, MAIN and the engine names included. MAIN/auto keep their
dynamic "the sole loaded model" meaning only while they are unassigned.
"""
from __future__ import annotations

import json
import logging
import threading

from ..config import ROOT

_PATH = ROOT / "aliases.json"
_LOCK = threading.Lock()

# OPERATOR LAW (2026-09-15): a nickname is ONLY an anchor tying a model to
# whatever app is looking for that model id, so a model wears as many as the
# operator wants and NO name is withheld. The old reserved set refused MAIN,
# auto and the three engine names outright -- which meant an app hardcoded to
# ask for "MAIN" (an earlier private project's house convention) could never be pointed at a
# chosen model: MAIN only ever meant "whichever model happens to be the only
# one loaded", and with two loaded it was a 409. Nothing is reserved now.
#
# MAIN/auto keep their dynamic meaning ONLY while unassigned (see
# server/app.py::_resolve_engine), so every client that relies on today's
# behaviour keeps working; assigning one simply wins over it.
# Engine names are safe to assign because engines are named in their OWN field
# (`engine` on /admin/models/load, `source` on /admin/logs), never in `model`.
RESERVED: set[str] = set()


def _raw() -> dict:
    try:
        data = json.loads(_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _load() -> dict[str, str]:
    """alias -> model id. Accepts both stored shapes.

    A nickname may be a bare string, or an object carrying LOAD SETTINGS:
        "NEOCODE": {"model": "…", "opts": {"ctx": 98304}}
    The nickname is the handle the app calls, so it is the right place to say
    what that role MEANS -- which model, at what context. Without this, every
    autoload fell back to default_ctx and a client configured for the bigger
    window started failing the moment anything reloaded.
    """
    out: dict[str, str] = {}
    for k, v in _raw().items():
        if isinstance(v, dict):
            t = v.get("model")
            if t:
                out[str(k)] = str(t)
        else:
            out[str(k)] = str(v)
    return out


def resolve_opts(name: str) -> dict:
    """Load settings stored on this nickname ({} when it carries none)."""
    with _LOCK:
        v = _raw().get(name)
    if isinstance(v, dict) and isinstance(v.get("opts"), dict):
        return dict(v["opts"])
    return {}


def opts_for_model(model_id: str) -> dict:
    """Load settings from the nickname(s) that target this model.

    resolve_opts() only fires when the caller NAMES the nickname. The UI and
    most clients load by the model's real id, so the settings the operator
    chose were silently dropped and default_ctx took over -- the load looked
    fine and the context was wrong.

    OPERATOR RULE (2026-09-15): LARGEST CONTEXT WINS. This used to return {}
    the moment two nicknames disagreed, on the grounds that picking one would
    be guessing -- but the effect was that adding a second role to a model
    silently threw away BOTH roles' settings and the load fell to default_ctx.
    Refusing to choose is not neutral when the fallback is worse than either
    answer. So the settings are merged: `ctx` takes the maximum, because a
    window large enough for the greediest role serves every other role too and
    no role is ever starved of the window it was configured for. Any other
    key that disagrees keeps the first value set, and the conflict is logged.
    """
    with _LOCK:
        raw = _raw()
    hits = [(name, v["opts"]) for name, v in raw.items()
            if isinstance(v, dict) and v.get("model") == model_id
            and isinstance(v.get("opts"), dict) and v["opts"]]
    if not hits:
        return {}
    if len(hits) == 1:
        return dict(hits[0][1])
    merged: dict = {}
    conflicts: list[str] = []
    for name, opts in hits:
        for k, v in opts.items():
            if k not in merged:
                merged[k] = v
            elif merged[k] == v:
                continue
            elif k == "ctx":
                merged[k] = max(merged[k], v)
            else:
                conflicts.append(f"{k} ({name} wanted {v!r}, keeping {merged[k]!r})")
    if conflicts:
        logging.getLogger("adonisllm").info(
            "nickname settings merged for %s: largest ctx wins; conflicts: %s",
            model_id, "; ".join(conflicts))
    return merged


def set_opts(alias: str, opts: dict) -> dict:
    """Attach load settings to an existing nickname. {} strips them."""
    with _LOCK:
        raw = _raw()
        if alias not in raw:
            raise KeyError(alias)
        cur = raw[alias]
        target = cur.get("model") if isinstance(cur, dict) else cur
        raw[alias] = {"model": target, "opts": dict(opts)} if opts else str(target)
        _save(raw)
        return opts


def _save(d: dict) -> None:
    tmp = _PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    tmp.replace(_PATH)          # atomic — never a half-written registry


def all_aliases() -> dict[str, str]:
    with _LOCK:
        return _load()


def resolve(name: str) -> str | None:
    """Alias target, or None if the name isn't an alias."""
    with _LOCK:
        return _load().get(name)


def set_alias(alias: str, model_id: str) -> None:
    alias = alias.strip()
    if not alias:
        raise ValueError("alias must not be empty")
    if alias in RESERVED:
        raise ValueError(f"{alias!r} is reserved")
    if "/" in alias:
        raise ValueError("alias must not contain '/'")
    with _LOCK:
        raw = _raw()
        prev = raw.get(alias)
        # repointing a nickname keeps the settings that define the role
        if isinstance(prev, dict) and prev.get("opts"):
            raw[alias] = {"model": model_id, "opts": prev["opts"]}
        else:
            raw[alias] = model_id
        _save(raw)


def rename(old: str, new: str) -> bool:
    """Change an alias's NAME, keeping its target. False if old doesn't exist."""
    new = new.strip()
    if not new:
        raise ValueError("alias must not be empty")
    if new in RESERVED:
        raise ValueError(f"{new!r} is reserved")
    if "/" in new:
        raise ValueError("alias must not contain '/'")
    with _LOCK:
        # ROOT FIX: _load() is the FLATTENED alias->model view (opts dropped).
        # Saving it wiped every nickname's settings store-wide on any rename.
        # Operate on the raw store so the full entry (target + opts) moves.
        raw = _raw()
        if old not in raw:
            return False
        raw[new] = raw.pop(old)
        _save(raw)
        return True


def remove(alias: str) -> bool:
    with _LOCK:
        raw = _raw()          # raw store, not the flattened view (see rename)
        if alias in raw:
            del raw[alias]
            _save(raw)
            return True
        return False


def aliases_for(model_id: str) -> list[str]:
    with _LOCK:
        return sorted(a for a, t in _load().items() if t == model_id)
