"""Model nicknames — stable, purpose-driven names for models.

An alias maps a name you choose ("coder", "rozi-main", "scout") to a concrete
model id, so external software can request a *role* and the operator can repoint
that role at any model — before or after it's loaded — without touching the
caller. Persisted to aliases.json in the project root (gitignored user data).

Reserved names: the dynamic MAIN/auto convention (resolves to the sole loaded
model) and engine names — those must never be shadowed.
"""
from __future__ import annotations

import json
import threading

from ..config import ROOT

_PATH = ROOT / "aliases.json"
_LOCK = threading.Lock()

RESERVED = {"MAIN", "auto", "llamacpp_sycl", "llamacpp_vulkan", "kaimera"}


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

    Exactly one nickname carrying settings -> use them. Two disagreeing ->
    none, because picking one would be guessing which role was meant. Same
    honesty as the MAIN/auto ambiguity law.
    """
    with _LOCK:
        raw = _raw()
    hits = [v["opts"] for v in raw.values()
            if isinstance(v, dict) and v.get("model") == model_id
            and isinstance(v.get("opts"), dict) and v["opts"]]
    if len(hits) == 1:
        return dict(hits[0])
    if len(hits) > 1 and all(h == hits[0] for h in hits[1:]):
        return dict(hits[0])        # several nicknames, same settings: no conflict
    return {}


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
