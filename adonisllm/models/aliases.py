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


def _load() -> dict[str, str]:
    try:
        data = json.loads(_PATH.read_text())
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(d: dict[str, str]) -> None:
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
        d = _load()
        d[alias] = model_id
        _save(d)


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
        d = _load()
        if old not in d:
            return False
        d[new] = d.pop(old)
        _save(d)
        return True


def remove(alias: str) -> bool:
    with _LOCK:
        d = _load()
        if alias in d:
            del d[alias]
            _save(d)
            return True
        return False


def aliases_for(model_id: str) -> list[str]:
    with _LOCK:
        return sorted(a for a, t in _load().items() if t == model_id)
