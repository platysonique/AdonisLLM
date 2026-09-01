"""Automatic chat-template selection.

A GGUF with no embedded template (or a stub) produces a subtly mis-prompted
model. This picks the closest library template from the model's OWN typed
metadata — architecture first, then name-token overlap.

LAW: no regex. Normalisation is str.translate + split.
"""
from __future__ import annotations

from pathlib import Path

_TPL_DIR = Path(__file__).resolve().parent / "chat_templates"
_SEPS = "-_.:/\\ ()[]"
_TRANS = str.maketrans({c: " " for c in _SEPS})


def _tokens(s: str) -> list[str]:
    """Lowercase alphanumeric tokens; digits split from letters so 'qwen3'
    yields both 'qwen' and '3' (a family match should not need the version)."""
    out: list[str] = []
    for raw in s.lower().translate(_TRANS).split():
        cur = ""
        last_digit = None
        for ch in raw:
            if not ch.isalnum():
                continue
            d = ch.isdigit()
            if last_digit is not None and d != last_digit and cur:
                out.append(cur); cur = ""
            cur += ch; last_digit = d
        if cur:
            out.append(cur)
    return out


def available() -> list[str]:
    return sorted(p.stem for p in _TPL_DIR.glob("*.jinja"))


def match(model_id: str, architecture: str = "", family: str = "") -> tuple[str | None, float, str]:
    """(template_name, score, reason). Score is 0..1; None if nothing plausible."""
    want = _tokens(model_id) + _tokens(architecture) + _tokens(family)
    if not want:
        return None, 0.0, "no metadata to match on"
    want_set = set(want)
    best, best_score, best_hits = None, 0.0, []
    for p in _TPL_DIR.glob("*.jinja"):
        cand = set(_tokens(p.stem))
        if not cand:
            continue
        hits = want_set & cand
        if not hits:
            continue
        # precision-weighted: how much of the TEMPLATE name we matched, with a
        # bonus for matching a non-numeric token (family names beat versions)
        named = [h for h in hits if not h.isdigit()]
        score = len(hits) / len(cand) + 0.5 * len(named)
        if score > best_score:
            best, best_score, best_hits = p.stem, score, sorted(hits)
    if not best or not [h for h in best_hits if not h.isdigit()]:
        return None, 0.0, "no family-level match in the library"
    norm = min(1.0, best_score / 2.5)
    return best, round(norm, 2), f"matched on {best_hits} -> {best}"
