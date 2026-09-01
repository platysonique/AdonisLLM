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


def _emitted_controls(tpl_text: str) -> set[str]:
    """Control tokens a template literally emits ('<|im_start|>' etc.)."""
    out = set()
    i = 0
    while True:
        a = tpl_text.find("<|", i)
        if a < 0:
            break
        b = tpl_text.find("|>", a)
        if b < 0:
            break
        tok = tpl_text[a:b + 2]
        if len(tok) < 40:
            out.add(tok)
        i = b + 2
    return out


def match_validated(model_id: str, architecture: str, family: str,
                    vocab_controls: set[str], eos: str = "") -> tuple[str | None, float, str]:
    """Vocabulary-validated selection (Perplexity 2026-09-01: name matching is
    the weakest signal; validate candidates against the model's real tokens).

    A candidate whose control tokens are absent from the vocabulary is
    IMPOSSIBLE for this model and is rejected outright. Remaining candidates
    are ranked by control-token agreement, with the name overlap as a weak
    tiebreaker. A tie between differing candidates returns ambiguous.
    """
    name_hint, name_score, _ = match(model_id, architecture, family)
    scored: list[tuple[float, str, str]] = []
    for p in _TPL_DIR.glob("*.jinja"):
        txt = p.read_text()
        emitted = _emitted_controls(txt)
        if emitted:
            if not vocab_controls:
                continue                     # cannot validate — skip evidence path
            missing = emitted - vocab_controls
            if missing:
                continue                     # impossible for this model
            ev = len(emitted) / (len(emitted) + 1)          # agreement strength
            if eos and eos in emitted:
                ev += 0.5                                   # emits the real EOS
        else:
            continue                          # no control tokens = no evidence
        if p.stem == name_hint:
            ev += 0.25                        # weak prior, never decisive
        scored.append((round(ev, 3), p.stem, f"controls {sorted(emitted)[:4]}"))
    if not scored:
        if name_hint:
            return name_hint, name_score, ("no vocabulary evidence; fell back to "
                                           f"name match '{name_hint}'")
        return None, 0.0, "no candidate validated against the model vocabulary"
    scored.sort(reverse=True)
    top = scored[0]
    ties = [s for s in scored if s[0] == top[0]]
    if len(ties) > 1:
        names = sorted(t[1] for t in ties)[:3]
        return None, 0.0, f"ambiguous — {len(ties)} templates fit equally: {names}"
    return top[1], min(1.0, top[0]), f"vocabulary-validated: {top[2]}"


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
