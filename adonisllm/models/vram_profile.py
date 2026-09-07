"""MEASURED VRAM cost of context, per model.

Why measurement and not arithmetic: the textbook KV formula
    2 x n_layers x n_ctx x n_head_kv x head_dim x bytes_per_elem
overestimates this fleet badly. Measured 2026-09-07 on OmniClaw-KL-Q4_K_M
(qwen35, 32 layers, 4 KV heads, key_length 256) at n_ctx 131072: the child
held 9.47 GiB total for 5.24 GiB of weights -- 4.23 GiB for KV plus compute
buffers, where the formula demands 8.50 GiB for KV alone. Modern archs are not
dense-attention on every layer, and the GGUF keys we can read do not say which
layers carry a cache.

A sizer built on that formula would refuse contexts that fit. So we observe
instead: every successful load records what it actually cost, and the estimate
improves with each sample. Two samples at different context give a real slope;
one gives a rough per-token figure; none says so honestly rather than
inventing a number.

Storage is a plain JSON file (transparent, greppable, deletable) keyed by
model id + KV quant, since q8_0 and f16 caches cost different amounts.
"""
from __future__ import annotations

import json
import threading

from ..config import get_settings

_LOCK = threading.Lock()
_MAX_SAMPLES = 8          # per key; newest wins, enough for a stable slope


def _path():
    s = get_settings()
    s.cache_dir.mkdir(parents=True, exist_ok=True)
    return s.cache_dir / "vram_profile.json"


def _load() -> dict:
    try:
        d = json.loads(_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(d: dict) -> None:
    p = _path()
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def _key(model_id: str, cache_type: str) -> str:
    return f"{model_id}|{cache_type or 'q8_0'}"


def record(model_id: str, ctx: int, vram_mb: int, cache_type: str = "q8_0") -> None:
    """Note what a real load actually cost. Never raises: telemetry must not
    be able to fail a load."""
    if not model_id or ctx <= 0 or vram_mb <= 0:
        return
    try:
        with _LOCK:
            d = _load()
            k = _key(model_id, cache_type)
            rows = [r for r in d.get(k, []) if r.get("ctx") != ctx]
            rows.append({"ctx": int(ctx), "vram_mb": int(vram_mb)})
            d[k] = sorted(rows, key=lambda r: r["ctx"])[-_MAX_SAMPLES:]
            _save(d)
    except Exception:
        return


def estimate(model_id: str, ctx: int, weights_mb: int = 0,
             cache_type: str = "q8_0") -> dict:
    """Predicted VRAM (MB) at this context, and how confident we are.

    basis: "measured"  -- two or more samples, real slope between them
           "sampled"   -- one sample, per-token cost from it
           "unknown"   -- nothing observed; caller must not show a number
    """
    with _LOCK:
        rows = _load().get(_key(model_id, cache_type), [])
    if len(rows) >= 2:
        lo, hi = rows[0], rows[-1]
        span = hi["ctx"] - lo["ctx"]
        if span > 0:
            per_tok = (hi["vram_mb"] - lo["vram_mb"]) / span
            base = hi["vram_mb"] - per_tok * hi["ctx"]
            return {"vram_mb": max(0, round(base + per_tok * ctx)),
                    "per_token_kb": round(per_tok * 1024, 3),
                    "basis": "measured", "samples": len(rows)}
    if len(rows) == 1:
        r = rows[0]
        overhead = max(0, r["vram_mb"] - weights_mb)
        per_tok = overhead / r["ctx"] if r["ctx"] else 0
        return {"vram_mb": max(0, round(weights_mb + per_tok * ctx)),
                "per_token_kb": round(per_tok * 1024, 3),
                "basis": "sampled", "samples": 1}
    return {"vram_mb": None, "per_token_kb": None, "basis": "unknown",
            "samples": 0}


def samples(model_id: str, cache_type: str = "q8_0") -> list[dict]:
    with _LOCK:
        return list(_load().get(_key(model_id, cache_type), []))
