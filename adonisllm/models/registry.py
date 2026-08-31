"""Model registry — discover local models, detect architecture/family, size them.

Scans the models/ repo dir (and any extra configured paths) for GGUF files,
derives a stable model id, detects the family (for chat-template selection) and
estimates VRAM fit. Listing uses fast filename heuristics; the (bounded, safe)
GGUF metadata reader is used on demand, not on the hot path.
"""
from __future__ import annotations

import re
import struct
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from ..config import get_settings
from .hardware import detect as detect_hw

_FAMILY_PATTERNS = [
    ("qwen", re.compile(r"qwen", re.I)),
    ("llama", re.compile(r"llama|dolphin", re.I)),
    ("deepseek", re.compile(r"deepseek", re.I)),
    ("mistral", re.compile(r"mistral|mixtral", re.I)),
    ("gemma", re.compile(r"gemma", re.I)),
    ("phi", re.compile(r"phi-?\d", re.I)),
]
_QUANT_RE = re.compile(r"(IQ?\d[_A-Z0-9]*K?_?[A-Z0-9]*|Q\d[_A-Z0-9]*|BF16|F16|F32)", re.I)

_MAX_GGUFS = 500              # safety cap on a single scan
_MAX_STR = 4 * 1024 * 1024   # never read a GGUF string longer than 4MB
_SCAN_TTL = 10.0             # seconds; cache scan results between requests


@dataclass
class ModelInfo:
    id: str
    path: str
    format: str
    family: str = "unknown"
    architecture: str = ""
    quant: str = ""
    size_bytes: int = 0
    context_length: int | None = None
    has_mmproj: bool = False
    fits_vram: bool | None = None
    recommended_engine: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _family_from_name(name: str) -> str:
    for fam, rx in _FAMILY_PATTERNS:
        if rx.search(name):
            return fam
    return "unknown"


def _quant_from_name(name: str) -> str:
    m = _QUANT_RE.search(name)
    return m.group(1).upper() if m else ""


# GGUF value type ids
_T_STR, _T_ARR = 8, 9
_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
          7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_FIXED_SIZE = {t: struct.calcsize(f) for t, f in _FIXED.items()}


def read_gguf_metadata(path: Path, max_kv: int = 4000) -> dict:
    """Bounded, safe GGUF metadata reader.

    Fully consumes every KV (including arrays) so offsets stay aligned, and
    refuses absurd string lengths (corrupt/misread → bail instead of hang).
    Returns {} on any problem.
    """
    want = {"general.architecture", "general.name"}
    ctx_rx = re.compile(r"\.context_length$")
    out: dict = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return out
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2:
                return out
            f.read(8)  # tensor_count
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def rd_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > _MAX_STR:
                    raise ValueError("gguf string too long")
                return f.read(n).decode("utf-8", "replace")

            def skip_val(vtype: int) -> object | None:
                """Consume one value; return it for scalars/strings, None for arrays."""
                if vtype in _FIXED:
                    return struct.unpack(_FIXED[vtype], f.read(_FIXED_SIZE[vtype]))[0]
                if vtype == _T_STR:
                    return rd_str()
                if vtype == _T_ARR:
                    elem_t = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0]
                    if elem_t in _FIXED:               # bulk-skip fixed-size arrays
                        f.seek(_FIXED_SIZE[elem_t] * n, 1)
                    else:
                        for _ in range(n):
                            skip_val(elem_t)
                    return None
                raise ValueError(f"unknown gguf vtype {vtype}")

            for _ in range(min(kv_count, max_kv)):
                key = rd_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                val = skip_val(vtype)
                if val is not None and (key in want or ctx_rx.search(key)):
                    out[key] = val
    except (OSError, struct.error, ValueError, UnicodeDecodeError):
        return {}
    return out


def _scan_dir(root: Path, usable_vram_mb: int | None) -> list[ModelInfo]:
    """Fast, filename-based listing (no per-file metadata reads)."""
    models: list[ModelInfo] = []
    if not root.exists():
        return models
    count = 0
    try:
        for p in root.rglob("*.gguf"):
            if "mmproj" in p.name.lower():
                continue
            count += 1
            if count > _MAX_GGUFS:
                break
            try:
                size = p.stat().st_size
            except OSError:
                continue
            name = p.stem
            has_mmproj = any(
                q.name.lower().startswith("mmproj") for q in p.parent.glob("*.gguf")
            )
            fits = None
            if usable_vram_mb:
                fits = (size / (1024 * 1024)) < (usable_vram_mb - 1200)
            models.append(ModelInfo(
                id=f"{p.parent.name}/{name}" if p.parent != root else name,
                path=str(p), format="gguf",
                family=_family_from_name(name), quant=_quant_from_name(name),
                size_bytes=size, has_mmproj=has_mmproj, fits_vram=fits,
                recommended_engine="llamacpp_sycl",
            ))
    except OSError:
        pass
    return models


_CACHE: tuple[float, tuple, list[ModelInfo]] | None = None


def scan(extra_paths: list[str] | None = None) -> list[ModelInfo]:
    """Discover local models across the repo dir + extra paths (10s TTL cache)."""
    global _CACHE
    key = tuple(extra_paths or [])
    now = time.monotonic()
    if _CACHE and _CACHE[1] == key and (now - _CACHE[0]) < _SCAN_TTL:
        return _CACHE[2]

    s = get_settings()
    arc = detect_hw().primary_arc
    usable = arc.vram_mb if arc else None

    roots = [s.models_dir] + [Path(e).expanduser() for e in (extra_paths or [])]
    seen: dict[str, ModelInfo] = {}
    for root in roots:
        for m in _scan_dir(root, usable):
            seen.setdefault(m.path, m)
    result = sorted(seen.values(), key=lambda m: m.id.lower())
    _CACHE = (now, key, result)
    return result


def enrich(m: ModelInfo) -> ModelInfo:
    """Read GGUF metadata for one model (arch, real context length) on demand."""
    meta = read_gguf_metadata(Path(m.path))
    if meta.get("general.architecture"):
        m.architecture = str(meta["general.architecture"])
    ctx = next((int(v) for k, v in meta.items() if k.endswith("context_length")), None)
    if ctx:
        m.context_length = ctx
    return m


def get(model_id: str, extra_paths: list[str] | None = None) -> ModelInfo | None:
    for m in scan(extra_paths):
        if m.id == model_id or Path(m.path).stem == model_id:
            return m
    return None
