"""Model registry — discover local models via their OWN typed metadata.

LAW: no regex, no keyword patterns. A model's family and quant come from the
GGUF file's own typed fields (`general.architecture`, `general.file_type`) —
the format's declared vocabulary, not filename guessing. Files whose metadata
can't be read are listed with family/quant unknown (fail-closed, never a
plausible guess).
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from ..config import get_settings
from .hardware import detect as detect_hw

# Embedding-model architectures — typed GGUF architecture ids (encoder-style).
_EMBEDDER_ARCHS = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2"}

_MAX_GGUFS = 500              # safety cap on a single scan
_MAX_STR = 4 * 1024 * 1024   # never read a GGUF string longer than 4MB
_SCAN_TTL = 60.0             # seconds; cache scan results between requests

# Per-file metadata cache keyed by (mtime, size) — a GGUF header never changes
# unless the file does, so cold scans stop re-reading every header.
_META_CACHE: dict[str, tuple[float, int, dict]] = {}

# GGUF general.file_type — typed enum from the llama.cpp format spec.
_FILE_TYPE = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
}


@dataclass
class ModelInfo:
    id: str
    path: str
    format: str
    family: str = "unknown"        # GGUF general.architecture, digits stripped
    architecture: str = ""         # GGUF general.architecture verbatim
    quant: str = ""                # GGUF general.file_type (typed enum)
    size_bytes: int = 0
    n_layers: int = 0              # GGUF {arch}.block_count — for VRAM offload math
    # KV-cache geometry, typed from the GGUF. Without these the context sizer
    # cannot say what a context costs, and a load either fails on VRAM or
    # silently under-sizes. Never inferred from a filename (no-regex law).
    n_head_kv: int = 0             # {arch}.attention.head_count_kv (GQA groups)
    head_dim: int = 0              # {arch}.attention.key_length, else n_embd/n_head
    context_length: int | None = None
    has_mmproj: bool = False
    # What the vision/audio file beside the model says it handles, read from that file's own typed flags
    # (llama.cpp tools/mtmd/clip-impl.h: clip.has_vision_encoder / has_audio_encoder / has_gen_audio_encoder).
    # His order 2026-12-21: «icons that show what a model can do? like text, voice, vision, listen, and multimodal».
    mm_vision: bool = False        # takes pictures
    mm_audio: bool = False         # takes sound
    mm_speech: bool = False        # produces speech
    is_embedder: bool = False      # encoder arch: embeddings only, cannot chat
    is_reranker: bool = False      # encoder arch WITH cls head: scores (query, doc) pairs
    has_chat_template: bool = False   # GGUF carries a usable embedded template
    fits_vram: bool | None = None
    recommended_engine: str = ""
    # Where the file is (his order 2026-12-19: «make sure that the models show their
    # location in description before loading»): "this machine", the remote's name, or both.
    location: str = "this machine"

    def to_dict(self) -> dict:
        return asdict(self)


# GGUF value type ids
_T_STR, _T_ARR = 8, 9
_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
          7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_FIXED_SIZE = {t: struct.calcsize(f) for t, f in _FIXED.items()}


def read_gguf_metadata(path: Path, max_kv: int = 4000) -> dict:
    """Bounded, safe GGUF metadata reader.

    Fully consumes every KV (including arrays) so offsets stay aligned, and
    refuses absurd string lengths. Returns {} on any problem — fail-closed.
    """
    out: dict = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return out
            version = struct.unpack("<I", f.read(4))[0]
            if version < 2:
                return out
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def rd_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > _MAX_STR:
                    raise ValueError("gguf string too long")
                return f.read(n).decode("utf-8", "replace")

            def read_val(vtype: int) -> object | None:
                """Consume one value; return scalars/strings, None for arrays."""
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
                            read_val(elem_t)
                    return None
                raise ValueError(f"unknown gguf vtype {vtype}")

            for _ in range(min(kv_count, max_kv)):
                key = rd_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                val = read_val(vtype)
                if val is None:
                    continue
                # Keep the small set of typed fields we key decisions on.
                if key == "tokenizer.chat_template":
                    # keep only the length — the template itself can be huge
                    out["_chat_template_len"] = len(val) if isinstance(val, str) else 0
                elif (key in ("general.architecture", "general.name",
                              "general.basename", "general.organization",
                              "general.file_type")
                      or key.endswith(".context_length")
                      or key.endswith(".block_count")   # layer count -> VRAM offload math
                      or key.endswith(".attention.head_count_kv")
                      or key.endswith(".attention.head_count")
                      or key.endswith(".attention.key_length")
                      or key.endswith(".embedding_length")
                      or key.startswith("general.sampling.")
                      or key in ("clip.has_vision_encoder", "clip.has_audio_encoder",
                                 "clip.has_gen_audio_encoder")):
                    out[key] = val
            # Rerankers are encoder models WITH a classification head — the
            # typed marker is a cls.* tensor (exactly what llama.cpp keys rank
            # pooling on). Only encoder archs pay the tensor-name walk.
            if out.get("general.architecture") in _EMBEDDER_ARCHS:
                for _ in range(tensor_count):
                    name = rd_str()
                    nd = struct.unpack("<I", f.read(4))[0]
                    f.seek(8 * nd + 4 + 8, 1)     # dims + dtype + offset
                    if name.startswith("cls"):
                        out["_has_cls_head"] = True
                        break
    except (OSError, struct.error, ValueError, UnicodeDecodeError):
        return {}
    return out


def control_tokens(path: Path) -> dict:
    """BOS/EOS token STRINGS from the GGUF vocabulary.

    Only called for models missing an embedded chat template — the token array
    is large, so this is deliberately on-demand, never part of a scan.
    A model moved off this machine answers from what was read before it moved.
    """
    out: dict = {}
    if not Path(path).exists():
        for r in _elsewhere_records():
            if r.get("path") == str(path):
                return dict(r.get("control") or {})
        return out
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return out
            struct.unpack("<I", f.read(4))[0]
            f.read(8)
            kv_count = struct.unpack("<Q", f.read(8))[0]

            def rd_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > _MAX_STR:
                    raise ValueError("too long")
                return f.read(n).decode("utf-8", "replace")

            ids: dict = {}
            toks: list[str] = []
            for _ in range(min(kv_count, 4000)):
                key = rd_str()
                vtype = struct.unpack("<I", f.read(4))[0]
                if vtype in _FIXED:
                    v = struct.unpack(_FIXED[vtype],
                                      f.read(_FIXED_SIZE[vtype]))[0]
                    if key in ("tokenizer.ggml.bos_token_id",
                               "tokenizer.ggml.eos_token_id",
                               "tokenizer.ggml.eot_token_id"):
                        ids[key.rsplit(".", 1)[-1]] = v
                elif vtype == _T_STR:
                    rd_str()
                elif vtype == _T_ARR:
                    elem_t = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0]
                    if key == "tokenizer.ggml.tokens" and elem_t == _T_STR:
                        toks = [rd_str() for _ in range(min(n, 300000))]
                    elif elem_t in _FIXED:
                        f.seek(_FIXED_SIZE[elem_t] * n, 1)
                    else:
                        for _ in range(n):
                            if elem_t == _T_STR:
                                rd_str()
                else:
                    return out
            for name, idx in ids.items():
                if isinstance(idx, int) and 0 <= idx < len(toks):
                    out[name] = toks[idx]
            # keep only control-looking tokens for candidate validation
            out["_control"] = sorted({s for s in toks
                                      if s.startswith("<") and s.endswith(">")
                                      and len(s) < 40})[:400]
    except (OSError, struct.error, ValueError, UnicodeDecodeError):
        return out
    return out


def _family_of(arch: str) -> str:
    """Family = the architecture id with trailing version digits stripped.

    'qwen3' -> 'qwen', 'gemma3' -> 'gemma', 'llama' -> 'llama'. Pure string
    method on the file's own typed field; no pattern table.
    """
    return arch.rstrip("0123456789.") or arch


def _cached_metadata(p: Path, mtime: float, size: int) -> dict:
    key = str(p)
    hit = _META_CACHE.get(key)
    if hit and hit[0] == mtime and hit[1] == size:
        return hit[2]
    meta = read_gguf_metadata(p)
    _META_CACHE[key] = (mtime, size, meta)
    return meta


def _mm_flags(p: Path) -> dict:
    """What one vision/audio file says it handles. A file with none of the flags is the older kind, which
    is a vision file (the meaning has_mmproj has always had here)."""
    try:
        st = p.stat()
    except OSError:
        return {"vision": True, "audio": False, "speech": False}
    meta = _cached_metadata(p, st.st_mtime, st.st_size)
    keys = ("clip.has_vision_encoder", "clip.has_audio_encoder", "clip.has_gen_audio_encoder")
    if not any(k in meta for k in keys):
        return {"vision": True, "audio": False, "speech": False}
    return {"vision": bool(meta.get(keys[0])), "audio": bool(meta.get(keys[1])), "speech": bool(meta.get(keys[2]))}


def _info_for(p: Path, root: Path, usable_vram_mb: int | None,
              dir_has_mmproj: bool, mm: dict | None = None) -> ModelInfo | None:
    try:
        st = p.stat()
        size = st.st_size
    except OSError:
        return None
    meta = _cached_metadata(p, st.st_mtime, size)
    arch = str(meta.get("general.architecture", "") or "")
    ft = meta.get("general.file_type")
    quant = _FILE_TYPE.get(ft, "") if isinstance(ft, int) else ""
    ctx = next((int(v) for k, v in meta.items()
                if k.endswith(".context_length") and isinstance(v, int)), None)
    n_layers = next((int(v) for k, v in meta.items()
                     if k.endswith(".block_count") and isinstance(v, int)), 0)

    def _mv(suffix: str) -> int:
        return next((int(v) for k, v in meta.items()
                     if k.endswith(suffix) and isinstance(v, int)), 0)

    # GQA: head_count_kv is the number of KV heads actually stored. Models
    # that predate the key are multi-head, so KV heads == attention heads.
    n_head = _mv(".attention.head_count")
    n_head_kv = _mv(".attention.head_count_kv") or n_head
    # key_length is authoritative when present; otherwise the classic
    # embedding_length / head_count. Zero when neither is knowable — the
    # sizer must say "unknown", never show a confident wrong number.
    head_dim = _mv(".attention.key_length")
    if not head_dim and n_head:
        head_dim = _mv(".embedding_length") // n_head
    has_mmproj = dir_has_mmproj
    fits = None
    if usable_vram_mb:
        fits = (size / (1024 * 1024)) < (usable_vram_mb - 1200)
    return ModelInfo(
        id=f"{p.parent.name}/{p.stem}" if p.parent != root else p.stem,
        path=str(p), format="gguf",
        family=_family_of(arch) if arch else "unknown",
        architecture=arch, quant=quant, size_bytes=size, n_layers=n_layers,
        n_head_kv=n_head_kv, head_dim=head_dim,
        context_length=ctx,
        has_mmproj=has_mmproj, mm_vision=bool((mm or {}).get("vision")),
        mm_audio=bool((mm or {}).get("audio")), mm_speech=bool((mm or {}).get("speech")),
        is_embedder=arch in _EMBEDDER_ARCHS,
        is_reranker=bool(meta.get("_has_cls_head")),
        has_chat_template=int(meta.get("_chat_template_len", 0) or 0) > 40,
        fits_vram=fits,
        recommended_engine="llamacpp_sycl",
    )


def _scan_dir(root: Path, usable_vram_mb: int | None) -> list[ModelInfo]:
    models: list[ModelInfo] = []
    if not root.exists():
        return models
    try:
        ggufs = []
        mmproj_dirs: dict[Path, dict] = {}
        for p in root.rglob("*.gguf"):
            if p.name.lower().startswith("mmproj"):
                got = _mm_flags(p)             # one dir pass, no per-file globbing
                had = mmproj_dirs.setdefault(p.parent, {"vision": False, "audio": False, "speech": False})
                for k in had:
                    had[k] = had[k] or got[k]
            else:
                ggufs.append(p)
            if len(ggufs) > _MAX_GGUFS:
                break
        for p in ggufs:
            m = _info_for(p, root, usable_vram_mb, p.parent in mmproj_dirs, mmproj_dirs.get(p.parent))
            if m:
                models.append(m)
    except OSError:
        pass
    return models


_CACHE: tuple[float, tuple, list[ModelInfo]] | None = None


def invalidate() -> None:
    """Bust the scan cache — next scan() re-walks the filesystem."""
    global _CACHE
    _CACHE = None


# Models kept on another machine (his order 2026-12-19: «move all the models 5gb and
# under to that machine, findable by adonisllm and loadable at will»). run/elsewhere.json
# holds, per machine, the record each model had here before it moved (and its control
# tokens), so it stays listed and loadable after its file is gone from this machine.
ELSEWHERE_FILE = "elsewhere.json"


def _elsewhere() -> dict:
    import json
    p = get_settings().run_dir / ELSEWHERE_FILE
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _elsewhere_records() -> list[dict]:
    return [r for recs in _elsewhere().values() if isinstance(recs, list) for r in recs]


def _add_elsewhere(seen: dict[str, "ModelInfo"]) -> None:
    fields = set(ModelInfo.__dataclass_fields__)
    for machine, recs in _elsewhere().items():
        for r in recs if isinstance(recs, list) else []:
            path = r.get("path")
            if not path:
                continue
            if path in seen:                              # the file is here too
                if machine not in seen[path].location:
                    seen[path].location = f"{seen[path].location} and {machine}"
                continue
            if Path(path).exists():                       # here but outside the scanned folders
                continue
            m = ModelInfo(**{k: v for k, v in r.items() if k in fields})
            m.location = machine
            seen[path] = m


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
    _add_elsewhere(seen)
    result = sorted(seen.values(), key=lambda m: m.id.lower())
    _CACHE = (now, key, result)
    return result


def get(model_id: str, extra_paths: list[str] | None = None) -> ModelInfo | None:
    for m in scan(extra_paths):
        if m.id == model_id or Path(m.path).stem == model_id:
            return m
    return None
