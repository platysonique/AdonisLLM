"""THE INSIDE VIEW OF A MODEL (his order 2026-12-21: «a "Details" button that gives you the most transparent
yet easy to understand inside view of the model. Yes metadata but anything else we can peek inside into as
well. we may have to build a custom tool for it.»).

This is that tool. It reads a model file's whole header, not just the handful of fields the server needs to
load it: every fact the file states about itself, and the table of every piece of the network (its name,
its shape, how its numbers are stored, how many bytes it takes). From those it works out the plain picture:
how many numbers the model is made of, how many layers, how tightly it is packed, where the size goes.

Only the header is read (a few megabytes at the front of the file), never the weights themselves, so a
14 GB model answers in well under a second. Nothing is guessed: a figure the file does not state is absent.
"""
from __future__ import annotations

import struct
from pathlib import Path

_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STR, _ARR = 8, 9
_MAX_STR = 64 * 1024 * 1024
_KEEP_STR = 6000                       # a long text value (the chat format) is cut here; its true length is given
_KEEP_ITEMS = 16                       # a long list (the vocabulary) shows its first items and its length
# how each piece's numbers are stored (ggml.h in this machine's engine source), with what it means
_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
          11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
          18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
          26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
          40: "NVFP4", 41: "Q1_0", 42: "Q2_0"}
_TYPE_WORDS = {"F32": "full precision", "F16": "half precision", "BF16": "half precision", "F64": "double precision"}
_CACHE: dict = {}

# what a field means, in a sentence, matched on the end of its name
_MEANS = (
    ("general.architecture", "the design family the model belongs to"),
    ("general.name", "the name its maker gave it"),
    ("general.basename", "the model it is a version of"),
    ("general.finetune", "what it was further trained for"),
    ("general.size_label", "its size class, as its maker states it"),
    ("general.license", "the terms it is published under"),
    ("general.file_type", "the overall packing scheme of this file (a code number)"),
    ("general.quantization_version", "the version of the packing method"),
    ("general.author", "who made it"), ("general.organization", "who published it"),
    ("general.languages", "the languages it was made for"), ("general.tags", "labels its maker gave it"),
    (".context_length", "how many tokens it was trained to read at once"),
    (".block_count", "how many layers it has"),
    (".embedding_length", "the width of each layer: how many numbers describe one token inside it"),
    (".feed_forward_length", "the width of the wide middle step inside each layer"),
    (".attention.head_count_kv", "how many separate memories each layer keeps per token"),
    (".attention.head_count", "how many places at once each layer can look back at"),
    (".attention.key_length", "the size of one look-back"),
    (".rope.freq_base", "how it tells positions apart (a tuning number)"),
    (".vocab_size", "how many word-pieces it knows"),
    ("tokenizer.ggml.model", "the method it uses to cut text into pieces"),
    ("tokenizer.ggml.pre", "the text clean-up rule used before cutting"),
    ("tokenizer.ggml.tokens", "its vocabulary: every word-piece it knows"),
    ("tokenizer.ggml.bos_token_id", "the piece that marks the start of text"),
    ("tokenizer.ggml.eos_token_id", "the piece that marks the end of an answer"),
    ("tokenizer.ggml.padding_token_id", "the filler piece"),
    ("tokenizer.chat_template", "the format it expects a conversation in (who said what, tools, thinking)"),
    ("general.sampling.", "a setting its maker recommends for how it picks words"),
    ("clip.has_vision_encoder", "this file lets a model take pictures"),
    ("clip.has_audio_encoder", "this file lets a model take sound"),
    ("clip.has_gen_audio_encoder", "this file lets a model produce speech"),
)
# which part of the network a piece belongs to, matched on its name
_PARTS = (
    ("token_embd", "word table", "turns each word-piece into numbers the model can work on"),
    ("output.", "answer head", "turns the model's last numbers back into a choice of word-piece"),
    ("attn", "attention", "lets each token look back at the others and take what matters"),
    ("ffn", "thinking steps", "the wide step in each layer where what was gathered is worked over"),
    ("norm", "levelling", "keeps the numbers in a steady range between steps"),
)


def _means(key: str) -> str:
    for tail, text in _MEANS:
        if key == tail or key.endswith(tail) or (tail.endswith(".") and key.startswith(tail)):
            return text
    return ""


def _part(name: str) -> str:
    for mark, part, _ in _PARTS:
        if mark in name:
            return part
    return "other"


def _big(n: float) -> str:
    for cut, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if n >= cut:
            return f"{n / cut:.1f} {word}"
    return f"{int(n)}"


def _read(path: Path) -> dict:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("this is not a GGUF model file")
        version, = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError(f"GGUF version {version} is too old to read")
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        if n_tensors > 200_000 or n_kv > 100_000:
            raise ValueError("the header's counts are not believable")

        def rd_str() -> str:
            n, = struct.unpack("<Q", f.read(8))
            if n > _MAX_STR:
                raise ValueError("a text value in the header is not believable")
            return f.read(n).decode("utf-8", "replace")

        def rd(vtype: int):
            if vtype in _FIXED:
                fmt = _FIXED[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vtype == _STR:
                return rd_str()
            if vtype == _ARR:
                et, = struct.unpack("<I", f.read(4))
                n, = struct.unpack("<Q", f.read(8))
                first = []
                if et in _FIXED:                                  # numbers: take the first few, skip the rest
                    size = struct.calcsize(_FIXED[et])
                    take = min(n, _KEEP_ITEMS)
                    first = [struct.unpack(_FIXED[et], f.read(size))[0] for _ in range(take)]
                    f.seek((n - take) * size, 1)
                else:
                    for i in range(n):
                        v = rd(et)
                        if i < _KEEP_ITEMS:
                            first.append(v)
                return {"_list": True, "length": n, "first": first}
            raise ValueError(f"the header holds a value of a kind this reader does not know ({vtype})")

        meta = []
        for _ in range(n_kv):
            key = rd_str()
            vtype, = struct.unpack("<I", f.read(4))
            meta.append((key, rd(vtype)))
        tensors = []
        for _ in range(n_tensors):
            name = rd_str()
            nd, = struct.unpack("<I", f.read(4))
            if nd > 8:
                raise ValueError("a piece has more dimensions than a model can")
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "shape": dims, "type": _TYPES.get(ttype, f"type {ttype}"), "offset": off})
        header_end = f.tell()
    return {"version": version, "meta": meta, "tensors": tensors, "header_end": header_end}


def inspect(path: str) -> dict:
    """The whole inside view of one model file. Raises ValueError (not a model file) or OSError."""
    p = Path(path)
    st = p.stat()
    key = (str(p), st.st_mtime, st.st_size)
    if key in _CACHE:
        return _CACHE[key]
    raw = _read(p)
    md = dict(raw["meta"])
    align = int(md.get("general.alignment") or 32) or 32
    data_start = (raw["header_end"] + align - 1) // align * align
    tensors = raw["tensors"]
    # how many bytes each piece takes: from where it starts to where the next one starts
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    data_bytes = max(0, st.st_size - data_start)
    for pos, i in enumerate(order):
        nxt = tensors[order[pos + 1]]["offset"] if pos + 1 < len(order) else data_bytes
        tensors[i]["bytes"] = max(0, nxt - tensors[i]["offset"])
    total_n = 0
    for t in tensors:
        n = 1
        for d in t["shape"]:
            n *= d
        t["numbers"] = n if t["shape"] else 0
        t["part"] = _part(t["name"])
        total_n += t["numbers"]
        del t["offset"]

    def table(field: str) -> list[dict]:
        agg: dict[str, dict] = {}
        for t in tensors:
            a = agg.setdefault(t[field], {"pieces": 0, "numbers": 0, "bytes": 0})
            a["pieces"] += 1
            a["numbers"] += t["numbers"]
            a["bytes"] += t["bytes"]
        rows = [{"name": k, **v, "share": (v["bytes"] / data_bytes if data_bytes else 0),
                 "bits": (v["bytes"] * 8 / v["numbers"] if v["numbers"] else 0)} for k, v in agg.items()]
        return sorted(rows, key=lambda r: -r["bytes"])
    storage, parts = table("type"), table("part")
    for r in storage:
        r["means"] = _TYPE_WORDS.get(r["name"], "packed" if r["bits"] and r["bits"] < 12 else "")
    words = {part: text for _, part, text in _PARTS}
    for r in parts:
        r["means"] = words.get(r["name"], "everything else: small pieces that fit the rest together")
    layers = set()
    for t in tensors:
        if t["name"].startswith("blk."):
            layers.add(t["name"].split(".")[1])

    def find(tail: str):
        return next((v for k, v in raw["meta"] if k.endswith(tail) and not isinstance(v, dict)), None)
    tpl = md.get("tokenizer.chat_template")
    tpl = tpl if isinstance(tpl, str) else ""
    vocab = md.get("tokenizer.ggml.tokens")
    vocab_n = vocab["length"] if isinstance(vocab, dict) else None
    bits = data_bytes * 8 / total_n if total_n else 0
    plain = []
    if total_n:
        plain.append(f"It is made of {_big(total_n)} numbers, kept in {len(tensors):,} pieces.")
    if layers:
        plain.append(f"A token passes through {len(layers)} layers, one after the other, before the next word is chosen.")
    if bits:
        top = storage[0]
        plain.append(f"Each number takes about {bits:.1f} bits on average (a full-precision one takes 32), so the "
                     f"file is about {32 / bits:.0f} times smaller than the model as it was trained. "
                     f"Most of it ({top['share'] * 100:.0f}%) is stored as {top['name']}.")
    ctx = find(".context_length")
    if ctx:
        plain.append(f"It was trained to read up to {int(ctx):,} tokens at once.")
    if vocab_n:
        plain.append(f"It knows {vocab_n:,} word-pieces.")
    width, heads = find(".embedding_length"), find(".attention.head_count")
    if width:
        plain.append(f"Inside, every token is described by {int(width):,} numbers"
                     + (f", and each layer can look back at {int(heads)} places at once." if heads else "."))
    if tpl:
        has = [w for w, marks in (("tools", ("tool_call", "tools")), ("thinking", ("<think", "reasoning", "enable_thinking")),
                                  ("pictures", ("image", "vision")), ("sound", ("audio",)))
               if any(m in tpl for m in marks)]
        plain.append(f"It carries its own conversation format ({len(tpl):,} characters)"
                     + (", which has a place for " + ", ".join(has) + "." if has else "."))
    else:
        plain.append("It carries no conversation format of its own; the server has to supply one.")
    metadata = []
    for k, v in raw["meta"]:
        row = {"key": k, "means": _means(k)}
        if isinstance(v, dict):
            row.update({"list": True, "length": v["length"],
                        "first": [x if not isinstance(x, str) else x[:80] for x in v["first"]]})
        elif isinstance(v, str):
            row.update({"value": v[:_KEEP_STR], "length": len(v)})
        else:
            row["value"] = v
        metadata.append(row)
    out = {
        "file": {"path": str(p), "bytes": st.st_size, "modified": st.st_mtime, "header_bytes": data_start,
                 "gguf_version": raw["version"]},
        "plain": plain,
        "figures": {"numbers": total_n, "pieces": len(tensors), "layers": len(layers), "bits_per_number": bits,
                    "context": int(ctx) if ctx else None, "vocabulary": vocab_n,
                    "width": int(width) if width else None, "heads": int(heads) if heads else None},
        "storage": storage, "parts": parts, "metadata": metadata,
        "pieces": [{"name": t["name"], "shape": t["shape"], "type": t["type"], "numbers": t["numbers"],
                    "bytes": t["bytes"], "part": t["part"]} for t in tensors],
    }
    _CACHE[key] = out
    return out
