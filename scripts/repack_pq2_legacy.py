#!/usr/bin/env python3
"""Repack a LEGACY Prism Q2_0 GGUF (group 128, stamped as ggml type 42) into the
standard llama.cpp Q2_0 layout (group 64, type 42) — losslessly.

Why this exists (measured 2026-09-18):
  Older PrismML llama.cpp builds wrote their group-128 2-bit format under type id
  42, the same id upstream uses for group-64 Q2_0. Prism later renamed theirs to
  PQ2_0 (142); their own current loader now REFUSES these legacy files. Stock
  llama.cpp reads 42 as group 64, over-counts every tensor by ~6% and fails with
  "gguf_init_from_reader: failed to read tensor data".

Why it is lossless:
  Prism's source calls PQ2_0 the "same 2-bit codec as Q2_0" and the legacy layout
  "byte-identical to PQ2_0". A group-128 block is {fp16 d, 32 bytes of 2-bit
  codes}; weight j sits in byte j/4 (llama.cpp dequantize_row_q2_0). So weights
  0..63 are bytes 0..15 and 64..127 are bytes 16..31 — splitting the block into
  two group-64 blocks that both keep the same scale reproduces every weight
  exactly. Nothing is requantised.

Safety: the source is never modified. The layout is PROVEN before a byte is
written (every recorded tensor offset must match group-128 arithmetic, and the
data section must end exactly at end of file), output goes to a .part file that
is renamed only after it re-parses cleanly, and a dequantisation spot-check
compares source and output weights numerically.

HOUSE LAW: no regex.
Usage: repack_pq2_legacy.py SRC.gguf DST.gguf
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np

T_F32, T_Q2_0 = 0, 42
LLAMA_FTYPE_MOSTLY_Q2_0 = 41            # include/llama.h in our vendored build
G128_BLOCK, G128_BYTES = 128, 34        # legacy Prism: fp16 d + 32 B codes
G64_BLOCK, G64_BYTES = 64, 18           # upstream:     fp16 d + 16 B codes
_FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _pad(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def parse(path: str) -> dict:
    """Header walk that records WHERE every offset field lives, so the header can
    be copied verbatim and patched in place (offsets are fixed-width u64)."""
    out = {"tensors": [], "alignment": 32, "file_type_pos": None, "file_type_vt": None}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        ver, = struct.unpack("<I", f.read(4))
        if ver < 2:
            raise ValueError(f"GGUF v{ver} is too old")
        nt, = struct.unpack("<Q", f.read(8))
        nkv, = struct.unpack("<Q", f.read(8))

        def rd_str() -> str:
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def skip(t: int) -> None:
            if t in _FIX:
                f.seek(_FIX[t], 1)
            elif t == 8:
                rd_str()
            elif t == 9:
                et, = struct.unpack("<I", f.read(4))
                n, = struct.unpack("<Q", f.read(8))
                if et in _FIX:
                    f.seek(_FIX[et] * n, 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                raise ValueError(f"unknown GGUF value type {t}")

        for _ in range(nkv):
            key = rd_str()
            vt, = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and vt in (4, 5):
                out["alignment"], = struct.unpack("<I", f.read(4))
            elif key == "general.file_type" and vt in (4, 5):
                out["file_type_pos"], out["file_type_vt"] = f.tell(), vt
                out["file_type"], = struct.unpack("<I", f.read(4))
            else:
                skip(vt)

        for _ in range(nt):
            name = rd_str()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            typ, = struct.unpack("<I", f.read(4))
            off_pos = f.tell()
            off, = struct.unpack("<Q", f.read(8))
            n = 1
            for d in dims:
                n *= d
            out["tensors"].append({"name": name, "dims": dims, "type": typ,
                                   "offset": off, "off_pos": off_pos, "n": n})
        out["data_start"] = _pad(f.tell(), out["alignment"])
    out["file_size"] = os.path.getsize(path)
    return out


def nbytes(t: dict, g128: bool) -> int:
    if t["type"] == T_F32:
        return t["n"] * 4
    if t["type"] == T_Q2_0:
        blk, per = (G128_BLOCK, G128_BYTES) if g128 else (G64_BLOCK, G64_BYTES)
        if t["dims"][0] % blk:
            raise ValueError(f"{t['name']}: row of {t['dims'][0]} not divisible by {blk}")
        return t["n"] // blk * per
    raise ValueError(f"{t['name']}: unsupported tensor type {t['type']} (only F32 and Q2_0)")


def prove_legacy(h: dict) -> None:
    """Refuse to write unless the file is EXACTLY the legacy group-128 layout."""
    a, cur = h["alignment"], 0
    for t in sorted(h["tensors"], key=lambda t: t["offset"]):
        if t["offset"] != cur:
            raise ValueError(f"{t['name']}: offset {t['offset']} != {cur} expected for "
                             "group-128 — this is not a legacy Prism Q2_0 file")
        cur = _pad(cur + nbytes(t, g128=True), a)
    end = h["data_start"] + cur
    # the last tensor may or may not be padded out to the alignment
    last = max(h["tensors"], key=lambda t: t["offset"])
    unpadded_end = h["data_start"] + last["offset"] + nbytes(last, g128=True)
    if h["file_size"] not in (end, unpadded_end):
        raise ValueError(f"data ends at {end} but the file is {h['file_size']} bytes")


def split_blocks(buf: bytes) -> bytes:
    """34-byte g128 blocks -> pairs of 18-byte g64 blocks sharing the scale."""
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, G128_BYTES)
    out = np.empty((b.shape[0], 2 * G64_BYTES), dtype=np.uint8)
    out[:, 0:2] = b[:, 0:2]          # d
    out[:, 2:18] = b[:, 2:18]        # codes for weights 0..63
    out[:, 18:20] = b[:, 0:2]        # same d
    out[:, 20:36] = b[:, 18:34]      # codes for weights 64..127
    return out.tobytes()


def dequant(buf: bytes, per: int, blk: int) -> np.ndarray:
    """llama.cpp's own Q2_0 formula: weight j = ((byte[j/4] >> 2*(j%4)) & 3) - 1) * d."""
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, per)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)          # (nb, 1)
    qs = b[:, 2:]
    codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=-1)  # (nb, blk/4, 4)
    codes = codes.reshape(b.shape[0], blk).astype(np.float32) - 1.0
    return (codes * d).reshape(-1)


def main(src: str, dst: str) -> None:
    h = parse(src)
    kinds = {}
    for t in h["tensors"]:
        kinds[t["type"]] = kinds.get(t["type"], 0) + 1
    print(f"source: {len(h['tensors'])} tensors {kinds}, alignment {h['alignment']}, "
          f"file_type {h.get('file_type')}")
    prove_legacy(h)
    print("layout PROVEN: every offset matches group-128; data ends at end of file")

    a = h["alignment"]
    order = sorted(h["tensors"], key=lambda t: t["offset"])
    cur, new_off = 0, {}
    for t in order:
        new_off[t["name"]] = cur
        cur = _pad(cur + nbytes(t, g128=False), a)
    total = h["data_start"] + cur

    with open(src, "rb") as f:
        header = bytearray(f.read(h["data_start"]))
    for t in h["tensors"]:
        struct.pack_into("<Q", header, t["off_pos"], new_off[t["name"]])
    if h["file_type_pos"] is not None:
        struct.pack_into("<I", header, h["file_type_pos"], LLAMA_FTYPE_MOSTLY_Q2_0)

    part = dst + ".part"
    CH = G128_BYTES * 131072                    # ~4.5 MB of source blocks per step
    done = 0
    with open(src, "rb") as fi, open(part, "wb") as fo:
        fo.write(header)
        for t in order:
            fi.seek(h["data_start"] + t["offset"])
            left = nbytes(t, g128=True)
            wrote = 0
            while left:
                take = min(left, CH)
                chunk = fi.read(take)
                if len(chunk) != take:
                    raise IOError(f"{t['name']}: short read")
                data = split_blocks(chunk) if t["type"] == T_Q2_0 else chunk
                fo.write(data)
                wrote += len(data)
                left -= take
            pad = _pad(wrote, a) - wrote
            if pad and t is not order[-1]:
                fo.write(b"\0" * pad)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(order)} tensors", flush=True)
        fo.flush()
        os.fsync(fo.fileno())

    # re-parse the OUTPUT and check it against group-64 arithmetic
    o = parse(part)
    cur = 0
    for t in sorted(o["tensors"], key=lambda t: t["offset"]):
        if t["offset"] != cur:
            raise ValueError(f"output {t['name']}: offset {t['offset']} != {cur}")
        cur = _pad(cur + nbytes(t, g128=False), a)
    print(f"output re-parsed cleanly: {o['file_size']:,} bytes (expected ~{total:,})")

    # numeric spot-check on real weights: dequantise source (g128) and output (g64)
    q2 = [t for t in h["tensors"] if t["type"] == T_Q2_0]
    picks = [q2[0], q2[len(q2) // 2], q2[-1]]
    with open(src, "rb") as fs, open(part, "rb") as fd:
        for t in picks:
            rows = 4
            ne0 = t["dims"][0]
            fs.seek(h["data_start"] + t["offset"])
            s = dequant(fs.read(rows * ne0 // G128_BLOCK * G128_BYTES), G128_BYTES, G128_BLOCK)
            fd.seek(o["data_start"] + new_off[t["name"]])
            d = dequant(fd.read(rows * ne0 // G64_BLOCK * G64_BYTES), G64_BYTES, G64_BLOCK)
            if not np.array_equal(s, d):
                raise ValueError(f"{t['name']}: dequantised weights DIFFER after repack")
            print(f"  weights identical: {t['name']} ({s.size:,} values checked)")

    os.replace(part, dst)
    print(f"done -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
