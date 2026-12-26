"""KAIMERA TIDY — keep the shared pool's live cells in the lowest cells (his «defrag»).

His words (the board, 2026-12-25): «Can we operationally defrag the context when things are
moved around? like some notes may be bigger than others. Sometimes a larger note replaced by
a smaller one will leave a weird gap of unused space that could be problematic if another
note needs to be loaded or vice versa. Can we live defrage the context to rearrange
acordingly to keep the model's context always fast and arranged?»

WHY: every pass looks across the pool up to the HIGHEST cell in use, not the count of cells
in use (engine: src/llama-kv-cache.cpp get_n_kv = used_max_p1). Measured on the card
2026-12-25: 1,539 live tokens write at 52.9 tok/s with nothing above them and at 48.4 with a
hole of 12,000 cells below them; the tree drops from 66-70 to 44.

WHAT THIS FILE DOES, with moves the engine already makes (no engine change):
  report  — where each slot's cells sit, the highest cell in use, the live cells, the dead
            span (cells below the highest that hold nothing). Nothing read this before.
  move    — one conversation down into the lowest free cells: the reader saves its bytes to
            RAM, the slot is erased on both children, the reader restores the bytes with its
            own allocator, the talker adopts the reader's placement.
  tidy    — report; move each conversation that has free cells below it, lowest first;
            report again.

MECCA: A = the pool has dead span. B = the highest cell in use is back down to the live
cells. C = this file reads the highest cell again after every move and says `owed` when it
did not come down. It never reports B without having read it.

THIS FILE HOLDS NO LOCK AND REMEMBERS NOTHING. The caller holds the engine's decode lock for
the whole call (the pool is one, and both children write it). It moves cells only: the
tokens a slot holds do not change, so the engine's own record of each slot stays true. It
never touches a parked file that is not its own (`kaimera_tidy*.bin`).

It does not decide WHEN to tidy: `min_dead` (how many dead cells start a tidy) has no value
here and must be given by the caller.
"""
from __future__ import annotations

import os
import struct
import time
from pathlib import Path

import httpx

HOLD_FILE = "/dev/shm/rozi_gpu_hold"     # her voice's hold words: ask, free (two 64-bit numbers)
_SEQ_MAGIC = 0x67677371                  # 'ggsq': a saved slot
_CELLS_ONLY = 0x4B4D5243                 # 'KMRC': the save names the cell ranges, no bytes follow
_seq = 0


class TidyError(RuntimeError):
    """A step failed in a way the caller must hear about."""


def _name(kind: str) -> str:
    global _seq
    _seq += 1
    return f"kaimera_tidy_{kind}_{os.getpid()}_{_seq}.bin"


def _drop(slot_dir: Path, fname: str) -> None:
    try:
        os.unlink(Path(slot_dir) / fname)
    except OSError:
        pass


def hold_free() -> bool:
    """True when her voice is not asking for the card (ask == free). A missing file = no hold."""
    try:
        with open(HOLD_FILE, "rb") as f:
            raw = f.read(16)
    except OSError:
        return True
    if len(raw) < 16:
        return True
    ask, free = struct.unpack("<QQ", raw)
    return ask == free


def read_layout(path: str | os.PathLike) -> dict:
    """The cell ranges a saved slot names. The file is a save WITHOUT bytes from a child of
    the shared pool: header, tokens, stream count, cell count, 'KMRC', ranges (first, end)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12:
            raise TidyError(f"{path}: not a saved slot (too short)")
        magic, _version, n_tok = struct.unpack("<III", head)
        if magic != _SEQ_MAGIC:
            raise TidyError(f"{path}: not a saved slot (magic {magic:#x})")
        f.seek(4 * n_tok, os.SEEK_CUR)
        raw = f.read(8)
        if len(raw) < 8:
            raise TidyError(f"{path}: no cell record after the tokens")
        n_stream, cells = struct.unpack("<II", raw)
        if n_stream != 1:
            raise TidyError(f"{path}: {n_stream} streams; this reads the one shared pool only")
        if cells == 0:
            return {"tokens": n_tok, "cells": 0, "ranges": [], "lowest": None, "highest": None}
        raw = f.read(8)
        if len(raw) < 8:
            raise TidyError(f"{path}: cell ranges missing")
        tag, n_ranges = struct.unpack("<II", raw)
        if tag != _CELLS_ONLY:
            raise TidyError(f"{path}: the save does not name its cells (tag {tag:#x})")
        raw = f.read(8 * n_ranges)
        if len(raw) < 8 * n_ranges:
            raise TidyError(f"{path}: cell ranges cut short")
    flat = struct.unpack(f"<{2 * n_ranges}I", raw)
    ranges = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
    if sum(b - a for a, b in ranges) != cells:
        raise TidyError(f"{path}: ranges hold {sum(b - a for a, b in ranges)} cells, the save says {cells}")
    return {"tokens": n_tok, "cells": cells, "ranges": ranges,
            "lowest": min(a for a, _ in ranges), "highest": max(b for _, b in ranges) - 1}


async def _act(client: httpx.AsyncClient, port: int, sid: int, action: str,
               fname: str | None = None, bytes_: bool = False) -> None:
    body = {"filename": fname} if fname else None
    if body is not None and bytes_:
        body["bytes"] = True
    r = await client.post(f"http://127.0.0.1:{port}/slots/{sid}?action={action}", json=body)
    r.raise_for_status()


async def _slots(client: httpx.AsyncClient, port: int) -> list[dict]:
    r = await client.get(f"http://127.0.0.1:{port}/slots")
    r.raise_for_status()
    return r.json()


async def slot_layout(client: httpx.AsyncClient, talker_port: int, sid: int, slot_dir: Path) -> dict:
    """Where slot `sid` sits in the pool, read from the talker (the child whose passes pay)."""
    fname = _name("look")
    try:
        await _act(client, talker_port, sid, "save", fname)
        return read_layout(Path(slot_dir) / fname)
    finally:
        _drop(slot_dir, fname)


async def report(client: httpx.AsyncClient, talker_port: int, slot_dir: Path) -> dict:
    """The pool as it stands: per slot its tokens, cells and ranges; then the highest cell in
    use, the live cells and the dead span below the highest cell."""
    slots = []
    for s in await _slots(client, talker_port):
        sid = int(s["id"])
        row = {"slot": sid, "busy": bool(s.get("is_processing")), "tokens": 0, "cells": 0,
               "ranges": [], "lowest": None, "highest": None}
        if not row["busy"] and int(s.get("n_prompt_tokens") or 0) > 0:
            row.update(await slot_layout(client, talker_port, sid, slot_dir))
        slots.append(row)
    live = sum(r["cells"] for r in slots)
    tops = [r["highest"] for r in slots if r["highest"] is not None]
    span = (max(tops) + 1) if tops else 0
    return {"slots": slots, "live_cells": live, "highest_cell": (max(tops) if tops else None),
            "span": span, "dead": span - live, "busy": any(r["busy"] for r in slots)}


def _free_below(rep: dict, sid: int) -> int:
    """Free cells below the top of slot `sid`: what a move down could win."""
    me = next(r for r in rep["slots"] if r["slot"] == sid)
    if me["highest"] is None:
        return 0
    taken = 0
    for r in rep["slots"]:
        for a, b in r["ranges"]:
            taken += max(0, min(b, me["highest"] + 1) - a)
    return (me["highest"] + 1) - taken


async def move(client: httpx.AsyncClient, reader_port: int, talker_port: int, slot_dir: Path,
               sid: int) -> dict:
    """Move slot `sid` down. The bytes stay in RAM until the new placement has been read back.
    On a failed step the slot is erased on both children (one re-read later, never an answer
    from someone else's cells) and the error is raised."""
    before = await slot_layout(client, talker_port, sid, slot_dir)
    out = {"slot": sid, "tokens": before["tokens"], "cells": before["cells"],
           "highest_before": before["highest"], "ranges_before": before["ranges"]}
    if before["cells"] == 0:
        return {**out, "moved": False, "why": "the slot holds nothing"}
    carry, mirror = _name("carry"), _name("mirror")
    t0 = time.monotonic()
    try:
        await _act(client, reader_port, sid, "save", carry, bytes_=True)      # bytes to RAM
        out["bytes"] = os.path.getsize(Path(slot_dir) / carry)
        for port in (talker_port, reader_port):                              # both agree: empty
            await _act(client, port, sid, "erase")
        # The READER writes the bytes back: the pool is its memory. The talker only imports it and
        # drops every write into it without an error (ggml-vulkan.cpp set_tensor, kaimera_imported),
        # so a restore on the talker moved the bookkeeping and left the old values in the cells
        # (card, 2026-12-25: a moved count-down dropped numbers; reader-side, the bytes are identical).
        await _act(client, reader_port, sid, "restore", carry, bytes_=True)   # its own allocator
        await _act(client, reader_port, sid, "save", mirror)                  # metadata only
        await _act(client, talker_port, sid, "restore", mirror)               # the talker adopts it
        after = read_layout(Path(slot_dir) / mirror)
    except (httpx.HTTPError, OSError, TidyError) as e:
        for port in (talker_port, reader_port):
            try:
                await _act(client, port, sid, "erase")
            except httpx.HTTPError:
                pass
        raise TidyError(f"move of slot {sid} failed ({type(e).__name__}: {e}); "
                        "the slot was erased on both children") from e
    finally:
        _drop(slot_dir, carry)
        _drop(slot_dir, mirror)
    out.update(moved=True, seconds=round(time.monotonic() - t0, 3),
               highest_after=after["highest"], ranges_after=after["ranges"],
               tokens_after=after["tokens"], cells_after=after["cells"])
    if after["cells"] != before["cells"] or after["tokens"] != before["tokens"]:
        raise TidyError(f"slot {sid} came back with {after['cells']} cells / {after['tokens']} tokens, "
                        f"it left with {before['cells']} / {before['tokens']}")
    return out


async def tidy(client: httpx.AsyncClient, reader_port: int, talker_port: int, slot_dir: Path,
               min_dead: int) -> dict:
    """One tidy pass. The caller holds the decode lock. `min_dead` = how many dead cells start
    a tidy (the caller's number; none is chosen here).
    Returns before / moves / after and `owed`: True when dead span is still there."""
    if not hold_free():
        return {"ran": False, "why": "her voice holds the card", "owed": None}
    before = await report(client, talker_port, slot_dir)
    out = {"ran": False, "before": before, "moves": [], "after": before, "owed": before["dead"] > 0}
    if before["busy"]:
        return {**out, "why": "a slot is working", "owed": None}
    if before["dead"] < max(1, int(min_dead)):
        return {**out, "why": f"dead span {before['dead']} is under {int(min_dead)}", "owed": False}
    t0 = time.monotonic()
    rep = before
    order = sorted((r for r in before["slots"] if r["lowest"] is not None), key=lambda r: r["lowest"])
    for row in order:
        if _free_below(rep, row["slot"]) <= 0:
            continue
        if not hold_free():
            out["why"] = "her voice took the card part way; the rest is owed"
            break
        out["moves"].append(await move(client, reader_port, talker_port, slot_dir, row["slot"]))
        rep = await report(client, talker_port, slot_dir)
    out.update(ran=bool(out["moves"]), after=rep, seconds=round(time.monotonic() - t0, 3),
               owed=rep["dead"] > 0)
    return out


async def _main(argv: list[str]) -> int:
    """`python -m adonisllm.engines.kaimera_tidy report` — print the pool as it stands.
    Read-only: it writes and removes its own small look files, and moves nothing."""
    import json
    from .llamacpp_sycl import _fast_dir
    if argv[1:] != ["report"]:
        print("usage: python -m adonisllm.engines.kaimera_tidy report")
        return 2
    async with httpx.AsyncClient(timeout=60) as client:
        rep = await report(client, 11513, _fast_dir("kaimera_slots"))
    rep["her_voice_holds_the_card"] = not hold_free()
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    import asyncio
    import sys
    raise SystemExit(asyncio.run(_main(sys.argv)))
