"""One small way to use a SQLite file from many requests at once (his order 2026-12-21, of the memory:
«i want it to be one that can handle several models being there»).

Every call opens its own connection, so no connection is shared between threads. Write-ahead logging lets
readers go on while one writer writes; a writer that finds the file busy WAITS (up to 20 s) and is then
tried again, so «database is locked» never ends a piece of work on the first knock. Deleted content is
overwritten on disk (secure_delete), which matters once a record has been sealed.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

_TRIES = 6


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(path), timeout=20, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=20000")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA secure_delete=ON")
    return c


def _busy(ex: sqlite3.OperationalError) -> bool:
    s = str(ex).lower()
    return "locked" in s or "busy" in s


def write(path: Path, fn):
    """Run fn(connection) inside one write transaction; a busy file is waited for and tried again."""
    last = None
    for attempt in range(_TRIES):
        c = connect(path)
        try:
            c.execute("BEGIN IMMEDIATE")
            out = fn(c)
            c.execute("COMMIT")
            return out
        except sqlite3.OperationalError as ex:
            try:
                c.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if not _busy(ex):
                raise
            last = ex
            time.sleep(0.25 * (attempt + 1))
        except BaseException:
            try:
                c.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            c.close()
    raise last


def read(path: Path, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    last = None
    for attempt in range(_TRIES):
        c = connect(path)
        try:
            return c.execute(sql, args).fetchall()
        except sqlite3.OperationalError as ex:
            if not _busy(ex):
                raise
            last = ex
            time.sleep(0.25 * (attempt + 1))
        finally:
            c.close()
    raise last


def scrub(path: Path) -> None:
    """After sealing: fold the write-ahead log back in and rewrite the file, so no plain copy of what was
    just sealed is left in freed pages."""
    c = connect(path)
    try:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.execute("VACUUM")
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        c.close()
