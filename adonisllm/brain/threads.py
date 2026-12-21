"""CHAT THREADS (his order 2026-12-21: «in chat i want chat threads that can be encrypted and password
protected»).

Until now a conversation in the console lived only in the open page and was gone on a reload. A THREAD is a
conversation kept on the server, in chats/threads.sqlite3, so it is there from any device.

A thread with a password: its title, its messages and the model's name are sealed together (brain/vault.py).
The key is held in memory from unlock until lock or until the server stops. While it is locked the list
shows only that a locked thread is there and when it was last used; it cannot be read or written.
Deleting a thread marks it gone and keeps it (nothing is destroyed).
"""
from __future__ import annotations

import json
import secrets
import time
from pathlib import Path

from ..config import ROOT
from . import sqlbox, vault

_READY: set[str] = set()
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS threads (id TEXT PRIMARY KEY, created REAL NOT NULL, updated REAL NOT NULL,"
    " title TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', count INTEGER NOT NULL DEFAULT 0,"
    " body TEXT NOT NULL DEFAULT '[]', salt BLOB, chk BLOB, sealed BLOB, gone REAL)",
)


def _db() -> Path:
    p = ROOT / "chats" / "threads.sqlite3"
    if str(p) not in _READY:
        sqlbox.write(p, lambda c: [c.execute(s) for s in _SCHEMA])
        _READY.add(str(p))
    return p


def _row(tid: str):
    rows = sqlbox.read(_db(), "SELECT * FROM threads WHERE id=? AND gone IS NULL", (str(tid),))
    if not rows:
        raise KeyError(tid)
    return rows[0]


def _scope(tid: str) -> str:
    return "thread:" + str(tid)


def _open(r) -> dict:
    """title, model and messages of a row. A locked one raises vault.Locked."""
    if r["sealed"] is None:
        try:
            msgs = json.loads(r["body"] or "[]")
        except ValueError:
            msgs = []
        return {"title": r["title"], "model": r["model"], "messages": msgs}
    key = vault.held(_scope(r["id"]))
    if key is None:
        raise vault.Locked("this thread is locked")
    return json.loads(vault.unseal(key, r["sealed"], r["id"].encode("utf-8")))


def _brief(r) -> dict:
    protected = r["salt"] is not None
    locked = protected and vault.held(_scope(r["id"])) is None
    out = {"id": r["id"], "created": r["created"], "updated": r["updated"], "count": r["count"],
           "protected": protected, "locked": locked, "title": None, "model": None}
    if not locked:
        d = _open(r)
        out["title"], out["model"] = d["title"], d["model"]
    return out


def list_threads() -> list[dict]:
    return [_brief(r) for r in sqlbox.read(_db(), "SELECT * FROM threads WHERE gone IS NULL ORDER BY updated DESC")]


def create(title: str = "", model: str = "", messages: list | None = None) -> dict:
    tid, now, msgs = "t-" + secrets.token_hex(6), time.time(), list(messages or [])
    sqlbox.write(_db(), lambda c: c.execute(
        "INSERT INTO threads (id, created, updated, title, model, count, body) VALUES (?,?,?,?,?,?,?)",
        (tid, now, now, str(title or ""), str(model or ""), len(msgs), json.dumps(msgs, ensure_ascii=False))))
    return get(tid)


def get(tid: str) -> dict:
    r = _row(tid)
    return {**_brief(r), "messages": _open(r)["messages"]}


def save(tid: str, title: str | None = None, messages: list | None = None, model: str | None = None) -> dict:
    """Write a thread's title, messages or model; what is left out stays as it is. Locked = vault.Locked."""
    r = _row(tid)
    d = _open(r)
    if title is not None:
        d["title"] = str(title)
    if model is not None:
        d["model"] = str(model)
    if messages is not None:
        d["messages"] = list(messages)
    key = vault.held(_scope(tid)) if r["salt"] is not None else None
    if key is not None:
        args = ("", "", "[]", vault.seal(key, json.dumps(d, ensure_ascii=False).encode("utf-8"), r["id"].encode("utf-8")))
    else:
        args = (d["title"], d["model"], json.dumps(d["messages"], ensure_ascii=False), None)
    sqlbox.write(_db(), lambda c: c.execute(
        "UPDATE threads SET title=?, model=?, body=?, sealed=?, count=?, updated=? WHERE id=?",
        (*args, len(d["messages"]), time.time(), r["id"])))
    return _brief(_row(tid))


def remove(tid: str) -> bool:
    n = sqlbox.write(_db(), lambda c: c.execute(
        "UPDATE threads SET gone=? WHERE id=? AND gone IS NULL", (time.time(), str(tid))).rowcount)
    vault.retire(_scope(tid))
    return bool(n)


def protect(tid: str, password: str) -> dict:
    r = _row(tid)
    if r["salt"] is not None:
        raise ValueError("this thread already has a password")
    d, salt = _open(r), vault.new_salt()
    key = vault.key_from(password, salt)
    sqlbox.write(_db(), lambda c: c.execute(
        "UPDATE threads SET title='', model='', body='[]', sealed=?, salt=?, chk=? WHERE id=?",
        (vault.seal(key, json.dumps(d, ensure_ascii=False).encode("utf-8"), r["id"].encode("utf-8")),
         salt, vault.check_blob(key), r["id"])))
    sqlbox.scrub(_db())
    vault.hold(_scope(tid), key)
    return _brief(_row(tid))


def _key_for(r, password: str) -> bytes:
    key = vault.key_from(password, bytes(r["salt"]))
    if not vault.right_key(key, bytes(r["chk"])):
        raise vault.WrongPassword("that password does not open this thread")
    return key


def unlock(tid: str, password: str) -> dict:
    r = _row(tid)
    if r["salt"] is not None:
        vault.hold(_scope(tid), _key_for(r, password))
    return _brief(_row(tid))


def unlock_key(tid: str, key: bytes) -> dict:
    """Open with the key itself (it came out of the fingerprint keyhole, brain/devices.py)."""
    r = _row(tid)
    if r["salt"] is not None:
        if not vault.right_key(key, bytes(r["chk"])):
            raise vault.WrongPassword("that key does not open this thread")
        vault.hold(_scope(tid), key)
    return _brief(_row(tid))


def scope_of(tid: str) -> str:
    return _scope(_row(tid)["id"])


def is_locked(tid: str) -> bool:
    """Has a password and is not open. KeyError when there is no such thread."""
    r = _row(tid)
    return r["salt"] is not None and vault.held(_scope(tid)) is None


def lock(tid: str) -> dict:
    r = _row(tid)
    vault.drop(_scope(tid))
    return _brief(r)


def unprotect(tid: str, password: str) -> dict:
    r = _row(tid)
    if r["salt"] is None:
        return _brief(r)
    key = _key_for(r, password)
    d = json.loads(vault.unseal(key, r["sealed"], r["id"].encode("utf-8")))
    sqlbox.write(_db(), lambda c: c.execute(
        "UPDATE threads SET title=?, model=?, body=?, sealed=NULL, salt=NULL, chk=NULL WHERE id=?",
        (d["title"], d["model"], json.dumps(d["messages"], ensure_ascii=False), r["id"])))
    vault.retire(_scope(tid))
    return _brief(_row(tid))
