"""MEMORY STORES (operator design, 2026-09-12).

Operator, verbatim: "create assignable stores for adonisllm. so when a model id
is applied - its linked to its own memories no matter who wore them last."

A STORE is a named memory. It is ASSIGNED to a NAME (a nickname, or a bare model
id) exactly the way a project is: the name carries the role, the role carries
its memories, and whichever model file is loaded behind that name today
inherits them. Swap the model, keep the memories -- the costume remembers, not
the wearer.

What a store holds (his order 2026-12-21: «If memory is not a db, i want it to be one that can handle
several models being there. Also encrypted and password protected.»):
    stores/memory.sqlite3      ONE database for every bank: its settings, its memories, and the forgotten
                               ones (kept, marked, never destroyed). Many models and requests at once.
    stores/bindings.json       {name: store}
The plain files a bank used to be (stores/<store>/memories.jsonl, settings.json, .trash/) are read ONCE,
copied into the database, and left where they are, untouched. They are deleted only when he puts a
password on that bank, because a plain copy beside a sealed one protects nothing.

A bank with a password: every memory's text, name, model and tags are sealed (brain/vault.py). The key is
held in memory from unlock until lock or until the server stops. While it is LOCKED the bank is closed:
nothing is recalled from it and nothing is recorded into it, each exchange that could not be recorded is
counted, and the bank reports itself as locked so the console can say so. It never reads as fine.

Two kinds of memory:
    note      -- written on purpose ("remember this"), by the operator or a client.
    exchange  -- recorded automatically after a turn: what was said to the name
                 and what it answered, stamped with the model that answered.

At request time the server RECALLS: the newest entries plus the older ones that
share words with the latest user message, rendered as ONE system message placed
after the project's system prompt. Laws honored:
- No regex: word matching is str.translate + split.
- Honesty: the recall block names the store and the counts; the intake trace
  says how many memories went in; the recorded exchange names the model.
- Precedence, same as projects: explicit x_adonis_store > binding > none, and
  the sentinel "none" force-disables even a binding.
- Data preservation: forgetting moves the line to .trash; nothing is unlinked.
"""
from __future__ import annotations

import json
import logging
import secrets
import shutil
import threading
import time
from pathlib import Path

from ..config import ROOT
from . import sqlbox, vault

NONE_SENTINEL = "none"
DEFAULT_SETTINGS = {"recall": 12, "recall_chars": 4000, "record": True}
_ENTRY_CHARS = 600                 # what one side of a recorded exchange keeps
_LOCK = threading.Lock()
_READY: set[str] = set()           # database files already set up (and old files copied in) by this process
_MISSED: dict[str, int] = {}       # bank -> exchanges not recorded because it was locked
_SAID: dict[str, float] = {}       # bank -> when the log last said it is locked
_log = logging.getLogger("adonisllm")


# --- paths ------------------------------------------------------------------
def _root() -> Path:
    p = ROOT / "stores"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe(name: str) -> str:
    """Filesystem-safe component: strip separators, keep the human name."""
    clean = str(name or "").strip().replace("/", "-").replace("\\", "-").replace("..", "-")
    if not clean:
        raise ValueError("empty name")
    return clean


def _dir(store: str) -> Path:
    return _root() / _safe(store)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --- the database -----------------------------------------------------------
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS banks (name TEXT PRIMARY KEY, settings TEXT NOT NULL, created REAL NOT NULL,"
    " salt BLOB, chk BLOB)",
    "CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, bank TEXT NOT NULL, ts REAL NOT NULL,"
    " kind TEXT NOT NULL, text TEXT NOT NULL DEFAULT '', name TEXT NOT NULL DEFAULT '',"
    " model TEXT NOT NULL DEFAULT '', tags TEXT NOT NULL DEFAULT '[]', sealed BLOB, gone REAL)",
    "CREATE INDEX IF NOT EXISTS memories_bank ON memories (bank, gone)",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
)


_GONE_OK: set[str] = set()


def _add_gone(c) -> None:
    """A database made before a bank could be deleted has no place to say one is gone: add it once."""
    if "gone" not in [r["name"] for r in c.execute("PRAGMA table_info(banks)").fetchall()]:
        c.execute("ALTER TABLE banks ADD COLUMN gone REAL")


def _db() -> Path:
    """The database file, set up on first use: tables made, and every bank still in plain files copied in."""
    p = _root() / "memory.sqlite3"
    if str(p) in _READY and str(p) in _GONE_OK:
        return p
    with _LOCK:
        if str(p) not in _READY:
            sqlbox.write(p, lambda c: [c.execute(s) for s in _SCHEMA])
        if str(p) not in _GONE_OK:          # its own mark: a server that was already running has _READY set
            sqlbox.write(p, _add_gone)
            _GONE_OK.add(str(p))
        if str(p) not in _READY:
            _copy_in_files(p)
            _READY.add(str(p))
    return p


def _file_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue                    # a damaged line is skipped, never "repaired"
        if isinstance(e, dict) and e.get("id"):
            out.append(e)
    return out


def _copy_in_files(db: Path) -> None:
    """Each bank that still lives in plain files is copied into the database, once. The files stay."""
    for d in sorted(_root().iterdir()):
        if not d.is_dir():
            continue
        live, gone = _file_lines(d / "memories.jsonl"), _file_lines(d / ".trash" / "memories.jsonl")
        try:
            settings = _coerce(json.loads((d / "settings.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            settings = dict(DEFAULT_SETTINGS)

        def work(c, d=d, live=live, gone=gone, settings=settings):
            if c.execute("SELECT 1 FROM meta WHERE key=?", (f"copied:{d.name}",)).fetchone():
                return 0
            c.execute("INSERT OR IGNORE INTO banks (name, settings, created) VALUES (?,?,?)",
                      (d.name, json.dumps(settings), d.stat().st_mtime))
            n = 0
            for e, is_gone in [(e, False) for e in live] + [(e, True) for e in gone]:
                cur = c.execute(
                    "INSERT OR IGNORE INTO memories (id, bank, ts, kind, text, name, model, tags, gone)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (str(e["id"]), d.name, float(e.get("ts") or 0),
                     "exchange" if e.get("kind") == "exchange" else "note", str(e.get("text") or ""),
                     str(e.get("name") or ""), str(e.get("model") or ""),
                     json.dumps([str(t) for t in (e.get("tags") or [])]),
                     float(e.get("forgotten_at") or time.time()) if is_gone else None))
                n += cur.rowcount
            c.execute("INSERT INTO meta (key, value) VALUES (?,?)",
                      (f"copied:{d.name}", json.dumps({"at": time.time(), "live": len(live), "gone": len(gone)})))
            return n
        n = sqlbox.write(db, work)
        if n:
            _log.info("memory bank %r: %d memories copied from its plain files into the database "
                      "(the files are left where they are)", d.name, n)


def _bank(store: str):
    try:
        name = _safe(store)
    except ValueError:
        return None
    rows = sqlbox.read(_db(), "SELECT * FROM banks WHERE name=? AND gone IS NULL", (name,))
    return rows[0] if rows else None


def _scope(store: str) -> str:
    return "bank:" + _safe(store)


def is_protected(store: str) -> bool:
    b = _bank(store)
    return bool(b and b["salt"] is not None)


def is_locked(store: str) -> bool:
    return is_protected(store) and vault.held(_scope(store)) is None


def _say_locked(store: str, what: str) -> None:
    now = time.time()
    if now - _SAID.get(store, 0) > 60:
        _SAID[store] = now
        _log.warning("memory bank %r is LOCKED: %s. Unlock it in the console (Memory) to use it.", store, what)


def _pack(text: str, name: str, model: str, tags: list) -> bytes:
    return json.dumps({"text": text, "name": name, "model": model, "tags": tags}, ensure_ascii=False).encode("utf-8")


def _entry(row, key: bytes | None) -> dict:
    if row["sealed"] is not None:
        d = json.loads(vault.unseal(key, row["sealed"], row["id"].encode("utf-8")))
        text, name, model, tags = d.get("text", ""), d.get("name", ""), d.get("model", ""), d.get("tags") or []
    else:
        text, name, model = row["text"], row["name"], row["model"]
        try:
            tags = json.loads(row["tags"] or "[]")
        except ValueError:
            tags = []
    e = {"id": row["id"], "ts": row["ts"], "kind": row["kind"], "text": text, "name": name,
         "model": model, "tags": tags}
    if row["gone"] is not None:
        e["forgotten_at"] = row["gone"]
    return e


# --- stores -----------------------------------------------------------------
def store_exists(store: str) -> bool:
    return _bank(store) is not None


def _read(store: str) -> list[dict]:
    """Every live memory of a bank, oldest first. A locked bank raises vault.Locked."""
    if is_locked(store):
        raise vault.Locked(f"memory bank {store!r} is locked")
    key = vault.held(_scope(store))
    rows = sqlbox.read(_db(), "SELECT * FROM memories WHERE bank=? AND gone IS NULL ORDER BY rowid", (_safe(store),))
    return [_entry(r, key) for r in rows]


def _count(store: str) -> int:
    return sqlbox.read(_db(), "SELECT COUNT(*) AS n FROM memories WHERE bank=? AND gone IS NULL",
                       (_safe(store),))[0]["n"]


def _state(store: str) -> dict:
    protected = is_protected(store)
    return {"protected": protected, "locked": protected and vault.held(_scope(store)) is None,
            "missed": _MISSED.get(_safe(store), 0)}


def list_stores() -> list[dict]:
    bindings = get_bindings()
    out = []
    for b in sqlbox.read(_db(), "SELECT name FROM banks WHERE gone IS NULL ORDER BY name COLLATE NOCASE"):
        name = b["name"]
        out.append({
            "name": name,
            "count": _count(name),
            "bound_to": sorted(n for n, s in bindings.items() if s == name),
            "settings": get_settings(name),
            **_state(name),
        })
    return out


def create_store(name: str) -> dict:
    clean = _safe(name)
    sqlbox.write(_db(), lambda c: c.execute(
        "INSERT OR IGNORE INTO banks (name, settings, created) VALUES (?,?,?)",
        (clean, json.dumps(DEFAULT_SETTINGS), time.time())))
    return {"name": clean, "count": _count(clean), "bound_to": [], "settings": get_settings(clean),
            **_state(clean)}


def get_store(store: str, limit: int = 50) -> dict | None:
    if not store_exists(store):
        return None
    base = {"name": _safe(store), "settings": get_settings(store), "count": _count(store), **_state(store)}
    if base["locked"]:
        return {**base, "memories": [], "models": []}
    entries = _read(store)
    limit = max(1, int(limit))
    seen: dict[str, int] = {}
    for e in entries:                                   # who has written here: several models share a bank
        if e.get("model"):
            seen[e["model"]] = seen.get(e["model"], 0) + 1
    models = [{"model": m, "memories": n} for m, n in sorted(seen.items(), key=lambda kv: -kv[1])]
    return {**base, "memories": entries[-limit:], "models": models}


# --- settings ---------------------------------------------------------------
def _coerce(raw: dict) -> dict:
    s = dict(DEFAULT_SETTINGS)
    if isinstance(raw, dict):
        for k in ("recall", "recall_chars"):
            v = raw.get(k)
            if v is not None:
                try:
                    s[k] = max(0, int(v))
                except (TypeError, ValueError):
                    pass
        v = raw.get("record")
        if v is not None:
            s["record"] = str(v).strip().lower() in ("1", "true", "yes", "on") if isinstance(v, str) else bool(v)
    return s


def get_settings(store: str) -> dict:
    b = _bank(store)
    if b is None:
        return dict(DEFAULT_SETTINGS)
    try:
        return _coerce(json.loads(b["settings"]))
    except ValueError:
        return dict(DEFAULT_SETTINGS)   # a broken value must not change behaviour silently


def save_settings(store: str, patch: dict) -> dict:
    if not store_exists(store):
        raise FileNotFoundError(f"store {store!r} does not exist")
    cur = get_settings(store)
    cur.update({k: v for k, v in (patch or {}).items() if k in DEFAULT_SETTINGS and v is not None})
    s = _coerce(cur)
    sqlbox.write(_db(), lambda c: c.execute("UPDATE banks SET settings=? WHERE name=?",
                                            (json.dumps(s), _safe(store))))
    return s


# --- memories ---------------------------------------------------------------
def add_memory(store: str, text: str, kind: str = "note", name: str = "",
               model: str = "", tags: list[str] | None = None) -> dict:
    text = str(text or "").strip()
    if not text:
        raise ValueError("empty memory")
    if not store_exists(store):
        raise FileNotFoundError(f"store {store!r} does not exist")
    if is_locked(store):
        raise vault.Locked(f"memory bank {store!r} is locked: unlock it to write into it")
    entry = {"id": "m-" + secrets.token_hex(6), "ts": time.time(),
             "kind": "exchange" if kind == "exchange" else "note",
             "text": text, "name": str(name or ""), "model": str(model or ""),
             "tags": [str(t) for t in (tags or []) if str(t).strip()]}
    key = vault.held(_scope(store))
    if key is not None:
        row = (entry["id"], _safe(store), entry["ts"], entry["kind"], "", "", "", "[]",
               vault.seal(key, _pack(entry["text"], entry["name"], entry["model"], entry["tags"]),
                          entry["id"].encode("utf-8")))
    else:
        row = (entry["id"], _safe(store), entry["ts"], entry["kind"], entry["text"], entry["name"],
               entry["model"], json.dumps(entry["tags"]), None)
    sqlbox.write(_db(), lambda c: c.execute(
        "INSERT INTO memories (id, bank, ts, kind, text, name, model, tags, sealed) VALUES (?,?,?,?,?,?,?,?,?)", row))
    return entry


def forget(store: str, memory_id: str) -> bool:
    """Data-preservation law: the memory is marked forgotten and kept, it is never destroyed."""
    if not store_exists(store):
        return False
    n = sqlbox.write(_db(), lambda c: c.execute(
        "UPDATE memories SET gone=? WHERE bank=? AND id=? AND gone IS NULL",
        (time.time(), _safe(store), memory_id)).rowcount)
    return bool(n)


# --- a password on a bank ---------------------------------------------------
def protect(store: str, password: str) -> dict:
    """Put a password on a bank: every memory it holds (the forgotten ones too) is sealed, and the plain
    files the bank used to live in are deleted. The bank stays open until it is locked or the server stops."""
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    if b["salt"] is not None:
        raise ValueError("this bank already has a password")
    name, salt = b["name"], vault.new_salt()
    key = vault.key_from(password, salt)

    def work(c):
        for r in c.execute("SELECT * FROM memories WHERE bank=?", (name,)).fetchall():
            e = _entry(r, None)
            c.execute("UPDATE memories SET text='', name='', model='', tags='[]', sealed=? WHERE id=?",
                      (vault.seal(key, _pack(e["text"], e["name"], e["model"], e["tags"]), r["id"].encode("utf-8")),
                       r["id"]))
        c.execute("UPDATE banks SET salt=?, chk=? WHERE name=?", (salt, vault.check_blob(key), name))
    sqlbox.write(_db(), work)
    sqlbox.scrub(_db())
    vault.hold(_scope(name), key)
    old = _dir(name)
    removed = old.is_dir()
    if removed:
        shutil.rmtree(old)             # the plain copy: sealed in the database, so it must not stay beside it
    _log.info("memory bank %r now has a password; its plain files %s", name, "were deleted" if removed else "did not exist")
    return {"name": name, **_state(name), "plain_files_deleted": removed}


def unlock(store: str, password: str) -> dict:
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    if b["salt"] is None:
        return {"name": b["name"], **_state(b["name"])}
    key = vault.key_from(password, bytes(b["salt"]))
    if not vault.right_key(key, bytes(b["chk"])):
        raise vault.WrongPassword("that password does not open this bank")
    vault.hold(_scope(b["name"]), key)
    return {"name": b["name"], **_state(b["name"])}


def unlock_key(store: str, key: bytes) -> dict:
    """Open with the key itself (it came out of the fingerprint keyhole, brain/devices.py)."""
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    if b["salt"] is not None:
        if not vault.right_key(key, bytes(b["chk"])):
            raise vault.WrongPassword("that key does not open this bank")
        vault.hold(_scope(b["name"]), key)
    return {"name": b["name"], **_state(b["name"])}


def scope_of(store: str) -> str:
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    return _scope(b["name"])


def delete_store(store: str) -> dict:
    """Delete a whole bank («master can delete anything», 2026-12-21; until then a bank could not be
    deleted at all). Nothing is destroyed: the bank and its memories are kept under a name that says when
    it was deleted, sealed if they were sealed, and the name is free to use again. Refused while a NAME is
    still bound to it, so no model is left writing into a bank that is gone."""
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    name = b["name"]
    bound = sorted(n for n, s in get_bindings().items() if s == name)
    if bound:
        raise ValueError(f"{name} is the memory of {', '.join(bound)}: give that name another memory bank first")
    kept = f"{name} (deleted {time.strftime('%Y%m%d-%H%M%S')})"

    def work(c):
        n = 0
        new = kept
        while c.execute("SELECT 1 FROM banks WHERE name=?", (new,)).fetchone():
            n += 1
            new = f"{kept[:-1]}.{n})"
        c.execute("UPDATE banks SET name=?, gone=? WHERE name=?", (new, time.time(), name))
        c.execute("UPDATE memories SET bank=? WHERE bank=?", (new, name))
        return new
    new = sqlbox.write(_db(), work)
    vault.retire(_scope(name))
    _MISSED.pop(_safe(name), None)
    _log.info("memory bank %r was deleted; it is kept as %r", name, new)
    return {"deleted": name, "kept_as": new}


def lock(store: str) -> dict:
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    vault.drop(_scope(b["name"]))
    return {"name": b["name"], **_state(b["name"])}


def unprotect(store: str, password: str) -> dict:
    """Take the password off: every memory is opened and written back plain."""
    b = _bank(store)
    if b is None:
        raise FileNotFoundError(f"store {store!r} does not exist")
    if b["salt"] is None:
        return {"name": b["name"], **_state(b["name"])}
    name = b["name"]
    key = vault.key_from(password, bytes(b["salt"]))
    if not vault.right_key(key, bytes(b["chk"])):
        raise vault.WrongPassword("that password does not open this bank")

    def work(c):
        for r in c.execute("SELECT * FROM memories WHERE bank=?", (name,)).fetchall():
            e = _entry(r, key)
            c.execute("UPDATE memories SET text=?, name=?, model=?, tags=?, sealed=NULL WHERE id=?",
                      (e["text"], e["name"], e["model"], json.dumps(e["tags"]), r["id"]))
        c.execute("UPDATE banks SET salt=NULL, chk=NULL WHERE name=?", (name,))
    sqlbox.write(_db(), work)
    vault.retire(_scope(name))
    return {"name": name, **_state(name)}


def _clip(s: str) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= _ENTRY_CHARS else s[:_ENTRY_CHARS] + "…"


def record_exchange(store: str, name: str, model: str,
                    user_text: str, assistant_text: str) -> dict | None:
    """One turn becomes one memory: what they said, what this name answered,
    and which model was wearing the name at the time."""
    if not get_settings(store)["record"]:
        return None
    u, a = _clip(user_text), _clip(assistant_text)
    if not u and not a:
        return None
    if is_locked(store):
        # A locked bank is closed. The exchange cannot be written sealed without the key and is not
        # written plain; it is COUNTED and said, so the bank never reads as if it had recorded it.
        _MISSED[_safe(store)] = _MISSED.get(_safe(store), 0) + 1
        _say_locked(store, f"this exchange was not recorded ({_MISSED[_safe(store)]} not recorded so far)")
        return None
    return add_memory(store, f"they said: {u}\nyou answered: {a}",
                      kind="exchange", name=name, model=model)


# --- recall -----------------------------------------------------------------
_PUNCT = str.maketrans({c: " " for c in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~“”‘’…"})


_STOP = {"the", "and", "that", "this", "with", "what", "have", "your", "you", "they",
         "said", "answered", "about", "from", "there", "here", "just", "like", "them"}


def _words(s: str) -> set[str]:
    """The words worth matching on: 4+ letters, minus the glue every sentence has
    (otherwise 'the' makes every memory a match)."""
    return {w for w in str(s or "").lower().translate(_PUNCT).split()
            if len(w) >= 4 and w not in _STOP}


def _short_model(model: str) -> str:
    m = str(model or "")
    return m.split("/")[-1] if "/" in m else m


def _render(e: dict) -> str:
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(e.get("ts") or 0)))
    text = " / ".join(str(e.get("text") or "").splitlines())
    if e.get("kind") == "exchange":
        who = _short_model(e.get("model") or "")
        return f"- [{stamp}]{f' (answered as {who})' if who else ''} {text}"
    return f"- [{stamp}] note: {text}"


def recall(store: str, query: str, settings: dict | None = None) -> tuple[str, int]:
    """The memories this turn gets: the newest `recall` entries, plus up to
    `recall` older ones that share words with the latest user message, in
    time order, trimmed oldest-first to `recall_chars`. Returns (block, n)."""
    if is_locked(store):
        _say_locked(store, "nothing was recalled from it for this message")
        return "", 0
    entries = _read(store)
    if not entries:
        return "", 0
    st = settings or get_settings(store)
    n = int(st.get("recall", 0))
    cap = max(200, int(st.get("recall_chars", 0) or 0))
    if n <= 0:
        return "", 0
    newest = entries[-n:]
    older = entries[:-n] if len(entries) > n else []
    chosen = {e["id"]: e for e in newest}
    q = _words(query)
    if q and older:
        scored = []
        for e in older:
            overlap = len(q & _words(e.get("text", "")))
            if overlap:
                scored.append((overlap, float(e.get("ts") or 0), e))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        for _, _, e in scored[:n]:
            chosen[e["id"]] = e
    picked = sorted(chosen.values(), key=lambda e: float(e.get("ts") or 0))
    lines = [_render(e) for e in picked]
    while len(lines) > 1 and sum(len(x) + 1 for x in lines) > cap:
        lines.pop(0)                    # the cap eats the oldest first
    head = (f'What you remember (memory store "{_safe(store)}": {len(lines)} of '
            f"{len(entries)} memories, oldest first). These are your own memories from "
            "earlier conversations under this name; use them when they matter, "
            "do not recite them.")
    return head + "\n" + "\n".join(lines), len(lines)


# --- bindings: a store belongs to a NAME ------------------------------------
def _bindings_path() -> Path:
    return _root() / "bindings.json"


def get_bindings() -> dict[str, str]:
    try:
        d = json.loads(_bindings_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def set_binding(name: str, store: str | None) -> dict[str, str]:
    """Assign a store to a NAME. store=None removes it (the none law)."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("empty name")
    with _LOCK:
        b = get_bindings()
        if store:
            if not store_exists(store):
                raise FileNotFoundError(f"store {store!r} does not exist")
            b[name] = _safe(store)
        else:
            b.pop(name, None)
        _write_atomic(_bindings_path(), json.dumps(b, indent=1))
    return b


def resolve_store(explicit: str | None, requested_name: str) -> str | None:
    """explicit request > binding on the name as asked > none."""
    if explicit is not None:
        e = str(explicit).strip()
        if e.lower() in (NONE_SENTINEL, ""):
            return None
        return e
    return get_bindings().get(str(requested_name or ""))
