"""MEMORY STORES (operator design, 2026-09-12).

Operator, verbatim: "create assignable stores for adonisllm. so when a model id
is applied - its linked to its own memories no matter who wore them last."

A STORE is a named memory. It is ASSIGNED to a NAME (a nickname, or a bare model
id) exactly the way a project is: the name carries the role, the role carries
its memories, and whichever model file is loaded behind that name today
inherits them. Swap the model, keep the memories -- the costume remembers, not
the wearer.

What a store holds, as plain files (transparent, greppable, backup-friendly):
    stores/<store>/memories.jsonl          one JSON object per line, append-only
    stores/<store>/settings.json           {"recall": 12, "recall_chars": 4000, "record": true}
    stores/<store>/.trash/memories.jsonl   forgotten memories (never destroyed)
    stores/bindings.json                   {name: store}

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
import secrets
import threading
import time
from pathlib import Path

from ..config import ROOT

NONE_SENTINEL = "none"
DEFAULT_SETTINGS = {"recall": 12, "recall_chars": 4000, "record": True}
_ENTRY_CHARS = 600                 # what one side of a recorded exchange keeps
_LOCK = threading.Lock()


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


def _mem_path(store: str) -> Path:
    return _dir(store) / "memories.jsonl"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --- stores -----------------------------------------------------------------
def store_exists(store: str) -> bool:
    try:
        return _dir(store).is_dir()
    except ValueError:
        return False


def _read(store: str) -> list[dict]:
    p = _mem_path(store)
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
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


def list_stores() -> list[dict]:
    bindings = get_bindings()
    out = []
    for d in sorted(_root().iterdir()):
        if not d.is_dir():
            continue
        out.append({
            "name": d.name,
            "count": len(_read(d.name)),
            "bound_to": sorted(n for n, s in bindings.items() if s == d.name),
            "settings": get_settings(d.name),
        })
    return out


def create_store(name: str) -> dict:
    d = _dir(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "memories.jsonl").touch()
    if not (d / "settings.json").exists():
        _write_atomic(d / "settings.json", json.dumps(DEFAULT_SETTINGS, indent=2))
    return {"name": d.name, "count": len(_read(d.name)), "bound_to": [],
            "settings": get_settings(d.name)}


def get_store(store: str, limit: int = 50) -> dict | None:
    if not store_exists(store):
        return None
    entries = _read(store)
    limit = max(1, int(limit))
    return {"name": _safe(store), "settings": get_settings(store),
            "count": len(entries), "memories": entries[-limit:]}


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
    p = _dir(store) / "settings.json"
    if not p.exists():
        return dict(DEFAULT_SETTINGS)
    try:
        return _coerce(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return dict(DEFAULT_SETTINGS)   # a broken file must not change behaviour silently


def save_settings(store: str, patch: dict) -> dict:
    if not store_exists(store):
        raise FileNotFoundError(f"store {store!r} does not exist")
    cur = get_settings(store)
    cur.update({k: v for k, v in (patch or {}).items() if k in DEFAULT_SETTINGS and v is not None})
    s = _coerce(cur)
    _write_atomic(_dir(store) / "settings.json", json.dumps(s, indent=2))
    return s


# --- memories ---------------------------------------------------------------
def add_memory(store: str, text: str, kind: str = "note", name: str = "",
               model: str = "", tags: list[str] | None = None) -> dict:
    text = str(text or "").strip()
    if not text:
        raise ValueError("empty memory")
    if not store_exists(store):
        raise FileNotFoundError(f"store {store!r} does not exist")
    entry = {"id": "m-" + secrets.token_hex(6), "ts": time.time(),
             "kind": "exchange" if kind == "exchange" else "note",
             "text": text, "name": str(name or ""), "model": str(model or ""),
             "tags": [str(t) for t in (tags or []) if str(t).strip()]}
    with _LOCK:
        with open(_mem_path(store), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def forget(store: str, memory_id: str) -> bool:
    """Data-preservation law: the line moves to .trash, it is never destroyed."""
    if not store_exists(store):
        return False
    with _LOCK:
        entries = _read(store)
        gone = [e for e in entries if e.get("id") == memory_id]
        if not gone:
            return False
        keep = [e for e in entries if e.get("id") != memory_id]
        trash = _dir(store) / ".trash"
        trash.mkdir(exist_ok=True)
        with open(trash / "memories.jsonl", "a", encoding="utf-8") as f:
            for e in gone:
                f.write(json.dumps({**e, "forgotten_at": time.time()}, ensure_ascii=False) + "\n")
        _write_atomic(_mem_path(store),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in keep))
    return True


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
