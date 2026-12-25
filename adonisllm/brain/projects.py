"""PROJECT PROMPT REFERENCE SYSTEM (operator design, 2026-09-01).

A project is a named workspace holding one system prompt and a library of
named REFERENCES — reusable prompt blocks. Any prompt (system or message) may
embed `[[ref-name]]`; at request time the server expands references in place,
recursively, so a network of composable blocks becomes one final prompt.

Storage is plain files — transparent, greppable, backup-friendly:
    projects/<project>/system.md
    projects/<project>/refs/<ref-name>.md

Laws honored here:
- No regex: expansion is a str.find scanner (LiveToolScanner lineage).
- Honesty: an unknown [[name]] stays VERBATIM in the prompt — a broken wire
  you can see, never a silent deletion. Cycles stop expanding and stay
  verbatim too. `expand()` reports both.
- Data preservation: saves never truncate someone else's file; ref deletion
  moves the file to a .trash/ sibling instead of unlinking.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ROOT
from . import vault

_OPEN, _CLOSE = "[[", "]]"
_MAX_DEPTH = 16                    # a network, not an infinite regress
_MAX_EXPANDED = 512 * 1024         # refuse prompt bombs past 512KB


def _root() -> Path:
    p = ROOT / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe(name: str) -> str:
    """Filesystem-safe component: strip separators, keep the human name."""
    clean = name.strip().replace("/", "-").replace("\\", "-").replace("..", "-")
    if not clean:
        raise ValueError("empty name")
    return clean


@dataclass
class Expansion:
    text: str
    used: list[str] = field(default_factory=list)      # refs expanded, in order
    unknown: list[str] = field(default_factory=list)   # [[names]] left verbatim
    cycles: list[str] = field(default_factory=list)    # refs skipped as cyclic


def list_projects() -> list[dict]:
    out = []
    for d in sorted(_root().iterdir()):
        if not d.is_dir() or d.name.startswith("."):        # .trash holds deleted ProSys projects
            continue
        refs = sorted(p.stem for p in (d / "refs").glob("*.md")) if (d / "refs").exists() else []
        out.append({"name": d.name, "refs": refs,
                    "has_system": (d / "system.md").exists()})
    return out


def create_project(name: str) -> dict:
    d = _root() / _safe(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "refs").mkdir(exist_ok=True)
    if not (d / "system.md").exists():
        (d / "system.md").write_text("")
    return {"name": d.name, "refs": [], "has_system": True}


# A LOCKED PROSYS NOTE (his order 2026-12-21: «i want prosys notes able to be locked and encrypted as well»).
# Any note, the starter included, can carry its own password. Its file then holds only a sealed copy
# (brain/vault.py). The key is held in memory from unlock until lock or until the server stops.
# While a note is LOCKED nobody reads it: not the console, and not a model, which is handed the plain
# sentence LOCKED_TEXT in its place, so it is told the truth instead of silently missing a part. The
# project reports which notes are locked, and the console says so for a running model.
# Every reader and writer of a note file goes through _page_text / _page_put, so there is one place
# where sealed and plain are told apart.
_SEAL_MARK = "~adonisllm-sealed-note-v1~"
LOCKED_TEXT = ("(This ProSys note is locked: its password has not been given since the server started, "
               "so what it says is not available.)")
_AAD = b"adonisllm-prosys-note"
_SAID_LOCKED: dict[str, float] = {}


def _note_name(page: Path) -> str:
    return "SYSTEM" if page.name == "system.md" else page.stem


def _note_scope(project: str, note: str) -> str:
    return f"note:{_safe(project)}/{note}"


def _sealed(raw: str) -> tuple[bytes, bytes, bytes] | None:
    """(salt, check, sealed copy) when the file holds a sealed note, else None."""
    if not raw.startswith(_SEAL_MARK):
        return None
    import base64
    lines = raw.split("\n")
    try:
        return bytes.fromhex(lines[1].strip()), bytes.fromhex(lines[2].strip()), base64.b64decode(lines[3].strip())
    except (IndexError, ValueError):
        raise ValueError("a sealed note's file is damaged") from None


def _write_sealed(page: Path, salt: bytes, chk: bytes, key: bytes, text: str) -> None:
    import base64
    blob = vault.seal(key, text.encode("utf-8"), _AAD)
    page.write_text(f"{_SEAL_MARK}\n{salt.hex()}\n{chk.hex()}\n{base64.b64encode(blob).decode('ascii')}\n")


def _page_state(project: str, page: Path) -> str | None:
    """None = a plain note, "open" = sealed and unlocked, "locked" = sealed and not unlocked."""
    if not page.exists() or _sealed(page.read_text()) is None:
        return None
    return "open" if vault.held(_note_scope(project, _note_name(page))) is not None else "locked"


def _page_text(project: str, page: Path) -> str:
    """What a note says. A locked one says LOCKED_TEXT."""
    raw = page.read_text()
    parts = _sealed(raw)
    if parts is None:
        return raw
    key = vault.held(_note_scope(project, _note_name(page)))
    if key is None:
        return LOCKED_TEXT
    return vault.unseal(key, parts[2], _AAD).decode("utf-8")


def _page_put(project: str, page: Path, text: str) -> None:
    """Write a note. A sealed one stays sealed; a locked one cannot be written (vault.Locked)."""
    parts = _sealed(page.read_text()) if page.exists() else None
    if parts is None:
        page.write_text(text)
        return
    key = vault.held(_note_scope(project, _note_name(page)))
    if key is None:
        raise vault.Locked(f"the note {_note_name(page)!r} is locked: unlock it first")
    _write_sealed(page, parts[0], parts[1], key, text)


def note_locks(project: str) -> dict:
    """Which notes of a ProSys carry a password, and which of those are locked right now."""
    out = {"locked": [], "open": []}
    for page in _pages(project):
        st = _page_state(project, page)
        if st:
            out[st].append(_note_name(page))
    return out


def _need_open(project: str) -> None:
    """Links run through every note, so renaming, replacing, moving or retiring one has to be able to read
    and rewrite all of them. With a note locked that would leave a wire behind that nobody can see."""
    locked = note_locks(project)["locked"]
    if locked:
        raise vault.Locked("unlock " + ", ".join(locked) + " first: this change has to follow the links in every note")


def _note_page(project: str, note: str) -> Path:
    d = _root() / _safe(project)
    page = d / "system.md" if note in ("", SYSTEM_NODE) else d / "refs" / f"{_safe(note)}.md"
    if not page.exists():
        raise FileNotFoundError(f"there is no note called {note!r}")
    return page


def note_protect(project: str, note: str, password: str) -> dict:
    page = _note_page(project, note)
    raw = page.read_text()
    if _sealed(raw) is not None:
        raise ValueError("this note already has a password")
    salt = vault.new_salt()
    key = vault.key_from(password, salt)
    _write_sealed(page, salt, vault.check_blob(key), key, raw)
    vault.hold(_note_scope(project, _note_name(page)), key)
    return note_locks(project)


def _note_key(project: str, page: Path, password: str) -> tuple[bytes, tuple]:
    parts = _sealed(page.read_text())
    if parts is None:
        raise ValueError("this note has no password")
    key = vault.key_from(password, parts[0])
    if not vault.right_key(key, parts[1]):
        raise vault.WrongPassword("that password does not open this note")
    return key, parts


def note_unlock(project: str, note: str, password: str) -> dict:
    page = _note_page(project, note)
    key, _parts = _note_key(project, page, password)
    vault.hold(_note_scope(project, _note_name(page)), key)
    return note_locks(project)


def note_unlock_key(project: str, note: str, key: bytes) -> dict:
    """Open with the key itself (it came out of the fingerprint keyhole, brain/devices.py)."""
    page = _note_page(project, note)
    parts = _sealed(page.read_text())
    if parts is not None:
        if not vault.right_key(key, parts[1]):
            raise vault.WrongPassword("that key does not open this note")
        vault.hold(_note_scope(project, _note_name(page)), key)
    return note_locks(project)


def note_scope_of(project: str, note: str) -> str:
    return _note_scope(project, _note_name(_note_page(project, note)))


def note_is_locked(project: str, note: str) -> bool:
    """Has a password and is not open. FileNotFoundError when there is no such note."""
    return _page_state(project, _note_page(project, note)) == "locked"


def note_lock(project: str, note: str) -> dict:
    page = _note_page(project, note)
    vault.drop(_note_scope(project, _note_name(page)))
    return note_locks(project)


def note_unprotect(project: str, note: str, password: str) -> dict:
    page = _note_page(project, note)
    key, parts = _note_key(project, page, password)
    page.write_text(vault.unseal(key, parts[2], _AAD).decode("utf-8"))
    vault.retire(_note_scope(project, _note_name(page)))
    return note_locks(project)


def get_project(name: str) -> dict | None:
    d = _root() / _safe(name)
    if not d.is_dir() or d.name.startswith("."):
        return None
    refs, sealed = {}, {}
    if (d / "refs").exists():
        for p in sorted((d / "refs").glob("*.md")):
            refs[p.stem] = _page_text(name, p)
            st = _page_state(name, p)
            if st:
                sealed[p.stem] = st
    system = ""
    if (d / "system.md").exists():
        system = _page_text(name, d / "system.md")
        st = _page_state(name, d / "system.md")
        if st:
            sealed["SYSTEM"] = st
    locked = sorted(k for k, v in sealed.items() if v == "locked")
    if locked:
        now = time.time()
        if now - _SAID_LOCKED.get(d.name, 0) > 60:
            _SAID_LOCKED[d.name] = now
            logging.getLogger("adonisllm").warning(
                "ProSys %r has %d LOCKED note(s): %s. A model using it is told they are locked instead of "
                "being given them. Unlock them in the console (ProSys).", d.name, len(locked), ", ".join(locked))
    return {"name": d.name, "system": system, "refs": refs, "sealed": sealed}


def save_system(project: str, text: str) -> None:
    d = _root() / _safe(project)
    if not d.is_dir():
        raise FileNotFoundError(f"project {project!r} does not exist")
    _page_put(project, d / "system.md", text)


SYSTEM_NODE = "SYSTEM"


def save_ref(project: str, ref: str, content: str,
             definition: str | None = None,
             parent: str | None = None) -> dict:
    """Write a reference, and hang it off its PARENT.

    OPERATOR SPEC (2026-09-19): "When save is clicked, ui automatically inserts
    the ref at the bottom of the system prompt with its ref def and the wire
    connects... The user can add a ref that connects specifically to the origin
    point that the ref is created from. this means that it DOES NOT always go
    back to system prompt. just the parent prompt."

    So `parent` is whatever node the operator was standing on when they pressed
    Add Ref -- SYSTEM, or another ref -- and the link is appended THERE. That is
    what makes the result a web instead of a star. Nobody types the brackets.

    `definition` is the one-line description that rides beside the link. It is
    stored as the FIRST LINE of the ref file, which is exactly what
    prompt_tools.manifest() already reads as a summary -- so the def a model sees
    in the manifest and the def shown beside the link can never drift apart.
    """
    d = _root() / _safe(project) / "refs"
    if not d.parent.is_dir():
        raise FileNotFoundError(f"project {project!r} does not exist")
    d.mkdir(exist_ok=True)
    name = _safe(ref)
    if parent is not None:                 # checked BEFORE anything is written: a refusal leaves nothing behind
        above = d.parent / "system.md" if parent in ("", SYSTEM_NODE) else d / f"{_safe(parent)}.md"
        if above.exists() and _page_state(project, above) == "locked":
            raise vault.Locked(f"the note {_note_name(above)!r} is locked: unlock it to hang something under it")
    body = (content or "").strip()
    definition = (definition or "").strip()
    if definition:
        body = f"{definition}\n\n{body}".strip()
    _page_put(project, d / f"{name}.md", body + "\n")

    linked_to = None
    if parent is not None:
        linked_to = _link_into(project, parent, name, definition)
    return {"saved": name, "definition": definition, "linked_to": linked_to}


def links(text: str) -> list[str]:
    """Every [[name]] in a text, in order (the wires the map draws)."""
    out: list[str] = []
    pos, s = 0, str(text or "")
    while True:
        a = s.find(_OPEN, pos)
        if a < 0:
            return out
        b = s.find(_CLOSE, a + 2)
        if b < 0:
            return out
        out.append(s[a + 2:b].strip())
        pos = b + 2


def _link_into(project: str, parent: str, ref: str,
               definition: str = "") -> str | None:
    """Hang `[[ref]]` off the parent, once. Returns the parent it wrote to, or None if it does not exist.

    Into its OWN LIST when the parent keeps one. A note that names its family on one line — "Sites you
    know: [[site-perplexity]] · [[site-craigslist]] …" — is the line actually read; a link appended below it
    is one that never gets read. Rozi's own words, 2026-09-23, after finding two notes she had written that
    night sitting unread at the bottom of the page: "I read those lists — I don't read the bottom of the
    page." Otherwise the bottom, with its definition, exactly as the 2026-09-19 spec says.

    Idempotent: a link that is already present is not written twice.
    """
    d = _root() / _safe(project)
    if parent == SYSTEM_NODE or not parent:
        path = d / "system.md"
    else:
        path = d / "refs" / f"{_safe(parent)}.md"
    if not path.exists():
        return None
    if _page_state(project, path) == "locked":
        raise vault.Locked(f"the note {_note_name(path)!r} is locked: unlock it to hang something under it")
    text = _page_text(project, path)
    token = f"{_OPEN}{ref}{_CLOSE}"
    if token in text:
        return parent or SYSTEM_NODE
    family = ref.split("-", 1)[0] if "-" in ref else ""
    if family:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            named = links(line)
            if len(named) >= 2 and any(n.split("-", 1)[0] == family for n in named):
                lines[i] = line.rstrip() + f" · {token}"        # it joins its own kind, where the eye lands
                _page_put(project, path, "\n".join(lines) + "\n")
                return parent or SYSTEM_NODE
    line = token + (f" — {definition}" if definition else "")
    joiner = "" if text.endswith("\n") or not text else "\n"
    _page_put(project, path, f"{text}{joiner}\n{line}\n")
    return parent or SYSTEM_NODE


def _pages(project: str) -> list[Path]:
    d = _root() / _safe(project)
    refs = sorted((d / "refs").glob("*.md")) if (d / "refs").is_dir() else []
    return [d / "system.md"] + refs


def _unlink_everywhere(project: str, name: str, master: bool = False) -> list[str]:
    """Take every [[name]] out of whatever points at it, separator and all. Returns the pages changed.
    master=True: the master deletes without passwords («master can delete anything even if its password
    protected», 2026-12-21). Notes that are locked cannot be read, so they are left as they are and the
    caller says which ones."""
    if not master:
        _need_open(project)
    token = f"{_OPEN}{name}{_CLOSE}"
    changed: list[str] = []
    for page in _pages(project):
        if not page.exists() or page.name == f"{name}.md":
            continue
        text = _page_text(project, page)
        if token not in text:
            continue
        for pattern in (f" · {token}", f"{token} · ", token):
            text = text.replace(pattern, "")
        _page_put(project, page, "\n".join(ln.rstrip() for ln in text.splitlines()) + "\n")
        changed.append(page.stem)
    return changed


def map_web(project: str) -> dict:
    """The whole prompt web at a glance — every note, what it points at, what points AT it, and what is wrong.

    `unreachable` is a note nothing links to (it will never be found); `dead_links` point at notes that do
    not exist. Built because the only way to audit this was a shell against the prompt library itself.
    """
    proj = get_project(project) or {"refs": {}, "system": ""}
    pages = {SYSTEM_NODE: proj.get("system") or "", **(proj.get("refs") or {})}
    notes: dict = {}
    for name, text in pages.items():
        first = next((ln.strip() for ln in str(text or "").splitlines() if ln.strip()), "")
        notes[name] = {"definition": first[:160], "links_to": links(text), "linked_from": []}
    for name, info in notes.items():
        for target in info["links_to"]:
            if target in notes:
                notes[target]["linked_from"].append(name)
    # A note nothing LINKS to may still be reachable: a prompt can name it in prose to be opened by name
    # ("open the note `growing`"). That is on purpose — it stays out of the head until wanted, which matters
    # once a prompt nears the size a context can carry. So say which, instead of crying wolf.
    unreachable: list[str] = []
    by_name: dict[str, list[str]] = {}
    for name in (proj.get("refs") or {}):
        if notes[name]["linked_from"]:
            continue
        spoken = sorted(p for p, text in pages.items() if p != name and f"`{name}`" in str(text))
        if spoken:
            by_name[name] = spoken
        else:
            unreachable.append(name)
    # [[tool:name]] assigns a shelf tool (brain/shelf.py); it is not a note, so it is not a dead link
    dead = sorted({t for info in notes.values() for t in info["links_to"]
                   if t not in notes and not t.startswith("tool:")})
    return {"notes": notes, "unreachable": sorted(unreachable), "named_not_linked": by_name,
            "dead_links": dead, "count": len(proj.get("refs") or {})}


def move_ref(project: str, ref: str, to_parent: str) -> dict:
    """Hang a note somewhere else — out of where it sits now, in under `to_parent`, keeping its definition."""
    proj = get_project(project) or {"refs": {}, "system": ""}
    name = _safe(ref)
    if name not in (proj.get("refs") or {}):
        return {"moved": None, "why": f"there is no note called {ref!r}"}
    target = SYSTEM_NODE if (to_parent in ("", SYSTEM_NODE)) else _safe(to_parent)
    if target != SYSTEM_NODE and target not in (proj.get("refs") or {}):
        return {"moved": None, "why": f"there is no note called {to_parent!r} to hang it under"}
    was = _unlink_everywhere(project, name)
    text = str((proj.get("refs") or {}).get(name) or "")
    definition = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return {"moved": name, "from": was, "to": _link_into(project, target, name, definition)}


def retire_ref(project: str, ref: str, master: bool = False) -> dict:
    """Retire a note: the file to the trash (never destroyed), and every link to it taken out of whatever
    pointed at it, so nothing is left pointing at nothing. Deleting a ref file alone leaves dead wires.
    master=True (the master's fingerprint was checked): locked notes do not stop it. A link to this note
    inside ANOTHER locked note cannot be seen or taken out, so those notes are named in `not_checked`."""
    name = _safe(ref)
    unlinked = _unlink_everywhere(project, name, master)
    not_checked = [n for n in note_locks(project)["locked"] if n != name] if master else []
    out = {"retired": name, "to_trash": delete_ref(project, name), "unlinked_from": unlinked}
    if out["to_trash"]:
        vault.retire(_note_scope(project, name))
    if not_checked:
        out["not_checked"] = not_checked
    return out


def _repoint(project: str, old: str, new: str) -> list[str]:
    """Every [[old]] becomes [[new]], and every `old` a page names in prose becomes `new`. In the page
    `new` itself a link to `old` is taken out, not turned into a link to itself. Returns the pages changed."""
    _need_open(project)
    tok_old, tok_new = f"{_OPEN}{old}{_CLOSE}", f"{_OPEN}{new}{_CLOSE}"
    changed: list[str] = []
    for page in _pages(project):
        if not page.exists():
            continue
        text = was = _page_text(project, page)
        if page.parent.name == "refs" and page.stem == new:
            for pattern in (f" · {tok_old}", f"{tok_old} · ", tok_old):
                text = text.replace(pattern, "")
        else:
            text = text.replace(tok_old, tok_new)
        text = text.replace(f"`{old}`", f"`{new}`")
        if text != was:
            _page_put(project, page, text if text.endswith("\n") else text + "\n")
            changed.append(page.stem)
    return changed


def rename_ref(project: str, ref: str, to: str) -> dict:
    """Give a note a new name, and carry the name through every page that links to it or names it, so
    no wire is left pointing at the old name (his order 2026-12-21: a right-click menu on a note with
    rename, delete, replace)."""
    proj = get_project(project) or {"refs": {}}
    old, new = _safe(ref), _safe(to)
    for bad in (_OPEN, _CLOSE, "`", "\n"):
        if bad in new:
            return {"renamed": None, "why": "a name cannot hold [[ ]] ` or a line break"}
    if old not in (proj.get("refs") or {}):
        return {"renamed": None, "why": f"there is no note called {ref!r}"}
    if new == old:
        return {"renamed": None, "why": "that is the name it already has"}
    if new == SYSTEM_NODE or new in (proj.get("refs") or {}):
        return {"renamed": None, "why": f"there is already a note called {new!r}"}
    _need_open(project)
    d = _root() / _safe(project) / "refs"
    (d / f"{old}.md").rename(d / f"{new}.md")
    carried = vault.held(_note_scope(project, old))          # a sealed note keeps its key under its new name
    if carried is not None:
        vault.hold(_note_scope(project, new), carried)
        vault.retire(_note_scope(project, old))
    pages = _repoint(project, old, new)
    lay = get_layout(project)
    if old in lay["pos"]:
        lay["pos"][new] = lay["pos"].pop(old)
        save_layout(project, lay)
    return {"renamed": old, "to": new, "pages": pages}


def replace_ref(project: str, ref: str, with_ref: str) -> dict:
    """Put another note of this project in a note's place: every page that linked to `ref` (or named it)
    now links to `with_ref`. The note that was replaced is not deleted; it stays in the project with
    nothing pointing at it. `ref` may be a link that was never written."""
    proj = get_project(project) or {"refs": {}}
    old, new = _safe(ref), _safe(with_ref)
    if new not in (proj.get("refs") or {}):
        return {"replaced": None, "why": f"there is no note called {with_ref!r} to put in its place"}
    if new == old:
        return {"replaced": None, "why": "that is the same note"}
    if old == SYSTEM_NODE:
        return {"replaced": None, "why": "the starter cannot be replaced"}
    pages = _repoint(project, old, new)
    if not pages:
        return {"replaced": None, "why": f"nothing links to {ref!r}, so there is nothing to replace"}
    return {"replaced": old, "with": new, "pages": pages, "kept": old in (proj.get("refs") or {})}


# Where he put each note on the map (his order 2026-12-21: «the notes should not be locked in place ...
# i want to be alble to drag them anway i like»). Kept on the server so the map looks the same from any
# device, and outside the project's own folder so a ProSys stays just its instructions.
def _layout_path(project: str) -> Path:
    d = ROOT / "run" / "maps"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe(project)}.json"


def get_layout(project: str) -> dict:
    try:
        raw = json.loads(_layout_path(project).read_text())
    except (OSError, ValueError):
        raw = {}
    pos = raw.get("pos") if isinstance(raw, dict) else None
    return {"pos": pos if isinstance(pos, dict) else {},
            "zoom": raw.get("zoom") if isinstance(raw, dict) and isinstance(raw.get("zoom"), (int, float)) else 1.0}


def save_layout(project: str, layout: dict) -> dict:
    pos = {}
    for name, p in list(((layout or {}).get("pos") or {}).items())[:4000]:
        try:
            pos[str(name)] = {"x": round(float(p["x"]), 1), "y": round(float(p["y"]), 1)}
        except (KeyError, TypeError, ValueError):
            continue
    try:
        zoom = min(3.0, max(0.2, float((layout or {}).get("zoom") or 1.0)))
    except (TypeError, ValueError):
        zoom = 1.0
    out = {"pos": pos, "zoom": round(zoom, 3)}
    path = _layout_path(project)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return out


# WHOLE WEBS AND SINGLE NOTES: delete, duplicate, copy to, move to (his order 2026-12-21: «we need delete,
# we need duplicate (for entire webs), same for the notes individually by way of right click menu item when
# you click on the note itself plus "copy to..." and "move to" to send it to another project. If its
# password protected, user must unlock it if not already unlocked.»)
# A sealed note travels sealed, under the same password, and is open in the copy exactly as it is open in
# the original. Nothing here reads past a lock: a locked note stops the action with vault.Locked, which
# names what to unlock.
def _new_name(taken, base: str) -> str:
    name, n = f"{base}-copy", 1
    while name in taken:
        n += 1
        name = f"{base}-copy-{n}"
    return name


def _carry_key(project: str, note: str, to_project: str, to_note: str) -> None:
    key = vault.held(_note_scope(project, note))
    if key is not None:
        vault.hold(_note_scope(to_project, to_note), key)


def _project_dir(name: str) -> Path:
    d = _root() / _safe(name)
    if not d.is_dir() or d.name.startswith("."):
        raise FileNotFoundError(f"there is no ProSys named {name!r}")
    return d


def delete_project(name: str, master: bool = False) -> dict:
    """Delete a whole ProSys: the folder goes to projects/.trash (never destroyed), with its map.
    master=True (the master's fingerprint was checked): locked notes do not stop it; they go to the trash
    still sealed."""
    import shutil
    d = _project_dir(name)
    if not master:
        _need_open(name)
    trash = _root() / ".trash"
    trash.mkdir(exist_ok=True)
    dst = trash / f"{d.name}.{time.strftime('%Y%m%d-%H%M%S')}"
    n = 0
    while dst.exists():
        n += 1
        dst = trash / f"{d.name}.{time.strftime('%Y%m%d-%H%M%S')}.{n}"
    for page in _pages(name):
        vault.retire(_note_scope(name, _note_name(page)))
    shutil.move(str(d), str(dst))
    lay = _layout_path(name)
    if lay.exists():
        shutil.move(str(lay), str(dst / "map-layout.json"))
    b = get_bindings()
    return {"deleted": d.name, "to_trash": f"projects/.trash/{dst.name}",
            "still_named_by": sorted(k for k, v in b.items() if v == d.name)}


def duplicate_project(name: str, to: str = "") -> dict:
    """Copy a whole ProSys under a new name: starter, every note, its settings, its lazy-load choice, its map."""
    import shutil
    d = _project_dir(name)
    _need_open(name)
    taken = {x.name for x in _root().iterdir()}
    new = _safe(to) if (to or "").strip() else _new_name(taken, d.name)
    if new.startswith("."):
        raise ValueError("a ProSys name cannot start with a dot")
    if new in taken or new.lower() in {x.lower() for x in taken}:
        raise ValueError(f"there is already a ProSys named {new!r}")
    shutil.copytree(d, _root() / new, ignore=shutil.ignore_patterns(".trash"))
    for page in _pages(name):
        _carry_key(name, _note_name(page), new, _note_name(page))
    lay = _layout_path(name)
    if lay.exists():
        shutil.copyfile(lay, _layout_path(new))
    return {"duplicated": d.name, "as": new, "notes": len(_pages(new)) - 1}


def _ref_file(project: str, ref: str) -> Path:
    page = _project_dir(project) / "refs" / f"{_safe(ref)}.md"
    if not page.exists():
        raise FileNotFoundError(f"there is no note called {ref!r} in {project}")
    if _page_state(project, page) == "locked":
        raise vault.Locked(f"the note {page.stem!r} is locked: unlock it first")
    return page


def duplicate_ref(project: str, ref: str) -> dict:
    """A second copy of one note in the same ProSys, under a new name. Nothing links to it yet."""
    import shutil
    src = _ref_file(project, ref)
    new = _new_name({x.stem for x in src.parent.glob("*.md")}, src.stem)
    shutil.copyfile(src, src.parent / f"{new}.md")
    _carry_key(project, src.stem, project, new)
    return {"duplicated": src.stem, "as": new}


def copy_ref(project: str, ref: str, to_project: str, as_name: str = "") -> dict:
    """Copy one note into another ProSys. What it links to is left as written; nothing there links to it yet."""
    import shutil
    src = _ref_file(project, ref)
    dst_dir = _project_dir(to_project) / "refs"
    if dst_dir.parent.resolve() == src.parent.parent.resolve():
        raise ValueError("that is the ProSys it is already in: use Duplicate")
    dst_dir.mkdir(exist_ok=True)
    new = _safe(as_name) if (as_name or "").strip() else src.stem
    if (dst_dir / f"{new}.md").exists():
        raise ValueError(f"{to_project} already has a note called {new!r}")
    shutil.copyfile(src, dst_dir / f"{new}.md")
    _carry_key(project, src.stem, to_project, new)
    text = _page_text(project, src)
    have = {x.stem for x in dst_dir.glob("*.md")}
    return {"copied": src.stem, "to": dst_dir.parent.name, "as": new,
            "links_not_there": sorted(set(n for n in links(text) if n not in have))}


def move_ref_out(project: str, ref: str, to_project: str, as_name: str = "") -> dict:
    """Send one note to another ProSys: copied there first, then retired here (to the trash, and every link
    to it here taken out, so nothing is left pointing at nothing)."""
    _need_open(project)                       # retiring follows the links in every note: check BEFORE copying
    out = copy_ref(project, ref, to_project, as_name)
    gone = retire_ref(project, ref)
    vault.retire(_note_scope(project, _safe(ref)))
    return {"moved": out["copied"], "to": out["to"], "as": out["as"],
            "links_not_there": out["links_not_there"], "unlinked_from": gone.get("unlinked_from") or []}


def delete_ref(project: str, ref: str) -> bool:
    """Data-preservation law: trash, never destroy."""
    d = _root() / _safe(project)
    src = d / "refs" / f"{_safe(ref)}.md"
    if not src.exists():
        return False
    trash = d / ".trash"
    trash.mkdir(exist_ok=True)
    n, dst = 0, trash / src.name
    while dst.exists():
        n += 1
        dst = trash / f"{src.stem}.{n}.md"
    src.rename(dst)
    vault.retire(_note_scope(project, _safe(ref)))     # its key and its fingerprint keyhole go with it
    return True


def expand(project: str, text: str) -> Expansion:
    """Expand every [[ref-name]] in text using the project's ref library.

    Recursive (refs may reference refs) with per-branch cycle detection and
    hard depth/size caps. Unknown or cyclic names remain verbatim.
    """
    proj = get_project(project)
    refs = proj["refs"] if proj else {}
    exp = Expansion(text="")

    def walk(s: str, stack: tuple[str, ...]) -> str:
        out: list[str] = []
        pos = 0
        while True:
            a = s.find(_OPEN, pos)
            if a < 0:
                out.append(s[pos:])
                break
            b = s.find(_CLOSE, a + 2)
            if b < 0:
                out.append(s[pos:])
                break
            name = s[a + 2:b].strip()
            out.append(s[pos:a])
            if name in stack or len(stack) >= _MAX_DEPTH:
                exp.cycles.append(name)
                out.append(s[a:b + 2])            # verbatim, visibly broken
            elif name in refs and name in exp.used:
                # Each ref is pasted ONCE (his order, 2026-09-30, same as Rozi's ProSys). Every link pasted the whole
                # ref again — in Rozi's web one note went in 12 times and two thirds of the prompt were copies.
                out.append(name)                  # a later link is a plain mention of the ref already above
            elif name in refs:
                exp.used.append(name)
                out.append(walk(refs[name], stack + (name,)))
            else:
                exp.unknown.append(name)
                out.append(s[a:b + 2])            # verbatim, visibly broken
            pos = b + 2
            if sum(len(x) for x in out) > _MAX_EXPANDED:
                out.append(s[pos:])
                break
        return "".join(out)

    exp.text = walk(text, ())
    return exp


# ---------------------------------------------------------------------------
# NICKNAME BINDINGS — assign a project to a NICKNAME, persistently.
# LAW (operator, 2026-09-10): the PROJECT BELONGS TO THE NICKNAME, not to the
# model. A model may carry many nicknames, each bound to its own project, so
# ONE loaded model serves many purposes: ask for "coder" and you get the coder
# project; ask the same model for "editor" and you get the editor project. The
# nickname IS the role.
#   * Requests resolve by the NAME AS ASKED (req.model), which is the nickname.
#   * A bare model id carries no role, so it gets no project. That is correct:
#     the role lives in the nickname you chose to call it by.
# LAW (operator, 2026-09-01): none is always a first-class option. A nickname
# with no binding gets NO project; a request may force none with the
# sentinel "none" even when a binding exists. Nothing is ever forced.
# ---------------------------------------------------------------------------
NONE_SENTINEL = "none"


def _bindings_path() -> Path:
    return _root() / "bindings.json"


def get_bindings() -> dict[str, str]:
    try:
        import json
        return json.loads(_bindings_path().read_text())
    except (OSError, ValueError):
        return {}


def set_binding(nickname: str, project: str | None) -> dict[str, str]:
    """Bind a project to a NICKNAME. project=None removes it (the none law).

    Keyed by nickname so one model can hold several roles at once — the caller
    picks the role by which name it asks for.
    """
    import json
    b = get_bindings()
    if project:
        if get_project(project) is None:
            raise FileNotFoundError(f"project {project!r} does not exist")
        b[nickname] = _safe(project)
    else:
        b.pop(nickname, None)
    tmp = _bindings_path().with_suffix(".json.tmp")
    tmp.write_text(json.dumps(b, indent=1))
    tmp.replace(_bindings_path())
    return b


def resolve_project(explicit: str | None, requested_name: str) -> str | None:
    """The precedence law: explicit request > nickname binding > none.

    `requested_name` is the name the CALLER asked for (req.model) — normally a
    nickname. That is deliberate: the nickname carries the role, so the same
    loaded model answers as a different project depending on which name was
    used. A bare model id simply has no binding, and gets no project.
    The sentinel "none" (or "") explicitly disables even a binding.
    """
    if explicit is not None:
        if explicit.strip().lower() in (NONE_SENTINEL, ""):
            return None
        return explicit
    return get_bindings().get(requested_name)


# --- per-project sampler params ---------------------------------------------
# A role's sampler settings belong WITH the role, next to its system prompt and
# its references, for the same reason: a project is the unit you switch between.
# Before this, temperature and max_tokens lived in whichever client happened to
# be talking, so every UI had to be re-tuned by hand each time the role changed.
# Grammar of projects/<project>/params.json:
#     {"temperature": 0.3, "max_tokens": 1024, "top_p": 0.95}
# Any sampler field the request schema accepts may appear. Absent file = no
# opinion; the server defaults stand.
#
# PRECEDENCE, matching resolve_project's law: an EXPLICIT request value always
# wins. That distinction is not free -- temperature and friends carry concrete
# schema defaults (temperature=0.8), so "absent" is indistinguishable from
# "sent 0.8" by value alone. The caller must therefore consult pydantic's
# model_fields_set, which lists only what the payload actually contained.

PARAM_KEYS = {
    "temperature", "top_p", "top_k", "min_p", "typical_p", "max_tokens",
    "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty",
    "dynatemp_range", "dynatemp_exponent", "top_n_sigma", "seed",
    # DRY and XTC belong to the ROLE like every other sampler: DRY is the tool that
    # actually stops a model replaying a phrase it already used, and XTC is what keeps
    # a persona from answering with the same safe words every turn. Both reach
    # llama.cpp; neither could be stored on a project until 2026-09-13.
    "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n",
    "xtc_probability", "xtc_threshold", "min_keep",
}


def _params_path(project: str) -> Path:
    return _root() / _safe(project) / "params.json"


def get_project_params(project: str | None) -> dict:
    """Sampler defaults this project asks for, or {} when it has no opinion."""
    if not project:
        return {}
    p = _params_path(project)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # A malformed params file must not silently change how a model samples.
        # Fall back to the server defaults and leave the broken file visible.
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if k in PARAM_KEYS and v is not None}


def eager_fraction(project: str | None) -> float | None:
    """This project's own eager/lazy line, or None to use the server's.

    projects/<name>/delivery.json: {"eager_prompt_ctx_fraction": 0.85}. The
    project is handed over WHOLE while its expanded size fits that share of the
    loaded window (operator, 2026-12-08, for Visus: "once everything is loaded
    into memory shouldn't it be pretty fucking fast?"). Only a project that has
    the file is affected; a missing, malformed or out-of-range value changes
    nothing and is logged, never guessed at.
    """
    if not project:
        return None
    p = _root() / _safe(project) / "delivery.json"
    if not p.exists():
        return None
    try:
        v = json.loads(p.read_text(encoding="utf-8")).get("eager_prompt_ctx_fraction")
        if v is None:
            return None      # the file carries only the lazy-load choice: no size line of its own
        v = float(v)
    except (OSError, ValueError, TypeError, AttributeError):
        logging.getLogger("adonisllm").warning("ignoring unreadable %s", p)
        return None
    if not 0 < v <= 1:
        logging.getLogger("adonisllm").warning("ignoring %s: eager_prompt_ctx_fraction %r is not in (0, 1]", p, v)
        return None
    return v


# LAZY LOAD, PER PROSYS (his order 2026-12-21: «can we add an option to each prosys web that is a toggle -
# lazy load. so each project can be catered to the user's needs? You will have to create native
# arcitechture for it.»). The choice lives with the ProSys, in the same projects/<name>/delivery.json
# that already carries its own size line, so it travels with the role like its sampler settings do.
# "lazy": true  -> the starter and the notes it links directly come with every message; every other note
#                  is listed by name and the model opens it when it needs it.
# "lazy": false -> every linked note is handed over at once.
# key missing   -> the server decides by size, exactly as it did before this existed.
def _delivery_raw(project: str | None) -> dict:
    if not project:
        return {}
    p = _root() / _safe(project) / "delivery.json"
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logging.getLogger("adonisllm").warning("ignoring unreadable %s", p)
        return {}
    return raw if isinstance(raw, dict) else {}


def lazy_choice(project: str | None) -> bool | None:
    """True = lazy load on, False = off, None = never set (the server decides by size)."""
    v = _delivery_raw(project).get("lazy")
    return v if isinstance(v, bool) else None


def set_lazy(project: str, lazy: bool | None) -> bool | None:
    """Write the ProSys's lazy-load choice. None takes the choice away again (back to by-size). Anything
    else the file holds (its own size line) is kept."""
    d = _root() / _safe(project)
    if not d.is_dir():
        raise ValueError(f"there is no ProSys named {project!r}")
    raw = _delivery_raw(project)
    if lazy is None:
        raw.pop("lazy", None)
    else:
        raw["lazy"] = bool(lazy)
    p = d / "delivery.json"
    if raw:
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    elif p.exists():
        p.unlink()
    return lazy_choice(project)


def delivery_decision(project: str | None, est: int, ctx: int, server_fraction: float, server_lazy: bool) -> dict:
    """THE one place that says whether a ProSys of ~`est` tokens reaches a model with a `ctx`-token window
    lazily or whole. The chat route, the tester and the console all ask here, so they cannot disagree.

    A = the ProSys's own choice; B = the notes reach the model that way; C = when they cannot, the other
    way is used and the reason is returned in "why" with "fallback" set, so it is logged and shown, never
    silently different from the switch."""
    own = eager_fraction(project)
    frac = own if own is not None else server_fraction
    budget = max(1, int(ctx * frac))
    choice = lazy_choice(project)
    fallback = False
    if choice is True:
        if server_lazy:
            mode, why = "lazy", "lazy load is switched on for this ProSys"
        else:
            mode, fallback = "whole", True
            why = ("lazy load is switched on for this ProSys, but the server's own note tools are switched "
                   "off (lazy_refs), so the notes come all at once")
    elif choice is False:
        if server_lazy and est >= ctx:
            mode, fallback = "lazy", True
            why = (f"lazy load is switched off for this ProSys, but its notes are about {est:,} tokens and "
                   f"this model's whole window is {ctx:,}, so they cannot come all at once")
        else:
            mode, why = "whole", "lazy load is switched off for this ProSys"
    elif server_lazy and est > budget:
        mode, why = "lazy", f"not set: decided by size, about {est:,} tokens is more than the {budget:,} allowed"
    else:
        mode, why = "whole", f"not set: decided by size, about {est:,} tokens fits the {budget:,} allowed"
    return {"mode": mode, "choice": choice, "fallback": fallback, "why": why, "est": est, "budget": budget,
            "ctx": ctx, "fraction": frac, "own_fraction": own is not None}


def delivery_plan(project: str, ctx: int, server_fraction: float, server_lazy: bool) -> dict:
    """delivery_decision for a ProSys as it stands on disk now (its starter with every linked note pasted in)."""
    proj = get_project(project) or {}
    est = len(expand(project, proj.get("system") or "").text) // 4
    return delivery_decision(project, est, ctx, server_fraction, server_lazy)


def save_project_params(project: str, params: dict) -> dict:
    """Write the sampler defaults for a project. Unknown keys are dropped."""
    d = _root() / _safe(project)
    d.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in (params or {}).items() if k in PARAM_KEYS and v is not None}
    _params_path(project).write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean
