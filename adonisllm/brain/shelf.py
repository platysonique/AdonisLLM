"""THE TOOL SHELF (his design, 2026-12-21; built 2026-12-25).

His words: «adonisllm can house ALL THE TOOLS making them accessible by any project. all they ahve to do is
be told about it in their prompt system.» · «when looking at your prosys web, youi'll have a button: tools.
we animate in a sidebar with two tabs, Assigned (to this project) and Shared (the ones everyone can reach).
we'll have a permanent first tool - "Vault" ... The chat will be the user's first experience in building as
the LLM will be able to build itself directly from AdonisLLM.» · «I SAID ENTERPRISE GRADE POWER» (a tool the
model makes is real and runs with the machine's full reach: no draft, no box, no approval step). · Tools
carry TAGS, and a lazy ProSys hands the model its tools by category (2026-12-25).

A TOOL IS ONE PYTHON FILE holding one function with the file's name:

    tools/lunch_menu.py
        \"\"\"Today's school lunch.\"\"\"
        TAGS = ["school"]
        def lunch_menu(day: str = "today") -> dict:
            ...

The card the model reads (name, what it does, its inputs) is written from the function itself, so the card and
the code cannot drift apart. A parameter named `vault` or `project` is filled in by the server and never shown
to the model.

WHERE TOOLS LIVE
    adonisllm/tools/            the starter tools that ship with AdonisLLM   (Shared)
    <root>/tools/               tools made on this machine for every ProSys  (Shared)
    projects/<name>/tools/      a ProSys's own tools                         (Assigned to it, always)

A ProSys is GIVEN a shared tool by naming it in its notes, the way it links a note: [[tool:read_file]].
Only the tools a ProSys is assigned are offered to its model.

THE VAULT holds a ProSys's keys and logins, sealed under a password (brain/vault.py). The model never sees a
value: a tool that asks for `vault` is handed the key only while it runs.

No regex (his law).
"""
from __future__ import annotations

import base64
import importlib.util
import inspect
import json
import logging
import threading
from pathlib import Path

from ..config import ROOT
from . import projects as _projects
from . import vault as _vault

LINK = "tool:"                      # [[tool:name]] in a ProSys note assigns the shared tool `name`
VAULT = "vault"                     # the permanent first tool
LAZY_NAMES = ("list_tools", "use_tool")
GIVEN = ("vault", "project")        # parameters the server fills in; never on the card
MAX_RESULT_CHARS = 24000            # builder's number: one result should not itself fill the context
ASSIGN_LINE = "Tools you can use:"  # the line the Tools sidebar keeps in the ProSys's first note
_LOG = logging.getLogger("adonisllm")
_LOADED: dict[str, tuple[float, object, str | None]] = {}
_LOCK = threading.Lock()


# ------------------------------------------------------------------ where tools live

def starter_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "tools"


def shared_dir() -> Path:
    return ROOT / "tools"


def own_dir(project: str) -> Path:
    return _projects._root() / _projects._safe(project) / "tools"


def good_name(name: str) -> str:
    """A tool's name is a Python name: small letters, digits and _, starting with a letter."""
    n = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    n = "".join(c for c in n if c.isalnum() or c == "_")
    if not n or not n[0].isalpha() or n in LAZY_NAMES or n in ("list_prompt_refs", "read_prompt_ref"):
        raise ValueError(f"{name!r} cannot be a tool's name: use letters, digits and _, starting with a letter")
    return n


def _files(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        return {}
    return {p.stem: p for p in sorted(folder.glob("*.py")) if not p.name.startswith("_")}


# ------------------------------------------------------------------ reading a tool file

def _load(path: Path):
    """(module, error). The file is run again only when it has changed."""
    key = str(path)
    try:
        when = path.stat().st_mtime
    except OSError as exc:
        return None, str(exc)
    with _LOCK:
        had = _LOADED.get(key)
        if had and had[0] == when:
            return had[1], had[2]
        mod, err = None, None
        try:
            spec = importlib.util.spec_from_file_location("adonisllm_tool_" + path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not callable(getattr(mod, path.stem, None)):
                mod, err = None, f"the file has no function named {path.stem}"
        except BaseException as exc:                       # a broken tool file is listed with its fault
            mod, err = None, f"{type(exc).__name__}: {exc}"
        _LOADED[key] = (when, mod, err)
        return mod, err


_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _type_of(ann) -> str | None:
    if ann in _TYPES:
        return _TYPES[ann]
    head = getattr(ann, "__origin__", None)
    if head in _TYPES:
        return _TYPES[head]
    if isinstance(ann, str):
        word = ann.split("[")[0].split("|")[0].strip()
        return {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array",
                "dict": "object"}.get(word)
    return None


def _doc_parts(doc: str) -> tuple[str, dict]:
    """(what the tool does, {input name: what it is}). What it does is the first paragraph; after it, a
    line reading `name: what it is` describes an input."""
    lines = [ln.strip() for ln in str(doc or "").strip().splitlines()]
    what, inputs, first = [], {}, True
    for ln in lines:
        if not ln:
            first = False
            continue
        if first:
            what.append(ln)
            continue
        head, colon, rest = ln.partition(":")
        if colon and head.isidentifier() and rest.strip():
            inputs[head] = rest.strip()
    return " ".join(what), inputs


def describe(path: Path, where: str) -> dict:
    """What one tool file is: its card's parts, its tags, and its fault if it has one."""
    name = path.stem
    out = {"name": name, "where": where, "file": str(path), "description": "", "tags": [], "inputs": {},
           "required": [], "error": None}
    mod, err = _load(path)
    if mod is None:
        out["error"] = err
        return out
    fn = getattr(mod, name)
    what, said = _doc_parts(fn.__doc__ or mod.__doc__ or "")
    if not what:
        what, _ = _doc_parts(mod.__doc__ or "")
    out["description"] = what or name.replace("_", " ")
    tags = getattr(mod, "TAGS", None)
    out["tags"] = [str(t).strip().lower() for t in tags if str(t).strip()] if isinstance(tags, (list, tuple)) else []
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    for pname, p in params.items():
        if pname in GIVEN or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        prop = {}
        kind = _type_of(p.annotation) if p.annotation is not p.empty else None
        if kind is None and p.default is not p.empty and type(p.default) in _TYPES:
            kind = _TYPES[type(p.default)]
        if kind:
            prop["type"] = kind
        if said.get(pname):
            prop["description"] = said[pname]
        out["inputs"][pname] = prop
        if p.default is p.empty:
            out["required"].append(pname)
    return out


def card(info: dict) -> dict:
    """The card as the model's client reads it (the OpenAI tool shape)."""
    return {"type": "function", "function": {
        "name": info["name"], "description": info["description"],
        "parameters": {"type": "object", "properties": info["inputs"], "required": info["required"]}}}


# ------------------------------------------------------------------ the two tabs

def shared() -> list[dict]:
    """Every tool everyone can reach: the starter tools, then the ones made on this machine (which win a
    name both hold)."""
    found = {n: describe(p, "starter") for n, p in _files(starter_dir()).items()}
    found.update({n: describe(p, "shared") for n, p in _files(shared_dir()).items()})
    return sorted(found.values(), key=lambda t: (t["name"] != VAULT, t["name"]))


def linked(project: str) -> list[str]:
    """The shared tools a ProSys names in its notes, in order."""
    proj = _projects.get_project(project) or {}
    out = []
    for text in [proj.get("system") or ""] + list((proj.get("refs") or {}).values()):
        for link in _projects.links(text):
            if link.startswith(LINK):
                out.append(link[len(LINK):].strip())
    return list(dict.fromkeys(out))


def assigned(project: str) -> list[dict]:
    """The tools this ProSys's model is offered: the Vault, its own tools, and the shared ones it names."""
    if not project or not _projects.get_project(project):
        return []
    on_shelf = {t["name"]: t for t in shared()}
    found = {n: describe(p, "own") for n, p in _files(own_dir(project)).items()}
    for name in linked(project):
        if name in on_shelf and name not in found:
            found[name] = on_shelf[name]
    if found and VAULT in on_shelf and VAULT not in found:
        found[VAULT] = on_shelf[VAULT]                  # the Vault comes with any tools at all
    return sorted(found.values(), key=lambda t: (t["name"] != VAULT, t["name"]))


def missing(project: str) -> list[str]:
    """Tools a ProSys names that are on no shelf."""
    have = {t["name"] for t in assigned(project)}
    return [n for n in linked(project) if n not in have]


def assign(project: str, name: str) -> list[str]:
    """Give a ProSys a shared tool: its name goes on the tools line of the ProSys's first note."""
    name = good_name(name)
    if name not in {t["name"] for t in shared()}:
        raise FileNotFoundError(f"there is no shared tool named {name!r}")
    if name in linked(project):
        return linked(project)
    proj = _projects.get_project(project)
    if proj is None:
        raise FileNotFoundError(f"project {project!r} does not exist")
    lines = (proj.get("system") or "").split("\n")
    link = f"[[{LINK}{name}]]"
    at = next((i for i, ln in enumerate(lines) if ln.strip().startswith(ASSIGN_LINE)), None)
    if at is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += ["", f"{ASSIGN_LINE} {link}"]
    else:
        lines[at] = lines[at].rstrip() + (" " if lines[at].rstrip().endswith(":") else ", ") + link
    _projects.save_system(project, "\n".join(lines) + "\n")
    return linked(project)


def unassign(project: str, name: str) -> list[str]:
    """Take a shared tool away from a ProSys: its link leaves every note of the ProSys."""
    link = f"[[{LINK}{name}]]"
    proj = _projects.get_project(project)
    if proj is None:
        raise FileNotFoundError(f"project {project!r} does not exist")

    def without(text: str) -> str:
        out = []
        for ln in text.split("\n"):
            if link in ln:
                ln = ln.replace(", " + link, "").replace(link + ", ", "").replace(link, "")
                if ln.strip() == ASSIGN_LINE:
                    continue
            out.append(ln)
        return "\n".join(out)
    if link in (proj.get("system") or ""):
        _projects.save_system(project, without(proj["system"]))
    for ref, text in (proj.get("refs") or {}).items():
        if link in text:
            _projects.save_ref(project, ref, without(text))
    return linked(project)


def plain_links(text: str) -> str:
    """[[tool:name]] read as the plain name: it is an assignment, not a note to paste in."""
    s, out, pos = str(text or ""), [], 0
    mark = "[[" + LINK
    while True:
        a = s.find(mark, pos)
        if a < 0:
            out.append(s[pos:])
            return "".join(out)
        b = s.find("]]", a)
        if b < 0:
            out.append(s[pos:])
            return "".join(out)
        out.append(s[pos:a])
        out.append(s[a + len(mark):b].strip())
        pos = b + 2


# ------------------------------------------------------------------ making and changing tools

def source(project: str | None, name: str) -> dict:
    """A tool's file, for reading in the sidebar."""
    for t in (assigned(project) if project else []) + shared():
        if t["name"] == name:
            return dict(t, code=Path(t["file"]).read_text())
    raise FileNotFoundError(f"there is no tool named {name!r}")


def write(name: str, code: str, project: str | None = None) -> dict:
    """Write a tool file: into the ProSys's own tools, or onto the shared shelf when no ProSys is named.
    It is a real tool from that moment (his ruling 2026-12-21: no draft, no approval step)."""
    name = good_name(name)
    code = str(code or "")
    if f"def {name}(" not in code:
        raise ValueError(f"the code must define a function named {name}")
    compile(code, name + ".py", "exec")                  # a file that is not Python is refused, with the reason
    if project:
        if not _projects.get_project(project):
            raise FileNotFoundError(f"project {project!r} does not exist")
        folder = own_dir(project)
    else:
        folder = shared_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".py")
    path.write_text(code if code.endswith("\n") else code + "\n")
    return describe(path, "own" if project else "shared")


def remove(name: str, project: str | None = None) -> bool:
    """Take a tool file away. A starter tool is part of AdonisLLM and stays."""
    path = (own_dir(project) if project else shared_dir()) / (good_name(name) + ".py")
    if not path.is_file():
        raise FileNotFoundError(f"there is no such tool file to remove ({name})")
    gone = path.with_name(path.name + ".removed")
    path.replace(gone)                                   # kept beside it, not destroyed
    return True


# ------------------------------------------------------------------ the Vault

class VaultLocked(RuntimeError):
    pass


def _vault_path(project: str) -> Path:
    return _projects._root() / _projects._safe(project) / "vault.json"


def _vault_scope(project: str) -> str:
    return f"toolvault:{_projects._safe(project)}"


_VAULT_AAD = b"adonisllm-tool-vault"


def _vault_read(project: str) -> dict | None:
    p = _vault_path(project)
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def vault_state(project: str) -> dict:
    """none = no vault yet · open = unlocked since the server started · locked = its password is needed.
    The names of the keys are shown either way; a value never is."""
    d = _vault_read(project)
    if d is None:
        return {"state": "none", "names": []}
    held = _vault.held(_vault_scope(project)) is not None
    return {"state": "open" if held else "locked", "names": sorted(d.get("keys") or {})}


def vault_open(project: str, password: str) -> dict:
    """Unlock the ProSys's vault; the first time, this makes it and sets its password."""
    if not _projects.get_project(project):
        raise FileNotFoundError(f"project {project!r} does not exist")
    if not password:
        raise ValueError("a vault needs a password")
    d = _vault_read(project)
    if d is None:
        salt = _vault.new_salt()
        key = _vault.key_from(password, salt)
        d = {"salt": salt.hex(), "check": _vault.check_blob(key).hex(), "keys": {}}
        _vault_path(project).write_text(json.dumps(d, indent=1))
    else:
        key = _vault.key_from(password, bytes.fromhex(d["salt"]))
        if not _vault.right_key(key, bytes.fromhex(d["check"])):
            raise PermissionError("that is not the vault's password")
    _vault.hold(_vault_scope(project), key)
    return vault_state(project)


def vault_lock(project: str) -> dict:
    _vault.drop(_vault_scope(project))
    return vault_state(project)


def _vault_key(project: str) -> bytes:
    key = _vault.held(_vault_scope(project))
    if key is None:
        raise VaultLocked(f"the vault of {project!r} is locked: unlock it in the console (ProSys, Tools, Vault)")
    return key


def vault_put(project: str, name: str, value: str) -> dict:
    name = str(name or "").strip()
    if not name:
        raise ValueError("the key needs a name")
    key = _vault_key(project)
    d = _vault_read(project)
    d.setdefault("keys", {})[name] = base64.b64encode(
        _vault.seal(key, str(value).encode("utf-8"), _VAULT_AAD + name.encode("utf-8"))).decode("ascii")
    _vault_path(project).write_text(json.dumps(d, indent=1))
    return vault_state(project)


def vault_delete(project: str, name: str) -> dict:
    _vault_key(project)
    d = _vault_read(project)
    (d.get("keys") or {}).pop(name, None)
    _vault_path(project).write_text(json.dumps(d, indent=1))
    return vault_state(project)


class VaultHand:
    """What a tool is handed when it asks for `vault`: it can take a key by name while it runs."""

    def __init__(self, project: str | None):
        self.project = project

    def names(self) -> list[str]:
        return vault_state(self.project)["names"] if self.project else []

    def state(self) -> str:
        return vault_state(self.project)["state"] if self.project else "none"

    def get(self, name: str) -> str:
        if not self.project:
            raise KeyError("there is no vault here: this conversation has no ProSys")
        d = _vault_read(self.project)
        if d is None or name not in (d.get("keys") or {}):
            raise KeyError(f"the vault holds no key named {name!r}; it holds: "
                           f"{', '.join(sorted((d or {}).get('keys') or {})) or 'nothing yet'}")
        key = _vault_key(self.project)
        return _vault.unseal(key, base64.b64decode(d["keys"][name]),
                             _VAULT_AAD + name.encode("utf-8")).decode("utf-8")


# ------------------------------------------------------------------ handing tools to a model

def categories(tools: list[dict]) -> dict[str, list[dict]]:
    """The tools by tag. A tool with several tags sits in each; one with none sits in "other"."""
    out: dict[str, list[dict]] = {}
    for t in tools:
        if t.get("error"):
            continue
        for tag in (t["tags"] or ["other"]):
            out.setdefault(tag, []).append(t)
    return dict(sorted(out.items()))


def manifest(project: str, taken: set[str] | None = None) -> str:
    """The lazy ProSys's tool list: categories and one line a tool, with two tools to reach them."""
    tools = [t for t in assigned(project) if t["name"] not in (taken or set())]
    cats = categories(tools)
    if not cats:
        return ""
    # his word for a group of tools is a drawer (2026-12-25): the model opens one to see what is in it
    lines = ["TOOLS", "Your tools are kept in drawers, listed here. Their full cards are NOT included here.",
             "list_tools(drawer) opens a drawer: its tools with their inputs. use_tool(name, inputs) runs one.", ""]
    for cat, ts in cats.items():
        lines.append(f"{cat}:")
        for t in ts:
            lines.append(f"- {t['name']} - {t['description'][:110]}")
    return "\n".join(lines)


def lazy_cards(project: str, taken: set[str] | None = None) -> list[dict]:
    tools = [t for t in assigned(project) if not t.get("error") and t["name"] not in (taken or set())]
    if not tools:
        return []
    cats = sorted(categories(tools))
    names = sorted(t["name"] for t in tools)
    return [
        {"type": "function", "function": {
            "name": "list_tools",
            "description": "Open one drawer of tools: what each tool in it does and the inputs it takes.",
            "parameters": {"type": "object", "properties": {
                "drawer": {"type": "string", "enum": cats, "description": "one of the drawers"}},
                "required": ["drawer"]}}},
        {"type": "function", "function": {
            "name": "use_tool",
            "description": f"Run one of your tools. Available: {', '.join(names)}.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "enum": names, "description": "the tool's exact name"},
                "inputs": {"type": "object", "description": "the tool's inputs, by name"}},
                "required": ["name"]}}},
    ]


def cards(project: str, lazy: bool = False, taken: set[str] | None = None) -> list[dict]:
    """The cards to hand the model. `taken` = names the caller's own tools already use: the caller's win, so
    a client that brings its own read_file keeps it and ours is left off."""
    if lazy:
        return [c for c in lazy_cards(project, taken) if c["function"]["name"] not in (taken or set())]
    return [card(t) for t in assigned(project) if not t.get("error") and t["name"] not in (taken or set())]


def _clip(out):
    text = json.dumps(out, default=str, ensure_ascii=False)
    if len(text) <= MAX_RESULT_CHARS:
        return out
    return {"cut": True, "note": f"the result was {len(text):,} characters; this is the first {MAX_RESULT_CHARS:,}",
            "result": text[:MAX_RESULT_CHARS]}


def run(project: str | None, name: str, args: dict) -> dict:
    """Carry out one tool call for real and say plainly what happened. Never raises: a fault is the answer."""
    args = args if isinstance(args, dict) else {}
    tools = {t["name"]: t for t in (assigned(project) if project else [])}
    if name == "list_tools":
        cats = categories(list(tools.values()))
        cat = str(args.get("drawer") or args.get("category") or "").strip().lower()
        if cat not in cats:
            return {"error": f"no drawer {cat!r}", "drawers": sorted(cats)}
        return {"drawer": cat, "tools": [{"name": t["name"], "does": t["description"], "inputs": t["inputs"],
                                            "required": t["required"]} for t in cats[cat]]}
    if name == "use_tool":
        inner = args.get("inputs")
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except ValueError:
                inner = {}
        return run(project, str(args.get("name") or ""), inner if isinstance(inner, dict) else {})
    t = tools.get(name)
    if t is None:
        return {"error": f"there is no tool named {name!r} for this ProSys", "available": sorted(tools)}
    if t.get("error"):
        return {"error": f"the tool {name} is broken: {t['error']}"}
    mod, err = _load(Path(t["file"]))
    if mod is None:
        return {"error": f"the tool {name} is broken: {err}"}
    fn = getattr(mod, name)
    params = inspect.signature(fn).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    call = {k: v for k, v in args.items() if (k in params or takes_any) and k not in GIVEN}
    if "vault" in params:
        call["vault"] = VaultHand(project)
    if "project" in params:
        call["project"] = project
    lacking = [k for k in t["required"] if k not in call]
    if lacking:
        return {"error": f"{name} needs: {', '.join(lacking)}", "inputs": t["inputs"]}
    try:
        out = fn(**call)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return {"error": f"{name} tried to stop the server; it was not allowed to"}
        _LOG.warning("tool %s failed for %r: %s: %s", name, project, type(exc).__name__, exc)
        return {"error": f"{type(exc).__name__}: {exc}"}
    return _clip(out if isinstance(out, dict) else {"result": out})


def view(project: str) -> dict:
    """Both tabs of the Tools sidebar for one ProSys."""
    mine = assigned(project)
    names = {t["name"] for t in mine}
    return {"assigned": mine, "shared": [dict(t, assigned=t["name"] in names) for t in shared()],
            "missing": missing(project), "vault": vault_state(project),
            "categories": {c: [t["name"] for t in ts] for c, ts in categories(mine).items()}}
