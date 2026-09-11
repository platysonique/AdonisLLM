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
from dataclasses import dataclass, field
from pathlib import Path

from ..config import ROOT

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
        if not d.is_dir():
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


def get_project(name: str) -> dict | None:
    d = _root() / _safe(name)
    if not d.is_dir():
        return None
    refs = {}
    if (d / "refs").exists():
        for p in sorted((d / "refs").glob("*.md")):
            refs[p.stem] = p.read_text()
    system = (d / "system.md").read_text() if (d / "system.md").exists() else ""
    return {"name": d.name, "system": system, "refs": refs}


def save_system(project: str, text: str) -> None:
    d = _root() / _safe(project)
    if not d.is_dir():
        raise FileNotFoundError(f"project {project!r} does not exist")
    (d / "system.md").write_text(text)


def save_ref(project: str, ref: str, content: str) -> None:
    d = _root() / _safe(project) / "refs"
    if not d.parent.is_dir():
        raise FileNotFoundError(f"project {project!r} does not exist")
    d.mkdir(exist_ok=True)
    (d / f"{_safe(ref)}.md").write_text(content)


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


# --- per-project host tool grants -------------------------------------------
# A project's TOOLS are declared as data, for the same reason its refs are
# files: capability should be readable and editable without touching engine
# code. Grammar of projects/<project>/tools.json:
#     {"tools": ["sdnext_*", "studio_*", "current_model"]}
# A bare name grants that one tool; a trailing * grants the namespace.
#
# The default is NOTHING. No file, or no binding at all, grants no host tools.
# That is the point: before this, every model on the box was handed the sdnext
# toolkit whatever it was bound to, so a coding model in an editor answered
# with <tool_call> for sdnext_list_checkpoints. A model gets its tools on
# purpose now, never by inheriting another project's.


def _tools_path(project: str) -> Path:
    return _root() / _safe(project) / "tools.json"


def get_project_tools(project: str | None) -> set[str] | None:
    """Tool-name patterns this project grants, or None when it grants none."""
    if not project:
        return None
    p = _tools_path(project)
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # A malformed grant file must not silently widen access. Grant
        # nothing and leave the broken file visible, the way an unknown
        # [[ref]] stays verbatim rather than vanishing.
        return None
    pats = raw.get("tools") if isinstance(raw, dict) else raw
    if not isinstance(pats, list):
        return None
    return {str(x).strip() for x in pats if str(x).strip()} or None


# --- per-project sampler params ---------------------------------------------
# A role's sampler settings belong WITH the role, next to its system prompt and
# its tool grants, for the same reason: a project is the unit you switch between.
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


def save_project_params(project: str, params: dict) -> dict:
    """Write the sampler defaults for a project. Unknown keys are dropped."""
    d = _root() / _safe(project)
    d.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in (params or {}).items() if k in PARAM_KEYS and v is not None}
    _params_path(project).write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean


def grants_tool(patterns: set[str] | None, name: str) -> bool:
    """Does this grant list cover `name`?  Trailing * = namespace prefix.

    No regex (engine law): a literal compare, or str.startswith on the part
    before the star.
    """
    if not patterns or not name:
        return False
    for pat in patterns:
        if pat == "*":
            return True
        if pat.endswith("*"):
            if name.startswith(pat[:-1]):
                return True
        elif pat == name:
            return True
    return False


def save_project_tools(project: str, patterns: list[str]) -> list[str]:
    """Write this project's grant list. Empty list = grants nothing.

    Kept as its own file rather than folded into bindings.json: WHICH project
    a model gets is one decision, WHAT a project may touch is another, and the
    second must not be edited by accident while making the first.
    """
    d = _root() / _safe(project)
    if not d.is_dir():
        raise FileNotFoundError(f"project {project!r} not found")
    clean = sorted({str(x).strip() for x in patterns if str(x).strip()})
    _tools_path(project).write_text(
        json.dumps({"tools": clean}, indent=2) + "\n", encoding="utf-8")
    return clean


def filter_tools(project: str | None, tools: list[dict]) -> list[dict]:
    """Keep only the tool schemas `project` grants. Ungranted -> empty list."""
    pats = get_project_tools(project)
    if not pats:
        return []
    return [t for t in tools
            if grants_tool(pats, ((t.get("function") or {}).get("name") or ""))]
