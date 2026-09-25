"""
A tiny toolset that lets a model navigate its own prompt web instead of
having the whole thing pasted in front of it.

Copyright (c) 2026 Adonis Carcamo. All rights reserved. PRIVATE / proprietary.

The prompt web is wiki-shaped: projects/<name>/system.md links refs as
[[ref-name]], and projects/<name>/refs/<ref-name>.md holds each one.
Eager expansion inlines every ref on every call -- the 'sdnext' project came to
21,534 chars (~13k tokens) that way, which overflowed an 8k worker context
before the user's own message was even added.

Lazy mode instead hands the model a MANIFEST (ref names + first line) and two
tools. It pulls only what a given turn actually needs. Two tools, not ten:
a small model that can barely chain calls will not navigate a big toolbox.
"""
from __future__ import annotations

from . import projects as _projects

MAX_REF_CHARS = 8000        # one ref should never itself blow the context
TOOL_NAMES = ("list_prompt_refs", "read_prompt_ref")


def _first_line(text: str, limit: int = 90) -> str:
    for raw in (text or "").splitlines():
        line = raw.strip().lstrip("#").strip()
        if line:
            return line[:limit]
    return ""


def manifest(project: str, only: set[str] | None = None) -> str:
    """The text that replaces eagerly-inlined refs in the system prompt.

    `only` narrows the list to the refs that are NOT already in the prompt.
    Eager expansion inlines just the refs the system prompt LINKS; a project
    whose refs are linked from nothing (the 'SDNXT' shape: ten orphan notes)
    would otherwise go eager and leave every one of them unreachable -- no
    inline copy, no manifest, no tools. The two modes must differ in HOW a ref
    is delivered, never in WHETHER it can be reached.
    """
    proj = _projects.get_project(project)
    refs = (proj or {}).get("refs") or {}
    if only is not None:
        refs = {k: v for k, v in refs.items() if k in only}
    if not refs:
        return ""
    lines = [
        "REFERENCE LIBRARY",
        "You have reference notes you can open on demand. They are NOT included",
        "here -- read one only when the current turn actually needs it.",
        "Use read_prompt_ref(name) to open one; list_prompt_refs() re-lists them.",
        "",
    ]
    for name, body in sorted(refs.items()):
        summary = _first_line(body)
        lines.append(f"- {name}" + (f" - {summary}" if summary else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ executors

def list_prompt_refs(project: str) -> dict:
    proj = _projects.get_project(project)
    refs = (proj or {}).get("refs") or {}
    return {"refs": [{"name": n, "summary": _first_line(b), "chars": len(b)}
                     for n, b in sorted(refs.items())]}


def read_prompt_ref(project: str, name: str) -> dict:
    proj = _projects.get_project(project)
    refs = (proj or {}).get("refs") or {}
    if name not in refs:
        # Name the alternatives; a wrong guess should not cost a whole turn.
        return {"error": f"no ref named {name!r}",
                "available": sorted(refs.keys())}
    body = refs[name]
    truncated = len(body) > MAX_REF_CHARS
    return {"name": name, "content": body[:MAX_REF_CHARS], "truncated": truncated}


EXECUTORS = {
    "list_prompt_refs": list_prompt_refs,
    "read_prompt_ref": read_prompt_ref,
}


def tools_for(project: str, only: set[str] | None = None) -> list[dict]:
    """OpenAI tool schemas, or [] when the project has no refs worth browsing.

    `only` narrows the advertised set the same way manifest() does.
    """
    proj = _projects.get_project(project)
    names = ((proj or {}).get("refs") or {}).keys()
    refs = sorted(n for n in names if only is None or n in only)
    if not refs:
        return []
    return [
        {"type": "function", "function": {
            "name": "list_prompt_refs",
            "description": "List the reference notes available for this project, "
                           "with a one-line summary of each.",
            "parameters": {"type": "object", "properties": {}, "required": []}}},
        {"type": "function", "function": {
            "name": "read_prompt_ref",
            "description": "Open one reference note and read its full text. Use it "
                           "when the current request needs that guidance. "
                           f"Available: {', '.join(refs)}.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "enum": refs,
                         "description": "exact ref name"}},
                "required": ["name"]}}},
    ]


def run(project: str, name: str, args: dict) -> dict:
    fn = EXECUTORS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name!r}"}
    try:
        if name == "read_prompt_ref":
            return fn(project, str(args.get("name", "")))
        return fn(project)
    except Exception as exc:                      # never kill a turn over a ref
        return {"error": f"{type(exc).__name__}: {exc}"}


def strip_links(text: str) -> str:
    """Turn [[ref-name]] into a plain mention.

    In lazy mode the ref body is no longer inlined, but the surrounding prose
    still refers to it ("follow [[outputformat]]"). Leaving the brackets would
    read as a broken link; dropping the name entirely would lose the pointer.
    So the name survives and the model can open it with read_prompt_ref.
    """
    out, pos = [], 0
    while True:
        a = text.find("[[", pos)
        if a < 0:
            out.append(text[pos:])
            return "".join(out)
        b = text.find("]]", a + 2)
        if b < 0:
            out.append(text[pos:])
            return "".join(out)
        out.append(text[pos:a])
        out.append(text[a + 2:b].strip())
        pos = b + 2
