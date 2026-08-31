"""Model-Family Translator — ported from earlier-project's proven design.

Each model family speaks a different tool-call dialect and has different
defaults. The family is detected from the model's OWN typed GGUF architecture
field (strongest evidence), never from name patterns. Unknown families get NO
tools (fail-closed, earlier-project certification-gate pattern) — chat still works.

LAW: no regex anywhere. Tool-call extraction is a single-pass scanner using
str.find + brace counting (the _LiveToolScanner approach), fail-open on prose:
malformed tool syntax degrades to visible text, never lost content.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FamilyCaps:
    """Capability descriptor per family (earlier-project FamilyCaps pattern)."""
    name: str
    tool_dialect: str = "openai-json"      # openai-json | hermes-xml
    default_temperature: float = 0.7
    reasoning_open: str = ""               # e.g. "<think>"
    reasoning_close: str = ""
    stop_tokens: tuple[str, ...] = ()
    tool_certified: bool = False           # uncertified → tools withheld
    supports_vision: bool = False


# Typed table keyed on GGUF architecture ids (the file's own vocabulary).
# Start with Qwen (the mandate), certify others as we verify them live.
_FAMILIES: dict[str, FamilyCaps] = {
    "qwen": FamilyCaps(
        name="qwen", tool_dialect="hermes-xml", default_temperature=0.7,
        reasoning_open="<think>", reasoning_close="</think>",
        stop_tokens=("<|im_end|>",), tool_certified=True, supports_vision=True,
    ),
    "llama": FamilyCaps(
        name="llama", tool_dialect="openai-json", default_temperature=0.7,
        tool_certified=True,
    ),
    "deepseek": FamilyCaps(
        name="deepseek", tool_dialect="openai-json",
        reasoning_open="<think>", reasoning_close="</think>",
        tool_certified=False,   # certify after live verification
    ),
    "mistral": FamilyCaps(name="mistral", tool_certified=True),
    "gemma": FamilyCaps(name="gemma", tool_certified=False),
    "phi": FamilyCaps(name="phi", tool_certified=False),
    "granite": FamilyCaps(name="granite", tool_certified=False),
    "gptoss": FamilyCaps(name="gptoss", tool_certified=False),
}

_UNKNOWN = FamilyCaps(name="unknown", tool_certified=False)


def caps_for(family: str) -> FamilyCaps:
    """Family caps by name; unknown families fail closed (no tools)."""
    key = family.rstrip("0123456789.").replace("-", "").replace("_", "").lower()
    return _FAMILIES.get(key, _UNKNOWN)


def gate_tools(family: str, tools: list[dict] | None) -> list[dict]:
    """earlier-project certification gate: uncertified family → no tools, chat only."""
    if not tools:
        return []
    return list(tools) if caps_for(family).tool_certified else []


# ---------------------------------------------------------------------------
# Hermes-XML tool-call extraction (Qwen dialect):
#   <tool_call>{"name": "...", "arguments": {...}}</tool_call>
# Single-pass scanner: find the open tag, brace-count the JSON body, find the
# close tag. Anything malformed stays as visible prose (fail-open on content).
# ---------------------------------------------------------------------------
_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"


@dataclass
class ExtractResult:
    text: str
    tool_calls: list[dict] = field(default_factory=list)


def _scan_json_object(s: str, start: int) -> int:
    """Return index just past the JSON object starting at s[start] ('{'),
    or -1 if unbalanced. Tracks strings/escapes so braces in values don't
    fool the counter."""
    depth = 0
    in_str = False
    escape = False
    i = start
    while i < len(s):
        c = s[i]
        if escape:
            escape = False
        elif c == "\\" and in_str:
            escape = True
        elif c == '"':
            in_str = not in_str
        elif not in_str:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return -1


def extract_hermes_tool_calls(text: str) -> ExtractResult:
    """Split assistant output into prose + parsed Hermes-XML tool calls."""
    prose_parts: list[str] = []
    calls: list[dict] = []
    pos = 0
    n_call = 0
    while True:
        tag = text.find(_OPEN, pos)
        if tag < 0:
            prose_parts.append(text[pos:])
            break
        prose_parts.append(text[pos:tag])
        body_start = text.find("{", tag + len(_OPEN))
        if body_start < 0:
            prose_parts.append(text[tag:])          # malformed → keep visible
            break
        body_end = _scan_json_object(text, body_start)
        if body_end < 0:
            prose_parts.append(text[tag:])          # unbalanced → keep visible
            break
        raw = text[body_start:body_end]
        close = text.find(_CLOSE, body_end)
        try:
            obj = json.loads(raw)
            args = obj.get("arguments", {})
            calls.append({
                "id": f"call_{n_call}",
                "type": "function",
                "function": {
                    "name": str(obj.get("name", "")),
                    # OpenAI wire: arguments is a JSON *string*
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            })
            n_call += 1
        except ValueError:
            prose_parts.append(text[tag:body_end])  # bad JSON → keep visible
        pos = (close + len(_CLOSE)) if close >= 0 else body_end
    return ExtractResult(text="".join(prose_parts).strip(), tool_calls=calls)


def split_reasoning(text: str, caps: FamilyCaps) -> tuple[str, str]:
    """Separate <think>…</think> reasoning from the final answer.
    Returns (reasoning, answer). Unclosed reasoning stays in the answer
    (fail-open: never hide content)."""
    if not caps.reasoning_open or caps.reasoning_open not in text:
        return "", text
    start = text.find(caps.reasoning_open)
    end = text.find(caps.reasoning_close, start)
    if end < 0:
        return "", text
    reasoning = text[start + len(caps.reasoning_open):end].strip()
    answer = (text[:start] + text[end + len(caps.reasoning_close):]).strip()
    return reasoning, answer


def translate_tools_for_family(family: str, tools: list[dict]) -> list[dict]:
    """OpenAI-nested tool defs pass through for both dialects we speak today
    (llama.cpp's --jinja templating renders them natively for Qwen/Hermes)."""
    return gate_tools(family, tools)
