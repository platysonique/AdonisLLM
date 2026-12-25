"""The starter tool: make a tool. This is how a model builds its own tools from chat."""
from adonisllm.brain import shelf

TAGS = ["building"]


def make_tool(name: str, code: str, shared: bool = False, project=None) -> dict:
    """Make a new tool, or replace one you made. It is real and usable as soon as this returns. The code is
    one Python file that defines one function with the tool's name. The function's docstring is what the
    tool does; after a blank line, lines reading `input: what it is` describe its inputs. Give inputs type
    hints (str, int, float, bool, list, dict). An optional line TAGS = ["web"] sets its category. A
    parameter named vault is filled in for you: vault.get("name") returns a key the person saved. Return a
    dict.

    name: the tool's name: small letters, digits and _
    code: the whole Python file
    shared: true to put it on the shared shelf for every ProSys; otherwise it belongs to this ProSys
    """
    made = shelf.write(name, code, None if (shared or not project) else project)
    if made.get("error"):
        return {"ok": False, "error": f"the file was saved but does not load: {made['error']}", "file": made["file"]}
    return {"ok": True, "tool": made["name"], "does": made["description"], "inputs": made["inputs"],
            "tags": made["tags"], "file": made["file"],
            "where": "this ProSys's own tools" if made["where"] == "own" else "the shared shelf"}
