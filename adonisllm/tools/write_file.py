"""The starter tool: write a file."""
from pathlib import Path

TAGS = ["files"]


def write_file(path: str, text: str, append: bool = False) -> dict:
    """Write text to a file on this machine, making its folder if needed. It replaces what the file held,
    or adds to the end when append is true.

    path: the file to write; ~ means the home folder
    text: what to write
    append: true to add to the end and keep what is there
    """
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a" if append else "w") as f:
        f.write(text)
    return {"ok": True, "path": str(p), "characters_written": len(text), "size_now": p.stat().st_size}
