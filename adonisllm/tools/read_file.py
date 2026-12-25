"""The starter tool: read a file."""
from pathlib import Path

TAGS = ["files"]


def read_file(path: str, start_line: int = 1, max_lines: int = 400) -> dict:
    """Read a text file on this machine and return what it says, with its line count.

    path: the file to read; ~ means the home folder
    start_line: the first line to return, counting from 1
    max_lines: how many lines to return at most
    """
    p = Path(path).expanduser()
    if not p.is_file():
        return {"error": f"there is no file at {p}"}
    lines = p.read_text(errors="replace").splitlines()
    a = max(1, int(start_line)) - 1
    part = lines[a:a + max(1, int(max_lines))]
    return {"path": str(p), "lines_total": len(lines), "from_line": a + 1, "to_line": a + len(part),
            "text": "\n".join(part)}
