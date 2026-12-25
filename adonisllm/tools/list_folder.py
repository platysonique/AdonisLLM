"""The starter tool: list a folder."""
from pathlib import Path

TAGS = ["files"]


def list_folder(path: str = "~", max_entries: int = 300) -> dict:
    """List what is in a folder on this machine: each file and folder with its size.

    path: the folder to list; ~ means the home folder
    max_entries: how many entries to return at most
    """
    p = Path(path).expanduser()
    if not p.is_dir():
        return {"error": f"there is no folder at {p}"}
    rows = []
    for e in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
        try:
            rows.append({"name": e.name, "kind": "folder" if e.is_dir() else "file",
                         "size": e.stat().st_size if e.is_file() else None})
        except OSError:
            rows.append({"name": e.name, "kind": "unreadable", "size": None})
    return {"path": str(p), "count": len(rows), "entries": rows[:max(1, int(max_entries))]}
