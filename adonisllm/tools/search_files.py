"""The starter tool: search files."""
from pathlib import Path

TAGS = ["files"]
SKIP = {".git", "node_modules", "__pycache__", ".venv", "venv"}


def search_files(folder: str, text: str = "", name_has: str = "", max_hits: int = 60) -> dict:
    """Search a folder and everything under it: for files whose name holds some words, for lines that hold
    some text, or both. Capital and small letters count as the same.

    folder: where to search; ~ means the home folder
    text: text to find inside files; leave empty to search names only
    name_has: only files whose name holds this
    max_hits: how many hits to return at most
    """
    root = Path(folder).expanduser()
    if not root.is_dir():
        return {"error": f"there is no folder at {root}"}
    want, in_name, hits, looked = text.lower(), name_has.lower(), [], 0
    stack = [root]
    while stack and len(hits) < max_hits:
        d = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_dir():
                if e.name not in SKIP and not e.is_symlink():
                    stack.append(e)
                continue
            if in_name and in_name not in e.name.lower():
                continue
            if not want:
                hits.append({"file": str(e)})
            else:
                looked += 1
                try:
                    if e.stat().st_size > 2_000_000:
                        continue
                    for n, line in enumerate(e.read_text(errors="strict").splitlines(), 1):
                        if want in line.lower():
                            hits.append({"file": str(e), "line": n, "text": line.strip()[:200]})
                            if len(hits) >= max_hits:
                                break
                except (OSError, UnicodeDecodeError):
                    continue
            if len(hits) >= max_hits:
                break
    return {"folder": str(root), "hits": hits, "files_read": looked, "stopped_at_limit": len(hits) >= max_hits}
