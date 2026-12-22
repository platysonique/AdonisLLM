"""Model locations + Import — Phase 1 of the fleet plan.

His order 2026-12-21: a Settings "Model locations" section with a Scan button, an
"Add a directory" button (+ more lines), and a final Import button that copies the
found models into this repo's own models/ folder, so a user's model files live in
one place. If no directory is added, a scan of this computer's KNOWN model homes
runs first and lists everything found; then Import copies them in.

COPY, NOT MOVE, by default: moving a file breaks LM Studio and ollama, which point
at it where it sits, and it is destructive to the user's files. A move option is
offered for when the user knowingly wants the disk space back.

Reuse, not reinvention:
  * registry._scan_dir already walks a directory for *.gguf and reads each file's
    OWN typed GGUF metadata (no filename guessing) — the candidate list is built
    from it, so an imported model is understood exactly as a native one is.
  * The copy job mirrors downloader.DownloadJob: a dataclass, the table mirrored to
    run/imports.json on every state change (so jobs survive a restart), honest
    byte-measured progress (never a bare status word), and a killable worker.

Safety details that matter:
  * A candidate already under models/ is never offered (nothing to import).
  * The copy writes to a "<name>.part" file and renames to the final name only when
    complete, so an interrupted copy is NEVER seen by the scanner as a finished
    model (a half model that "loads" would be a silent corruption).
  * A vision model's mmproj sibling in the same source folder travels with it.
  * registry.invalidate() is called when a job finishes, so the new model shows at
    once without waiting out the scan cache.
"""
from __future__ import annotations

import json
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..config import get_settings
from . import registry
from .hardware import detect as detect_hw

_CHUNK = 8 * 1024 * 1024          # 8 MiB copy chunks — measurable progress, light on RAM
_LOCATIONS_FILE = "model_locations.json"
_IMPORTS_FILE = "imports.json"


# ----------------------------------------------------------------------------
# The persisted list of extra directories the user added in the console.
# ----------------------------------------------------------------------------
def _locations_path() -> Path:
    s = get_settings()
    s.run_dir.mkdir(parents=True, exist_ok=True)
    return s.run_dir / _LOCATIONS_FILE


def get_locations() -> list[str]:
    """The directories the user added, in order, deduped. Missing/garbage file
    reads back as an empty list (honest, never a crash)."""
    try:
        d = json.loads(_locations_path().read_text())
    except (OSError, ValueError):
        return []
    out: list[str] = []
    for x in d if isinstance(d, list) else []:
        x = str(x).strip()
        if x and x not in out:
            out.append(x)
    return out


def set_locations(dirs: list[str]) -> list[str]:
    seen: list[str] = []
    for x in dirs or []:
        x = str(x).strip()
        if x and x not in seen:
            seen.append(x)
    _locations_path().write_text(json.dumps(seen, indent=1))
    return seen


def add_location(path: str) -> list[str]:
    return set_locations(get_locations() + [path])


def remove_location(path: str) -> list[str]:
    path = str(path).strip()
    return set_locations([x for x in get_locations() if x != path])


# ----------------------------------------------------------------------------
# Known model homes on this computer — the fallback when the user added nothing.
# Only the ones that actually exist are returned; nothing is invented.
# ----------------------------------------------------------------------------
def known_homes() -> list[str]:
    home = Path.home()
    cands = [
        home / ".cache" / "lm-studio" / "models",   # LM Studio (its default tree)
        home / ".lmstudio" / "models",              # LM Studio (newer layout)
        home / ".ollama" / "models",                # ollama
        home / ".cache" / "huggingface" / "hub",    # Hugging Face hub cache
        home / "models",                            # a plain ~/models some keep
    ]
    out: list[str] = []
    for p in cands:
        if p.is_dir() and str(p) not in out:
            out.append(str(p))
    return out


def _under(path: Path, root: Path) -> bool:
    """True when `path` is inside `root` (resolved), so we never offer to import a
    model that already lives under models/."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def candidates(extra_dirs: list[str] | None = None) -> dict:
    """Itemised list of importable models found under the given directories, or —
    when none are given — under this computer's known homes. Anything already
    under models/ is excluded. Reuses registry._scan_dir so each model is read
    from its own GGUF metadata, exactly as a native model is."""
    s = get_settings()
    models_root = s.models_dir
    arc = detect_hw().primary_arc
    usable = arc.vram_mb if arc else None

    roots = [Path(x).expanduser() for x in (extra_dirs if extra_dirs is not None
                                            else get_locations())]
    used_known = False
    if not roots:
        roots = [Path(x) for x in known_homes()]
        used_known = True

    seen: dict[str, dict] = {}
    scanned: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        scanned.append(str(root))
        for m in registry._scan_dir(root, usable):
            p = Path(m.path)
            if _under(p, models_root):          # already home — nothing to import
                continue
            if m.path in seen:                  # same file reachable via two roots
                continue
            seen[m.path] = {
                "id": m.id, "path": m.path, "name": p.name,
                "size_bytes": m.size_bytes, "family": m.family, "quant": m.quant,
                "has_mmproj": m.has_mmproj, "from_dir": str(root),
            }
    items = sorted(seen.values(), key=lambda d: d["name"].lower())
    return {"candidates": items, "count": len(items),
            "total_bytes": sum(i["size_bytes"] for i in items),
            "scanned": scanned, "used_known_homes": used_known}


# ----------------------------------------------------------------------------
# The copy job. Mirrors downloader.DownloadJob so the console treats imports and
# downloads the same way.
# ----------------------------------------------------------------------------
@dataclass
class ImportJob:
    src: str
    dest: str = ""
    status: str = "queued"          # queued | copying | done | error | cancelled
    error: str = ""
    move: bool = False              # move (reclaim space) instead of copy — never the default
    total_bytes: int = 0
    done_bytes: int = 0
    extras: list[str] = field(default_factory=list)   # mmproj siblings copied alongside


_JOBS: dict[str, ImportJob] = {}
_LOCK = threading.Lock()
_CANCELLED: dict[str, bool] = {}


def _table_path() -> Path:
    s = get_settings()
    s.run_dir.mkdir(parents=True, exist_ok=True)
    return s.run_dir / _IMPORTS_FILE


def _save() -> None:
    """Atomic mirror of the job table (write a tmp, rename under the lock) — the
    same discipline as downloader._save, which a startup race taught the hard way."""
    with _LOCK:
        data = {k: asdict(j) for k, j in _JOBS.items()}
        tmp = _table_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(_table_path())


def _dest_for(src: Path) -> Path:
    """models/<source folder name>/<file name>. The source's own folder becomes the
    repo-style subdir, mirroring the downloader's models/<org__repo>/ layout and
    keeping two same-named files from different folders apart."""
    return get_settings().models_dir / src.parent.name / src.name


def _mmproj_siblings(src: Path) -> list[Path]:
    """The vision sidecar(s) in the same folder — a vision model is unusable without
    its mmproj, so it must travel with the model."""
    out: list[Path] = []
    try:
        for p in src.parent.glob("*.gguf"):
            if p != src and p.name.lower().startswith("mmproj"):
                out.append(p)
    except OSError:
        pass
    return out


def _copy_one(src: Path, dest: Path, job: ImportJob, stop: "threading.Event") -> None:
    """Copy src -> dest through a .part file, measuring bytes as we go. The final
    name appears only when the copy is whole; a cancel removes the .part."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == src.stat().st_size:
        job.done_bytes += dest.stat().st_size       # already there — count it, skip the copy
        return
    part = dest.with_name(dest.name + ".part")
    try:
        with src.open("rb") as r, part.open("wb") as w:
            while True:
                if _CANCELLED.get(_key(job.src)) or stop.is_set():
                    raise _Cancelled()
                chunk = r.read(_CHUNK)
                if not chunk:
                    break
                w.write(chunk)
                job.done_bytes += len(chunk)
                _save()
        shutil.copystat(src, part)                   # carry mtime/mode so caches stay sane
        part.replace(dest)                           # atomic: now the scanner may see it
    except BaseException:
        part.unlink(missing_ok=True)                 # never leave a half file behind
        raise


class _Cancelled(Exception):
    """The operator killed this import; partial .part files are removed."""


def _key(src: str) -> str:
    return src


def list_imports() -> list[dict]:
    with _LOCK:
        return [asdict(j) for j in _JOBS.values()]


def cancel_import(src: str) -> dict | None:
    with _LOCK:
        job = _JOBS.get(src)
    if not job:
        return None
    _CANCELLED[src] = True
    return asdict(job)


def start_import(paths: list[str], move: bool = False) -> list[str]:
    """Queue one copy job per source file. Returns the job keys (the source paths)."""
    keys: list[str] = []
    for raw in paths or []:
        src = Path(str(raw)).expanduser()
        key = _key(str(src))
        with _LOCK:
            if key in _JOBS and _JOBS[key].status in ("queued", "copying"):
                keys.append(key)
                continue
            job = ImportJob(src=str(src), dest=str(_dest_for(src)), move=bool(move))
            _JOBS[key] = job
        _CANCELLED.pop(key, None)
        keys.append(key)
        threading.Thread(target=_run_import, args=(key,), daemon=True).start()
    _save()
    return keys


def _run_import(key: str) -> None:
    job = _JOBS[key]
    src = Path(job.src)
    stop = threading.Event()
    try:
        if not src.is_file():
            raise FileNotFoundError(f"no file at {src}")
        extras = _mmproj_siblings(src)
        job.total_bytes = src.stat().st_size + sum(
            p.stat().st_size for p in extras if p.exists())
        job.status = "copying"
        _save()

        _copy_one(src, Path(job.dest), job, stop)
        for ex in extras:
            _copy_one(ex, _dest_for(ex), job, stop)
            job.extras.append(ex.name)

        if job.move:                                 # reclaim space — only when asked
            src.unlink(missing_ok=True)
            for ex in extras:
                ex.unlink(missing_ok=True)
        job.status = "done"
    except _Cancelled:
        job.status = "cancelled"
        job.error = ""
    except Exception as e:                           # honest failure, never a silent pass
        job.status = "error"
        job.error = f"{type(e).__name__}: {e}"
    finally:
        _CANCELLED.pop(key, None)
        _save()
        registry.invalidate()                        # the imported model shows immediately


def restore() -> None:
    """At boot, reload the table and mark any job the last process died mid-copy as
    an error (a local copy cannot resume cleanly), removing its .part file. A copy
    that finished stays done. Honest state, no pretend-resume."""
    path = _table_path()
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    for key, row in data.items():
        job = ImportJob(**{k: v for k, v in row.items()
                           if k in ImportJob.__dataclass_fields__})
        if job.status in ("queued", "copying"):
            part = Path(job.dest).with_name(Path(job.dest).name + ".part")
            part.unlink(missing_ok=True)
            job.status = "error"
            job.error = "interrupted by a restart; the partial copy was removed"
        with _LOCK:
            _JOBS[key] = job
    _save()
