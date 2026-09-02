"""Model downloader — pull any repo/file from HuggingFace into the models/ repo.

Thin, honest wrapper over huggingface_hub with progress reporting and the ability
to fetch either a whole repo or a single quant file (the common GGUF case).
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from ..config import get_settings


@dataclass
class DownloadJob:
    repo_id: str
    filename: str | None = None
    status: str = "queued"          # queued | downloading | done | error
    dest: str = ""
    error: str = ""
    files: list[str] = field(default_factory=list)


# Job table. Held in memory for speed, mirrored to run/downloads.json on
# every state change so jobs SURVIVE server restarts (flaw found 2026-08-31:
# jobs died with the process). Ledger law: every job carries its purpose
# (repo/file) and its completion condition (status=done + dest on disk).
_JOBS: dict[str, DownloadJob] = {}
_LOCK = threading.Lock()


def _table_path() -> Path:
    s = get_settings()
    s.run_dir.mkdir(parents=True, exist_ok=True)
    return s.run_dir / "downloads.json"


def _save() -> None:
    """Atomic mirror of the job table. The WHOLE write+rename happens under
    the lock — two concurrent saves sharing one tmp name raced at startup
    (worker thread vs restore) and one renamed the file out from under the
    other. Serializing them is the root fix; the table is tiny."""
    with _LOCK:
        data = {k: asdict(j) for k, j in _JOBS.items()}
        tmp = _table_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(_table_path())


def restore_and_resume() -> list[str]:
    """Reload the job table at boot; restart every job the last process died
    holding. hf_hub_download resumes partial files at the HTTP level, so a
    restart continues where the bytes stopped. Returns resumed job keys."""
    path = _table_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []                      # unreadable table: start fresh, honest
    resumed: list[str] = []
    for key, row in data.items():
        job = DownloadJob(**row)
        if job.status == "done" and job.dest and not Path(job.dest).exists():
            # completion condition no longer holds — say so, don't pretend
            job.status = "error"
            job.error = "file missing on disk (removed after download)"
        with _LOCK:
            _JOBS[key] = job
    for key, job in list(_JOBS.items()):
        if job.status in ("queued", "downloading"):
            job.status = "queued"
            start_download(job.repo_id, job.filename, _resume=True)
            resumed.append(key)
    _save()
    return resumed


def list_repo_files(repo_id: str) -> list[dict]:
    """List downloadable files in an HF model repo (name + size)."""
    s = get_settings()
    api = HfApi(token=s.hf_token or None)
    info = api.model_info(repo_id, files_metadata=True)
    out = []
    for sib in info.siblings or []:
        out.append({"filename": sib.rfilename, "size": getattr(sib, "size", None)})
    return out


def search_hub(query: str, limit: int = 20, gguf_only: bool = False) -> list[dict]:
    """Search the HF Hub for models matching a query."""
    s = get_settings()
    api = HfApi(token=s.hf_token or None)
    # hub >= 1.x: no `direction` kwarg; sort="downloads" is descending already.
    kwargs = {"search": query, "limit": limit, "sort": "downloads"}
    if gguf_only:
        kwargs["filter"] = "gguf"
    return [
        {"id": m.id, "downloads": getattr(m, "downloads", None),
         "likes": getattr(m, "likes", None)}
        for m in api.list_models(**kwargs)
    ]


def _job_key(repo_id: str, filename: str | None) -> str:
    return f"{repo_id}::{filename or '*'}"


def start_download(repo_id: str, filename: str | None = None,
                   _resume: bool = False) -> DownloadJob:
    """Begin a download in a worker thread. Returns the job handle immediately.

    filename=None pulls the whole repo (snapshot); otherwise just that file
    (e.g. a single GGUF quant) — plus any mmproj sibling for vision models.
    """
    s = get_settings()
    key = _job_key(repo_id, filename)
    with _LOCK:
        if (not _resume and key in _JOBS
                and _JOBS[key].status in ("queued", "downloading")):
            return _JOBS[key]
        job = DownloadJob(repo_id=repo_id, filename=filename)
        _JOBS[key] = job

    def _run() -> None:
        job.status = "downloading"
        _save()
        try:
            target_dir = s.models_dir / repo_id.replace("/", "__")
            target_dir.mkdir(parents=True, exist_ok=True)
            if filename:
                path = hf_hub_download(
                    repo_id=repo_id, filename=filename,
                    local_dir=str(target_dir), token=s.hf_token or None,
                )
                job.files = [path]
                job.dest = path
            else:
                path = snapshot_download(
                    repo_id=repo_id, local_dir=str(target_dir),
                    token=s.hf_token or None,
                )
                job.dest = path
                job.files = [str(p) for p in Path(path).rglob("*") if p.is_file()]
            job.status = "done"
            from . import registry
            registry.invalidate()      # new files appear without waiting for TTL
        except Exception as exc:  # noqa: BLE001 — surface any hub error to the caller
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}"
        _save()

    threading.Thread(target=_run, name=f"dl-{key}", daemon=True).start()
    return job


def job_status(repo_id: str, filename: str | None = None) -> DownloadJob | None:
    return _JOBS.get(_job_key(repo_id, filename))


def all_jobs() -> list[DownloadJob]:
    return list(_JOBS.values())
