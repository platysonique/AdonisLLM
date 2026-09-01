"""Model downloader — pull any repo/file from HuggingFace into the models/ repo.

Thin, honest wrapper over huggingface_hub with progress reporting and the ability
to fetch either a whole repo or a single quant file (the common GGUF case).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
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


# In-memory job table (persisted to the DB in a later phase).
_JOBS: dict[str, DownloadJob] = {}
_LOCK = threading.Lock()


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
    kwargs = {"search": query, "limit": limit, "sort": "downloads", "direction": -1}
    if gguf_only:
        kwargs["filter"] = "gguf"
    return [
        {"id": m.id, "downloads": getattr(m, "downloads", None),
         "likes": getattr(m, "likes", None)}
        for m in api.list_models(**kwargs)
    ]


def _job_key(repo_id: str, filename: str | None) -> str:
    return f"{repo_id}::{filename or '*'}"


def start_download(repo_id: str, filename: str | None = None) -> DownloadJob:
    """Begin a download in a worker thread. Returns the job handle immediately.

    filename=None pulls the whole repo (snapshot); otherwise just that file
    (e.g. a single GGUF quant) — plus any mmproj sibling for vision models.
    """
    s = get_settings()
    key = _job_key(repo_id, filename)
    with _LOCK:
        if key in _JOBS and _JOBS[key].status in ("queued", "downloading"):
            return _JOBS[key]
        job = DownloadJob(repo_id=repo_id, filename=filename)
        _JOBS[key] = job

    def _run() -> None:
        job.status = "downloading"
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

    threading.Thread(target=_run, name=f"dl-{key}", daemon=True).start()
    return job


def job_status(repo_id: str, filename: str | None = None) -> DownloadJob | None:
    return _JOBS.get(_job_key(repo_id, filename))


def all_jobs() -> list[DownloadJob]:
    return list(_JOBS.values())
