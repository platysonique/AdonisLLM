"""Model downloader — pull any repo/file from HuggingFace into the models/ repo.

Thin, honest wrapper over huggingface_hub with progress reporting and the ability
to fetch either a whole repo or a single quant file (the common GGUF case).
"""
from __future__ import annotations

import json
import multiprocessing
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from ..config import get_settings


@dataclass
class DownloadJob:
    repo_id: str
    filename: str | None = None
    status: str = "queued"          # queued | downloading | done | error | paused | cancelled
    dest: str = ""
    error: str = ""
    files: list[str] = field(default_factory=list)
    # Real progress, not just a word. total comes from the hub's own file
    # metadata; done is measured off the disk, because hf_hub_download gives
    # us no callback and a status string tells the operator nothing about a
    # 14 GB file that will take twenty minutes.
    total_bytes: int = 0
    done_bytes: int = 0


# Job table. Held in memory for speed, mirrored to run/downloads.json on
# every state change so jobs SURVIVE server restarts (flaw found 2026-08-31:
# jobs died with the process). Ledger law: every job carries its purpose
# (repo/file) and its completion condition (status=done + dest on disk).
_JOBS: dict[str, DownloadJob] = {}
# Live child processes, so a download can be KILLED rather than abandoned.
_PROCS: dict[str, object] = {}
_CANCELLED: dict[str, bool] = {}
_PAUSED: dict[str, bool] = {}


class _Cancelled(Exception):
    """Raised in the supervisor when the operator killed this job."""


class _Paused(Exception):
    """Raised in the supervisor when the operator paused this job. Unlike a
    cancel, the half-written .incomplete blobs are KEPT so continue() resumes
    from where the bytes stopped (hf_hub_download resumes at the HTTP level)."""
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


def _download_worker(repo_id: str, filename: str | None, target_dir: str,
                     token: str | None, q) -> None:
    """Runs in a CHILD PROCESS so it can actually be killed.

    hf_hub_download blocks inside a socket read; a thread running it cannot be
    interrupted, which is why "cancel" used to mean "stop watching and let it
    finish". A separate process can be terminated for real.
    """
    try:
        from huggingface_hub import hf_hub_download as _dl, snapshot_download as _snap
        if filename:
            path = _dl(repo_id=repo_id, filename=filename,
                       local_dir=target_dir, token=token)
            q.put(("done", [path], path))
        else:
            path = _snap(repo_id=repo_id, local_dir=target_dir, token=token)
            files = [str(x) for x in Path(path).rglob("*") if x.is_file()]
            q.put(("done", files, path))
    except BaseException as exc:      # noqa: BLE001 — report anything, incl. kill
        q.put(("error", [], f"{type(exc).__name__}: {exc}"))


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

    def _dir_bytes(d: Path) -> int:
        """Bytes on disk under d, partial .incomplete blobs included."""
        tot = 0
        try:
            for f in d.rglob("*"):
                try:
                    if f.is_file():
                        tot += f.stat().st_size
                except OSError:
                    continue
        except OSError:
            return tot
        return tot

    def _run() -> None:
        job.status = "downloading"
        _save()
        stop = threading.Event()
        try:
            target_dir = s.models_dir / repo_id.replace("/", "__")
            target_dir.mkdir(parents=True, exist_ok=True)

            # How big is this going to be? Ask the hub, not the filename.
            try:
                sizes = {r["filename"]: (r.get("size") or 0)
                         for r in list_repo_files(repo_id)}
                job.total_bytes = (int(sizes.get(filename) or 0) if filename
                                   else int(sum(sizes.values())))
            except Exception:
                job.total_bytes = 0        # unknown -> the UI shows a spinner, not a lie

            # hf_hub_download exposes no progress hook, so measure the disk.
            # Measure the TARGET, not the directory delta: a resumed job would
            # otherwise report 0 bytes for an almost-finished file, because the
            # already-downloaded part was on disk before this process started.
            def _target_bytes() -> int:
                """Bytes downloaded so far, measured where they actually land.

                huggingface_hub does NOT name its partial after the file: it
                writes hash-named blobs under
                    <dir>/.cache/huggingface/download/<hash>.<tok>.incomplete
                (several at once for chunked/xet transfers). Matching on the
                filename stem therefore always found nothing and the progress
                bar sat at 0 while gigabytes moved. Count the download cache
                plus any finished file instead.
                """
                tot = 0
                cache = target_dir / ".cache" / "huggingface" / "download"
                try:
                    for f in cache.rglob("*.incomplete"):
                        try:
                            tot += f.stat().st_size
                        except OSError:
                            continue
                except OSError:
                    pass
                if filename:
                    f = target_dir / Path(filename).name
                    try:
                        if f.is_file():
                            tot += f.stat().st_size
                    except OSError:
                        pass
                else:
                    tot += _dir_bytes(target_dir)
                return tot

            def _watch() -> None:
                while not stop.wait(1.0):
                    job.done_bytes = _target_bytes()
            threading.Thread(target=_watch, name=f"dlwatch-{key}",
                             daemon=True).start()
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            proc = ctx.Process(target=_download_worker,
                               args=(repo_id, filename, str(target_dir),
                                     s.hf_token or None, q),
                               daemon=True)
            proc.start()
            _PROCS[key] = proc
            proc.join()                       # cancel()/pause() terminates it from outside
            if _PAUSED.pop(key, False):
                raise _Paused()
            if _CANCELLED.pop(key, False):
                raise _Cancelled()
            try:
                kind, files, payload = q.get_nowait()
            except Exception:
                raise RuntimeError(
                    f"download process exited {proc.exitcode} without reporting")
            if kind == "error":
                raise RuntimeError(payload)
            job.files, job.dest = files, payload
            job.status = "done"
            if job.total_bytes:
                job.done_bytes = job.total_bytes   # land exactly on 100%
            from . import registry
            registry.invalidate()      # new files appear without waiting for TTL
        except _Cancelled:
            job.status = "cancelled"
            job.error = "cancelled by operator"
        except _Paused:
            job.status = "paused"
            job.error = ""
        except Exception as exc:  # noqa: BLE001 — surface any hub error to the caller
            job.status = "error"
            job.error = f"{type(exc).__name__}: {exc}"
        finally:
            stop.set()
            _PROCS.pop(key, None)
        _save()

    threading.Thread(target=_run, name=f"dl-{key}", daemon=True).start()
    return job


def repo_id_for_path(path: str) -> str | None:
    """Best-effort HF repo id for a local model file.

    Two layouts on this box, both typed rather than guessed:
      models/<org>__<repo>/file.gguf        -> org/repo   (our downloader)
      .cache/lm-studio/models/<org>/<repo>/ -> org/repo   (LM Studio's tree)
    Returns None rather than a wrong guess when neither shape matches.
    """
    try:
        p = Path(path)
    except (TypeError, ValueError):
        return None
    parent = p.parent
    if "__" in parent.name:
        org, _, repo = parent.name.partition("__")
        if org and repo:
            return f"{org}/{repo}"
    gp = parent.parent
    if gp.name and gp.name not in ("models", "", "/") and parent.name:
        return f"{gp.name}/{parent.name}"
    return None


def fetch_model_card(repo_id: str) -> str:
    """The repo's README.md — the text a human reads on the model page."""
    s = get_settings()
    path = hf_hub_download(repo_id=repo_id, filename="README.md",
                           repo_type="model", token=s.hf_token or None)
    return Path(path).read_text(encoding="utf-8", errors="replace")


def forget(repo_id: str, filename: str | None = None) -> dict:
    """✕ on a download: cancel it if running, remove it from the list either way.

    A running job is KILLED, not detached -- the transfer happens in a child
    process precisely so terminate() means something. Its half-written
    .incomplete blob is removed too, because a cancelled partial is dead weight
    and the operator asked for the download to stop, not to linger.

    COMPLETED files are never touched. Tidying a list must not delete data.
    """
    key = _job_key(repo_id, filename)
    with _LOCK:
        job = _JOBS.get(key)
    was_live = bool(job) and job.status in ("queued", "downloading")

    killed = False
    if was_live:
        _CANCELLED[key] = True
        proc = _PROCS.get(key)
        if proc is not None:
            try:
                proc.terminate()
                proc.join(timeout=8)
                if proc.is_alive():
                    proc.kill()          # it ignored TERM; do not leave it running
                    proc.join(timeout=5)
                killed = True
            except Exception:
                killed = False
        # drop the partial blob, never a finished file
        try:
            s = get_settings()
            d = s.models_dir / repo_id.replace("/", "__")
            stem = Path(filename).name if filename else ""
            for f in d.rglob("*.incomplete"):
                if not stem or stem in f.name:
                    f.unlink(missing_ok=True)
        except OSError:
            pass

    with _LOCK:
        _JOBS.pop(key, None)
        _PROCS.pop(key, None)
        _CANCELLED.pop(key, None)
    # _save() takes _LOCK itself, so it MUST be called after releasing it --
    # threading.Lock is not reentrant and calling it inside deadlocked the
    # whole server (found 2026-09-07, the hard way).
    _save()
    if job is None:
        return {"removed": False, "reason": "no such job"}
    return {"removed": True, "was_active": was_live, "cancelled": killed,
            "note": ("download cancelled and the partial file removed"
                     if was_live else "removed from the list; the file on disk is kept")}


def pause(repo_id: str, filename: str | None = None) -> dict:
    """Pause a running download: terminate the child but KEEP the partial, so
    continue() picks up where it stopped. Unlike forget(), nothing on disk is
    removed and the job stays in the list, marked paused."""
    key = _job_key(repo_id, filename)
    with _LOCK:
        job = _JOBS.get(key)
    if job is None or job.status not in ("queued", "downloading"):
        return {"paused": False, "reason": "not running"}
    _PAUSED[key] = True
    proc = _PROCS.get(key)
    if proc is not None:
        try:
            proc.terminate()
            proc.join(timeout=8)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        except Exception:
            pass
    return {"paused": True}


def resume(repo_id: str, filename: str | None = None) -> DownloadJob | None:
    """Continue a paused (or errored/cancelled) download from its partial.
    Re-enters start_download with _resume so hf_hub_download resumes the
    .incomplete blobs over HTTP instead of starting from zero."""
    key = _job_key(repo_id, filename)
    with _LOCK:
        job = _JOBS.get(key)
    if job is None:
        return None
    if job.status in ("downloading", "queued"):
        return job
    return start_download(repo_id, filename, _resume=True)


def job_status(repo_id: str, filename: str | None = None) -> DownloadJob | None:
    return _JOBS.get(_job_key(repo_id, filename))


def all_jobs() -> list[DownloadJob]:
    return list(_JOBS.values())
