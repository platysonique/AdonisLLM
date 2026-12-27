"""AdonisLLM FastAPI application — the OpenAI-compatible server surface.

Model lifecycle is explicit: nothing loads automatically. The operator loads a
model onto a chosen engine (or 'auto'); chat routes to whichever engine holds
it. OpenAI clients that want JIT loading opt in with x_adonis_autoload.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import time
import secrets
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (FileResponse, JSONResponse, PlainTextResponse,
                               StreamingResponse)
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..config import ROOT, get_settings, reload as reload_settings
from ..engines.base import (EngineCapabilityError, EngineError,
                            GenerationRequest)
from ..engines.router import (_ENGINE_FACTORIES, available_engines, get_engine,
                              is_remote, live_engines,
                              plan, select_engine)
from ..brain import projects as prompt_projects
from ..models import vram_profile
from . import logbuf
from . import hot
from . import updates
from ..brain import prompt_tools
from ..brain import shelf as tool_shelf
from ..brain import stores as memory_stores
from ..brain import devices as fp_devices
from ..brain import context_policy
from ..models import aliases, downloader, last_load, prefs, registry
from ..brain import params_meta
from ..models.hardware import detect as detect_hw
from .schemas import MemoryAdd, StoreCreate, StoreSettingsPatch
from .schemas import (
    CompletionRequest,
    DetokenizeRequest,
    ExpandPreview,
    ProjectCreate,
    RefMove,
    RefSave,
    SystemSave,
    RerankRequest,
    TokenizeRequest,
    ChatCompletionRequest,
    DownloadRequest,
    EmbeddingsRequest,
    model_card,
)

# Extra scan paths — existing model stores on this box (discovery day one).
_EXTRA_MODEL_PATHS = [
    "~/.cache/lm-studio/models",
    "~/.config/anythingllm-desktop/storage/models",
    "~/Downloads",
]

_ENGINE_CHOICES = ("auto", *_ENGINE_FACTORIES)


class LoadRequest(BaseModel):
    model_id: str
    engine: str = "auto"           # auto | llamacpp_sycl | llamacpp_vulkan | llamacpp_cpu
    threads: int | None = None     # llamacpp_cpu only; default 12 (measured peak)
    ctx: int | None = None
    gpu_layers: int | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    draft_model: str | None = None  # speculative / MTP draft
    pooling: str | None = None      # embeddings pooling (last|mean|cls|none)
    reasoning_format: str | None = None   # auto|deepseek|none — <think> handling
    reasoning: str | None = None          # on|off|auto — flips the template switch
    reasoning_effort: str | None = None   # minimal|low|medium|high|xhigh|max
    reasoning_budget: int | None = None   # thinking tokens: -1 none, 0 immediate
    chat_template: str | None = None      # named built-in template override
    chat_template_file: str | None = None # custom Jinja template path
    chat_template_kwargs: str | None = None
    force: bool = False             # override the VRAM budget guard
    # PER-MODEL PREFERENCES (operator law 2026-09-19: no bindings). Set before
    # the model starts; `remember` says which of them survive to the next load.
    model_id_as: str | None = None   # the name apps ask for; blank = the file id
    parallel: int | None = None      # slots on one child (-np); 2 = fold-and-flip on one server
    kv_unified: bool | None = None   # one pool of cells for all slots (-kvu); off = each slot its own
    decode_backend: str | None = None  # kaimera only: "sycl" = two SYCL children (talker imports over Level Zero); default Vulkan talker
    kaimera_build: str | None = None   # kaimera only: "hold" (default when built) = her voice's hold gate + step three, "s3" = step three, "live" = the old pair; else env ADONISLLM_KAIMERA_BUILD
    prosys: str | None = None        # prompt system, "none"/"" = none
    memory: str | None = None        # memory store,  "none"/"" = none
    # MANAGED CONTEXT (operator spec 2026-09-22). The model keeps itself inside
    # its own window: the head is pinned, the rest rolls, and a growing thread
    # is condensed rather than refused.
    manage_context: bool = False
    reserve_tokens: int | str | None = None   # None/"auto" = measure the head
    remember: dict[str, bool] = {}   # {"model_id_as": true, "prosys": true, ...}


class UnloadRequest(BaseModel):
    engine: str | None = None      # None = unload every engine


class SettingsUpdate(BaseModel):
    hf_token: str | None = None
    # Which loaded model writes the condensed note for managed models. A serving
    # id, or "" for "the model condenses itself". A setting with no way to set it
    # is a setting that does not exist.
    condense_with: str | None = None


class FilesRequest(BaseModel):
    repo_id: str


class AliasRequest(BaseModel):
    alias: str
    model_id: str


class AliasPatch(BaseModel):
    new_alias: str | None = None    # rename (target kept)
    model_id: str | None = None     # repoint to a different model
    hot_swap: bool = False          # if repointing and the old target is loaded,
                                    # load the new target on that same engine


log = logging.getLogger("adonisllm")   # the module logger unload_model already assumed

_ALERTS: list[dict] = []          # newest last; small on purpose
_ALERTS_MAX = 20


def _alert(kind: str, text: str, **extra) -> None:
    """Record something the OPERATOR needs to see, not just the log.

    2026-09-06: a client configured for a larger window than the model held
    retried on a 40s timer for an entire evening. The server knew both numbers
    the whole time and said nothing on screen. Diagnostics belong in the app.
    """
    import time as _t
    row = {"kind": kind, "text": text, "at": int(_t.time()), **extra}
    for i, r in enumerate(_ALERTS):
        if r.get("kind") == kind and r.get("text") == text:
            _ALERTS[i] = {**row, "count": r.get("count", 1) + 1}
            return
    _ALERTS.append({**row, "count": 1})
    del _ALERTS[:-_ALERTS_MAX]


def _header_bool(raw: str | None) -> bool | None:
    """Parse an X-Adonis-* boolean header. None = absent or unrecognised.

    Deliberately forgiving: this value is typed by hand into an editor's
    "custom headers" box, so 1/yes/on are accepted alongside true.
    """
    if raw is None:
        return None
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return None


def _persist_env(key: str, value: str) -> None:
    """Write KEY=value into the project .env (gitignored), replacing any prior."""
    env_path = ROOT / ".env"
    lines: list[str] = []
    if env_path.exists():
        lines = [l for l in env_path.read_text().splitlines()
                 if not l.startswith(f"{key}=")]
    lines.append(f"{key}={value}")
    env_path.write_text("\n".join(lines) + "\n")


def _serving_map() -> dict[str, str]:
    """engine name -> the Model ID it is answering to, for loaded engines.

    The id is the engine's `serving_id` when the operator set one, else the
    model's own file id. This is the ONLY place ids are resolved now -- there is
    no binding table (operator law 2026-09-19).
    """
    out = {}
    for e in available_engines():
        if not e["loaded_model"]:
            continue
        eng = get_engine(e["name"])
        out[e["name"]] = (", ".join(getattr(eng, "serving_ids", None) or [])
                          or getattr(eng, "serving_id", "") or
                          Path(e["loaded_model"]).stem)   # every name it answers to, comma-separated
    return out


def _loaded_map() -> dict[str, str]:
    """engine name -> loaded model path, for engines holding a model."""
    out = {}
    for e in available_engines():
        if e["loaded_model"]:
            out[e["name"]] = e["loaded_model"]
    return out


def _engine_holding(model_path: str):
    for name, path in _loaded_map().items():
        if path == model_path:
            return get_engine(name)
    return None


def _gpu_weight_bytes(size_bytes: int, ngl, n_layers: int) -> int:
    """Weights actually resident in VRAM for a given -ngl (n_gpu_layers).
    Full offload or unknown layer count -> whole model (conservative); a partial
    -ngl -> proportional slice; ngl <= 0 -> nothing on the GPU."""
    if not n_layers or ngl is None or ngl >= n_layers + 1:   # +1 = output layer
        return size_bytes
    if ngl <= 0:
        return 0
    return int(size_bytes * ngl / (n_layers + 1))


def _engine_vram_need(size_bytes: int, n_layers: int, engine: str,
                      main_ngl, prefill_ngl, overhead: int) -> int:
    """VRAM a load will occupy: one resident weight copy per backend child that
    keeps layers on the GPU, plus per-copy ctx/kv/activation overhead. Kaimera
    runs two children (SYCL prefill + Vulkan decode); each copy is scaled by how
    many layers THAT child actually offloads, so a partial prefill costs less."""
    if engine.startswith("kaimera"):
        decode = _gpu_weight_bytes(size_bytes, main_ngl, n_layers)
        if get_settings().kaimera_shared_weights:
            # v3: ONE shared weight copy AND one shared KV cache serve both
            # children; each child still carries its own compute buffers/runtime.
            return decode + 2 * overhead
        prefill = _gpu_weight_bytes(size_bytes, prefill_ngl, n_layers)
        copies = (1 if decode else 0) + (1 if prefill else 0)
        return decode + prefill + max(1, copies) * overhead
    return _gpu_weight_bytes(size_bytes, main_ngl, n_layers) + overhead


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="AdonisLLM", version=__version__,
                  description="Server-first, Intel Arc-native, OpenAI-compatible LLM engine.")
    app.add_middleware(
        CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(hot.InFlight)      # counts requests being answered: a code load waits for none

    async def _scan():
        return await run_in_threadpool(registry.scan, _EXTRA_MODEL_PATHS)

    async def _get_model(model_id: str):
        # Nicknames resolve first, then the registry (cold scans off the loop).
        target = aliases.resolve(model_id)
        if target:
            model_id = target
        return await run_in_threadpool(registry.get, model_id, _EXTRA_MODEL_PATHS)

    @app.middleware("http")
    async def _api_key_gate(request, call_next):
        """Enforce api_keys on the OpenAI surface.

        Until now `api_keys` was configurable and REPORTED as
        api_key_required, but nothing ever checked it -- the declaration was a
        lie waiting to be believed. Now setting a key actually closes /v1/*.

        Scope is deliberate and stated: only /v1/* is gated. The console and
        /admin/* stay open because the UI is a browser page with no key to
        send, and locking the operator out of his own machine remotely is the
        worse failure. /admin is protected by not being exposed, not by this.
        """
        keys = get_settings().api_keys
        if keys and request.url.path.startswith("/v1/"):
            sent = (request.headers.get("authorization", "") or "")
            if sent.lower().startswith("bearer "):
                sent = sent[7:]
            sent = sent.strip() or request.headers.get("x-api-key", "").strip()
            if sent not in keys:
                return JSONResponse(status_code=401, content={"error": {
                    "message": "invalid or missing API key",
                    "type": "invalid_request_error"}})
        return await call_next(request)

    @app.on_event("startup")
    async def _warm():
        logbuf.install()          # in-app log tail; see server/logbuf.py
        await _scan()
        resumed = await run_in_threadpool(downloader.restore_and_resume)
        if resumed:
            print(f"downloads resumed from last run: {resumed}")
        from ..models import locations as _loc
        await run_in_threadpool(_loc.restore)   # mark imports interrupted mid-copy as errors

    @app.on_event("shutdown")
    async def _reap_children():
        """Terminate every child we started. An orphaned llama-server keeps
        its port and makes the NEXT server's load look successful."""
        for eng in live_engines():
            try:
                await eng.unload()
            except (EngineError, OSError) as e:
                print(f"shutdown: {eng.name} did not stop cleanly: {e}")

    # --- UI -------------------------------------------------------------
    _ui_index = Path(__file__).resolve().parent.parent / "ui" / "static" / "index.html"

    # THE NEW INTERFACE IS IN PLACE (his order 2026-12-21: «and i want the new interface in place now»).
    # index.html IS the new layout (it was next.html while it was a preview). The console that was at /ui
    # until then is not removed: its file is old.html, at /ui/old. /ui/next keeps working, so a link
    # saved while the new layout was a preview still opens.
    _ui_next = _ui_index
    _ui_old = _ui_index.parent / "old.html"

    @app.get("/ui/next")
    async def ui_next():
        return FileResponse(_ui_next, media_type="text/html",
                            headers={"Cache-Control": "no-store, must-revalidate"})

    # A test page, not a feature («lets to a quick test on the qr and bluetooth, create it and give me the
    # link», 2026-12-21): can this browser reach a phone by QR code and Bluetooth, and does the phone hand
    # back a secret after a fingerprint. It runs in the browser only; it reads and writes nothing here.
    _ui_passkey_test = _ui_index.parent / "passkey-test.html"

    @app.get("/ui/passkey-test")
    async def ui_passkey_test():
        return FileResponse(_ui_passkey_test, media_type="text/html",
                            headers={"Cache-Control": "no-store, must-revalidate"})

    # The same test with OUR OWN QR code («UM, YEAH IT DOES. you fucking download a qrcode maker.»): the
    # phone scans it and opens this machine directly, with no relay and no internet. server/pair_test.py
    # carries plain yes/no lines from the phone's page to the computer's page and nothing else.
    _ui_passkey_phone = _ui_index.parent / "passkey-test-phone.html"

    @app.get("/ui/passkey-test/phone")
    async def ui_passkey_test_phone():
        return FileResponse(_ui_passkey_phone, media_type="text/html",
                            headers={"Cache-Control": "no-store, must-revalidate"})

    @app.post("/admin/passkey-test/start")
    async def passkey_test_start(body: dict = Body(default={})):
        from . import lan, pair_test
        found, problems = await lan.my_addresses()
        try:
            return await run_in_threadpool(pair_test.start, str(body.get("origin") or ""), found,
                                           get_settings().port, problems)
        except ImportError:
            raise HTTPException(503, "the QR code maker (segno) is not installed in this server's Python")

    @app.post("/admin/passkey-test/report")
    async def passkey_test_report(body: dict = Body(default={})):
        from . import pair_test
        if not pair_test.report(str(body.get("ticket") or ""), body.get("title"), body.get("lines")):
            raise HTTPException(404, "this test code is not known or has run out: show a new one on the computer")
        return {"ok": True}

    @app.get("/admin/passkey-test/status")
    async def passkey_test_status(ticket: str = ""):
        from . import pair_test
        return pair_test.status(ticket)

    @app.get("/ui")
    async def ui():
        # no-store: the console is edited in place and a cached copy silently
        # shows OLD controls after a change — the edit lands on disk, the
        # browser keeps serving yesterday's markup, and it reads as "the fix
        # did not work". Never cache it.
        return FileResponse(_ui_index, media_type="text/html",
                            headers={"Cache-Control": "no-store, must-revalidate"})

    @app.get("/ui/old")
    async def ui_old():
        return FileResponse(_ui_old, media_type="text/html",
                            headers={"Cache-Control": "no-store, must-revalidate"})

    # --- liveness / server info ----------------------------------------
    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "adonisllm", "version": __version__}

    @app.get("/admin/server")
    async def server_info():
        st = get_settings()
        hw = detect_hw()
        arc = hw.primary_arc
        return {
            "name": "AdonisLLM", "version": __version__,
            "host": st.host, "port": st.port,
            "base_url": f"http://{st.host}:{st.port}",
            "openai_base_url": f"http://{st.host}:{st.port}/v1",
            "api_key_required": bool(st.api_keys),
            "models_dir": str(st.models_dir),
            "hf_token_set": bool(st.hf_token),
            "gpu": arc.name if arc else None,
            "vram_mb": arc.vram_mb if arc else None,
            "dispatch_bound": hw.dispatch_profile().dispatch_bound,
            "loaded": _loaded_map(),
        }

    @app.get("/")
    async def root():
        return await server_info()

    def _adonis_unit_active() -> bool:
        """True when we run under the `adonisllm` systemd user unit — then a
        plain SIGTERM is futile (Restart=always resurrects us in 5s), so stop
        the UNIT instead."""
        try:
            return subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                                   "adonisllm"], timeout=3).returncode == 0
        except Exception:
            return False

    _LAUNCHER = str(Path(__file__).resolve().parents[2] / "run-adonisllm.sh")

    @app.post("/admin/shutdown")
    async def shutdown_server():
        """Stop the whole AdonisLLM server from the console.

        SIGTERM to ourselves so uvicorn shuts down GRACEFULLY -- that fires the
        shutdown event above, which unloads every engine child. Hard-killing
        instead would orphan llama-server children that keep squatting their
        ports and make the NEXT server's load look successful.
        The response is sent first, then the signal, so the browser is told
        what happened instead of just seeing the connection drop.
        """
        engines = list(_loaded_map())
        pid = os.getpid()
        supervised = _adonis_unit_active()

        async def _stop():
            await asyncio.sleep(0.3)      # let the response reach the browser
            if supervised:
                subprocess.Popen(["systemctl", "--user", "--no-block", "stop",
                                  "adonisllm"], start_new_session=True)
            else:
                os.kill(pid, signal.SIGTERM)

        asyncio.get_running_loop().create_task(_stop())
        return {"stopping": True, "pid": pid, "supervised": supervised,
                "unloading": engines}

    @app.post("/admin/server/restart")
    async def restart_server():
        """Restart the whole server from the console — the reliable button."""
        engines = list(_loaded_map())
        pid = os.getpid()
        supervised = _adonis_unit_active()

        async def _restart():
            await asyncio.sleep(0.3)
            if supervised:
                subprocess.Popen(
                    ["bash", "-c",
                     "systemctl --user reset-failed adonisllm 2>/dev/null; "
                     "systemctl --user --no-block restart adonisllm"],
                    start_new_session=True)
            else:
                script = (f"sleep 0.5; kill -TERM {pid} 2>/dev/null; "
                          f"for i in $(seq 1 40); do kill -0 {pid} 2>/dev/null "
                          f"|| break; sleep 0.5; done; kill -KILL {pid} 2>/dev/null; "
                          f"exec '{_LAUNCHER}'")
                subprocess.Popen(["setsid", "bash", "-lc", script],
                                 start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 stdin=subprocess.DEVNULL)

        asyncio.get_running_loop().create_task(_restart())
        return {"restarting": True, "pid": pid, "supervised": supervised,
                "unloading": engines}

    # --- settings -------------------------------------------------------
    @app.post("/admin/settings")
    async def update_settings(body: SettingsUpdate):
        if body.hf_token is not None:
            _persist_env("ADONIS_HF_TOKEN", body.hf_token.strip())
            reload_settings()
        if body.condense_with is not None:
            _persist_env("ADONIS_CONDENSE_WITH", body.condense_with.strip())
            reload_settings()
        st = get_settings()
        return {"hf_token_set": bool(st.hf_token),
                "condense_with": st.condense_with}

    # --- OpenAI: models -------------------------------------------------
    @app.get("/v1/models")
    async def list_models():
        loaded = set(_loaded_map().values())
        cards = [
            model_card(m.id, {
                "arch": m.architecture or m.family, "quant": m.quant,
                "size_bytes": m.size_bytes, "context_length": m.context_length,
                "fits_vram": m.fits_vram, "state": "loaded" if m.path in loaded else "not-loaded",
            })
            for m in await _scan()
        ]
        by_id = {m.id: m for m in await _scan()}
        for alias, target in aliases.all_aliases().items():
            m = by_id.get(target)
            if m:
                cards.append(model_card(alias, {
                    "x_adonis_alias_of": m.id, "arch": m.architecture or m.family,
                    "quant": m.quant,
                    "state": "loaded" if m.path in loaded else "not-loaded",
                }))
        return {"object": "list", "data": cards}

    # --- admin: hardware / engines / models ----------------------------
    @app.get("/admin/hardware")
    async def hardware():
        return detect_hw().to_dict()

    @app.get("/admin/engines")
    async def engines():
        return {"engines": available_engines()}

    # WHAT A MODEL CAN DO (his order 2026-12-21: «can we create icons that show what a model can do? like
    # text, voice, vision, listen, and multimodal»). A running model is asked itself (its model server's
    # own "modalities"); one that is not running goes by what the vision/audio file beside it declares.
    _takes_seen: dict = {}

    async def _can_of(m, loaded_on: str | None) -> dict:
        import time as _time
        vision, listen, src = bool(m.mm_vision), bool(m.mm_audio), "files"
        if loaded_on:
            key, now = (loaded_on, m.path), _time.monotonic()
            hit = _takes_seen.get(key)
            if not hit or now - hit[0] > 30:
                from ..engines.router import engine_takes
                try:
                    hit = (now, await engine_takes(get_engine(loaded_on)))
                except Exception:
                    hit = None
                if hit:
                    _takes_seen[key] = hit
            if hit:
                vision, listen, src = bool(hit[1].get("vision")), bool(hit[1].get("audio")), "running"
        text = not (m.is_embedder or m.is_reranker)
        voice = bool(m.mm_speech)
        known = bool(loaded_on) or "this machine" in (m.location or "")
        return {"text": text, "vision": vision, "listen": listen, "voice": voice,
                "multimodal": vision or listen or voice, "from": src, "known": known}

    @app.get("/admin/models")
    async def admin_models(refresh: bool = False):
        if refresh:
            registry.invalidate()
        loaded = _loaded_map()
        models = []
        for m in await _scan():
            d = m.to_dict()
            d["loaded_on"] = next((n for n, p in loaded.items() if p == m.path), None)
            d["can"] = await _can_of(m, d["loaded_on"])
            d["aliases"] = aliases.aliases_for(m.id)
            from ..engines.base import Workload as _W
            rec, why = plan(m, _W.LATENCY)
            if is_remote(m.location):
                rec, why = m.location, f"kept on {m.location}: its file is not on this machine"
            d["recommended_engine"], d["recommended_reason"] = rec, why
            models.append(d)
        # Enrolled peers' models, grouped under each machine's name (Phase 2). Empty
        # unless peers are enrolled; a down peer is skipped. Console view only — these
        # are NOT added to /v1/models, since this machine cannot load a peer's file yet.
        try:
            from ..models import peers as _peers
            models.extend(await _peers.peer_models())
        except Exception:
            pass
        return {"models": models}

    @app.get("/admin/models/brief")
    async def admin_models_brief():
        """A light model list for peers to read: the static display fields and cheap
        capability flags only — no engine planning, capability probes, or /props calls,
        so a remote server can surface this machine's models fast and without side work.
        This is what fleet peers query (not the heavy /admin/models)."""
        out = []
        for m in await _scan():
            d = m.to_dict()
            vision, listen, voice = bool(m.mm_vision), bool(m.mm_audio), bool(m.mm_speech)
            d["can"] = {"text": not (m.is_embedder or m.is_reranker), "vision": vision,
                        "listen": listen, "voice": voice,
                        "multimodal": vision or listen or voice, "from": "files",
                        "known": "this machine" in (m.location or "")}
            out.append(d)
        return {"models": out}

    @app.get("/admin/models/details")
    async def model_details(id: str):
        """The inside view of one model (his order 2026-12-21: «a "Details" button that gives you the most
        transparent yet easy to understand inside view of the model»): what its file says about itself and
        is made of (models/inspect.py), the vision/audio files beside it, and, while it is running, what
        the engine holding it reports."""
        from ..models import inspect as model_inspect
        m = await _get_model(id)
        if not m:
            raise HTTPException(status_code=404, detail=f"model {id!r} not found")
        loaded_on = next((n for n, pth in _loaded_map().items() if pth == m.path), None)
        out = {"id": m.id, "location": m.location, "loaded_on": loaded_on, "can": await _can_of(m, loaded_on)}
        here = Path(m.path)
        if not here.exists():
            out["note"] = (f"This model's file is on {m.location}, not on this machine, so its inside "
                           "cannot be read from here.")
        else:
            try:
                out.update(await run_in_threadpool(model_inspect.inspect, m.path))
            except (ValueError, OSError, model_inspect.struct.error) as ex:
                out["note"] = f"The file could not be read as a model: {ex}"
            beside = []
            for f in sorted(here.parent.glob("*.gguf")):
                if f.name.lower().startswith("mmproj"):
                    flags = await run_in_threadpool(registry._mm_flags, f)
                    beside.append({"file": f.name, "bytes": f.stat().st_size, **flags})
            out["beside"] = beside
        if loaded_on:
            row = next((e for e in available_engines() if e.get("name") == loaded_on), {})
            live = {k: row.get(k) for k in ("name", "loaded_ctx", "slots", "gpu_active", "last_decode_tps",
                                            "manage_context", "reserve_tokens", "serving_ids", "prosys",
                                            "memory_store", "context_shift") if row.get(k) is not None}
            try:
                eng = get_engine(loaded_on)
                child = getattr(eng, "_prefill", None) or eng
                port = getattr(child, "child_port", None) or getattr(child, "_port", None)
                if port:
                    import httpx
                    async with httpx.AsyncClient(timeout=5) as client:
                        pr = (await client.get(f"http://127.0.0.1:{port}/props")).json() or {}
                    live["engine_build"] = pr.get("build_info")
                    live["at_once"] = pr.get("total_slots")
                    live["takes"] = pr.get("modalities")
                    gen = pr.get("default_generation_settings") or {}
                    live["window_per_conversation"] = gen.get("n_ctx")
                    live["format_in_use_chars"] = len(pr.get("chat_template") or "")
            except Exception as ex:
                live["engine_note"] = f"the engine did not answer: {ex}"
            out["live"] = live
        return out

    @app.get("/admin/models/card")
    async def model_card_full(id: str):
        m = await _get_model(id)
        if not m:
            raise HTTPException(status_code=404, detail=f"model {id!r} not found")
        loaded = _loaded_map()
        d = m.to_dict()
        d["loaded_on"] = next((n for n, p in loaded.items() if p == m.path), None)
        d["aliases"] = aliases.aliases_for(m.id)
        return d

    # --- nicknames ------------------------------------------------------
    @app.get("/admin/aliases")
    async def list_aliases():
        return {"aliases": aliases.all_aliases()}

    @app.post("/admin/aliases")
    async def create_alias(body: AliasRequest):
        m = await _get_model(body.model_id)
        if not m:
            raise HTTPException(status_code=404,
                                detail=f"model {body.model_id!r} not found")
        try:
            aliases.set_alias(body.alias, m.id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"alias": body.alias.strip(), "model_id": m.id}

    @app.post("/admin/aliases/{alias}/opts")
    async def set_alias_opts(alias: str, body: dict):
        """Attach load settings to a nickname ({} strips them).

        Body is the same option names /admin/models/load takes, e.g.
        {"ctx": 98304}. This is what makes a role stable: every path that
        brings the model up -- autoload, the UI, a client -- gets it.
        """
        allowed = {"ctx", "gpu_layers", "cache_type_k", "cache_type_v",
                   "draft_model", "pooling", "reasoning_format", "reasoning",
                   "reasoning_effort", "reasoning_budget",
                   "chat_template", "chat_template_file", "chat_template_kwargs"}
        bad = set(body) - allowed
        if bad:
            raise HTTPException(status_code=400,
                                detail=f"unknown load option(s): {sorted(bad)}")
        try:
            aliases.set_opts(alias, body)
        except KeyError:
            raise HTTPException(status_code=404,
                                detail=f"alias {alias!r} not found") from None
        return {"alias": alias, "opts": body}

    @app.patch("/admin/aliases/{alias}")
    async def patch_alias(alias: str, body: AliasPatch):
        target = aliases.resolve(alias)
        if target is None:
            raise HTTPException(status_code=404, detail=f"alias {alias!r} not found")
        out = {"alias": alias, "model_id": target}
        if body.model_id is not None:
            m = await _get_model(body.model_id)
            if not m:
                raise HTTPException(status_code=404,
                                    detail=f"model {body.model_id!r} not found")
            old_m = await _get_model(target)
            aliases.set_alias(alias, m.id)
            out["model_id"] = m.id
            if body.hot_swap and old_m:
                eng = _engine_holding(old_m.path)
                if eng is not None:
                    try:
                        # keep the role's pin + the model's last-used settings —
                        # a bare load here dropped ctx to default on every swap
                        _o = {**last_load.for_model(m.id),
                              **(aliases.resolve_opts(alias)
                                 or aliases.opts_for_model(m.id) or {})}
                        _o = {k: v for k, v in _o.items()
                              if k != "engine" and v is not None}
                        await eng.load(m.path, **_o)     # same engine, new occupant
                        out["hot_swapped_on"] = eng.name
                    except EngineError as e:
                        raise HTTPException(status_code=503,
                                            detail=f"hot swap failed: {e}") from e
        if body.new_alias:
            try:
                if not aliases.rename(alias, body.new_alias):
                    raise HTTPException(status_code=404,
                                        detail=f"alias {alias!r} not found")
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            out["alias"] = body.new_alias.strip()
        return out

    @app.delete("/admin/aliases/{alias}")
    async def delete_alias(alias: str):
        if not aliases.remove(alias):
            raise HTTPException(status_code=404, detail=f"alias {alias!r} not found")
        return {"removed": alias}

    # --- model lifecycle (explicit — never automatic) -------------------
    def _record_vram(engine, model_id: str, ctx: int | None, cache_k: str | None) -> None:
        """Note what this load actually cost, so the sizer stops guessing.

        Measured, never derived: the textbook KV formula overestimates this
        fleet ~2x (see models/vram_profile.py). Best-effort only -- telemetry
        must never be able to fail a load.
        """
        try:
            used = engine.vram_used_mb()
            if used:
                vram_profile.record(model_id, int(ctx or get_settings().default_ctx),
                                    int(used), cache_k or "q8_0")
        except Exception:
            pass

    async def _warmup(engine, model_id: str) -> dict | None:
        """Run one tiny generation so the FIRST real message is not the one that
        pays for the cold start.

        Loading maps the weights; it does not build the KV cache, touch the
        sampler, or compile whatever the backend compiles on first use. Without
        this the user's opening message eats all of that and just sits there.
        Doing it here moves the wait into the load, where a spinner is expected.

        Never fatal: a model that will not warm can still serve, so a failure is
        reported alongside the load rather than turned into a load error.
        """
        if not get_settings().warmup:
            return None
        from ..engines.base import ChatMessage, GenerationRequest, SamplingParams
        t0 = time.monotonic()
        try:
            req = GenerationRequest(
                model=model_id,
                messages=[ChatMessage(role="user", content="hi")],
                sampling=SamplingParams(max_tokens=1, temperature=0.0),
            )
            await asyncio.wait_for(engine.generate(req),
                                   timeout=get_settings().warmup_timeout)
            return {"ok": True, "seconds": round(time.monotonic() - t0, 2)}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200],
                    "seconds": round(time.monotonic() - t0, 2)}

    def _pref(explicit: str | None, on_engine: str | None) -> str | None:
        """Explicit request value > what the model was started with > none.

        The none law survives the death of bindings: "none" or "" on the request
        force-disables even a preference the model was started with.
        """
        if explicit is not None:
            e = str(explicit).strip()
            return None if e.lower() in ("", "none") else e
        return on_engine or None

    def _prosys_for(engine, asked: str | None) -> str | None:
        """The ProSys of the name the request asked for, else the model's first one."""
        by = getattr(engine, "prosys_by_name", None) or {}
        return by[asked] if asked in by else getattr(engine, "prosys", None)

    def _none(v) -> str:
        """"" and the literal "none" both mean none -- the operator's none law."""
        v = (v or "").strip()
        return "" if v.lower() in ("", "none") else v

    def _apply_prefs(engine, body, model_id: str) -> None:
        """Stamp the live engine with this model's preferences, then persist the
        ones whose "Remember for next load" box was ticked."""
        # Several names, comma-separated (his order 2026-12-19): the model answers to each.
        # serving_id stays ONE name (the first) for every reader that compares it whole.
        _ids = prefs.names(body.model_id_as)
        engine.serving_id = _ids[0] if _ids else None
        engine.serving_ids = _ids or None
        # Each name its own ProSys (his answer 2026-12-19): the ProSys box holds one entry per
        # name, comma-separated in the same order ("fleshyeti, Visus" with "lmv, visus"). A name
        # with no entry of its own gets the first one, as every name did before.
        _pros = [p.strip() for p in str(body.prosys or "").split(",")]
        engine.prosys = _none(_pros[0]) or None
        engine.prosys_by_name = {n: (_none(p) or None) for n, p in zip(_ids, _pros)} or None
        # Each name its own slot (his order 2026-12-19: «fucking fix it», on lmv and visus
        # wiping each other's read prompt out of the one slot they shared). Only when the
        # child was started with a slot for every name; Kaimera keeps its own slot rules.
        engine.slot_by_name = ({n: i for i, n in enumerate(_ids)}
                               if len(_ids) > 1 and not engine.name.startswith("kaimera")
                               and int(getattr(engine, "loaded_slots", 1) or 1) >= len(_ids)
                               else {})
        engine.memory_store = _none(body.memory) or None
        engine.manage_context = bool(body.manage_context)
        # A NEW LOAD IS A NEW HEAD. Engine objects outlive the models they hold,
        # so a reserve measured for the last model would otherwise be reported
        # against this one -- a number that looks measured and is not.
        engine.reserve_resolved = 0
        engine.reserve_note = None
        engine._head_fp = None
        engine.reserve_wanted = (body.reserve_tokens
                                 if body.reserve_tokens not in (None, "") else
                                 context_policy.AUTO)
        try:
            prefs.remember(model_id,
                           {"model_id_as": (body.model_id_as or "").strip(),
                            "prosys": _none(body.prosys),
                            "memory": _none(body.memory),
                            "manage_context": ("1" if body.manage_context else ""),
                            "reserve_tokens": ("" if body.reserve_tokens in (None, "")
                                               else str(body.reserve_tokens))},
                           body.remember or {})
        except OSError as exc:          # never fail a load over a preference file
            log.warning("could not save preferences for %s: %s", model_id, exc)

    @app.post("/admin/models/load")
    async def load_model(body: LoadRequest):
        if body.engine not in _ENGINE_CHOICES:
            raise HTTPException(status_code=400,
                                detail=f"engine must be one of {_ENGINE_CHOICES}")
        # model_id="last": bring back the last-loaded model WITH the settings it
        # had. One explicit call restores the session after a restart.
        if body.model_id in ("last", "__last__"):
            _prev = last_load.last()
            if not _prev:
                raise HTTPException(status_code=404,
                                    detail="no previous load recorded yet")
            body.model_id = _prev["model_id"]
            for _k, _v in _prev.items():
                if _k == "model_id":
                    continue
                if _k == "engine":
                    if body.engine == "auto":
                        body.engine = _v
                elif getattr(body, _k, None) is None:
                    setattr(body, _k, _v)
        m = await _get_model(body.model_id)
        if not m:
            raise HTTPException(status_code=404, detail=f"model {body.model_id!r} not found")
        # A model kept only on the remote machine starts there: "auto" means the remote
        # engine, and an engine on this machine has no file to start.
        _auto = body.engine == "auto"
        if is_remote(m.location):
            if body.engine == "auto":
                body.engine = m.location
            elif not is_remote(body.engine):
                raise HTTPException(status_code=409, detail=(
                    f"{m.id} is kept on {m.location} now, not on this machine: start it on "
                    f"{m.location} (or Runs on: auto)"))
        # Settings stored on the nickname fill only the fields this request
        # left unset -- an explicit value in the body always wins.
        # by nickname first, then by the model it resolved to -- the UI loads
        # by real id, which used to lose the settings entirely.
        # The model's own saved preferences fill what the request left unset.
        # No binding table is consulted: a model carries its own settings.
        # A Model ID sent as "" is a blank he asked for (his words 2026-12-25: «shouldn't it
        # remember - blank?»): only a Model ID that was not sent at all takes the saved one.
        _saved = prefs.get(m.id)
        for _k in ("model_id_as", "prosys", "memory"):
            _given = getattr(body, _k, None)
            if (_given is None or (_given == "" and _k != "model_id_as")) and _saved.get(_k):
                setattr(body, _k, _saved[_k])

        # MODEL ID UNIQUENESS -- among LOADED models only, and blank is always
        # allowed because blank means "use the file id".
        _want = (body.model_id_as or "").strip()
        # A RELOAD is not a clash. Exclude the engine we are about to replace:
        # the one pinned in the request, and any engine already holding THIS
        # model. Without this, reloading a model to change its context was
        # refused by its own id.
        _mine = {n for n, p in _loaded_map().items() if p == m.path}
        if body.engine != "auto":
            _mine.add(body.engine)
        _serving = {n: sid for n, sid in _serving_map().items() if n not in _mine}
        _clash = prefs.id_clash(_want, _serving)
        if _clash:
            raise HTTPException(status_code=409, detail=prefs.CLASH_MESSAGE,
                                headers={"X-Adonis-Id-Held-By": _clash})

        _nick = aliases.resolve_opts(body.model_id) or aliases.opts_for_model(m.id)
        for _k, _v in _nick.items():
            if getattr(body, _k, None) is None:
                setattr(body, _k, _v)
        # Then what this model was LAST loaded with: a reload comes back the way
        # it was, instead of silently falling to default_ctx.
        for _k, _v in last_load.for_model(m.id).items():
            if _k == "engine":
                if body.engine == "auto":
                    body.engine = _v
            elif getattr(body, _k, None) is None:
                setattr(body, _k, _v)

        # "Let it choose" never replaces a different running model while a copy of the same
        # engine stands free (his words 2026-12-19: «i want multiple loads of same engines
        # damnit»). A pinned engine is his choice and is used as given.
        if _auto and body.engine != "auto":
            _held = _loaded_map()
            if _held.get(body.engine) not in (None, m.path) or get_engine(body.engine).is_loading:
                _fam = body.engine.rstrip("23")
                for _c in (_fam, _fam + "2", _fam + "3"):
                    if _c in _ENGINE_CHOICES and _held.get(_c) in (None, m.path) \
                            and not get_engine(_c).is_loading:
                        body.engine = _c
                        break

        _names = prefs.names(body.model_id_as)
        if len(_names) > 1 and body.parallel is None and not body.engine.startswith("kaimera"):
            body.parallel = len(_names)   # one slot per name; each gets its share of ctx

        # --- VRAM budget guard (skip with force=true) --------------------
        # Offload-aware: reserve only the weights that actually land in VRAM given
        # each engine's -ngl. Kaimera holds up to two copies (SYCL prefill + Vulkan
        # decode); lowering kaimera_prefill_gpu_layers shrinks the prefill copy so a
        # big model fits. See _gpu_weight_bytes / _engine_vram_need.
        # The processor lane holds nothing on the card, so the VRAM budget has
        # no opinion about it. Guarding it would refuse a load for the capacity
        # of a device it never touches.
        # The remote engine holds its model on the other machine's card, never on this one.
        if not body.force and not (
                body.engine.startswith("llamacpp_cpu") or is_remote(body.engine)):
            hw = detect_hw(); arc = hw.primary_arc
            if arc and arc.vram_mb and m.size_bytes:
                s = get_settings()
                OVERHEAD = 1200 * 1024 * 1024   # ctx/activations per resident copy
                prefill_ngl = s.kaimera_prefill_gpu_layers
                main_ngl = body.gpu_layers if body.gpu_layers is not None else s.default_gpu_layers
                committed = 0
                for name, path in _loaded_map().items():
                    if path == m.path:
                        continue                 # reload of same model
                    if getattr(get_engine(name), "remote", False):
                        continue                 # on the other machine's card
                    lm = await run_in_threadpool(registry.get, Path(path).stem, _EXTRA_MODEL_PATHS)
                    if not lm:
                        continue
                    committed += _engine_vram_need(
                        lm.size_bytes, getattr(lm, "n_layers", 0), name,
                        s.default_gpu_layers, prefill_ngl, OVERHEAD)
                need = _engine_vram_need(
                    m.size_bytes, getattr(m, "n_layers", 0), body.engine,
                    main_ngl, prefill_ngl, OVERHEAD)
                total = arc.vram_mb * 1024 * 1024
                free = total - committed
                if need > free:
                    idle = []
                    for e in available_engines():
                        if e["loaded_model"]:
                            idle.append(f"{e['name']} (idle {e.get('idle_seconds') or '?'}s)")
                    GiB = 1024 ** 3
                    why = ""
                    if body.engine.startswith("kaimera"):
                        nl = getattr(m, "n_layers", 0)
                        two_full = prefill_ngl is None or not nl or prefill_ngl >= nl + 1
                        why = (" (kaimera = 2 full GPU copies: SYCL prefill + Vulkan decode; "
                               "lower kaimera_prefill_gpu_layers to shrink the prefill copy)"
                               if two_full else
                               " (kaimera: Vulkan decode + partial SYCL prefill copy)")
                    raise HTTPException(status_code=409, detail=(
                        f"insufficient VRAM: need ~{need/GiB:.1f}GiB{why}, "
                        f"~{max(free,0)/GiB:.1f}GiB free of {total/GiB:.1f}GiB. "
                        f"Evictable: {', '.join(idle) or 'none'}. "
                        "Unload something or pass force=true."))
        opts = {k: v for k, v in {
            "ctx": body.ctx, "gpu_layers": body.gpu_layers,
            "cache_type_k": body.cache_type_k, "cache_type_v": body.cache_type_v,
            "draft_model": body.draft_model, "pooling": body.pooling,
            "reasoning_format": body.reasoning_format,
            "reasoning": body.reasoning,
            "reasoning_effort": body.reasoning_effort,
            "reasoning_budget": body.reasoning_budget,
            "threads": body.threads,
            "family": m.family,
            "model_id": m.id, "architecture": m.architecture,
            "has_chat_template": m.has_chat_template,
            "chat_template": body.chat_template,
            "chat_template_file": body.chat_template_file,
            "chat_template_kwargs": body.chat_template_kwargs,
            "parallel": body.parallel, "kv_unified": body.kv_unified,
            "decode_backend": body.decode_backend,
            "kaimera_build": body.kaimera_build,
        }.items() if v is not None}
        if m.is_reranker:
            opts["reranker"] = True
        elif m.is_embedder:
            opts["embedder"] = True
        # MANAGED CONTEXT must be known at LAUNCH: --context-shift is a startup
        # flag, not a per-request one, so the preference has to ride in opts
        # here rather than wait for _apply_prefs (which runs after load).
        if body.manage_context:
            opts["manage_context"] = True
            # The ctx/2 rule, enforced where the operator can act on it. An
            # explicit reserve is knowable now; "auto" is only known once a real
            # head arrives, so it is checked again per request below.
            try:
                _rv = int(body.reserve_tokens)
            except (TypeError, ValueError):
                _rv = 0
            _bad = context_policy.refuse_reserve(
                _rv, int(body.ctx or get_settings().default_ctx))
            if _rv and _bad:
                raise HTTPException(status_code=400, detail=_bad)

        if body.engine != "auto":
            # Pinned engine: no fallback — the honest error is the answer.
            engine = get_engine(body.engine)
            if not engine.is_available():
                raise HTTPException(status_code=503,
                                    detail=f"engine {engine.name} is not built/available")
            try:
                await engine.load(m.path, **opts)
            except EngineError as e:
                raise HTTPException(status_code=503,
                                    detail=f"{engine.name}: {e}") from e
            _apply_prefs(engine, body, m.id)
            _wu = await _warmup(engine, m.id)
            _record_vram(engine, m.id, body.ctx, body.cache_type_k)
            last_load.remember(m.id, engine.name, {**opts, "ctx": (
                body.ctx if body.ctx is not None else get_settings().default_ctx)})
            return {"loaded": m.id, "engine": engine.name, "path": m.path,
                    "template_reason": getattr(engine, "template_reason", None),
                    "warmup": _wu}

        # auto: the measurement-driven placement brain decides first (with a
        # citable reason); on runtime failure fall through the preference
        # chain and report every failure.
        from ..engines.base import Workload as _W
        chosen, reason = plan(m, _W.LATENCY)
        st = get_settings()
        errors: list[str] = []
        order = [chosen] + [n for n in st.engine_preference if n != chosen]
        for name in order:
            try:
                engine = get_engine(name)
            except KeyError:
                continue
            if not engine.is_available():
                continue
            try:
                await engine.load(m.path, **opts)
                _apply_prefs(engine, body, m.id)
                _wu2 = await _warmup(engine, m.id)
                _record_vram(engine, m.id, body.ctx, body.cache_type_k)
                last_load.remember(m.id, engine.name, {**opts, "ctx": (
                    body.ctx if body.ctx is not None else get_settings().default_ctx)})
                return {"loaded": m.id, "engine": engine.name, "path": m.path,
                        "routing_reason": (reason if engine.name == chosen
                                           else "fallback after: " + "; ".join(errors)),
                        "fallback_errors": errors or None,
                        "warmup": _wu2}
            except EngineError as e:
                errors.append(f"{name}: {e}")
        raise HTTPException(
            status_code=503,
            detail="no engine could load the model — " + ("; ".join(errors) or
                   "no engines available"))

    @app.post("/admin/context/preread")
    async def context_preread(body: dict):
        """Fire the fold pre-read NOW for the given messages (research trigger,
        2026-10-18): read them into the idle slot while the talker keeps talking.
        What the gap pre-read does by itself, made callable so the overlap can be
        measured on its own: a long reply streaming on one slot, this on the other.
        Returns the engine's own report (slot, tokens, seconds)."""
        from ..engines.base import GenerationRequest as _GR
        model = str(body.get("model") or "")
        msgs = _as_messages(body.get("messages") or [])
        if not model or not msgs:
            raise HTTPException(status_code=400, detail="model and messages are required")
        engine = await _resolve_engine(_GR(model=model, messages=msgs), autoload=False)
        if not hasattr(engine, "preread"):
            raise HTTPException(status_code=400, detail=f"{engine.name} has no pre-read")
        return await engine.preread(_GR(model=model, messages=msgs))

    @app.post("/admin/context/park")
    async def context_park(body: dict):
        """Step three of fold-and-flip (his RAM cell, 2026-10-18): compute the fold now
        and park it in RAM as bytes; the next request that starts with it swaps it
        into the talker's own cells. Research trigger, same body as /preread."""
        from ..engines.base import GenerationRequest as _GR
        model = str(body.get("model") or "")
        msgs = _as_messages(body.get("messages") or [])
        if not model or not msgs:
            raise HTTPException(status_code=400, detail="model and messages are required")
        engine = await _resolve_engine(_GR(model=model, messages=msgs), autoload=False)
        if not hasattr(engine, "park"):
            raise HTTPException(status_code=400, detail=f"{engine.name} has no RAM cell")
        return await engine.park(_GR(model=model, messages=msgs))

    @app.get("/admin/context/folds")
    async def list_folds(name: str | None = None):
        """What each managed model has folded away, and what the notes SAY.

        The notes are the only record of the turns they replaced -- they are the
        model's memory of its own conversation. Without this they existed only
        in process memory, so when a run answered "I don't have that
        conversation history" there was no way to tell whether the fact had been
        lost by the fold or merely not recognised by the model. A memory nobody
        can read is not a memory anyone can debug.
        """
        out = {}
        for eng_name, fold in _FOLD.items():
            if name and eng_name != name:
                continue
            out[eng_name] = {
                "notes": list(fold.notes),
                "covers_messages_1_to": fold.upto,
                "covered_tokens": fold.covered_tokens,
                "signature": fold.sig[:16],
            }
        return {"folds": out}

    @app.get("/admin/network/find")
    async def network_find(port: int | None = None):
        """Other AdonisLLM installs on the networks this machine is on (his order 2026-12-21: «i also
        want it to be able to find another install of itself on a network. so that we can make remote
        usage easily accessible to anyone.»). server/lan.py says how."""
        from . import lan as _lan
        return await _lan.find(port or get_settings().port)

    @app.get("/admin/network/here")
    async def network_here():
        """How another device reaches THIS install: its address on each network it is on."""
        from . import lan as _lan
        st = get_settings()
        out = await _lan.here(st.port, st.host)
        out["key_needed"] = bool(st.api_keys)
        return out

    @app.post("/admin/engines/{name}/role")
    async def engine_role(name: str, body: dict = Body(default={})):
        """Change a RUNNING model's ProSys or memory bank without starting it again (his words 2026-12-21:
        «some stuff that should be easily accessible... isnt. like changing prosys projects»). Until now
        both were set only by the Start dialog (_apply_prefs), so a change meant a reload. `prosys` /
        `memory`: the new one, "none" for none; a key left out is left as it is. `as`: which of the
        model's names the ProSys is for, when it answers to several; left out, it is for all of them.
        This changes what the model runs with NOW; what it starts with next time stays as saved."""
        try:
            eng = get_engine(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {name!r}") from None
        if not eng.loaded_model:
            raise HTTPException(status_code=409, detail="nothing is running there")
        body = body or {}
        if "prosys" in body:
            want = _none(body.get("prosys")) or None
            if want and not prompt_projects.get_project(want):
                raise HTTPException(status_code=404, detail=f"there is no ProSys named {want!r}")
            by = dict(getattr(eng, "prosys_by_name", None) or {})
            one = str(body.get("as") or "").strip()
            if one and by:
                if one not in by:
                    raise HTTPException(status_code=404, detail=f"this model does not answer to {one!r}")
                by[one] = want
                if one == (getattr(eng, "serving_id", None) or one):
                    eng.prosys = want
            else:
                by = {n: want for n in by}
                eng.prosys = want
            eng.prosys_by_name = by or None
        if "memory" in body:
            want = _none(body.get("memory")) or None
            if want and not memory_stores.store_exists(want):
                raise HTTPException(status_code=404, detail=f"there is no memory bank named {want!r}")
            eng.memory_store = want
        return {"engine": eng.name, "prosys": getattr(eng, "prosys", None),
                "prosys_by_name": getattr(eng, "prosys_by_name", None),
                "memory_store": getattr(eng, "memory_store", None)}

    @app.post("/admin/engines/{name}/clear_context")
    async def clear_context(name: str):
        """Start the conversation over WITHOUT reloading the model.

        Operator spec 2026-09-19. The weights stay mapped; only the accumulated
        KV goes. Instant, and nothing restarts.
        """
        try:
            eng = get_engine(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {name!r}") from None
        try:
            return await eng.clear_context()
        except AttributeError:
            raise HTTPException(status_code=400, detail=(
                f"{name} cannot clear its context without a reload")) from None
        except EngineError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

    @app.get("/admin/engines/{name}/pool")
    async def engine_pool(name: str):
        """Where the held conversations sit in the engine's shared pool: per slot the cells in
        use, the highest cell in use, and the dead span under it. Reads only."""
        try:
            eng = get_engine(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {name!r}") from None
        if not hasattr(eng, "pool_report"):
            raise HTTPException(status_code=400, detail=f"{name} has no shared pool to report")
        return await eng.pool_report()

    @app.post("/admin/engines/{name}/tidy")
    async def engine_tidy(name: str, body: dict = Body(default={})):
        """The live tidy, on request: move held conversations down into the lowest free cells.
        `min_dead` (how many dead cells make it worth running) must be given; it has no value
        of its own here."""
        try:
            eng = get_engine(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {name!r}") from None
        if not hasattr(eng, "tidy"):
            raise HTTPException(status_code=400, detail=f"{name} has no shared pool to tidy")
        md = (body or {}).get("min_dead")
        if not isinstance(md, int) or isinstance(md, bool) or md < 0:
            raise HTTPException(status_code=400, detail="min_dead (a whole number, 0 or more) must be given")
        return await eng.tidy(md)

    @app.get("/admin/bench/prompt")
    async def bench_prompt():
        """The standard bench: an input big enough to time, an output worth
        grading. See brain/bench.py for why both halves matter."""
        from ..brain import bench as _b
        return {"system": _b.SYSTEM, "prompt": _b.PROMPT,
                "chars": len(_b.PROMPT), "tokens_estimate": len(_b.PROMPT) // 4,
                "answer": _b._ANSWER}

    @app.post("/admin/bench/grade")
    async def bench_grade(body: dict = Body(...)):
        """Score one answer. Speed alone is a vanity number."""
        from ..brain import bench as _b
        g = _b.grade(str((body or {}).get("answer") or ""))
        return {"summary": _b.summary(g), **g.__dict__}

    # ---- THE MODEL TEST (his order 2026-12-06): the Test Model button. A running model answers the
    # ProSysTest questions and actions through this server's own chat route; brain/modeltest.py runs and grades.
    @app.post("/admin/modeltest/start")
    async def modeltest_start(body: dict = Body(...)):
        from ..brain import modeltest as _mt
        name = str((body or {}).get("engine") or "")
        try:
            eng = get_engine(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {name!r}") from None
        if not eng.loaded_model:
            raise HTTPException(status_code=409, detail="start the model first: the test runs on a running model")
        model = getattr(eng, "serving_id", None) or eng.loaded_model
        # The model is tested on ITS OWN published sampling (the same tiers as /admin/models/params:
        # the GGUF's general.sampling.*, the repo's generation_config.json, the vendor family card),
        # never forced to temperature 0: greedy decoding makes Qwen-family models loop (their own card
        # says so), and that is not the model anyone uses (found 2026-12-06 on the Literotica run).
        sampling, source = {}, "none published: the server's defaults"
        m = await _get_model(Path(str(eng.loaded_model)).stem)
        if m is not None:
            from ..brain.families import suggested_params
            from ..models.registry import read_gguf_metadata
            meta = await run_in_threadpool(read_gguf_metadata, Path(m.path))
            sampling, source = suggested_params(m.family, meta, str(Path(m.path).parent))
        # His suites (2026-12-20): full suite, questions, tool use, vision, puzzles. Vision only for a
        # model that can see: one started with its vision file (mmproj).
        from ..engines.router import engine_sees
        try:
            return _mt.start(model, name, _loaded_ctx_for(eng), str(eng.loaded_model),
                             dict(sampling or {}), str(source),
                             suite=str((body or {}).get("suite") or "full"), vision=engine_sees(eng),
                             count=int((body or {}).get("count") or 0) or None,
                             items_wanted=(body or {}).get("items") or None)
        except RuntimeError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.post("/admin/modeltest/stop")
    async def modeltest_stop():
        from ..brain import modeltest as _mt
        return _mt.stop()

    # ---- LOAD CODE UPDATES WITHOUT RESTARTING (his order 2026-12-20: «make adonisllm able to load code
    # updates without actually restarting»). server/hot.py does it; the model stays loaded. A load waits
    # for a quiet moment: no request being answered, no model test running, no fold being written.
    def _test_running():
        m = __import__("sys").modules.get("adonisllm.brain.modeltest")
        return "a model test is running" if (m and m.status().get("running")) else None

    def _fold_running():
        if any(_CONDENSE_INFLIGHT.values()) or any(not t.done() for t in _CONDENSE_TASK.values()):
            return "a conversation fold is being written"
        return None
    hot.busy_when("modeltest", _test_running)
    hot.busy_when("fold", _fold_running)

    @app.get("/admin/code")
    async def code_status():
        return hot.status()

    @app.post("/admin/code/load")
    async def code_load(body: dict = Body(default={})):
        wait = float((body or {}).get("wait") or 600)
        return await hot.load(wait=max(0.0, min(wait, 3600.0)))

    # ---- UPDATES FROM GITHUB (his order 2026-12-26: «watch for github updates, then pop up a thing on the screen
    # that says "update available" then you click it, and it just autoupdates and live loads plus refreshes the
    # page»). The paths sit under /admin/code so hot.py does not count the update's own request as an answer
    # being written (hot.InFlight.QUIET): the load waits for the others, never for itself.
    @app.get("/admin/code/update")
    async def code_update_check():
        return await updates.check()

    @app.post("/admin/code/update/apply")
    async def code_update_apply(body: dict = Body(default={})):
        wait = float((body or {}).get("wait") or 600)
        return await updates.apply(wait=max(0.0, min(wait, 3600.0)))

    # ---- FILE INTAKE FOR CHAT (his order 2026-12-20: «build file intakes in chat with the proper
    # architecture to read any document but block images if the model doesnt support it. audio allowed
    # aswell but under the same circumstances»). brain/intake.py sorts the file by its bytes, holds a
    # picture or audio at the gate when the running model does not take it, and reads it.
    def _intake_engine(name: str):
        try:
            eng = get_engine(str(name or ""))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {name!r}") from None
        if not eng.loaded_model:
            raise HTTPException(status_code=409, detail="start a model first: a file is read for a running model")
        return eng

    @app.get("/admin/intake/takes")
    async def intake_takes(engine: str):
        from ..engines.router import engine_takes
        return await engine_takes(_intake_engine(engine))

    @app.post("/admin/intake")
    async def intake_file(engine: str = Form(...), file: UploadFile = File(...)):
        from ..brain import intake as _intake
        from ..engines.router import engine_takes
        eng = _intake_engine(engine)
        takes = await engine_takes(eng)
        label = Path(str(eng.loaded_model)).stem
        name = file.filename or "file"
        data = await file.read(_intake.MAX_BYTES + 1)
        try:
            got = await run_in_threadpool(_intake.take, name, data, takes, label)
        except _intake.IntakeError as e:
            log.info("intake: %s not taken: %s", name, e)
            return {"ok": False, "name": Path(name).name, "why": str(e)}
        log.info("intake: %s taken as %s (%s bytes)", name, got["kind"], got["bytes"])
        return {"ok": True, **got}

    @app.get("/admin/modeltest/status")
    async def modeltest_status():
        from ..brain import modeltest as _mt
        return _mt.status()

    @app.get("/admin/modeltest/latest")
    async def modeltest_latest(model: str | None = None):
        from ..brain import modeltest as _mt
        return {"result": _mt.latest(model)}

    @app.get("/admin/modeltest/compound")
    async def modeltest_compound(model_file: str | None = None, model: str | None = None):
        """Every saved run of one model, newest result per item (his order 2026-12-20: results saved and
        compounded)."""
        from ..brain import modeltest as _mt
        return {"result": _mt.compound(model_file, model)}

    @app.get("/admin/modeltest/needs")
    async def modeltest_needs(engine: str | None = None):
        """How much context the test needs, and whether the loaded model has it (the notice on the Tests
        page). No model call."""
        from ..brain import modeltest as _mt
        ctx = None
        if engine:
            try:
                eng = get_engine(engine)
                ctx = _loaded_ctx_for(eng) if eng.loaded_model else None
            except KeyError:
                ctx = None
        return {"result": await run_in_threadpool(_mt.context_needed, ctx)}

    @app.get("/admin/modeltest/owed")
    async def modeltest_owed(engine: str):
        """What the loaded model's saved test is missing against the test as it stands now (his order
        2026-12-25: amend a previous test when the exact model is matched). No model call."""
        from ..brain import modeltest as _mt
        from ..engines.router import engine_sees
        try:
            eng = get_engine(engine)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no engine {engine!r}") from None
        if not eng.loaded_model:
            return {"result": None}
        mode = _mt.delivery_mode(_loaded_ctx_for(eng))["mode"]
        return {"result": await run_in_threadpool(_mt.owed, str(eng.loaded_model), mode, engine_sees(eng))}

    @app.get("/admin/modeltest/history")
    async def modeltest_history():
        from ..brain import modeltest as _mt
        return {"runs": _mt.history()}

    @app.get("/admin/modeltest/run")
    async def modeltest_run(file: str):
        """One saved run, whole, by its file name: what the Tests page opens from its list of past runs."""
        from ..brain import modeltest as _mt, modeltest_pdf as _pdf
        job, why = _pdf.job_for(_mt, file)
        if job is None:
            raise HTTPException(404, why)
        return {"result": job}

    @app.delete("/admin/modeltest/run")
    async def modeltest_delete_run(file: str):
        """Delete one saved run, from the right-click menu of the Tests page's list."""
        from ..brain import modeltest as _mt
        try:
            return _mt.delete_run(file)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/admin/modeltest/pdf")
    async def modeltest_pdf(file: str | None = None, model_file: str | None = None, model: str | None = None,
                            thinking: int = 0):
        """A PDF of test results (his order 2026-12-21: «I need you to build an exporter that creates a pdf of
        the test results.»). `file` = one saved run; `model_file` or `model` = every saved run of that model
        together; none = the run in memory, else the newest saved one. LibreOffice writes it, in a thread."""
        from fastapi.responses import Response as _Resp
        from ..brain import modeltest as _mt, modeltest_pdf as _pdf
        job, why = _pdf.job_for(_mt, file, model_file, model)
        if job is None:
            raise HTTPException(404, why)
        try:
            data = await run_in_threadpool(_pdf.make, job, bool(thinking))
        except _pdf.PdfError as exc:
            raise HTTPException(500, str(exc))
        return _Resp(content=data, media_type="application/pdf",
                     headers={"Content-Disposition": f'attachment; filename="{_pdf.file_name(job)}"'})

    @app.get("/admin/loadavg")
    async def loadavg():
        """How busy this box is. One run on a loaded machine tells you nothing,
        so the speed test says so before you trust a number."""
        try:
            one, five, fifteen = os.getloadavg()
        except OSError:
            return {"load1": None}
        return {"load1": round(one, 2), "load5": round(five, 2),
                "load15": round(fifteen, 2), "cpus": os.cpu_count()}

    @app.get("/admin/models/prefs")
    async def model_prefs_all():
        """What each model has asked to be remembered. Replaces every binding
        table: the console reads this to fill the Start dialog."""
        return {"prefs": prefs.all_prefs()}

    @app.get("/admin/params/meta")
    async def params_catalogue(model_id: str | None = None):
        """Every knob: what it does, an analogy, its REAL limits, and whether 0
        means off or breaks it. Drives the console's tooltips and its fences.

        With ?model_id= the model's own declared values and its family's
        published preset come too, so the console can show provenance and offer
        a one-click known-good set.
        """
        out = params_meta.catalogue()
        out["presets"] = _family_presets()
        if model_id:
            m = await _get_model(model_id)
            if m:
                from ..brain.families import suggested_params, caps_for
                from ..models.registry import read_gguf_metadata
                meta = await run_in_threadpool(read_gguf_metadata, Path(m.path))
                vals, source = suggested_params(m.family, meta, str(Path(m.path).parent))
                fam = caps_for(m.family).name
                fixed, notes = params_meta.repair(
                    vals, _family_presets().get(fam, {}).get("params"))
                out["model"] = {
                    "id": m.id, "family": m.family, "known_family": fam != "unknown",
                    "declared": fixed, "source": source, "repairs": notes,
                }
        return out

    def _family_presets() -> dict:
        """The settings each vendor published, straight from the family table."""
        from ..brain.families import VENDOR_SAMPLING
        return {name: {"params": dict(params), "source": src}
                for name, (params, src) in VENDOR_SAMPLING.items()}

    @app.post("/admin/engines/cancel")
    async def cancel_load(body: UnloadRequest):
        # engine=None -> cancel every in-flight load (covers engine=auto loads)
        names = ([body.engine] if body.engine
                 else [e["name"] for e in available_engines() if e["loading"]])
        cancelled = []
        for name in names:
            try:
                if await get_engine(name).cancel_load():
                    cancelled.append(name)
            except KeyError:
                continue
        return {"cancelled": cancelled}

    @app.post("/admin/models/unload")
    async def unload_model(body: UnloadRequest):
        # No engine named -> unload EVERY engine (each unload force-kills its
        # child if graceful stop times out). Using _loaded_map() here missed a
        # child left in a partial/stuck state, so "Unload" did not free it.
        names = [body.engine] if body.engine else [e["name"] for e in available_engines()]
        out = []
        for name in names:
            try:
                eng = get_engine(name)
            except KeyError:
                continue
            try:
                await eng.unload()
                out.append(name)
            except Exception as e:
                log.warning("unload %s: %s", name, e)
        return {"unloaded": out}

    # --- HF browse / download -------------------------------------------
    @app.post("/admin/models/search")
    async def search_models(body: dict):
        q = body.get("query", "")
        try:
            results = await run_in_threadpool(
                downloader.search_hub, q, body.get("limit", 20),
                body.get("gguf_only", False))
        except Exception as e:  # hub errors surface honestly
            raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e
        return {"results": results}

    @app.post("/admin/models/files")
    async def repo_files(body: FilesRequest):
        try:
            files = await run_in_threadpool(downloader.list_repo_files, body.repo_id)
        except Exception as e:  # hub errors surface honestly
            raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}") from e
        return {"repo_id": body.repo_id, "files": files}

    @app.post("/admin/models/download")
    async def download_model(body: DownloadRequest):
        job = downloader.start_download(body.repo_id, body.filename)
        return {"status": job.status, "repo_id": job.repo_id, "filename": job.filename}

    @app.post("/admin/models/download/pause")
    async def download_pause(body: DownloadRequest):
        return downloader.pause(body.repo_id, body.filename)

    @app.post("/admin/models/download/resume")
    async def download_resume(body: DownloadRequest):
        job = downloader.resume(body.repo_id, body.filename)
        if job is None:
            raise HTTPException(status_code=404, detail="no such download to continue")
        return {"status": job.status, "repo_id": job.repo_id, "filename": job.filename}

    @app.get("/admin/models/downloads")
    async def downloads():
        return {"jobs": [j.__dict__ for j in downloader.all_jobs()]}

    # --- Model locations + Import (models/locations.py, Phase 1) ----------
    @app.get("/admin/models/locations")
    async def locations_get():
        """The directories the user added, plus this computer's known model homes
        (only the ones that exist)."""
        from ..models import locations as loc
        return {"locations": loc.get_locations(), "known_homes": loc.known_homes()}

    @app.post("/admin/models/locations")
    async def locations_set(body: dict):
        """Change the saved directory list. {"op":"add","path":...},
        {"op":"remove","path":...}, or {"op":"set","dirs":[...]}."""
        from ..models import locations as loc
        b = body or {}
        op = b.get("op", "set")
        if op == "add":
            dirs = loc.add_location(b.get("path", ""))
        elif op == "remove":
            dirs = loc.remove_location(b.get("path", ""))
        else:
            dirs = loc.set_locations(b.get("dirs", []))
        return {"locations": dirs, "known_homes": loc.known_homes()}

    @app.post("/admin/models/locations/scan")
    async def locations_scan(body: dict | None = None):
        """Itemise the importable models. {"dirs":[...]} scans those; omit or {} to
        scan the saved locations, or — when none are saved — the known homes."""
        from ..models import locations as loc
        dirs = (body or {}).get("dirs")
        return loc.candidates(dirs if dirs else None)

    @app.post("/admin/models/locations/import")
    async def locations_import(body: dict):
        """Copy the chosen models into models/. {"paths":[...], "move":false}.
        move=true reclaims space (breaks LM Studio/ollama for those files) and is
        never the default."""
        from ..models import locations as loc
        b = body or {}
        keys = loc.start_import(b.get("paths", []), bool(b.get("move", False)))
        return {"jobs": keys}

    @app.get("/admin/models/locations/imports")
    async def locations_imports():
        from ..models import locations as loc
        return {"jobs": loc.list_imports()}

    @app.post("/admin/models/locations/import/cancel")
    async def locations_import_cancel(body: dict):
        from ..models import locations as loc
        job = loc.cancel_import((body or {}).get("path", ""))
        if job is None:
            raise HTTPException(status_code=404, detail="no such import to cancel")
        return job

    # --- Probability drive: read its live output for the Tests page ------
    @app.get("/admin/probdrive")
    async def probdrive_live():
        """The probability drive's live leaderboard and headline numbers, read from
        its output file. available=False (with a reason) when it is not on this
        machine — AdonisLLM only reads it, never runs it."""
        from .probdrive import read_live, service_state

        def _both():
            d = read_live()
            d["service"] = service_state()
            return d
        return await run_in_threadpool(_both)

    @app.post("/admin/probdrive/switch")
    async def probdrive_switch(body: dict):
        """Turn the probability drive's own service on or off (his order 2026-12-25)."""
        from .probdrive import switch
        return await run_in_threadpool(switch, bool((body or {}).get("on")))

    # --- Fleet peers: enrolled servers whose models surface on the Models page ----
    @app.get("/admin/peers")
    async def peers_list():
        """The enrolled peer servers (empty on a fresh install)."""
        from ..models import peers as _peers
        return {"peers": _peers.get_peers()}

    @app.post("/admin/peers")
    async def peers_add(body: dict):
        """Enrol a peer: {name, base_url}. Replaces a same-named one. The peer's models
        then show on the Models page under its name."""
        from ..models import peers as _peers
        try:
            peers = _peers.add_peer((body or {}).get("name", ""), (body or {}).get("base_url", ""))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"peers": peers}

    @app.post("/admin/peers/remove")
    async def peers_remove(body: dict):
        from ..models import peers as _peers
        return {"peers": _peers.remove_peer((body or {}).get("name", ""))}

    @app.get("/admin/about")
    async def about():
        """About & credits: the open-source software AdonisLLM is built on, with each
        dependency's licence read live from its installed metadata."""
        from .credits import about as _about
        return await run_in_threadpool(_about)

    # --- Remote Setup (Phase 3): reach-check and link a machine into the fleet ----
    @app.post("/admin/remote/preflight")
    async def remote_preflight(body: dict):
        """Read-only: can we reach the remote and is SSH open? Never logs in."""
        from .remote_setup import preflight
        b = body or {}
        try:
            port = int(b.get("port") or 22)
        except (TypeError, ValueError):
            port = 22
        return await preflight(b.get("host", ""), port)

    @app.post("/admin/remote/link")
    async def remote_link(body: dict):
        """Link a remote that already runs AdonisLLM as a peer, so its models surface."""
        from .remote_setup import link_to_self
        b = body or {}
        try:
            return {"peers": link_to_self(b.get("name", ""), b.get("base_url", ""))}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/admin/models/template")
    async def model_template():
        """What chat template and tool dialect is actually in force."""
        import httpx as _hx
        from ..brain.families import caps_for
        out = {}
        for e in available_engines():
            if not e["loaded_model"]:
                continue
            eng = get_engine(e["name"])
            base = getattr(eng, "_base", None) or \
                   f"http://127.0.0.1:{getattr(eng, 'child_port', 0)}"
            try:
                async with _hx.AsyncClient(timeout=10) as c:
                    props = (await c.get(f"{base}/props")).json()
            except Exception as ex:
                out[e["name"]] = {"error": f"{type(ex).__name__}: {ex}"}
                continue
            m = await _get_model(Path(e["loaded_model"]).stem)
            fam = (m.family if m else "unknown")
            fc = caps_for(fam)
            out[e["name"]] = {
                "family": fam,
                "tool_dialect": fc.tool_dialect,
                "tools_certified": fc.tool_certified,
                "reasoning_tags": [fc.reasoning_open, fc.reasoning_close],
                "default_temperature": fc.default_temperature,
                "chat_template": (props.get("chat_template") or "")[:600],
                "model_path": props.get("model_path"),
            }
        return out or {"detail": "no model loaded"}

    _TPL_DIR = Path(__file__).resolve().parent.parent / "brain" / "chat_templates"

    @app.get("/admin/chat_templates")
    async def list_chat_templates(q: str | None = None):
        """Jinja templates for models with missing/broken ones. ?q= filters."""
        out = {}
        for p in sorted(_TPL_DIR.glob("*.jinja")):
            if q and q.lower() not in p.stem.lower():
                continue
            txt = p.read_text()
            out[p.stem] = {
                "bytes": p.stat().st_size,
                "validates": "raise_exception" in txt,
                "tools": "tools" in txt,
                "thinking": "enable_thinking" in txt or "thinking" in txt,
            }
        return {"count": len(out), "templates": out}

    # --- OpenAI: chat completions --------------------------------------
    async def _resolve_engine(req, autoload: bool):
        """Alias → embedder check → explicit-load gate. Shared by every
        generation endpoint so they cannot drift on the house laws."""
        req.extra["asked_name"] = req.model   # the name as asked: picks that name's slot
        # Alias ids ("MAIN" — an earlier private project's house convention — and "auto") resolve
        # to the model that is ALREADY loaded, LM-Studio-style. The explicit-
        # load law is untouched: nothing loads here, and with zero or multiple
        # models loaded the alias is ambiguous → the honest 409 below names it.
        # MAIN/auto are no longer reserved (operator law 2026-09-15): they are
        # ordinary nicknames the operator may point at a chosen model, because a
        # nickname is only an anchor for whatever app asks for that id. The
        # dynamic "sole loaded model" meaning is the FALLBACK, kept so every
        # client written against the old behaviour keeps working -- an actual
        # assignment simply wins over it.
        # A Model ID the operator set at load names a RUNNING model directly.
        # This is what replaced the binding table: the id lives on the engine.
        for _en, _sid in _serving_map().items():
            if _sid and req.model in prefs.names(_sid):
                _held = get_engine(_en).loaded_model
                if _held:
                    req.model = _held
                break

        if req.model in ("MAIN", "auto") and not aliases.resolve(req.model):
            held = _loaded_map()
            if len(held) == 1:
                req.model = next(iter(held.values()))
            elif len(held) > 1:
                raise HTTPException(
                    status_code=409,
                    detail=(f"{req.model!r} is not assigned to a model and "
                            f"{len(held)} are loaded: {sorted(held.values())}. "
                            f"Assign it (POST /admin/aliases "
                            f'{{"alias": "{req.model}", "model_id": "…"}}) or '
                            "address one by its exact id."),
                )
        minfo = await _get_model(req.model)
        if minfo and minfo.is_embedder:
            raise HTTPException(
                status_code=400,
                detail=(f"{req.model!r} is an embedding model (encoder) — it has "
                        "no generative capability. Use POST /v1/embeddings."))
        model_path = minfo.path if minfo else req.model

        engine = _engine_holding(model_path)
        if engine is None:
            # Never load implicitly — unless the client explicitly opts in.
            if autoload:
                engine = select_engine(minfo, req.workload)
                if not engine.is_available():
                    raise HTTPException(status_code=503,
                                        detail=f"engine {engine.name} not available")
                try:
                    # The nickname carries what the role MEANS: which model,
                    # at what context. Without this an autoload silently fell
                    # back to default_ctx and a client configured for the
                    # bigger window broke the moment anything reloaded.
                    _o = (aliases.resolve_opts(req.model)
                          or aliases.opts_for_model(minfo.id if minfo else req.model))
                    await engine.load(model_path, **_o)
                except EngineError as e:
                    raise HTTPException(status_code=503, detail=str(e)) from e
            else:
                raise HTTPException(
                    status_code=409,
                    detail=(f"model {req.model!r} is not loaded. Load it first "
                            "(POST /admin/models/load) or pass x_adonis_autoload=true."),
                )
        return engine

    def _note_tool_names(req, project: str | None) -> set:
        """The note tools (list_prompt_refs / read_prompt_ref) this request really holds."""
        # ... and the shelf tools the ProSys was handed for this request (brain/shelf.py). Both kinds run on
        # THIS box, so the server answers them; a caller's own tools still go back to the caller.
        if not project:
            return set()
        attached = {(t.get("function") or {}).get("name") for t in (req.tools or [])}
        names = ({n for n in prompt_tools.TOOL_NAMES if n in attached} if get_settings().lazy_refs else set())
        return names | {n for n in (getattr(req, "_shelf_names", None) or ()) if n in attached}

    def _server_rounds(req) -> int:
        """How many times the model may ask the server for a note or a tool in one reply. Opening notes
        takes a few; real work with tools (read, change, run, check) takes more."""
        st = get_settings()
        rounds = max(0, int(st.lazy_ref_max_rounds))
        return max(rounds, int(st.tool_max_rounds)) if getattr(req, "_shelf_names", None) else rounds

    def _merge_calls(pieces: list) -> list:
        """Whole tool calls from the pieces a stream hands over (a call's arguments arrive in parts)."""
        out: dict = {}
        for tc in pieces:
            idx = tc.get("index")
            if idx is None:
                idx = len(out) if (tc.get("id") or not out) else max(out)
            cur = out.setdefault(idx, {"id": "", "type": "function",
                                       "function": {"name": "", "arguments": ""}})
            if tc.get("id"):
                cur["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                cur["function"]["name"] = fn["name"]
            arg = fn.get("arguments")
            if isinstance(arg, dict):
                cur["function"]["arguments"] = json.dumps(arg)
            elif arg:
                cur["function"]["arguments"] += arg
        return [out[k] for k in sorted(out)]

    def _note_results(req, project, text: str, calls: list, names: set | None = None) -> None:
        """Open the notes and run the shelf tools the model asked for, and put its request and their
        results into the conversation. `names` is the caller's set of server-run tool names: a tool the
        model has just made is added to it, so it can be used in the same reply."""
        from ..engines.base import ChatMessage
        req.messages.append(ChatMessage(role="assistant", content=text or "", tool_calls=calls))
        made = False
        for c in calls:
            fn = c.get("function") or {}
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except Exception:
                args = {}
            nm = fn.get("name")
            if nm in prompt_tools.TOOL_NAMES:
                out = prompt_tools.run(project, nm, args)
            else:
                out = tool_shelf.run(project, nm, args if isinstance(args, dict) else {})
                made = made or "make_tool" in (nm, (args or {}).get("name") if isinstance(args, dict) else None)
                _MODEL_LOG.info("· %s used tool %s%s", _label(req.model), nm,
                                " — " + str(out.get("error"))[:160] if isinstance(out, dict) and out.get("error") else "")
            req.messages.append(ChatMessage(
                role="tool", name=nm, tool_call_id=c.get("id", nm),
                content=json.dumps(out, default=str)))
        if made and not getattr(req, "_shelf_lazy", False):
            # A tool made a moment ago is handed over now (a lazy ProSys reaches it through use_tool already).
            have = {(t.get("function") or {}).get("name") for t in (req.tools or [])}
            for card in tool_shelf.cards(project, lazy=False, taken=have):
                req.tools = list(req.tools or []) + [card]
                req._shelf_names.add(card["function"]["name"])
                if names is not None:
                    names.add(card["function"]["name"])

    _WORDS_NOW = ("Stop calling tools. Using only the tool results above, "
                  "tell me plainly what you did and what the outcome was. "
                  "If something failed, say so and why.")

    async def _resolve_server_tools(engine, req, project: str | None):
        """Answer the model's own prompt-navigation calls before it replies.

        RETURNS the answer when the model wrote one without asking for a note (and no fixed
        form is waiting to be put back): the caller sends THAT answer. Before 2026-12-21 it was
        thrown away and the caller had the model write it a second time; on his Test Model run
        that was 137.6 s of writing nobody saw before a 133 s answer («can you look at the
        timing and tell me why each questions takes to long to start on?» / «so why the fuck
        did you not fucking fix it?!»). A streamed reply does not come through here any more
        unless a fixed form rides with it: chat_completions reads the notes inside the stream.

        list_prompt_refs / read_prompt_ref read files on THIS box, so a client
        cannot execute them -- the server must. Run short non-streaming turns
        until the model stops asking for refs, then let the caller stream (or
        return) the real answer with those refs already in context. Tools the
        CLIENT supplied are ignored here and still round-trip as normal.
        """
        names = _note_tool_names(req, project)
        if True:
            # Probe ONLY when the model actually holds the ref tools. A project
            # with no refs gets [] from tools_for(), so it cannot emit a call --
            # yet this loop used to generate the entire answer once to discover
            # that, and the caller then generated it a second time.
            # MEASURED (Qwen3.5-4B bound to "General Use", 0 refs, max_tokens=64):
            # two child tasks, 64 tokens generated EACH, 3.69 s -- against one
            # task, 64 tokens, 1.73 s with the binding forced off. 2.1x for
            # nothing. Projects that do have refs are unaffected: their tools are
            # attached, so the probe still runs and still fetches refs.
            pass
        if not names:
            return None
        from ..engines.base import ChatMessage
        # A FIXED-FORM reply (response_format / json_schema / grammar) cannot ride
        # with the ref tools: llama-server builds one grammar from the pair and
        # refuses it ("Failed to initialize samplers: failed to parse grammar",
        # measured 2026-12-08 on Qwen3.5-4B/kaimera for Visus's Set up; the same
        # form with no tools answered 200). So the note rounds run WITHOUT the
        # form, and the real answer gets the form back WITHOUT the ref tools --
        # the notes are already in the messages by then. No form: unchanged.
        form = (req.response_format, req.json_schema, req.grammar)
        has_form = any(f is not None for f in form)
        if has_form:
            req.response_format = req.json_schema = req.grammar = None

        def _answer_with_form() -> None:
            if not has_form:
                return
            req.response_format, req.json_schema, req.grammar = form
            kept = [t for t in (req.tools or [])
                    if (t.get("function") or {}).get("name") not in names]
            req.tools = kept or None

        rounds = _server_rounds(req)
        for _ in range(rounds):
            res = await engine.generate(req)
            calls = [c for c in (res.tool_calls or [])
                     if (c.get("function") or {}).get("name") in names]
            if not calls:
                _answer_with_form()
                return None if has_form else res
            # Only the note calls are kept in this turn. A client tool asked in
            # the same turn (Visus's find_models, 2026-12-19) would otherwise sit
            # here with no answer and never reach the client; dropped, the model
            # asks it again after the note and that call goes back as normal.
            await run_in_threadpool(_note_results, req, project, res.text or "", calls, names)

        # Rounds exhausted and it is STILL asking for tools. Handing back now
        # produces an empty reply -- the model emits another tool call, there is
        # nobody left to run it, and the user sees "(empty)". So take the tools
        # away and require words: it has the results already, it just has to say
        # what happened.
        req.tools = None
        if has_form:
            # The form itself now forces words in the asked shape; a plain-words
            # "tell me what you did" would only pollute that answer.
            _answer_with_form()
            return None
        req.messages.append(ChatMessage(role="user", content=_WORDS_NOW))
        return None

    _MODEL_LOG = logging.getLogger(logbuf.MODEL_LOGGER)

    class _LiveTrace:
        """Write what the model is thinking and saying AS IT ARRIVES.

        Operator, 2026-09-21: "the logs should also show everything the model is
        thinking or saying streaming. no showing what it said or did after."

        Until now `_trace_out` ran after the stream loop closed, so the log only
        learned about a turn once it was over. This flushes on a cadence instead
        -- one line per burst rather than one per token, which keeps the log
        readable without making you wait for the end.
        """
        FLUSH_CHARS = 180
        FLUSH_SECONDS = 0.5

        def __init__(self, model: str) -> None:
            self.model = model
            self._chan = ""
            self._buf: list[str] = []
            self._at = time.monotonic()
            self.think: list[str] = []
            self.said: list[str] = []

        def add(self, channel: str, text: str) -> None:
            if not text:
                return
            (self.think if channel == "reasoning" else self.said).append(text)
            if channel != self._chan:
                self.flush()
                self._chan = channel
            self._buf.append(text)
            if (sum(len(x) for x in self._buf) >= self.FLUSH_CHARS
                    or time.monotonic() - self._at >= self.FLUSH_SECONDS):
                self.flush()

        def flush(self) -> None:
            if not self._buf:
                self._at = time.monotonic()
                return
            body = "".join(self._buf).rstrip()
            self._buf.clear()
            self._at = time.monotonic()
            if not body:
                return
            tag = "… THINK" if self._chan == "reasoning" else "◀ SAY"
            _MODEL_LOG.info("%s %s\n%s", tag, _label(self.model), body)

        def rate(self, engine) -> None:
            """One line of live speed, from the child's own timings."""
            tps = getattr(engine, "last_decode_tps", None)
            if tps:
                _MODEL_LOG.info("· speed %s %.1f tok/s", _label(self.model), tps)

    def _trace_intake(req, project, tool_names, store=None, recalled=0) -> None:
        """What went IN. Names and shapes, not the whole prompt -- dumping a
        100k-token editor prompt would bury everything else."""
        try:
            msgs = req.messages or []
            chars = sum(len(getattr(m, "content", "") or "") for m in msgs)
            # The LAST message, whatever its role. Scanning back for the last
            # role=="user" walked straight past every tool result and reprinted
            # the task's opening turn on every call -- a client feeding results
            # back correctly looked IDENTICAL to one that never did, and the
            # editor's "[TASK RESUMPTION]" appeared to repeat forever when it
            # had been sent exactly once.
            last, last_role, n_tool = "", "", 0
            for m in msgs:
                if getattr(m, "role", "") == "tool":
                    n_tool += 1
            if msgs:
                m = msgs[-1]
                last_role = getattr(m, "role", "") or "?"
                c = getattr(m, "content", "")
                last = (c if isinstance(c, str) else json.dumps(c, default=str)).strip()
            if len(last) > 400:
                last = last[:400] + f"… (+{len(last) - 400} chars)"
            _MODEL_LOG.info(
                "▶ IN  %s | %d msgs, %d chars%s%s\n    last %s",
                _label(req.model), len(msgs), chars,
                f" | project {project}" if project else "",
                (f" | memory {store} ({recalled} recalled)" if store else "")
                + (f" | tools {len(tool_names)}" if tool_names else "")
                + (f" | tool_results {n_tool}" if n_tool else ""),
                f"{last_role or 'msg'}: {last}" if last else "(empty turn)")
        except Exception:
            pass

    def _label(model: str) -> str:
        """A name a human can scan. req.model may be a full path once MAIN or
        an alias has been resolved."""
        m = str(model or "?")
        return m.split("/")[-1] if "/" in m else m

    def _trace_out(model: str, reasoning: str, text: str,
                   tool_calls=None, usage=None) -> None:
        """What it THOUGHT and what it SAID — verbatim, both."""
        try:
            if reasoning and reasoning.strip():
                _MODEL_LOG.info("… THINK %s\n%s", _label(model), reasoning.rstrip())
            # Streamed tool calls arrive as FRAGMENTS -- a name in one delta,
            # argument text split across many. Logging each delta produced a
            # wall of "None(" lines. Merge by index first.
            merged: dict = {}
            for c in (tool_calls or []):
                if not isinstance(c, dict):
                    continue
                idx = c.get("index", 0)
                fn = c.get("function") or {}
                cur = merged.setdefault(idx, {"name": None, "args": []})
                if fn.get("name"):
                    cur["name"] = fn["name"]
                if fn.get("arguments"):
                    cur["args"].append(fn["arguments"])
            for idx in sorted(merged):
                c = merged[idx]
                _MODEL_LOG.info("⚙ CALL %s %s(%s)", _label(model),
                                c["name"] or "?", "".join(c["args"])[:800])
            if text and text.strip():
                _MODEL_LOG.info("◀ SAY %s\n%s", _label(model), text.rstrip())
            if usage:
                _MODEL_LOG.info("· usage %s prompt=%s completion=%s", _label(model),
                                getattr(usage, "prompt_tokens", "?"),
                                getattr(usage, "completion_tokens", "?"))
        except Exception:
            pass

    def _last_user_text(req) -> str:
        for m in reversed(req.messages or []):
            if getattr(m, "role", "") == "user" and isinstance(getattr(m, "content", None), str):
                return m.content.strip()
        return ""

    def _apply_store(req, store: str | None) -> int:
        """MEMORY STORES (operator design 2026-09-12): the name's memories go in
        as one system message right after the project's system prompt. Returns
        how many memories were recalled, so the trace can say so."""
        if not store or not req.messages:
            return 0
        if not memory_stores.store_exists(store):
            logging.getLogger("adonisllm").warning(
                "memory store %r asked for by %r does not exist -- nothing recalled", store, req.model)
            return 0
        block, n = memory_stores.recall(store, _last_user_text(req))
        if not n:
            return 0
        from ..engines.base import ChatMessage
        idx = 0
        while idx < len(req.messages) and req.messages[idx].role == "system":
            idx += 1
        if idx > 0:
            # Strict templates (Qwen3.5, Nemotron) allow ONE system message, at the start:
            # merge the project block into the caller's system message instead of adding a second.
            prev = req.messages[idx - 1]
            prev.content = ((prev.content or "").rstrip() + "\n\n" + block).strip()
        else:
            req.messages.insert(idx, ChatMessage(role="system", content=block))
        return n

    def _remember(store: str | None, asked: str, req, said: str) -> None:
        """After the answer: one turn becomes one memory in the name's store,
        stamped with the model that was wearing the name."""
        if not store or not (said or "").strip() or not memory_stores.store_exists(store):
            return
        try:
            model_id = aliases.resolve(asked) or asked
            e = memory_stores.record_exchange(store, asked, model_id, _last_user_text(req), said)
            if e:
                _MODEL_LOG.info("· memory %s: +1 exchange (%s)", store, _label(model_id))
        except Exception as exc:
            logging.getLogger("adonisllm").warning("memory store %r record failed: %s", store, exc)

    # --- managed context --------------------------------------------------

    async def _condense_engine(engine):
        """Who writes the note: the server's chosen small model if it is loaded,
        otherwise the model itself (and the log says which, because a 0.6B and a
        27B do not write the same note)."""
        want = (get_settings().condense_with or "").strip()
        if want:
            for other in _ENGINES_LIVE():
                if want in (getattr(other, "serving_ids", None) or [getattr(other, "serving_id", None) or ""]):
                    return other, want
            log.warning("condense_with=%r is not loaded — the model is writing "
                        "its own note instead", want)
        return engine, "itself"

    def _ENGINES_LIVE():
        for row in available_engines():
            if row.get("loaded_model"):
                try:
                    yield get_engine(row["name"])
                except KeyError:
                    continue

    # --- layer (b), scheduled in the read gap (operator design 2026-09-22) ---
    # "write a logic that auto condenses when it's close to the condense mark
    #  after the last reply is begun. Normally it takes about 20 s or so for a
    #  user to read and comprehend the reply before the next action is given."
    #
    # So the trigger is THE REPLY, not the request: the note is written while he
    # reads, and exists before he types again. The next request NEVER waits for
    # it -- ready means a lookup, not ready means exactly today's path.
    # ONE number, because two paths that disagree about what they keep can
    # never produce the same fold set -- and the note is cached BY that set. The
    # background path kept 3 and the request path kept 4, so a note written in
    # the read gap was discarded almost every time and a synchronous one written
    # in its place. The read gap was working; the lookup could not match it.
    _KEEP_LAST = 3
    # hot.keep: these live between requests, so they must be the SAME objects after a code load builds
    # the routes again (server/hot.py). A plain {} here would forget every fold at each load.
    _CONDENSE_INFLIGHT: dict[str, bool] = hot.keep("condense_inflight", {})
    _CONDENSE_SECONDS: dict[str, float] = hot.keep("condense_seconds", {})
    _CONDENSE_ALERTED: dict[str, bool] = hot.keep("condense_alerted", {})

    async def _write_note(writer, eaten: str, budget: int = 200) -> str:
        """The note itself, folded in chunks that MEASURE under the writer's
        window.

        Chunks used to be sized by dividing characters by three. MEASURED
        2026-09-22, that guess failed in production: an 11,388-character chunk
        of table text tokenised to 4,685 tokens and the 4,096-token condenser
        answered "request exceeds the available context size" -- the condense
        died, the turn went out unfolded, the child refused IT, and the caller
        saw an empty answer. Table text runs ~2.4 characters per token, not 3.
        So the split is done on REAL TOKENS from the writer's own tokenizer,
        never on a characters-per-token assumption.
        """
        from ..engines.base import ChatMessage as _CM, SamplingParams as _SP
        wctx = int(getattr(writer, "loaded_ctx", 0) or 4096)
        # instruction (~150) + the note it must still write + margin
        room = max(256, wctx - 250 - int(budget))

        async def one(text: str) -> str:
            sub = GenerationRequest(
                model=writer._model or "", messages=[
                    _CM(role="system", content=_condense_instruction()),
                    _CM(role="user", content=text)],
                sampling=_SP(max_tokens=int(budget), temperature=0.0),
                extra={"internal": True})
            out = await writer.generate(sub)
            return (out.text or "").strip()

        try:
            toks = await writer.tokenize(eaten)
        except Exception:
            toks = []
        if toks:
            pieces = [await writer.detokenize(toks[i:i + room])
                      for i in range(0, len(toks), room)]
        else:
            # tokenizer unreachable: fall back to a DELIBERATELY pessimistic
            # 2 characters per token rather than an optimistic three.
            step = room * 2
            pieces = [eaten[i:i + step] for i in range(0, len(eaten), step)]
        pieces = pieces or [""]
        notes = [await one(pc) for pc in pieces]
        if len(notes) == 1:
            return notes[0]
        joined = "\n\n".join(notes)
        jt = await writer.tokenize(joined)
        return await one(await writer.detokenize(jt[:room]) if jt else joined)

    async def _note_or_fallback(engine, writer, who, eaten: str,
                                budget: int = 200):
        """Write the note; if the designated condenser fails, try the model
        itself before giving up.

        MEASURED 2026-09-22: when the condenser failed, the turn went out
        unfolded and was refused -- one small model's bad day became the
        caller's dead turn. A second opinion from the model already holding the
        conversation costs one attempt and saves the turn.
        """
        try:
            return await _write_note(writer, eaten, budget), who
        except Exception as exc:
            if writer is engine:
                raise
            log.warning("context: %s could not write the note (%s) — falling "
                        "back to the model itself", who, exc)
            _alert("condense_fallback", f"{who}: {exc}"[:300], engine=engine.name)
            return await _write_note(engine, eaten, budget), "itself (fallback)"

    async def _condense_in_read_gap(engine, messages, ctx, reserve, room,
                                    t_trigger: float, req_tpl=None) -> None:
        """Extend the frozen fold off the request path, in the gap the operator
        spends reading. Adds ONE bounded note; existing notes are carried
        forward untouched, so the next request re-reads only from the new note
        instead of from the top."""
        name = engine.name
        try:
            # Reorder the held region the SAME way the request path does, from the same
            # unreordered list, so the fold the gap builds matches what the next request sees.
            _held = _held_region(engine, messages)
            messages = _held.messages
            _pinned = _held.pinned
            fold = _FOLD.get(name)
            if fold is not None and not fold.valid_for(messages):
                fold = None                   # the thread moved; do not guess
            fold = fold or context_policy.FrozenFold()
            fold.pinned = _pinned
            fold.upto = max(fold.upto, _pinned)
            # SECOND GUARD, independent of the trigger: never extend a fold that
            # already fits. The trigger decides WHEN to look; this decides
            # whether there is anything to do. Two separate mistakes would have
            # to line up for the over-folding to come back.
            try:
                # MEASURE WHAT IS SENT: the tool schemas ride in every request
                # (her head carries 43 of them, 7,412 tokens). Measured without
                # them this guard under-counts by that much and returns in
                # silence: the worst-case run of 2026-10-18 crossed the 70% line
                # at 45,989 sent tokens and no note was ever written.
                _probe = {"messages": [engine._msg(m) for m in
                                       _as_messages(context_policy.apply_frozen(messages, fold))]}
                if req_tpl is not None and getattr(req_tpl, "tools", None):
                    _probe["tools"] = req_tpl.tools
                now = await engine.measure_prompt(_probe)
                if not context_policy.Budget(ctx=ctx, reserve=reserve, room=room,
                                             prompt_tokens=now).should_condense:
                    log.info("context: not folding — measured %s of %s with the fold applied", now, ctx)
                    return
            except Exception:
                pass                       # cannot measure -> fall through
            writer, who = await _condense_engine(engine)
            # FOLD-TO (worst case 2026-10-18): one minimal note left a 90K
            # conversation at 88K folded, and the RAM cell parked all of it in 7
            # minutes. ADONISLLM_FOLD_TO=0.45 keeps adding notes in this same gap
            # until the folded prompt measures at or under that share of the
            # window (or nothing old enough is left). Each note stays bounded.
            _fold_to = 0.0
            try:
                _fold_to = float(os.environ.get("ADONISLLM_FOLD_TO") or 0)
            except ValueError:
                _fold_to = 0.0
            added = await _extend_fold(engine, writer, who, messages, fold,
                                       keep_last=_KEEP_LAST)
            if added is None:
                return
            if _fold_to > 0:
                for _extra in range(12):           # bounded: at most 12 more notes in one gap
                    try:
                        _now = await engine.measure_prompt({
                            "messages": [engine._msg(m) for m in
                                         _as_messages(context_policy.apply_frozen(messages, fold))],
                            **({"tools": req_tpl.tools} if req_tpl is not None and getattr(req_tpl, "tools", None) else {})})
                    except Exception:
                        break
                    if _now <= ctx * _fold_to:
                        break
                    more = await _extend_fold(engine, writer, who, messages, fold, _KEEP_LAST)
                    if more is None:
                        break
                log.info("context: fold-to %.2f — %d note(s) cover %d tokens", _fold_to, len(fold.notes), fold.covered_tokens)
            _FOLD[name] = fold
            _CONDENSE_SECONDS[name] = time.monotonic() - t_trigger
            _CONDENSE_ALERTED.pop(name, None)
            log.info("context: note ready in %.1fs — %d note(s) now cover "
                     "%d tokens, written while the reply was being read",
                     _CONDENSE_SECONDS[name], len(fold.notes),
                     fold.covered_tokens)
            # FOLD-AND-FLIP, step one (his design 2026-10-17): the note exists, so
            # the folded conversation is read into the engine's other slot NOW, in
            # the same gap, instead of on his next request. The next request renders
            # to the same prefix and lands on that slot; only the new tail is read.
            _park = os.environ.get("ADONISLLM_FOLD_MODE") == "park" and hasattr(engine, "park")
            if req_tpl is not None and (_park or hasattr(engine, "preread")):
                import dataclasses as _dc
                folded = _dc.replace(req_tpl, messages=_as_messages(
                    context_policy.apply_frozen(messages, fold)), stream=False)
                got = await (engine.park(folded) if _park else engine.preread(folded))
                _PREREAD[name] = {**got, "notes": len(fold.notes)}
                if "parked" in got:
                    log.info("context: fold parked in RAM — %s tokens, %.0f MB, %.1f s (SYCL read %s); the next request swaps it in",
                             got.get("tokens"), (got.get("bytes") or 0) / 1e6, got.get("seconds") or 0, got.get("read"))
                elif "slot" in got and "failed" not in got:
                    log.info("context: fold pre-read into slot %s — %s tokens in %.1f s "
                             "(SYCL read %s); the next request lands on it",
                             got["slot"], got["tokens"], got["seconds"], got.get("read"))
                else:
                    log.warning("context: fold pre-read did not happen: %s", got)
        except asyncio.CancelledError:
            _CONDENSE_INFLIGHT.pop(name, None)
            log.info("context: fold work on %s stopped for a request; it resumes in the next gap", name)
            raise
        except Exception as exc:
            if not _CONDENSE_ALERTED.get(name):
                _CONDENSE_ALERTED[name] = True
                _alert("condense_failed", f"{exc}"[:300], engine=name)
            log.warning("context: background condense failed: %s", exc)
        finally:
            _CONDENSE_INFLIGHT.pop(name, None)

    def _schedule_condense(engine, req, info: dict) -> None:
        """Start the note if this reply crossed the 70% line. One per model."""
        if not info.get("managed"):
            return
        # HELD-NOTES: in the gap after this answer (never before the first word), park a RAM-cell
        # state at each boundary of the held region, so a later note swap is swapped in from RAM
        # (~0.5 s) and only the changed note and what follows are read. Fires on any managed answer
        # that had a held region; cancelled by a new request (her words win).
        pend = _HELD_PENDING.pop(engine.name, None)
        if pend and getattr(engine, "park_held_boundaries", None):
            prev = _PARK_TASK.get(engine.name)
            if prev is None or prev.done():
                rmsgs, bounds = pend
                # Hand the park the request's OWN render (text + token ids), captured now from the engine
                # (this request just finished, nothing newer has rendered yet). The park cuts THAT, so a
                # parked state is a true prefix of the request path's render — not a second render of its own.
                _text = getattr(engine, "_last_prompt_text", None)
                _toks = list(getattr(engine, "_last_tokens", None) or [])
                if _text and len(_toks) >= 2:
                    _PARK_TASK[engine.name] = asyncio.get_running_loop().create_task(
                        engine.park_held_boundaries(list(rmsgs), bounds, _text, _toks))
        # TRIGGER ON WHAT WAS SENT, NOT ON WHAT ARRIVED. thread_tokens is the
        # UNFOLDED size and the fold has already fixed it; measuring the 70%
        # line against it means the trigger believes the window is permanently
        # full and extends the fold after EVERY reply. MEASURED 2026-09-22: the
        # note count went 4 -> 6 -> 8 across three turns and the prompt was
        # crushed from 24,642 to 7,398 tokens for no reason, each extra note
        # changing the prefix and defeating the freeze it was meant to serve.
        sent = info.get("sent_tokens")
        if not sent:
            return
        ctx = int(info.get("ctx") or 0)
        budget = context_policy.Budget(
            ctx=ctx, reserve=int(info.get("reserve") or 0),
            room=int(info.get("room") or 512),
            prompt_tokens=int(sent))
        if not budget.should_condense:
            return
        if _CONDENSE_INFLIGHT.get(engine.name):
            return                            # one in flight; this one is dropped
        _CONDENSE_INFLIGHT[engine.name] = True
        # THE ORIGINAL turns, not the folded ones. req.messages has already been
        # replaced with the folded list by the time this runs, and a fold whose
        # signature was computed over FOLDED content can never match the client's
        # next request -- MEASURED 2026-09-22: it re-folded on every turn and the
        # freeze bought nothing (115 s where the frozen path costs 2.5 s).
        snapshot = list(_ARRIVED.get(engine.name) or req.messages or [])
        _CONDENSE_TASK[engine.name] = asyncio.get_running_loop().create_task(
            _condense_in_read_gap(engine, snapshot, ctx,
                                  int(info.get("reserve") or 0),
                                  int(info.get("room") or 512),
                                  time.monotonic(), req_tpl=req))

    _FOLD: dict[str, context_policy.FrozenFold] = hot.keep("fold", {})
    _CONDENSE_TASK: dict[str, asyncio.Task] = hot.keep("condense_task", {})   # the gap's note/park, so a request can make it yield
    # held-notes: the reordered messages + boundary message-counts for the gap to park as RAM-cell
    # states, and the task that does it (cancelled when a request arrives — her words win).
    _HELD_PENDING: dict[str, tuple] = hot.keep("held_pending", {})
    _PARK_TASK: dict[str, asyncio.Task] = hot.keep("held_park_task", {})

    def _yield_condense(engine) -> bool:
        """HER WORDS WIN (his law 2026-09-21: a slow task never holds her). A note
        being written, or a fold being parked, is background work on the one
        model; a person's message cancels it — the child's generation stops
        when its request is closed — and the fold carries on from where it was
        in the next gap (notes chain; a half-written note is simply dropped).
        Measured need 2026-10-18 run 4: messages landing inside the notes waited
        up to 66 s."""
        yielded = False
        for d in (_CONDENSE_TASK, _PARK_TASK):            # the note/fold park AND the held-notes park
            t = d.get(engine.name)
            if t is not None and not t.done():
                t.cancel()
                yielded = True
        if yielded:
            log.info("context: note/park yielded to a request on %s", engine.name)
        return yielded
    # fold-and-flip: the last gap pre-read per engine (slot, tokens, seconds, read)
    _PREREAD: dict[str, dict] = hot.keep("preread", {})
    # The last UNFOLDED message list seen per engine. The background fold must
    # extend from the originals or its signature describes a thread the client
    # never sends.
    _ARRIVED: dict[str, list] = hot.keep("arrived", {})

    def _as_messages(items) -> list:
        """apply_frozen/apply_note hand back plain dicts for what they replaced;
        the engine's _msg() reads attributes, so they go back to ChatMessage --
        tool_call_id included, or a strict client rejects a call whose result
        vanished."""
        from ..engines.base import ChatMessage as _CM
        out = []
        for m in items:
            if isinstance(m, dict):
                m = _CM(role=m.get("role", "user"), content=m.get("content", ""),
                        tool_call_id=m.get("tool_call_id"))
            out.append(m)
        return out

    def _held_region(engine, messages):
        """THE HELD-NOTES REGION (operator 2026-12-25). Lift the notes the model opened
        (read_prompt_ref results) to a region held WHOLE right after the head, within the
        eager share (eager_prompt_ctx_fraction, the same 0.25 that governs how much of the
        window notes may take); evict the longest-unused when the share is full.

        IN PLAY ONLY where the model opened notes -- i.e. a lazy-delivered ProSys under
        managed context. On every other path (an ordinary chat, an eager ProSys, a tool
        loop with non-note results, a fold) there are no read_prompt_ref results, so this
        returns the list UNCHANGED with pinned=1 and nothing downstream changes. The cost
        is a cheap char/4 estimate -- no model call, no tokenizer round-trip, per his law."""
        ctx = int(getattr(engine, "loaded_ctx", 0) or 0)
        share = max(1, int(ctx * get_settings().eager_prompt_ctx_fraction)) if ctx else 1
        return context_policy.plan_held(
            messages, share,
            lambda m: len(str(getattr(m, "content", "") or "")) // 4)

    def _condense_instruction() -> str:
        """The note's instruction: his file when ADONISLLM_CONDENSE_INSTRUCTION_FILE
        names one (her own words about what her memory must keep, read fresh each
        time so he can edit it live), else the engine's generic one."""
        f = os.environ.get("ADONISLLM_CONDENSE_INSTRUCTION_FILE")
        if f:
            try:
                t = open(f, encoding="utf-8").read().strip()
                if t:
                    return t
            except OSError as exc:
                log.warning("context: instruction file %s unreadable (%s); engine's own used", f, exc)
        return context_policy.CONDENSE_INSTRUCTION

    async def _extend_fold(engine, writer, who, messages, fold, keep_last: int):
        """Fold ONE more bounded slice into a NEW note. Existing notes are
        carried forward untouched -- a note is written once, from original
        turns, and never summarised again."""
        n = len(messages)
        last = n - keep_last
        i = max(max(1, int(getattr(fold, "pinned", 1))), fold.upto)   # never fold the head or the held region
        if i >= last:
            return None                      # nothing old enough left to fold
        picked, text = [], ""
        for j in range(i, last):
            body_j = str(getattr(messages[j], "content", "") or "")
            # 2.4 chars/token is MEASURED on table text (the 3.0 guess is what
            # overflowed a condenser and blanked a turn on 2026-09-22).
            if picked and (len(text) + len(body_j)) / 2.4 > context_policy.SLICE_TOKENS:
                break
            picked.append(j)
            text = (text + "\n\n" + body_j) if text else body_j
        if not picked:
            return None
        try:
            slice_tokens = len(await writer.tokenize(text))
        except Exception:
            slice_tokens = int(len(text) / 2.4)
        budget = context_policy.note_budget(slice_tokens)
        note, who2 = await _note_or_fallback(engine, writer, who, text, budget)
        fold.notes.append(note)
        fold.upto = picked[-1] + 1
        fold.covered_tokens += slice_tokens
        fold.sig = context_policy.span_signature(messages, fold.upto, getattr(fold, "pinned", 1))
        log.info("context: note %d folds %d message(s), %d tokens -> %d budget "
                 "(%d:1) by %s", len(fold.notes), len(picked), slice_tokens,
                 budget, max(1, slice_tokens // max(1, budget)), who2)
        return slice_tokens

    async def _manage_context(engine, req, body) -> dict:
        """Keep a managed model inside its window. Returns usage.context.

        Nothing here runs for an unmanaged model: it keeps the behaviour it has
        always had, including the refusal, which is the honest answer when
        nobody asked the server to manage anything.
        """
        info = {"managed": False}
        if not getattr(engine, "manage_context", False):
            return info
        if not (req.extra or {}).get("internal"):
            _yield_condense(engine)            # her words win over a note or a park in progress
        ctx = int(getattr(engine, "loaded_ctx", 0) or 0)
        reserve = await engine.ensure_reserve(req)
        room = context_policy.answer_room(
            (req.sampling.max_tokens if req.sampling else None),
            get_settings().max_output_tokens)
        info.update(managed=True, ctx=ctx, reserve=reserve, room=room,
                    shifted=context_policy.shift_is_live(
                        getattr(engine, "context_shift", "")),
                    condensed=False)
        if _CONDENSE_SECONDS.get(engine.name) is not None:
            info["note_ready_in_s"] = round(_CONDENSE_SECONDS[engine.name], 1)
        refusal = context_policy.refuse_multi(getattr(body, "n", 1))
        if refusal:
            raise HTTPException(status_code=400, detail=refusal)
        over_half = context_policy.refuse_reserve(reserve, ctx)
        if over_half:
            raise HTTPException(status_code=400, detail=over_half)
        too_big = context_policy.head_too_big(reserve, ctx, room)
        if too_big:
            raise HTTPException(status_code=400, detail=too_big)

        # THE BOUNDARY, declared and never guessed.
        if getattr(body, "x_adonis_new_conversation", False):
            _FOLD.pop(engine.name, None)
            _CONDENSE_SECONDS.pop(engine.name, None)
            _PREREAD.pop(engine.name, None)
            info["new_conversation"] = True

        # THE HELD-NOTES REGION, then the fold. _ARRIVED keeps the UNREORDERED list (the
        # gap fold re-derives the same reorder from it). The region lifts opened notes to
        # just after the head and raises `pinned` so the fold below covers only the talk
        # after them; pinned stays 1 and the list is unchanged when no note was opened.
        arrived = list(req.messages or [])
        _ARRIVED[engine.name] = arrived
        held = _held_region(engine, arrived)
        arrived = held.messages
        pinned_ = held.pinned
        if held:
            info["held_notes"] = held.kept
            if held.dropped:
                info["held_evicted"] = held.dropped
            log.info("context: %d note(s) held whole after the head%s",
                     len(held.kept),
                     (" — " + ", ".join(held.dropped) + " left, the share was full") if held.dropped else "")

        # APPLY THE FROZEN FOLD. Verified, never assumed: if the client's older
        # turns are not the ones this fold covers, the fold is wrong and goes.
        fold = _FOLD.get(engine.name)
        if fold is not None and not fold.valid_for(arrived):
            log.info("context: the thread changed under the fold — re-folding")
            _FOLD.pop(engine.name, None)
            fold = None
            info["refolded"] = True
        if fold:
            fold.pinned = pinned_                               # the region may have grown or shrunk
            fold.upto = max(fold.upto, pinned_)                 # never fold into the region
            req.messages = _as_messages(context_policy.apply_frozen(arrived, fold))
            info["condensed"] = True
            info["notes"] = len(fold.notes)
            info["note_from"] = "frozen"
            if _PREREAD.get(engine.name):
                info["preread"] = _PREREAD[engine.name]     # the slot already holding this fold
        elif held and pinned_ > 1:
            # No fold, but notes are held: the reorder itself is what the engine must see.
            req.messages = _as_messages(arrived)

        # NO STAGED READS. The first wiring staged each boundary with engine.preread, but
        # preread reads into the OTHER slot (it is the fold-and-flip primitive); on Kaimera's
        # 2-slot pool a short-prefix preread EVICTED the slot that held head+notes, so a swap
        # then re-read from the first note (live pass 2026-12-25: swap re-read 13,430, reused
        # only the 8k head). The region instead keeps the [head + notes] prefix byte-stable, so
        # the engine's own same-slot prefix reuse re-reads only from the note that changed. If
        # that natural reuse is not enough on this engine, same-slot staging needs a new engine
        # read-into-the-live-slot primitive (none exists today: preread targets the other slot,
        # and the live-slot n_predict:0 read lives inside _shared_prepare, not as a callable).
        if held and pinned_ > 1:
            info["held_boundaries"] = held.boundaries
            # Stash the REORDERED messages + boundaries so the post-answer gap can park a RAM-cell
            # state at each boundary (operator's RAM cell; done after the first word, never before).
            _HELD_PENDING[engine.name] = (list(arrived), list(held.boundaries))

        # thread_tokens -- the UNFOLDED size -- is a REPORT, not an input: every
        # decision below uses the folded size. It used to be measured on every
        # request, which meant a full /apply-template + /tokenize of the whole
        # unfolded thread (52,309 tokens on a real turn) to produce a number
        # nobody acts on, on the fast path as well as the slow one. It is now
        # measured only when a fold decision is actually being made, and on a
        # frozen request that already fits it is simply not reported. A field
        # that costs a full render of the thread every turn is a field that has
        # to earn it.
        async def _sent() -> int:
            return await engine.measure_prompt(
                {"messages": [engine._msg(m) for m in (req.messages or [])],
                 **({"tools": req.tools} if req.tools else {})})

        try:
            used = await _sent()
        except Exception as exc:
            log.warning("context: could not measure the prompt: %s", exc)
            info["measure_failed"] = True
            return info
        budget = context_policy.Budget(ctx=ctx, reserve=reserve, room=room,
                                       prompt_tokens=used)
        if not budget.must_condense:
            info["sent_tokens"] = used
            return info
        # A fold IS happening, so the unfolded size is now worth its render.
        try:
            info["thread_tokens"] = await engine.measure_prompt(
                {"messages": [engine._msg(m) for m in arrived],
                 **({"tools": req.tools} if req.tools else {})})
        except Exception:
            pass

        # STILL TOO BIG: extend the fold, one bounded note at a time, until it
        # fits. Existing notes are untouched, so everything before the new one
        # stays byte-identical and the engine re-reads only from there.
        writer, who = await _condense_engine(engine)
        fold = fold or context_policy.FrozenFold()
        fold.pinned = pinned_                               # the fold starts after the held region
        fold.upto = max(fold.upto, pinned_)
        _notes_before = len(fold.notes)
        for _ in range(8):                      # bounded: never an open loop
            added = await _extend_fold(engine, writer, who, arrived, fold,
                                       keep_last=_KEEP_LAST)
            if added is None:
                break
            req.messages = _as_messages(context_policy.apply_frozen(arrived, fold))
            try:
                used = await _sent()
            except Exception:
                break
            # FOLD TO THE 70% LINE, not merely until it fits. Stopping the
            # instant it fits frees the MINIMUM: MEASURED 2026-09-22, five folds
            # fired inside one turn because each bought about one token of
            # headroom and her tool loop refilled it in four rounds -- ~110 s
            # paid five times. Folding to the line costs the same ~110 s once
            # and buys ~30% of the window. Per-slice retention is unchanged
            # (still 8:1); the same material is folded, just batched.
            #
            # No caller-timing heuristic: "fold properly whenever you are forced
            # to fold at all" is right in the read gap and in a tool loop alike,
            # and needs no guess about who is on the other end.
            if used <= ctx * context_policy.CONDENSE_AT:
                break
        if fold:
            _FOLD[engine.name] = fold
            info.update(condensed=True, notes=len(fold.notes),
                        # HONEST: a request that applied a frozen fold AND then
                        # had to fold again is NOT "frozen". It said so, and a
                        # 171.5 s first token was reported as a frozen hit --
                        # the one label that promises it paid nothing.
                        note_from=("frozen" if len(fold.notes) == _notes_before
                                   else ("frozen + extended"
                                         if info.get("note_from") == "frozen"
                                         else "request path")),
                        notes_written=len(fold.notes) - _notes_before,
                        condensed_from=who)
        info["sent_tokens"] = used
        return info

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        x_adonis_autoload: str | None = Header(default=None),
        x_adonis_project: str | None = Header(default=None),
        x_adonis_store: str | None = Header(default=None),
    ):
        # Editor extensions (Zoo Code, Cline, Continue) can set custom HEADERS
        # on an OpenAI-compatible provider, but cannot add custom JSON body
        # keys. Header-less, the x_adonis_* knobs are therefore unreachable
        # from an editor: every coding turn gets the 50 host tools force-
        # attached plus up to lazy_ref_max_rounds speculative generations, and
        # an unloaded slot is a hard 409 with no way to opt in. Same knobs,
        # second door. The BODY still wins -- a header is only the fallback.
        # autoload defaults to False, so "unset" and "explicitly false" are
        # indistinguishable; a header can only ever turn it ON.
        if not body.x_adonis_autoload and _header_bool(x_adonis_autoload):
            body.x_adonis_autoload = True
        if body.x_adonis_project is None and x_adonis_project:
            body.x_adonis_project = x_adonis_project
        if body.x_adonis_store is None and x_adonis_store:
            body.x_adonis_store = x_adonis_store
        req = body.to_generation_request()
        _asked = req.model                      # the NAME as asked: what a store binds to
        # (project/store are resolved after the engine is known — they live on it)
        # This server serves models; it does not act on the box for them.
        # The only server-side tools left are the two that let a model walk its
        # own prompt web (list_prompt_refs / read_prompt_ref), and those are
        # attached by the project layer, not here. Tools the CLIENT supplies
        # round-trip untouched, the way they always did.
        engine = await _resolve_engine(req, body.x_adonis_autoload)
        # NO BINDINGS (operator law 2026-09-19). The ProSys and the memory store
        # were chosen when this model was started and live on the engine; an
        # explicit x_adonis_* on the request still wins, and "none" still
        # disables. Nothing is looked up in a table keyed by name.
        _project = _pref(body.x_adonis_project, _prosys_for(engine, body.model))
        _store = _pref(body.x_adonis_store, getattr(engine, "memory_store", None))
        # The project is applied AFTER the engine is known: eager-vs-lazy is
        # priced against the context the child is actually running.
        _apply_project(req, _project, set(body.model_fields_set), engine)
        _recalled = _apply_store(req, _store)
        # ONE answer, not two. A streamed reply that holds the note tools is written once, in
        # front of the caller: sse() below shows it as it comes and steps in only when it turns
        # out to be a note request. Anything else (not streamed, or a fixed form) keeps the
        # rounds before the reply, and the answer those rounds already wrote is the one sent.
        _note_names = _note_tool_names(req, _project)
        _note_rounds = _server_rounds(req)
        _notes_live = (bool(body.stream) and bool(_note_names) and _note_rounds > 0
                       and not any(f is not None for f in
                                   (req.response_format, req.json_schema, req.grammar)))
        _first = None
        try:
            if not _notes_live:
                _first = await _resolve_server_tools(engine, req, _project)
        except EngineCapabilityError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except EngineError as e:
            # Was uncaught here: the caller saw a bare 500 with no reason.
            raise HTTPException(status_code=503, detail=str(e)) from e
        # MANAGED CONTEXT runs HERE: after the project, the store and the server
        # tools have all had their say, because every one of them adds tokens.
        # Measuring before them would reserve and budget against a prompt that
        # is not the one the child receives.
        _ctxinfo = await _manage_context(engine, req, body)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        _trace_intake(req, _project,
                      [((t.get("function") or {}).get("name")) for t in (req.tools or [])],
                      store=_store, recalled=_recalled)

        if not body.stream:
            try:
                res = _first if _first is not None else await engine.generate(req)
            except EngineCapabilityError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            except EngineError as e:
                msg = str(e)
                if "exceeds the available context size" in msg:
                    _alert("context_mismatch", msg, model=req.model)
                raise HTTPException(status_code=503, detail=msg) from e
            # REPLY-END: the answer is written, the decode is free, and he is
            # about to start reading. Start the note now (a no-op unless this
            # reply crossed the 70% line, and never more than one in flight).
            _schedule_condense(engine, req, _ctxinfo)
            _trace_out(req.model, res.reasoning or "", res.text or "",
                       res.tool_calls, res.usage)
            _remember(_store, _asked, req, res.text or "")
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": created,
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": res.text,
                                "reasoning_content": res.reasoning or None,
                                "tool_calls": res.tool_calls or None},
                    "logprobs": res.logprobs,
                    "finish_reason": res.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": res.usage.prompt_tokens,
                    "completion_tokens": res.usage.completion_tokens,
                    "total_tokens": res.usage.total_tokens,
                    # What the window did this turn. A consumer budgets its next
                    # request on these; without them "managed" is a claim nobody
                    # can check from the outside.
                    **({"context": _ctxinfo} if _ctxinfo.get("managed") else {}),
                },
            })

        async def sse():
            head = {"id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"},
                                 "finish_reason": None}]}
            yield f"data: {json.dumps(head)}\n\n"
            _live = _LiveTrace(req.model)   # streams into the log as it arrives
            _calls: list = []
            _usage = None
            _ticks = 0
            _begun = False
            nonlocal _ctxinfo
            _pass, _watch, _last_text = 0, _notes_live, []
            try:
              while True:
                _held, _text, _notes = [], [], []
                async for d in engine.stream(req):
                    # REPLY-BEGIN: the first real token is out, so he has
                    # started reading. Start the note HERE only when another
                    # child writes it -- the tagger on SYCL runs beside Bonsai
                    # on Kaimera without contending for the same decode. When
                    # the model condenses itself, reply-end costs nothing and
                    # avoids fighting its own generation.
                    if not _begun and d.text and d.channel != "reasoning":
                        _begun = True
                        _w = (get_settings().condense_with or "").strip()
                        if _w and _w not in (getattr(engine, "serving_ids", None) or [getattr(engine, "serving_id", "") or ""]):
                            _schedule_condense(engine, req, _ctxinfo)
                    if d.usage is not None:
                        # Counts ride the ONE final chunk below, never a delta.
                        _usage = d.usage
                        continue
                    delta: dict = {}
                    if d.text and d.channel == "reasoning":
                        delta["reasoning_content"] = d.text
                        _live.add("reasoning", d.text)
                    elif d.text:
                        delta["content"] = d.text
                        _live.add("content", d.text)
                        _text.append(d.text)
                    if d.text:
                        _ticks += 1
                        if _ticks % 64 == 0:
                            _live.rate(engine)
                    _fin, _kept_back = d.finish_reason, False
                    if d.tool_call and _watch:
                        # Held until this pass ends: only then is it known whether the model
                        # asked for a note (answered here) or for the caller's own tool.
                        _held.append(d.tool_call)
                        _kept_back = True
                    elif d.tool_call:
                        delta["tool_calls"] = [d.tool_call]
                        _calls.append(d.tool_call)
                    if _watch and _fin and _held:
                        _notes = [c for c in _merge_calls(_held)
                                  if (c.get("function") or {}).get("name") in _note_names]
                        if _notes:
                            _fin, _kept_back = None, True     # not the end: the note is opened and it goes on
                        else:
                            for tc in _held:                  # the caller's own tools: handed over now
                                _calls.append(tc)
                                yield "data: " + json.dumps({
                                    "id": cid, "object": "chat.completion.chunk",
                                    "created": created, "model": req.model,
                                    "choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                                 "finish_reason": None}]}) + "\n\n"
                            _held = []
                    if _kept_back and not delta and _fin is None:
                        continue
                    chunk = {"id": cid, "object": "chat.completion.chunk",
                             "created": created, "model": req.model,
                             "choices": [{"index": 0, "delta": delta,
                                          "finish_reason": _fin}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                _last_text = _text
                if not _notes:
                    for tc in _held:      # the stream ended without saying so: nothing held is lost
                        _calls.append(tc)
                        yield "data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk",
                            "created": created, "model": req.model,
                            "choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                         "finish_reason": None}]}) + "\n\n"
                    break
                # The model asked for a note. Open it, and let it go on in the SAME reply. A
                # caller's tool asked in the same breath is dropped, as before: it asks again.
                # off the event loop: a tool may run a command that takes a while
                await run_in_threadpool(_note_results, req, _project, "".join(_text), _notes, _note_names)
                _MODEL_LOG.info("· %s opened %s", _label(req.model), ", ".join(
                    str((c.get("function") or {}).get("arguments") or "")[:60] for c in _notes))
                _pass += 1
                if _pass >= _note_rounds:
                    # Still asking after every allowed round: the tools go and words are required.
                    from ..engines.base import ChatMessage as _CM
                    req.tools = None
                    req.messages.append(_CM(role="user", content=_WORDS_NOW))
                    _watch = False
                _ctxinfo = await _manage_context(engine, req, body)   # the notes added tokens
            except HTTPException as e:
                _MODEL_LOG.error("✗ %s %s", req.model, e.detail)
                yield "data: " + json.dumps({"error": {"message": str(e.detail), "type": "engine_error"}}) + "\n\n"
            except (EngineError, EngineCapabilityError) as e:
                msg = str(e)
                if "exceeds the available context size" in msg:
                    _alert("context_mismatch", msg, model=req.model)
                _MODEL_LOG.error("✗ %s %s", req.model, msg)
                err = {"error": {"message": msg, "type": "engine_error"}}
                yield f"data: {json.dumps(err)}\n\n"
            _live.flush()                   # whatever is left, now — not later
            _said_text = "".join(_last_text) if _pass else "".join(_live.said)
            # calls and counts still land once, at the end: a tool call is only
            # meaningful once its fragments are merged, and usage arrives last.
            _trace_out(req.model, "", "", _calls, _usage)
            _live.rate(engine)
            _remember(_store, _asked, req, _said_text)
            # OpenAI streaming contract: a caller that sets
            # stream_options.include_usage gets ONE extra final chunk whose
            # `choices` array is EMPTY and which carries the token counts.
            # Editor clients read their token counter from exactly this chunk
            # -- Cline hardcodes include_usage:true, and with no chunk to read
            # its counter simply stays blank. Sent only when asked, so a client
            # that never opted in still sees the stream shape it expects.
            if _usage is not None and (body.stream_options or {}).get("include_usage"):
                yield "data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk",
                    "created": created, "model": req.model, "choices": [],
                    "usage": {
                        "prompt_tokens": _usage.prompt_tokens,
                        "completion_tokens": _usage.completion_tokens,
                        "total_tokens": _usage.total_tokens,
                        # What the window did this turn. A consumer budgets its next
                        # request on these; without them "managed" is a claim nobody
                        # can check from the outside.
                        **({"context": _ctxinfo} if _ctxinfo.get("managed") else {}),
                    },
                }) + "\n\n"
            # REPLY-END: if nothing started at reply-begin (the model writes
            # its own note), start it now that the decode is free.
            _schedule_condense(engine, req, _ctxinfo)
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    # --- MEMORY STORES (operator design 2026-09-12) -------------------------
    # "create assignable stores ... so when a model id is applied - its linked
    # to its own memories no matter who wore them last."
    @app.get("/admin/stores")
    async def stores_list():
        return {"stores": memory_stores.list_stores()}

    @app.post("/admin/stores")
    async def stores_create(body: StoreCreate):
        try:
            return memory_stores.create_store(body.name)
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex

    @app.get("/admin/stores/{name}")
    async def stores_get(name: str, limit: int = 50):
        st = memory_stores.get_store(name, limit)
        if st is None:
            raise HTTPException(status_code=404, detail=f"store {name!r} not found")
        return st

    @app.post("/admin/stores/{name}/memories")
    async def stores_remember(name: str, body: MemoryAdd):
        try:
            return memory_stores.add_memory(name, body.text, kind="note", tags=body.tags)
        except _vault.Locked as ex:
            raise HTTPException(status_code=423, detail=str(ex)) from ex
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex

    # --- THE MASTER'S WORD (his order 2026-12-21: «master can delete anything even if its password
    # protected.»). A locked thing is deleted either after it is unlocked, or by the master: the page
    # sends a pass in X-Master-Pass that brain/devices.py gave out after checking the master device's
    # fingerprint just now. The pass works once. Nothing unlocked asks for one, so nothing that worked
    # without a password before is changed.
    def _master(token: str | None) -> bool:
        try:
            return fp_devices.pass_ok(token)
        except fp_devices.Refused as ex:
            raise HTTPException(status_code=403, detail=str(ex)) from ex

    def _master_or_423(token: str | None, what: str) -> None:
        if not _master(token):
            raise HTTPException(status_code=423, detail=f"{what} is locked: unlock it first, or delete it as "
                                "the master (the master device's fingerprint)")

    @app.delete("/admin/stores/{name}/memories/{memory_id}")
    async def stores_forget(name: str, memory_id: str, x_master_pass: str | None = Header(default=None)):
        if memory_stores.is_locked(name):
            _master_or_423(x_master_pass, f"the memory bank {name}")
        if not memory_stores.forget(name, memory_id):
            raise HTTPException(status_code=404, detail=f"memory {memory_id!r} not in store {name!r}")
        return {"forgotten": memory_id, "store": name}

    @app.delete("/admin/stores/{name}")
    async def stores_delete(name: str, x_master_pass: str | None = Header(default=None)):
        """Delete a whole memory bank. Kept, never destroyed (see brain/stores.py delete_store)."""
        if not memory_stores.store_exists(name):
            raise HTTPException(status_code=404, detail=f"there is no memory bank named {name!r}")
        if memory_stores.is_locked(name):
            _master_or_423(x_master_pass, f"the memory bank {name}")
        try:
            return await run_in_threadpool(memory_stores.delete_store, name)
        except ValueError as ex:
            raise HTTPException(status_code=409, detail=str(ex)) from ex

    @app.post("/admin/stores/{name}/settings")
    async def stores_settings(name: str, body: StoreSettingsPatch):
        try:
            return memory_stores.save_settings(name, body.model_dump())
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex

    # --- LOCKS (his order 2026-12-21: chat threads and the memory «encrypted and password protected») ---
    # One shape for everything that can carry a password: protect (put one on), unlock, lock (close it
    # again), unprotect (take it off). The password is in the request body, never in the address, and is
    # not written to any log here. Wrong password = 403. Locked = 423.
    from ..brain import vault as _vault
    from ..brain import threads as chat_threads

    @app.exception_handler(_vault.Locked)
    async def _locked_answer(_request, ex):
        """Any door that meets something locked answers the same way: 423, with the reason in words."""
        return JSONResponse(status_code=423, content={"detail": str(ex)})

    def _locks(fn, *args):
        try:
            return fn(*args)
        except _vault.WrongPassword as ex:
            raise HTTPException(status_code=403, detail=str(ex)) from ex
        except _vault.Locked as ex:
            raise HTTPException(status_code=423, detail=str(ex)) from ex
        except _vault.VaultError as ex:
            raise HTTPException(status_code=500, detail=str(ex)) from ex
        except (KeyError, FileNotFoundError):
            raise HTTPException(status_code=404, detail="there is no such thing here") from None
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex

    def _pw(body: dict) -> str:
        pw = (body or {}).get("password")
        if not isinstance(pw, str) or not pw:
            raise HTTPException(status_code=400, detail="type a password")
        return pw

    @app.post("/admin/stores/{name}/protect")
    async def stores_protect(name: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, memory_stores.protect, name, _pw(body))

    @app.post("/admin/stores/{name}/unlock")
    async def stores_unlock(name: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, memory_stores.unlock, name, _pw(body))

    @app.post("/admin/stores/{name}/lock")
    async def stores_lock(name: str):
        return _locks(memory_stores.lock, name)

    @app.post("/admin/stores/{name}/unprotect")
    async def stores_unprotect(name: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, memory_stores.unprotect, name, _pw(body))

    @app.get("/admin/threads")
    async def threads_list():
        return {"threads": await run_in_threadpool(chat_threads.list_threads)}

    @app.post("/admin/threads")
    async def threads_create(body: dict = Body(default={})):
        body = body or {}
        return await run_in_threadpool(_locks, chat_threads.create, str(body.get("title") or ""),
                                       str(body.get("model") or ""), body.get("messages") or [])

    @app.get("/admin/threads/{tid}")
    async def threads_get(tid: str):
        return await run_in_threadpool(_locks, chat_threads.get, tid)

    @app.post("/admin/threads/{tid}")
    async def threads_save(tid: str, body: dict = Body(...)):
        body = body or {}
        msgs = body.get("messages")
        if msgs is not None and not isinstance(msgs, list):
            raise HTTPException(status_code=400, detail="messages is a list")
        return await run_in_threadpool(_locks, chat_threads.save, tid, body.get("title"), msgs, body.get("model"))

    @app.delete("/admin/threads/{tid}")
    async def threads_remove(tid: str, x_master_pass: str | None = Header(default=None)):
        try:
            locked = await run_in_threadpool(chat_threads.is_locked, tid)
        except KeyError:
            raise HTTPException(status_code=404, detail="there is no such thread") from None
        if locked:
            _master_or_423(x_master_pass, "this thread")
        if not await run_in_threadpool(chat_threads.remove, tid):
            raise HTTPException(status_code=404, detail="there is no such thread")
        return {"removed": tid}

    @app.post("/admin/threads/{tid}/protect")
    async def threads_protect(tid: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, chat_threads.protect, tid, _pw(body))

    @app.post("/admin/threads/{tid}/unlock")
    async def threads_unlock(tid: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, chat_threads.unlock, tid, _pw(body))

    @app.post("/admin/threads/{tid}/lock")
    async def threads_lock(tid: str):
        return _locks(chat_threads.lock, tid)

    @app.post("/admin/threads/{tid}/unprotect")
    async def threads_unprotect(tid: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, chat_threads.unprotect, tid, _pw(body))

    # --- delete / duplicate a whole ProSys; duplicate / copy / move one note (his order 2026-12-21) ---
    def _prosys_do(fn, *args):
        try:
            return fn(*args)
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        except ValueError as ex:
            raise HTTPException(status_code=409, detail=str(ex)) from ex

    @app.delete("/admin/projects/{name}")
    async def projects_delete(name: str, x_master_pass: str | None = Header(default=None)):
        """To the trash, never destroyed. Refused while a running model is using it. With a note locked it
        needs the notes unlocked, or the master's pass."""
        users = [e["name"] for e in available_engines() if e.get("loaded_model") and (
            e.get("prosys") == name or name in (e.get("prosys_by_name") or {}).values())]
        if users:
            raise HTTPException(status_code=409, detail=f"{name} is in use by the model running on "
                                + ", ".join(users) + ": give that model another ProSys first")
        as_master = bool(x_master_pass) and bool(prompt_projects.note_locks(name)["locked"]) and _master(x_master_pass)
        return await run_in_threadpool(_prosys_do, prompt_projects.delete_project, name, as_master)

    @app.post("/admin/projects/{name}/duplicate")
    async def projects_duplicate(name: str, body: dict = Body(default={})):
        return await run_in_threadpool(_prosys_do, prompt_projects.duplicate_project, name,
                                       str((body or {}).get("to") or ""))

    @app.post("/admin/projects/{name}/refs/{ref}/duplicate")
    async def projects_ref_duplicate(name: str, ref: str):
        return await run_in_threadpool(_prosys_do, prompt_projects.duplicate_ref, name, ref)

    @app.post("/admin/projects/{name}/refs/{ref}/copy_to")
    async def projects_ref_copy(name: str, ref: str, body: dict = Body(...)):
        return await run_in_threadpool(_prosys_do, prompt_projects.copy_ref, name, ref,
                                       str((body or {}).get("project") or ""), str((body or {}).get("as") or ""))

    @app.post("/admin/projects/{name}/refs/{ref}/move_to")
    async def projects_ref_move(name: str, ref: str, body: dict = Body(...)):
        return await run_in_threadpool(_prosys_do, prompt_projects.move_ref_out, name, ref,
                                       str((body or {}).get("project") or ""), str((body or {}).get("as") or ""))

    @app.get("/admin/projects/{name}/locks")
    async def projects_note_locks(name: str):
        """Which notes of this ProSys carry a password, and which are locked right now."""
        if not prompt_projects.get_project(name):
            raise HTTPException(status_code=404, detail=f"there is no ProSys named {name!r}")
        return prompt_projects.note_locks(name)

    @app.post("/admin/projects/{name}/notes/{ref}/protect")
    async def projects_note_protect(name: str, ref: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, prompt_projects.note_protect, name, ref, _pw(body))

    @app.post("/admin/projects/{name}/notes/{ref}/unlock")
    async def projects_note_unlock(name: str, ref: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, prompt_projects.note_unlock, name, ref, _pw(body))

    @app.post("/admin/projects/{name}/notes/{ref}/lock")
    async def projects_note_lock(name: str, ref: str):
        return _locks(prompt_projects.note_lock, name, ref)

    @app.post("/admin/projects/{name}/notes/{ref}/unprotect")
    async def projects_note_unprotect(name: str, ref: str, body: dict = Body(...)):
        return await run_in_threadpool(_locks, prompt_projects.note_unprotect, name, ref, _pw(body))

    # --- THE TOOL SHELF (his design 2026-12-21; brain/shelf.py): the Tools sidebar of the ProSys page.
    def _shelf(fn, *args):
        """One shelf action, its refusals said in words: 404 not there, 423 the vault is locked, 403 wrong
        password, 400 anything else that was asked wrongly."""
        try:
            return fn(*args)
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        except tool_shelf.VaultLocked as ex:
            raise HTTPException(status_code=423, detail=str(ex)) from ex
        except PermissionError as ex:
            raise HTTPException(status_code=403, detail=str(ex)) from ex
        except (ValueError, SyntaxError) as ex:
            raise HTTPException(status_code=400, detail=f"{type(ex).__name__}: {ex}") from ex

    def _shelf_project(name: str) -> str:
        if not prompt_projects.get_project(name):
            raise HTTPException(status_code=404, detail=f"there is no ProSys named {name!r}")
        return name

    @app.get("/admin/projects/{name}/tools")
    async def projects_tools(name: str):
        """Both tabs for one ProSys: Assigned (what its model is offered) and Shared (what everyone can
        reach), with the vault's state and the tools by category."""
        return await run_in_threadpool(_shelf, tool_shelf.view, _shelf_project(name))

    @app.post("/admin/projects/{name}/tools/{tool}/assign")
    async def projects_tool_assign(name: str, tool: str):
        await run_in_threadpool(_shelf, tool_shelf.assign, _shelf_project(name), tool)
        return await run_in_threadpool(_shelf, tool_shelf.view, name)

    @app.post("/admin/projects/{name}/tools/{tool}/unassign")
    async def projects_tool_unassign(name: str, tool: str):
        await run_in_threadpool(_shelf, tool_shelf.unassign, _shelf_project(name), tool)
        return await run_in_threadpool(_shelf, tool_shelf.view, name)

    @app.post("/admin/projects/{name}/tools/{tool}/run")
    async def projects_tool_run(name: str, tool: str, body: dict = Body(default={})):
        """Run one of the ProSys's tools from the sidebar, exactly as its model would."""
        return await run_in_threadpool(tool_shelf.run, _shelf_project(name), tool, (body or {}).get("inputs") or {})

    @app.get("/admin/tools/{tool}")
    async def tool_source(tool: str, project: str | None = None):
        return await run_in_threadpool(_shelf, tool_shelf.source, project or None, tool)

    @app.post("/admin/tools")
    async def tool_write(body: dict = Body(...)):
        """Make or change a tool file: a ProSys's own when `project` is given, else on the shared shelf."""
        return await run_in_threadpool(_shelf, tool_shelf.write, str((body or {}).get("name") or ""),
                                       str((body or {}).get("code") or ""), (body or {}).get("project") or None)

    @app.delete("/admin/tools/{tool}")
    async def tool_remove(tool: str, project: str | None = None):
        return {"removed": await run_in_threadpool(_shelf, tool_shelf.remove, tool, project or None)}

    @app.post("/admin/projects/{name}/vault/open")
    async def projects_vault_open(name: str, body: dict = Body(...)):
        return await run_in_threadpool(_shelf, tool_shelf.vault_open, name, str((body or {}).get("password") or ""))

    @app.post("/admin/projects/{name}/vault/lock")
    async def projects_vault_lock(name: str):
        return _shelf(tool_shelf.vault_lock, _shelf_project(name))

    @app.post("/admin/projects/{name}/vault/keys")
    async def projects_vault_put(name: str, body: dict = Body(...)):
        return _shelf(tool_shelf.vault_put, _shelf_project(name), str((body or {}).get("name") or ""),
                      str((body or {}).get("value") or ""))

    @app.delete("/admin/projects/{name}/vault/keys/{key}")
    async def projects_vault_delete(name: str, key: str):
        return _shelf(tool_shelf.vault_delete, _shelf_project(name), key)

    # --- REGISTERED DEVICES and the fingerprint keyhole (his order 2026-12-21, «BUILD AWAY»). The rules
    # are in brain/devices.py. Refused = 403 with the reason in words.
    def _dev(fn, *args):
        try:
            return fn(*args)
        except fp_devices.Refused as ex:
            raise HTTPException(status_code=403, detail=str(ex)) from ex
        except KeyError:
            raise HTTPException(status_code=404, detail="there is no such device") from None

    @app.get("/admin/devices")
    async def devices_state():
        return await run_in_threadpool(fp_devices.state)

    @app.post("/admin/devices/challenge")
    async def devices_challenge(body: dict = Body(default={})):
        """A fresh challenge for one fingerprint, and the passkeys registered at the name the page was
        opened at (`site`)."""
        site = str((body or {}).get("site") or "")[:253]
        return {"challenge": fp_devices.challenge(), "credentials": fp_devices.credentials(site)}

    @app.post("/admin/devices/setup")
    async def devices_setup(body: dict = Body(...)):
        return await run_in_threadpool(_dev, fp_devices.setup, body or {})

    @app.post("/admin/devices/prove")
    async def devices_prove(body: dict = Body(...)):
        return await run_in_threadpool(_dev, fp_devices.prove, body or {})

    @app.post("/admin/devices/add")
    async def devices_add(body: dict = Body(...)):
        return await run_in_threadpool(_dev, fp_devices.add, body or {})

    @app.post("/admin/devices/recover")
    async def devices_recover(body: dict = Body(...)):
        return await run_in_threadpool(_dev, fp_devices.recover, (body or {}).get("auth"))

    @app.delete("/admin/devices/{device_id}")
    async def devices_remove(device_id: str, x_master_pass: str | None = Header(default=None)):
        return await run_in_threadpool(_dev, fp_devices.remove, device_id, x_master_pass)

    @app.post("/admin/devices/{device_id}/master")
    async def devices_hand_on(device_id: str, x_master_pass: str | None = Header(default=None)):
        return await run_in_threadpool(_dev, fp_devices.hand_on, device_id, x_master_pass)

    def _scope_for(body: dict) -> str:
        kind, name = str(body.get("kind") or ""), str(body.get("name") or "")
        if kind == "bank":
            return memory_stores.scope_of(name)
        if kind == "thread":
            return chat_threads.scope_of(name)
        if kind == "note":
            return prompt_projects.note_scope_of(str(body.get("project") or ""), name)
        raise ValueError("kind is bank, thread or note")

    def _key_of(body: dict) -> bytes:
        import base64
        try:
            key = base64.b64decode(str(body.get("key") or ""), validate=True)
        except ValueError:
            key = b""
        if len(key) != 32:
            raise HTTPException(status_code=400, detail="that is not a key")
        return key

    @app.post("/admin/devices/keyhole")
    async def devices_keyhole(body: dict = Body(...)):
        """The fingerprint keyhole of one locked thing, for a device whose fingerprint was just checked.
        What comes back opens only with the owner's private key, which this server does not have."""
        body = body or {}
        await run_in_threadpool(_dev, fp_devices.ticket_ok, body.get("ticket"))
        hole = fp_devices.keyhole(_locks(_scope_for, body))
        if hole is None:
            raise HTTPException(status_code=404, detail="this has no fingerprint keyhole yet: open it once "
                                "with its password, and the fingerprint works from then on")
        return hole

    @app.post("/admin/devices/unlock")
    async def devices_unlock(body: dict = Body(...)):
        """Open a locked thing with its own key, which the browser took out of the fingerprint keyhole."""
        body = body or {}
        await run_in_threadpool(_dev, fp_devices.ticket_ok, body.get("ticket"))
        key, kind, name = _key_of(body), str(body.get("kind") or ""), str(body.get("name") or "")
        if kind == "bank":
            return await run_in_threadpool(_locks, memory_stores.unlock_key, name, key)
        if kind == "thread":
            return await run_in_threadpool(_locks, chat_threads.unlock_key, name, key)
        if kind == "note":
            return await run_in_threadpool(_locks, prompt_projects.note_unlock_key,
                                           str(body.get("project") or ""), name, key)
        raise HTTPException(status_code=400, detail="kind is bank, thread or note")

    @app.post("/admin/locks/lock_all")
    async def locks_lock_all():
        """Close every memory bank and thread that has a password and is open."""
        return {"locked": _vault.drop_all()}

    # --- THE ENCRYPTED DOOR (his order 2026-12-21: «e2e encryption for communication on a network ...
    # if its fast»). Its own small process in its own unit, so the plain door and everything that
    # uses it are untouched, and a restart of this server does not close it. See server/secure_door.py.
    _SECURE_UNIT = "adonisllm-secure"

    def _secure_state() -> dict:
        import subprocess as _sp
        from . import secure_door
        try:
            on = _sp.run(["systemctl", "--user", "is-active", _SECURE_UNIT], capture_output=True,
                         text=True, timeout=10).stdout.strip() == "active"
        except (OSError, _sp.SubprocessError):
            on = False
        return {"on": on, "port": secure_door.PORT, "fingerprint": secure_door.fingerprint()}

    async def _secure_view() -> dict:
        from . import lan
        st = await run_in_threadpool(_secure_state)
        found, _problems = await lan.my_addresses()
        st["addresses"] = [{"network": a.get("network") or a.get("kind") or "",
                            "console": f"https://{a['address']}:{st['port']}/ui"} for a in found]
        return st

    @app.get("/admin/network/secure")
    async def network_secure_get():
        return await _secure_view()

    @app.post("/admin/network/secure")
    async def network_secure_set(body: dict = Body(...)):
        import subprocess as _sp
        import sys as _sys
        from ..config import ROOT as _ROOT
        from . import lan, secure_door
        want = (body or {}).get("on")
        if not isinstance(want, bool):
            raise HTTPException(status_code=400, detail="on is true or false")
        now = (await run_in_threadpool(_secure_state))["on"]

        def switch():
            if want and not now:
                _sp.run(["systemd-run", "--user", "--unit", _SECURE_UNIT, "--collect",
                         f"--working-directory={_ROOT}", _sys.executable, "-m", "adonisllm.server.secure_door",
                         "--port", str(secure_door.PORT), "--to", str(get_settings().port)],
                        check=True, capture_output=True, text=True, timeout=30)
            elif now and not want:
                _sp.run(["systemctl", "--user", "stop", _SECURE_UNIT], check=True, capture_output=True,
                        text=True, timeout=30)
        try:
            if want and not now:
                found, _problems = await lan.my_addresses()
                await run_in_threadpool(secure_door.ensure_cert, [a["address"] for a in found])
            await run_in_threadpool(switch)
        except (OSError, _sp.SubprocessError) as ex:
            why = (getattr(ex, "stderr", "") or str(ex)).strip()
            raise HTTPException(status_code=500, detail=f"the encrypted door could not be switched: {why}") from ex
        await asyncio.sleep(1.2)
        st = await _secure_view()
        if st["on"] != want:
            raise HTTPException(status_code=500, detail="the encrypted door did not come " + ("up" if want else "down")
                                + f"; see: journalctl --user -u {_SECURE_UNIT}")
        return st

    # --- PROJECT PROMPT REFERENCE SYSTEM (operator design 2026-09-01) ---
    @app.get("/admin/projects")
    async def projects_list():
        return {"projects": prompt_projects.list_projects()}

    @app.post("/admin/projects")
    async def projects_create(body: ProjectCreate):
        try:
            return prompt_projects.create_project(body.name)
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex

    @app.get("/admin/projects/{name}")
    async def projects_get(name: str):
        p = prompt_projects.get_project(name)
        if p is None:
            raise HTTPException(status_code=404, detail=f"project {name!r} not found")
        return p

    @app.post("/admin/projects/{name}/system")
    async def projects_system(name: str, body: SystemSave):
        try:
            prompt_projects.save_system(name, body.text)
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        return {"saved": "system"}

    @app.post("/admin/projects/{name}/refs")
    async def projects_ref_save(name: str, body: RefSave):
        try:
            out = prompt_projects.save_ref(name, body.name, body.content,
                                           definition=body.definition,
                                           parent=body.parent)
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        return out

    @app.delete("/admin/projects/{name}/refs/{ref}")
    async def projects_ref_delete(name: str, ref: str, x_master_pass: str | None = Header(default=None)):
        try:
            locked = prompt_projects.note_is_locked(name, ref)
        except (FileNotFoundError, ValueError):
            locked = False
        if locked:
            _master_or_423(x_master_pass, f"the note {ref}")
        if not prompt_projects.delete_ref(name, ref):
            raise HTTPException(status_code=404, detail=f"ref {ref!r} not found")
        return {"trashed": ref}   # data-preservation law: moved to .trash/

    @app.get("/admin/projects/{name}/map")
    async def projects_map(name: str):
        """The whole web at a glance: every note, what it points at, what points AT it, and what is wrong.
        `unreachable` = nothing links to it and nothing names it, so it is never found; `named_not_linked` =
        no wire, but prose names it on purpose; `dead_links` = wires pointing at notes that do not exist."""
        if prompt_projects.get_project(name) is None:
            raise HTTPException(status_code=404, detail=f"project {name!r} not found")
        return prompt_projects.map_web(name)

    @app.post("/admin/projects/{name}/refs/{ref}/move")
    async def projects_ref_move(name: str, ref: str, body: RefMove):
        """Rehang a ref under a different parent, keeping its definition and leaving no dead wire behind."""
        try:
            out = prompt_projects.move_ref(name, ref, body.to_parent)
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        if out.get("moved") is None:
            raise HTTPException(status_code=404, detail=out.get("why") or "cannot move that ref")
        return out

    @app.post("/admin/projects/{name}/refs/{ref}/rename")
    async def projects_ref_rename(name: str, ref: str, body: dict = Body(...)):
        """Rename a note; every page that links to it or names it follows."""
        try:
            out = prompt_projects.rename_ref(name, ref, str((body or {}).get("to") or ""))
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        if out.get("renamed") is None:
            raise HTTPException(status_code=409, detail=out.get("why") or "cannot rename that note")
        return out

    @app.post("/admin/projects/{name}/refs/{ref}/replace")
    async def projects_ref_replace(name: str, ref: str, body: dict = Body(...)):
        """Put another note of the project in this one's place: what linked to it now links to the other."""
        try:
            out = prompt_projects.replace_ref(name, ref, str((body or {}).get("with") or ""))
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        if out.get("replaced") is None:
            raise HTTPException(status_code=409, detail=out.get("why") or "cannot replace that note")
        return out

    def _delivery_view(name: str) -> dict:
        st_ = get_settings()
        running = []
        for e in available_engines():
            if not e.get("loaded_model"):
                continue
            by = e.get("prosys_by_name") or {}
            names = [n for n, p in by.items() if p == name] if by else []
            if not names and e.get("prosys") != name:
                continue
            ctx = int(e.get("loaded_ctx") or 0) or int(st_.default_ctx)
            plan = prompt_projects.delivery_plan(name, ctx, st_.eager_prompt_ctx_fraction, bool(st_.lazy_refs))
            running.append({"engine": e.get("name"), "model": Path(str(e.get("loaded_model"))).name,
                            "names": names, **plan})
        return {"project": name, "lazy": prompt_projects.lazy_choice(name), "running": running,
                "server_lazy": bool(st_.lazy_refs), "server_fraction": st_.eager_prompt_ctx_fraction}

    @app.get("/admin/projects/{name}/delivery")
    async def projects_delivery_get(name: str):
        """This ProSys's lazy-load switch, and what it means right now for each running model that uses it."""
        if not prompt_projects.get_project(name):
            raise HTTPException(status_code=404, detail=f"there is no ProSys named {name!r}")
        return _delivery_view(name)

    @app.post("/admin/projects/{name}/delivery")
    async def projects_delivery_set(name: str, body: dict = Body(...)):
        """{"lazy": true | false | null}. null takes the choice away again: the server decides by size."""
        if not prompt_projects.get_project(name):
            raise HTTPException(status_code=404, detail=f"there is no ProSys named {name!r}")
        want = (body or {}).get("lazy")
        if want is not None and not isinstance(want, bool):
            raise HTTPException(status_code=400, detail="lazy is true, false or null")
        prompt_projects.set_lazy(name, want)
        return _delivery_view(name)

    @app.get("/admin/projects/{name}/layout")
    async def projects_layout_get(name: str):
        """Where each note sits on this ProSys's map, and how far it is zoomed."""
        if not prompt_projects.get_project(name):
            raise HTTPException(status_code=404, detail=f"there is no ProSys named {name!r}")
        return prompt_projects.get_layout(name)

    @app.post("/admin/projects/{name}/layout")
    async def projects_layout_save(name: str, body: dict = Body(...)):
        if not prompt_projects.get_project(name):
            raise HTTPException(status_code=404, detail=f"there is no ProSys named {name!r}")
        return prompt_projects.save_layout(name, body or {})

    @app.post("/admin/projects/{name}/refs/{ref}/retire")
    async def projects_ref_retire(name: str, ref: str, x_master_pass: str | None = Header(default=None)):
        """Retire a ref: file to .trash (never destroyed) AND every link to it removed, so nothing is left
        pointing at nothing. Plain delete leaves dead wires behind; this is the door that does both.
        With a note locked it needs the notes unlocked, or the master's pass (then `not_checked` names the
        locked notes whose links could not be looked at)."""
        as_master = bool(x_master_pass) and bool(prompt_projects.note_locks(name)["locked"]) and _master(x_master_pass)
        try:
            out = prompt_projects.retire_ref(name, ref, as_master)
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        if not out.get("to_trash") and not out.get("unlinked_from"):
            raise HTTPException(status_code=404, detail=f"ref {ref!r} not found")
        return out

    @app.get("/admin/projects/{name}/params")
    async def projects_params_get(name: str):
        """Sampler defaults this project applies when a request omits them."""
        return {"project": name,
                "params": prompt_projects.get_project_params(name),
                "keys": sorted(prompt_projects.PARAM_KEYS)}

    @app.post("/admin/projects/{name}/params")
    async def projects_params_save(name: str, body: dict = Body(...)):
        params = body.get("params", body) if isinstance(body, dict) else {}
        try:
            saved = prompt_projects.save_project_params(name, params)
        except OSError as ex:
            raise HTTPException(status_code=500, detail=str(ex)) from ex
        return {"saved": "params", "params": saved}

    @app.post("/admin/projects/{name}/expand")
    async def projects_expand(name: str, body: ExpandPreview):
        e = prompt_projects.expand(name, body.text)
        return {"text": e.text, "used": e.used,
                "unknown": e.unknown, "cycles": e.cycles}

    @app.get("/admin/models/hf_card")
    async def hf_card(model_id: str):
        """The model's own HuggingFace card (README.md), verbatim.

        The local GGUF carries typed facts; the card carries what the AUTHOR
        said — intended use, quant guidance, prompt format, the caveats that
        never make it into metadata.
        """
        m = await _get_model(model_id)
        if not m:
            raise HTTPException(status_code=404,
                                detail=f"model {model_id!r} not found")
        repo = downloader.repo_id_for_path(m.path)
        if not repo:
            raise HTTPException(status_code=404, detail=(
                "cannot tell which HuggingFace repo this file came from — "
                f"its path ({m.path}) matches neither models/<org>__<repo>/ "
                "nor a <org>/<repo>/ cache layout"))
        try:
            text = await run_in_threadpool(downloader.fetch_model_card, repo)
        except Exception as exc:  # noqa: BLE001 — hub errors belong to the caller
            raise HTTPException(status_code=502, detail=(
                f"{repo}: {type(exc).__name__}: {exc}")) from exc
        return {"model_id": m.id, "repo_id": repo, "text": text,
                "url": f"https://huggingface.co/{repo}"}

    @app.delete("/admin/models/downloads")
    async def download_forget(repo_id: str, filename: str | None = None):
        """Remove a download from the list — finished, failed, or running."""
        return downloader.forget(repo_id, filename)

    @app.get("/admin/api_keys")
    async def api_keys_get():
        """Current keys, shown in full: this is a localhost console and a key
        you cannot read is a key you cannot put in a client."""
        keys = get_settings().api_keys
        return {"enabled": bool(keys), "keys": keys,
                "note": "gates /v1/* only; /admin stays open for this console"}

    @app.post("/admin/api_keys")
    async def api_keys_set(body: dict):
        """Create (or set) the key. {} or {"key": ""} turns auth OFF again.

        Persisted to .env as ADONIS_API_KEYS so it survives a restart, and
        applied immediately by clearing the settings cache.
        """
        key = (body or {}).get("key")
        if key is None and (body or {}).get("generate"):
            key = "adl-" + secrets.token_urlsafe(32)
        keys = [key.strip()] if isinstance(key, str) and key.strip() else []
        _persist_env("ADONIS_API_KEYS", json.dumps(keys))
        os.environ["ADONIS_API_KEYS"] = json.dumps(keys)
        reload_settings()
        return {"enabled": bool(keys), "keys": keys}

    @app.get("/admin/logs")
    async def logs(source: str = "server", limit: int = 300,
                   after: int = 0, level: str = ""):
        """Live log tail for the console.

        source=server -> this process's own records (uvicorn access included).
        source=<engine name> -> that engine child's stdout log, which is where
        llama.cpp says things like "no usable GPU" that never reach us.
        Poll with `after` to stream only what is new.
        """
        if source == "model":
            # the inference trace: what went in, what it thought, what it said
            return {"source": "model",
                    **logbuf.tail(limit=limit, after=after, level=level,
                                  name=logbuf.MODEL_LOGGER)}
        if source and source != "server":
            try:
                eng = get_engine(source)
            except KeyError:
                raise HTTPException(status_code=404,
                                    detail=f"no engine {source!r}") from None
            lp = getattr(eng, "_log_path", None)
            if not lp or not Path(lp).exists():
                return {"lines": [], "last_seq": 0, "source": source,
                        "note": "this engine has not started a child yet"}
            txt = Path(lp).read_text(errors="replace").splitlines()
            keep = txt[-max(1, min(limit, 2000)):]
            return {"source": source, "last_seq": 0,
                    "lines": [{"seq": 0, "t": 0, "level": "CHILD",
                               "name": source, "msg": l} for l in keep]}
        return {"source": "server", **logbuf.tail(limit=limit, after=after,
                                                  level=level)}

    @app.get("/admin/logs/export")
    async def logs_export(source: str = "server", limit: int = 2000):
        """The same tail as a downloadable text file — one click, no shell."""
        d = await logs(source=source, limit=limit)
        body = logbuf.as_text(d.get("lines", [])) if source == "server" \
            else "\n".join(r["msg"] for r in d.get("lines", []))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return PlainTextResponse(
            body, headers={"Content-Disposition":
                           f'attachment; filename="adonisllm-{source}-{stamp}.log"'})

    @app.get("/admin/alerts")
    async def alerts():
        """Things the operator should see. Newest last; repeats are counted,
        not duplicated, so one misconfigured client cannot bury the rest."""
        return {"alerts": list(_ALERTS)}

    @app.delete("/admin/alerts")
    async def alerts_clear():
        _ALERTS.clear()
        return {"cleared": True}

    @app.get("/admin/models/vram")
    async def model_vram(model_id: str, ctx: int | None = None,
                         cache_type: str = "q8_0"):
        """What a given context will actually cost this model, and how sure.

        `basis` is the honest part: "measured" (>=2 real loads), "sampled"
        (one), or "unknown" -- in which case there is NO number, because a
        confident wrong figure is worse than none. `formula_mb` is the
        dense-attention upper bound for reference only; it runs ~2x high on
        archs that do not carry a KV cache on every layer.
        """
        m = await _get_model(model_id)
        if not m:
            raise HTTPException(status_code=404,
                                detail=f"model {model_id!r} not found")
        s = get_settings()
        ctx = int(ctx or m.context_length or s.default_ctx)
        weights_mb = int((m.size_bytes or 0) / (1024 * 1024))
        est = vram_profile.estimate(m.id, ctx, weights_mb, cache_type)
        BPE = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}
        formula_mb = None
        if m.n_layers and m.n_head_kv and m.head_dim:
            formula_mb = round(
                (2 * m.n_layers * ctx * m.n_head_kv * m.head_dim
                 * BPE.get(cache_type, 1.0625)) / (1024 * 1024))
        hw = detect_hw(); arc = hw.primary_arc
        total_mb = int(arc.vram_mb) if arc and arc.vram_mb else None
        return {
            "model_id": m.id, "ctx": ctx, "cache_type": cache_type,
            "weights_mb": weights_mb, "max_ctx": m.context_length,
            "vram_total_mb": total_mb,
            "formula_mb": formula_mb,          # upper bound, reference only
            "samples": vram_profile.samples(m.id, cache_type),
            **est,
        }

    @app.get("/admin/models/params")
    async def model_params(model_id: str):
        """Suggested sampling parameters with provenance. Tiers: the GGUF's
        own general.sampling.* -> repo generation_config.json -> vendor
        family defaults -> honest none."""
        m = await _get_model(model_id)
        if not m:
            raise HTTPException(status_code=404, detail=f"model {model_id!r} not found")
        from ..brain.families import suggested_params
        from ..models.registry import read_gguf_metadata
        meta = await run_in_threadpool(read_gguf_metadata, Path(m.path))
        params, source = suggested_params(m.family, meta, str(Path(m.path).parent))
        return {"model": m.id, "params": params, "source": source}

    def _loaded_ctx_for(engine) -> int:
        """The context the child is ACTUALLY running, or the configured default.
        The prompt strategy is priced against the real window, never a guess."""
        try:
            return int(getattr(engine, "loaded_ctx", 0) or 0) or int(get_settings().default_ctx)
        except (TypeError, ValueError):
            return int(get_settings().default_ctx)

    def _apply_project(req, project: str | None,
                       sent: set[str] | None = None, engine=None) -> None:
        """Expand [[refs]] in every message + inject the project system
        prompt (expanded) when the request carries none. Server-side, so
        EVERY caller gets the network — not just the UI."""
        if not project:
            return
        # Sampler defaults travel WITH the role. An explicit request value always wins,
        # but temperature and friends carry concrete schema defaults (temperature=0.8),
        # so "absent" cannot be told from "sent 0.8" by value -- model_fields_set lists
        # only what the payload actually contained.
        params = prompt_projects.get_project_params(project)
        if params:
            # THE SAMPLER LIVES ON req.sampling, NOT ON req.
            # This used to read `hasattr(req, key)` against the GenerationRequest,
            # whose fields are model/messages/prompt/sampling/tools/... -- never
            # max_tokens or temperature. Every sampler key therefore failed the
            # test and was dropped in silence: a project could carry parameters,
            # the route would store and return them, and not one of them ever
            # reached a generation. Storage round-tripping is not delivery.
            #
            # `sent` is what the CALLER actually put in the payload. It has to
            # come from the request body, because by this point the sampler has
            # already been filled in with schema defaults (and max_tokens with
            # the runaway cap), so "absent" and "sent the default" look the same
            # here. An explicit request value still always wins.
            sent = sent or set()
            for key, value in params.items():
                if key in sent:
                    continue
                if hasattr(req.sampling, key):
                    setattr(req.sampling, key, value)
                elif hasattr(req, key):
                    setattr(req, key, value)
        for m in req.messages:
            if isinstance(m.content, str) and "[[" in m.content:
                m.content = prompt_projects.expand(project, m.content).text
        if req.prompt is not None and "[[" in req.prompt:
            req.prompt = prompt_projects.expand(project, req.prompt).text
        if req.messages and not any(m.role == "system" for m in req.messages):
            proj = prompt_projects.get_project(project)
            sys_text = (proj or {}).get("system", "").strip()
            if sys_text:
                from ..engines.base import ChatMessage
                # the caller's own tools, read before the server adds any: a name the caller uses stays theirs
                _client_tools = {(t.get("function") or {}).get("name") for t in (req.tools or [])}
                # OPERATOR RULE (2026-09-10): "load the whole prompt system if
                # it detects multiple model ids for itself."
                #
                # A model wearing several names is serving several ROLES, and
                # the two strategies price out opposite ways for it:
                #
                #   lazy  -- a manifest plus two tools, so only the refs a turn
                #            needs get opened. Cheap in prompt tokens, but it
                #            costs a PROBE GENERATION on every single turn: the
                #            model has to be allowed to answer once just to see
                #            whether it wants a ref. MEASURED at 2.1x wall time.
                #   eager -- the whole prompt system inlined. Expensive the FIRST
                #            time that role is used, and free every time after:
                #            llama.cpp keeps each role's KV state in its RAM
                #            prompt cache (8 GiB, on by default) and restores it
                #            on a switch. MEASURED switching back and forth
                #            between two roles: 26 and 30 tokens re-prefilled out
                #            of 460 and 418.
                #
                # So a one-name model keeps lazy (it pays the probe, but never
                # pays a big prefill twice), and a many-named model goes eager:
                # it pays each role's prompt once, the cache holds them all, and
                # every turn after is a plain single generation.
                # OPERATOR RULE (2026-09-15): price this against the PROJECT'S
                # SIZE and the window actually loaded -- not against how many
                # nicknames the model happens to wear. A nickname is only an
                # anchor, so adding one must not change how anything is prompted.
                #
                # The two strategies price out opposite ways:
                #   eager -- the whole prompt system inlined. Expensive the FIRST
                #            time, free every time after: llama.cpp holds each
                #            role's KV state in its prompt cache and restores it
                #            on a switch (measured: 26 and 30 tokens re-prefilled
                #            out of 460 and 418 switching between two roles).
                #   lazy  -- a manifest plus two tools, so only the refs a turn
                #            needs get opened. Cheap in prompt tokens, but it
                #            costs a PROBE GENERATION on every single turn:
                #            MEASURED at 2.1x wall time.
                # So eager is the better deal whenever the project FITS. Lazy
                # exists for the case that made it necessary: inlining 'sdnext'
                # (~14k tokens) into a small window is a hard 400 from the child.
                st_ = get_settings()
                ctx_ = _loaded_ctx_for(engine)
                # A project may carry its own line (projects/<name>/delivery.json);
                # every other project keeps the server's.
                _own = prompt_projects.eager_fraction(project)
                frac_ = _own if _own is not None else st_.eager_prompt_ctx_fraction
                budget = max(1, int(ctx_ * frac_))
                exp_ = prompt_projects.expand(project, sys_text)
                whole = exp_.text
                est = len(whole) // 4          # ~4 chars/token, the usual rule
                # The ProSys's own lazy-load switch, when it has one, decides; with none set this is the
                # by-size rule above, unchanged (his order 2026-12-21: «a toggle - lazy load. so each
                # project can be catered to the user's needs»).
                plan_ = prompt_projects.delivery_decision(project, est, ctx_, st_.eager_prompt_ctx_fraction,
                                                          bool(st_.lazy_refs))
                if plan_["choice"] is not None:
                    (logging.getLogger("adonisllm").warning if plan_["fallback"]
                     else logging.getLogger("adonisllm").info)(
                        "project %r for %r: %s", project, req.model, plan_["why"])
                if plan_["mode"] == "lazy":
                    # Do NOT inline the ref bodies. Give the model a manifest and
                    # two tools so it opens only what this turn needs. Eagerly
                    # expanding 'sdnext' produced ~14k tokens of system prompt
                    # before the user had said anything.
                    # The refs the starter links DIRECTLY are the core (who it is, its laws): they come whole even
                    # here; only what hangs below them waits to be opened (his order, 2026-09-30, same as Rozi's —
                    # lazy used to strip those to titles too, and a role lost its own core the moment it outgrew).
                    refs_ = (prompt_projects.get_project(project) or {}).get("refs") or {}
                    core = [n for n in dict.fromkeys(prompt_projects.links(sys_text)) if n in refs_]
                    content = sys_text
                    for name_ in core:
                        content = content.replace(f"[[{name_}]]", refs_[name_])
                    content = prompt_tools.strip_links(tool_shelf.plain_links(content))
                    rest = set(refs_) - set(core)
                    man = prompt_tools.manifest(project, only=rest) if rest else ""
                    if man:
                        content = f"{content}\n\n{man}"
                    extra = prompt_tools.tools_for(project, only=rest) if rest else []
                    if extra:
                        req.tools = list(req.tools or []) + extra
                    if plan_["choice"] is not None:
                        logging.getLogger("adonisllm").info(
                            "project %r stays LAZY for %r: its own lazy-load switch (~%d tokens, "
                            "%d-token window)", project, req.model, est, ctx_)
                    else:
                        logging.getLogger("adonisllm").info(
                            "project %r stays LAZY for %r: ~%d tokens would not fit "
                            "the %d-token budget (%.0f%% of a %d-token window%s)",
                            project, req.model, est, budget,
                            frac_ * 100, ctx_,
                            ", the project's own line" if _own is not None else "")
                else:
                    content = whole
                    # Eager inlines only the refs the prompt actually LINKS.
                    # A project whose refs are linked from nothing (the 'SDNXT'
                    # shape: ten orphan notes) would otherwise go eager and
                    # leave every one of them unreachable -- no inline copy, no
                    # manifest, no tools, where lazy would at least have offered
                    # them. So whatever was not inlined still gets a manifest
                    # and the two navigation tools. The modes differ in HOW a
                    # ref arrives, never in WHETHER it can be reached.
                    all_refs = set(((prompt_projects.get_project(project) or {})
                                    .get("refs") or {}).keys())
                    rest = all_refs - set(exp_.used)
                    if rest:
                        man = prompt_tools.manifest(project, only=rest)
                        if man:
                            content = f"{content}\n\n{man}"
                        extra = prompt_tools.tools_for(project, only=rest)
                        if extra:
                            req.tools = list(req.tools or []) + extra
                    # Say it out loud either way: the operator should read WHY
                    # in his own log rather than decode a stack.
                    if plan_["choice"] is not None:
                        logging.getLogger("adonisllm").info(
                            "project %r expanded WHOLE for %r: its own lazy-load switch (~%d tokens, "
                            "%d-token window); %d ref(s) inlined, %d offered on demand",
                            project, req.model, est, ctx_, len(set(exp_.used)), len(rest))
                    else:
                        logging.getLogger("adonisllm").info(
                            "project %r expanded WHOLE for %r: ~%d tokens within the "
                            "%d-token budget (%.0f%%%s) of a %d-token window; %d ref(s) "
                            "inlined, %d offered on demand",
                            project, req.model, est, budget, frac_ * 100,
                            ", the project's own line" if _own is not None else "",
                            ctx_, len(set(exp_.used)), len(rest))
                # THE TOOL SHELF (his design 2026-12-21, brain/shelf.py): the tools this ProSys is assigned are
                # handed to its model. A ProSys with no tools is untouched. A lazy ProSys gets them by
                # category with two tools (list_tools / use_tool); otherwise each tool is its own card.
                try:
                    content = tool_shelf.plain_links(content)
                    _lazy_tools = plan_["mode"] == "lazy"
                    _cards = tool_shelf.cards(project, lazy=_lazy_tools, taken=_client_tools)
                    if _cards:
                        if _lazy_tools:
                            content = f"{content}\n\n{tool_shelf.manifest(project, _client_tools)}"
                        req.tools = list(req.tools or []) + _cards
                        req._shelf_names = {c["function"]["name"] for c in _cards}
                        req._shelf_lazy = _lazy_tools
                except Exception as _exc:            # a broken shelf never costs a turn
                    logging.getLogger("adonisllm").warning("tools of project %r not handed over: %s", project, _exc)
                req.messages.insert(0, ChatMessage(role="system", content=content))

    # --- rerank (Cohere/Jina convention) --------------------------------
    @app.post("/v1/rerank")
    async def rerank(body: RerankRequest):
        minfo = await _get_model(body.model)
        if minfo and not minfo.is_reranker:
            raise HTTPException(
                status_code=400,
                detail=(f"{body.model!r} is not a reranker — its GGUF has no "
                        "classification head (cls.* tensors). Load a reranker "
                        "such as bge-reranker-v2-m3."))
        model_path = minfo.path if minfo else body.model
        engine = _engine_holding(model_path)
        if engine is None:
            raise HTTPException(
                status_code=409,
                detail=(f"model {body.model!r} is not loaded. Load it first "
                        "(POST /admin/models/load)."))
        try:
            results = await engine.rerank(body.query, body.documents, body.top_n)
        except EngineCapabilityError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        except EngineError as ex:
            raise HTTPException(status_code=503, detail=str(ex)) from ex
        return {"model": body.model, "object": "rerank",
                "results": results[:body.top_n] if body.top_n else results}

    # --- tokenizer surface ----------------------------------------------
    @app.post("/v1/tokenize")
    async def tokenize(body: TokenizeRequest):
        req = GenerationRequest(model=body.model, prompt=body.content)
        engine = await _resolve_engine(req, False)
        try:
            toks = await engine.tokenize(body.content)
        except EngineCapabilityError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        return {"model": req.model, "tokens": toks, "count": len(toks)}

    @app.post("/v1/detokenize")
    async def detokenize(body: DetokenizeRequest):
        req = GenerationRequest(model=body.model, prompt="")
        engine = await _resolve_engine(req, False)
        try:
            text = await engine.detokenize(body.tokens)
        except (EngineCapabilityError, AttributeError) as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        return {"model": req.model, "content": text}

    # --- OpenAI: legacy completions (raw prompt, NO chat template) -------
    @app.post("/v1/completions")
    async def completions(body: CompletionRequest):
        bad = body.unsupported()
        if bad:
            raise HTTPException(
                status_code=400,
                detail=(f"unsupported parameter(s): {', '.join(bad)}. The "
                        "backend cannot honour them, and AdonisLLM refuses a "
                        "parameter it would have to ignore."))
        req = body.to_generation_request()
        engine = await _resolve_engine(req, body.x_adonis_autoload)
        _proj = _pref(body.x_adonis_project, _prosys_for(engine, body.model))
        _apply_project(req, _proj, set(body.model_fields_set), engine)
        cid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not body.stream:
            try:
                res = await engine.generate(req)
            except EngineCapabilityError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            except EngineError as e:
                msg = str(e)
                if "exceeds the available context size" in msg:
                    _alert("context_mismatch", msg, model=req.model)
                raise HTTPException(status_code=503, detail=msg) from e
            return JSONResponse({
                "id": cid, "object": "text_completion", "created": created,
                "model": req.model,
                "choices": [{"index": 0, "text": res.text, "logprobs": res.logprobs,
                             "finish_reason": res.finish_reason}],
                "usage": {
                    "prompt_tokens": res.usage.prompt_tokens,
                    "completion_tokens": res.usage.completion_tokens,
                    "total_tokens": res.usage.total_tokens,
                },
            })

        async def sse():
            _usage = None
            try:
                async for d in engine.stream(req):
                    if d.usage is not None:
                        _usage = d.usage
                        continue
                    chunk = {"id": cid, "object": "text_completion",
                             "created": created, "model": req.model,
                             "choices": [{"index": 0, "text": d.text,
                                          "logprobs": d.logprobs,
                                          "finish_reason": d.finish_reason}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
            except (EngineError, EngineCapabilityError) as e:
                err = {"error": {"message": str(e), "type": "engine_error"}}
                yield f"data: {json.dumps(err)}\n\n"
            # Same contract as /v1/chat/completions: counts only when asked.
            if _usage is not None and (body.stream_options or {}).get("include_usage"):
                yield "data: " + json.dumps({
                    "id": cid, "object": "text_completion",
                    "created": created, "model": req.model, "choices": [],
                    "usage": {
                        "prompt_tokens": _usage.prompt_tokens,
                        "completion_tokens": _usage.completion_tokens,
                        "total_tokens": _usage.total_tokens,
                    },
                }) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    # --- OpenAI: embeddings --------------------------------------------
    @app.post("/v1/embeddings")
    async def embeddings(body: EmbeddingsRequest):
        texts = [body.input] if isinstance(body.input, str) else body.input
        minfo = await _get_model(body.model)
        model_path = minfo.path if minfo else body.model
        engine = _engine_holding(model_path)
        if engine is None:
            raise HTTPException(status_code=409,
                                detail=f"model {body.model!r} is not loaded")
        try:
            vecs = await engine.embed(texts, model_ref=body.model)
        except (EngineError, EngineCapabilityError) as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return {
            "object": "list", "model": body.model,
            "data": [{"object": "embedding", "index": i, "embedding": v}
                     for i, v in enumerate(vecs)],
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    return hot.adopt(app)
