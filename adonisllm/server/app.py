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

from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (FileResponse, JSONResponse, PlainTextResponse,
                               StreamingResponse)
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..config import ROOT, get_settings, reload as reload_settings
from ..engines.base import (EngineCapabilityError, EngineError,
                            GenerationRequest)
from ..engines.router import (available_engines, get_engine, live_engines,
                              plan, select_engine)
from ..brain import projects as prompt_projects
from ..models import vram_profile
from . import logbuf
from ..brain import prompt_tools
from ..brain import stores as memory_stores
from ..models import aliases, downloader, last_load, registry
from ..models.hardware import detect as detect_hw
from .schemas import MemoryAdd, StoreBindingSet, StoreCreate, StoreSettingsPatch
from .schemas import (
    CompletionRequest,
    DetokenizeRequest,
    ExpandPreview,
    BindingSet,
    ProjectCreate,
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

_ENGINE_CHOICES = ("auto", "llamacpp_sycl", "llamacpp_vulkan", "kaimera",
                   "llamacpp_cpu")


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


class UnloadRequest(BaseModel):
    engine: str | None = None      # None = unload every engine


class SettingsUpdate(BaseModel):
    hf_token: str | None = None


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
    if engine == "kaimera":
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

    @app.get("/ui")
    async def ui():
        # no-store: the console is edited in place and a cached copy silently
        # shows OLD controls after a change — the edit lands on disk, the
        # browser keeps serving yesterday's markup, and it reads as "the fix
        # did not work". The file is tiny; never cache it.
        return FileResponse(_ui_index, media_type="text/html",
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
        st = get_settings()
        return {"hf_token_set": bool(st.hf_token)}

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

    @app.get("/admin/models")
    async def admin_models(refresh: bool = False):
        if refresh:
            registry.invalidate()
        loaded = _loaded_map()
        models = []
        for m in await _scan():
            d = m.to_dict()
            d["loaded_on"] = next((n for n, p in loaded.items() if p == m.path), None)
            d["aliases"] = aliases.aliases_for(m.id)
            from ..engines.base import Workload as _W
            rec, why = plan(m, _W.LATENCY)
            d["recommended_engine"], d["recommended_reason"] = rec, why
            models.append(d)
        return {"models": models}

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
        # Settings stored on the nickname fill only the fields this request
        # left unset -- an explicit value in the body always wins.
        # by nickname first, then by the model it resolved to -- the UI loads
        # by real id, which used to lose the settings entirely.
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

        # --- VRAM budget guard (skip with force=true) --------------------
        # Offload-aware: reserve only the weights that actually land in VRAM given
        # each engine's -ngl. Kaimera holds up to two copies (SYCL prefill + Vulkan
        # decode); lowering kaimera_prefill_gpu_layers shrinks the prefill copy so a
        # big model fits. See _gpu_weight_bytes / _engine_vram_need.
        # The processor lane holds nothing on the card, so the VRAM budget has
        # no opinion about it. Guarding it would refuse a load for the capacity
        # of a device it never touches.
        if not body.force and body.engine != "llamacpp_cpu":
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
                    if body.engine == "kaimera":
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
        }.items() if v is not None}
        if m.is_reranker:
            opts["reranker"] = True
        elif m.is_embedder:
            opts["embedder"] = True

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

    @app.get("/admin/models/downloads")
    async def downloads():
        return {"jobs": [j.__dict__ for j in downloader.all_jobs()]}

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
        # Alias ids ("MAIN" — the earlier-project house convention — and "auto") resolve
        # to the model that is ALREADY loaded, LM-Studio-style. The explicit-
        # load law is untouched: nothing loads here, and with zero or multiple
        # models loaded the alias is ambiguous → the honest 409 below names it.
        if req.model in ("MAIN", "auto"):
            held = _loaded_map()
            if len(held) == 1:
                req.model = next(iter(held.values()))
            elif len(held) > 1:
                raise HTTPException(
                    status_code=409,
                    detail=(f"alias {req.model!r} is ambiguous — "
                            f"{len(held)} models loaded: {sorted(held.values())}. "
                            "Address one by its exact id."),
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

    async def _resolve_server_tools(engine, req, project: str | None) -> None:
        """Answer the model's own prompt-navigation calls before it replies.

        list_prompt_refs / read_prompt_ref read files on THIS box, so a client
        cannot execute them -- the server must. Run short non-streaming turns
        until the model stops asking for refs, then let the caller stream (or
        return) the real answer with those refs already in context. Tools the
        CLIENT supplied are ignored here and still round-trip as normal.
        """
        st = get_settings()
        names = set()
        if project and st.lazy_refs:
            # Probe ONLY when the model actually holds the ref tools. A project
            # with no refs gets [] from tools_for(), so it cannot emit a call --
            # yet this loop used to generate the entire answer once to discover
            # that, and the caller then generated it a second time.
            # MEASURED (Qwen3.5-4B bound to "General Use", 0 refs, max_tokens=64):
            # two child tasks, 64 tokens generated EACH, 3.69 s -- against one
            # task, 64 tokens, 1.73 s with the binding forced off. 2.1x for
            # nothing. Projects that do have refs are unaffected: their tools are
            # attached, so the probe still runs and still fetches refs.
            attached = {(t.get("function") or {}).get("name")
                        for t in (req.tools or [])}
            names |= {n for n in prompt_tools.TOOL_NAMES if n in attached}
        if not names:
            return
        from ..engines.base import ChatMessage
        rounds = max(0, int(get_settings().lazy_ref_max_rounds))
        for _ in range(rounds):
            res = await engine.generate(req)
            calls = [c for c in (res.tool_calls or [])
                     if (c.get("function") or {}).get("name") in names]
            if not calls:
                return
            req.messages.append(ChatMessage(role="assistant", content=res.text or "",
                                            tool_calls=res.tool_calls))
            for c in calls:
                fn = c.get("function") or {}
                raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else (raw or {})
                except Exception:
                    args = {}
                nm = fn.get("name")
                out = prompt_tools.run(project, nm, args)
                req.messages.append(ChatMessage(
                    role="tool", name=nm, tool_call_id=c.get("id", nm),
                    content=json.dumps(out)))

        # Rounds exhausted and it is STILL asking for tools. Handing back now
        # produces an empty reply -- the model emits another tool call, there is
        # nobody left to run it, and the user sees "(empty)". So take the tools
        # away and require words: it has the results already, it just has to say
        # what happened.
        req.tools = None
        req.messages.append(ChatMessage(
            role="user",
            content="Stop calling tools. Using only the tool results above, "
                    "tell me plainly what you did and what the outcome was. "
                    "If something failed, say so and why."))

    _MODEL_LOG = logging.getLogger(logbuf.MODEL_LOGGER)

    def _trace_intake(req, project, tool_names, store=None, recalled=0) -> None:
        """What went IN. Names and shapes, not the whole prompt -- dumping a
        100k-token editor prompt would bury everything else."""
        try:
            msgs = req.messages or []
            chars = sum(len(getattr(m, "content", "") or "") for m in msgs)
            last = ""
            for m in reversed(msgs):
                if getattr(m, "role", "") == "user":
                    last = (getattr(m, "content", "") or "").strip()
                    break
            if len(last) > 400:
                last = last[:400] + f"… (+{len(last) - 400} chars)"
            _MODEL_LOG.info(
                "▶ IN  %s | %d msgs, %d chars%s%s\n    ask: %s",
                _label(req.model), len(msgs), chars,
                f" | project {project}" if project else "",
                (f" | memory {store} ({recalled} recalled)" if store else "")
                + (f" | tools {len(tool_names)}" if tool_names else ""),
                last or "(no user turn)")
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
        _project = prompt_projects.resolve_project(body.x_adonis_project, req.model)
        _apply_project(req, _project, set(body.model_fields_set))
        _store = memory_stores.resolve_store(body.x_adonis_store, _asked)
        _recalled = _apply_store(req, _store)
        # This server serves models; it does not act on the box for them.
        # The only server-side tools left are the two that let a model walk its
        # own prompt web (list_prompt_refs / read_prompt_ref), and those are
        # attached by the project layer, not here. Tools the CLIENT supplies
        # round-trip untouched, the way they always did.
        engine = await _resolve_engine(req, body.x_adonis_autoload)
        await _resolve_server_tools(engine, req, _project)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        _trace_intake(req, _project,
                      [((t.get("function") or {}).get("name")) for t in (req.tools or [])],
                      store=_store, recalled=_recalled)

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
                },
            })

        async def sse():
            head = {"id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"},
                                 "finish_reason": None}]}
            yield f"data: {json.dumps(head)}\n\n"
            _think: list[str] = []          # accumulated so the trace is verbatim
            _said: list[str] = []
            _calls: list = []
            _usage = None
            try:
                async for d in engine.stream(req):
                    if d.usage is not None:
                        # Counts ride the ONE final chunk below, never a delta.
                        _usage = d.usage
                        continue
                    delta: dict = {}
                    if d.text and d.channel == "reasoning":
                        delta["reasoning_content"] = d.text
                        _think.append(d.text)
                    elif d.text:
                        delta["content"] = d.text
                        _said.append(d.text)
                    if d.tool_call:
                        delta["tool_calls"] = [d.tool_call]
                        _calls.append(d.tool_call)
                    chunk = {"id": cid, "object": "chat.completion.chunk",
                             "created": created, "model": req.model,
                             "choices": [{"index": 0, "delta": delta,
                                          "finish_reason": d.finish_reason}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
            except (EngineError, EngineCapabilityError) as e:
                msg = str(e)
                if "exceeds the available context size" in msg:
                    _alert("context_mismatch", msg, model=req.model)
                _MODEL_LOG.error("✗ %s %s", req.model, msg)
                err = {"error": {"message": msg, "type": "engine_error"}}
                yield f"data: {json.dumps(err)}\n\n"
            _trace_out(req.model, "".join(_think), "".join(_said), _calls, _usage)
            _remember(_store, _asked, req, "".join(_said))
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
                    },
                }) + "\n\n"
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

    @app.get("/admin/stores/bindings")
    async def store_bindings_get():
        return {"bindings": memory_stores.get_bindings()}

    @app.post("/admin/stores/bindings")
    async def store_bindings_set(body: StoreBindingSet):
        try:
            return {"bindings": memory_stores.set_binding(body.name, body.store)}
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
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
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex

    @app.delete("/admin/stores/{name}/memories/{memory_id}")
    async def stores_forget(name: str, memory_id: str):
        if not memory_stores.forget(name, memory_id):
            raise HTTPException(status_code=404, detail=f"memory {memory_id!r} not in store {name!r}")
        return {"forgotten": memory_id, "store": name}

    @app.post("/admin/stores/{name}/settings")
    async def stores_settings(name: str, body: StoreSettingsPatch):
        try:
            return memory_stores.save_settings(name, body.model_dump())
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex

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

    # ROUTE-ORDER LAW: static /bindings MUST register before /{name},
    # or FastAPI captures "bindings" as a project name and 404s.
    @app.get("/admin/projects/bindings")
    async def bindings_get():
        return {"bindings": prompt_projects.get_bindings()}

    @app.post("/admin/projects/bindings")
    async def bindings_set(body: BindingSet):
        # The project belongs to the NICKNAME (operator law 2026-09-10): a model
        # may carry many nicknames, each with its own project, so ONE loaded
        # model serves many purposes — the caller picks the role by the name it
        # asks for. A project may still be assigned ONLY when the nickname's
        # model is currently loaded (operator rule). Unbinding (project=None) is
        # always allowed, so a stale binding can be cleared after an unload.
        name = body.target
        if not name:
            raise HTTPException(status_code=400,
                                detail="a model id or nickname is required")
        if body.project:
            # A project binds to a NAME, and a model answers to several: its own
            # model id AND every nickname on it. Both are bindable, so one model
            # serves many purposes — bind the bare id for its default role and a
            # nickname for each other role.
            target = aliases.resolve(name) or name
            m = await _get_model(target)
            if not m:
                raise HTTPException(status_code=404, detail=(
                    f"{name!r} is neither a known nickname nor a model id"))
            if m.path not in _loaded_map().values():
                where = (f"nickname {name!r} points at {target!r}, which is"
                         if target != name else f"{name!r} is")
                raise HTTPException(status_code=409, detail=(
                    f"{where} not loaded — load it first, then assign a project"))
        try:
            return {"bindings": prompt_projects.set_binding(name, body.project)}
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex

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
            prompt_projects.save_ref(name, body.name, body.content)
        except FileNotFoundError as ex:
            raise HTTPException(status_code=404, detail=str(ex)) from ex
        except ValueError as ex:
            raise HTTPException(status_code=400, detail=str(ex)) from ex
        return {"saved": body.name}

    @app.delete("/admin/projects/{name}/refs/{ref}")
    async def projects_ref_delete(name: str, ref: str):
        if not prompt_projects.delete_ref(name, ref):
            raise HTTPException(status_code=404, detail=f"ref {ref!r} not found")
        return {"trashed": ref}   # data-preservation law: moved to .trash/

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

    def _names_of(requested: str) -> list[str]:
        """Every name this model answers to: its model id plus its nicknames.

        A nickname IS a model id here -- the operator's words. One loaded model
        wearing several names is one model serving several purposes, which is
        exactly the case this is asked to detect.
        """
        model_id = aliases.resolve(requested) or requested
        return [model_id] + list(aliases.aliases_for(model_id))

    def _apply_project(req, project: str | None,
                       sent: set[str] | None = None) -> None:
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
                names = _names_of(req.model)
                if get_settings().lazy_refs and len(names) < 2:
                    # Do NOT inline the ref bodies. Give the model a manifest and
                    # two tools so it opens only what this turn needs. Eagerly
                    # expanding 'sdnext' produced ~14k tokens of system prompt
                    # before the user had said anything.
                    content = prompt_tools.strip_links(sys_text)
                    man = prompt_tools.manifest(project)
                    if man:
                        content = f"{content}\n\n{man}"
                    extra = prompt_tools.tools_for(project)
                    if extra:
                        req.tools = list(req.tools or []) + extra
                else:
                    content = prompt_projects.expand(project, sys_text).text
                    if len(names) > 1:
                        # Say it out loud. Eager expansion is the whole point
                        # here, but a big project inlined into a small context
                        # is a hard 400 from the child, and the operator should
                        # read WHY in his own log rather than decode a stack.
                        logging.getLogger("adonisllm").info(
                            "project %r expanded WHOLE for %r: %d names on this "
                            "model, system prompt %d chars (~%d tokens)",
                            project, req.model, len(names),
                            len(content), len(content) // 4)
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
        _apply_project(req, prompt_projects.resolve_project(
            body.x_adonis_project, req.model), set(body.model_fields_set))
        engine = await _resolve_engine(req, body.x_adonis_autoload)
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

    return app
