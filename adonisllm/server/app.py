"""AdonisLLM FastAPI application — the OpenAI-compatible server surface.

v0 endpoints:
  GET  /health, GET /                  — liveness + banner
  GET  /v1/models                      — local models (registry) as model cards
  GET  /admin/hardware                 — Arc detection + dispatch profile
  GET  /admin/engines                  — engine availability
  GET  /admin/models                   — full registry with sizes/quants/fit
  POST /admin/models/search            — search HuggingFace
  POST /admin/models/download          — pull a repo/file into models/
  GET  /admin/models/downloads         — download job status
  POST /v1/chat/completions            — chat (SSE stream), routed to an engine
  POST /v1/embeddings                  — embeddings
"""
from __future__ import annotations

import json
import time
import uuid

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..config import get_settings
from ..engines.base import EngineCapabilityError, EngineError
from ..engines.router import available_engines, select_engine
from ..models import downloader, registry
from ..models.hardware import detect as detect_hw
from .schemas import (
    ChatCompletionRequest,
    DownloadRequest,
    EmbeddingsRequest,
    model_card,
)

# Extra scan paths — existing model stores on this box (so we see models day one).
_EXTRA_MODEL_PATHS = [
    "~/.cache/lm-studio/models",
    "~/.config/anythingllm-desktop/storage/models",
    "~/Downloads",
]


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="AdonisLLM", version=__version__,
                  description="Server-first, Intel Arc-native, OpenAI-compatible LLM engine.")
    app.add_middleware(
        CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"],
        allow_headers=["*"],
    )

    async def _scan():
        # Registry scan touches the filesystem — keep it off the event loop.
        return await run_in_threadpool(registry.scan, _EXTRA_MODEL_PATHS)

    @app.on_event("startup")
    async def _warm():
        # Warm the model-scan cache so the first /v1/models is instant.
        await _scan()

    # --- UI -------------------------------------------------------------
    _ui_index = Path(__file__).resolve().parent.parent / "ui" / "static" / "index.html"

    @app.get("/ui")
    async def ui():
        return FileResponse(_ui_index, media_type="text/html")

    # --- liveness -------------------------------------------------------
    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "adonisllm", "version": __version__}

    @app.get("/")
    async def root():
        hw = detect_hw()
        arc = hw.primary_arc
        return {
            "name": "AdonisLLM",
            "version": __version__,
            "tagline": "LM Studio's worst nightmare — server-first, Arc-native.",
            "gpu": arc.name if arc else "no Arc GPU detected",
            "vram_mb": arc.vram_mb if arc else None,
            "docs": "/docs",
        }

    # --- OpenAI: models -------------------------------------------------
    @app.get("/v1/models")
    async def list_models():
        cards = [
            model_card(m.id, {
                "arch": m.architecture or m.family, "quant": m.quant,
                "size_bytes": m.size_bytes, "context_length": m.context_length,
                "fits_vram": m.fits_vram,
            })
            for m in await _scan()
        ]
        return {"object": "list", "data": cards}

    # --- admin: hardware / engines / models ----------------------------
    @app.get("/admin/hardware")
    async def hardware():
        return detect_hw().to_dict()

    @app.get("/admin/engines")
    async def engines():
        return {"engines": available_engines()}

    @app.get("/admin/models")
    async def admin_models():
        return {"models": [m.to_dict() for m in await _scan()]}

    @app.post("/admin/models/search")
    async def search_models(body: dict):
        q = body.get("query", "")
        return {"results": downloader.search_hub(q, limit=body.get("limit", 20),
                                                 gguf_only=body.get("gguf_only", False))}

    @app.post("/admin/models/download")
    async def download_model(body: DownloadRequest):
        job = downloader.start_download(body.repo_id, body.filename)
        return {"status": job.status, "repo_id": job.repo_id, "filename": job.filename}

    @app.get("/admin/models/downloads")
    async def downloads():
        return {"jobs": [j.__dict__ for j in downloader.all_jobs()]}

    # --- OpenAI: chat completions --------------------------------------
    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest):
        req = body.to_generation_request()
        minfo = registry.get(req.model, _EXTRA_MODEL_PATHS)
        engine = select_engine(minfo, req.workload)

        if not engine.is_available():
            raise HTTPException(
                status_code=503,
                detail=(f"engine {engine.name} not ready — the llama.cpp SYCL binary "
                        "is still building (scripts/build_llama_sycl.sh)."),
            )
        # Load on demand (JIT).
        model_path = minfo.path if minfo else req.model
        try:
            if engine.loaded_model != model_path:
                await engine.load(model_path)
        except EngineError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not body.stream:
            try:
                res = await engine.generate(req)
            except EngineCapabilityError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": created,
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": res.text,
                                "tool_calls": res.tool_calls or None},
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
            try:
                async for d in engine.stream(req):
                    delta: dict = {}
                    if d.text:
                        delta["content"] = d.text
                    if d.tool_call:
                        delta["tool_calls"] = [d.tool_call]
                    chunk = {"id": cid, "object": "chat.completion.chunk",
                             "created": created, "model": req.model,
                             "choices": [{"index": 0, "delta": delta,
                                          "finish_reason": d.finish_reason}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
            except (EngineError, EngineCapabilityError) as e:
                err = {"error": {"message": str(e), "type": "engine_error"}}
                yield f"data: {json.dumps(err)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    # --- OpenAI: embeddings --------------------------------------------
    @app.post("/v1/embeddings")
    async def embeddings(body: EmbeddingsRequest):
        texts = [body.input] if isinstance(body.input, str) else body.input
        minfo = registry.get(body.model, _EXTRA_MODEL_PATHS)
        engine = select_engine(minfo)
        if not engine.is_available():
            raise HTTPException(status_code=503, detail=f"engine {engine.name} not ready")
        try:
            if minfo and engine.loaded_model != minfo.path:
                await engine.load(minfo.path, embedding=True)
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
