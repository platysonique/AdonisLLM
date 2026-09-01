"""KAIMERA ENGINE — cross-backend prefill/decode disaggregation on one Arc GPU.

v0 (slot-handoff): two llama-server children of the same source tree share a
model: the SYCL child (XMX) does prompt processing, saves its KV slot to a
tmpfs file; the Vulkan child restores the slot and decodes. Same KV layout —
same build tree — so the handoff is byte-compatible. See docs/KAIMERA_ENGINE.md.

Flow per request:
  1) POST sycl:/completion  {prompt, n_predict:0, cache_prompt:true, id_slot:0}
  2) POST sycl:/slots/0?action=save    -> file in slot dir (tmpfs)
  3) POST vulkan:/slots/0?action=restore
  4) stream from vulkan:/v1/chat/completions (prefix found in restored KV ->
     prompt phase is nearly free; Vulkan only decodes)
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import get_settings
from .base import (
    Engine,
    EngineCapabilities,
    EngineError,
    GenerationRequest,
    GenerationResult,
    StreamDelta,
)
from .llamacpp_sycl import LlamaCppSyclEngine
from .llamacpp_vulkan import LlamaCppVulkanEngine


class _PrefillChild(LlamaCppSyclEngine):
    name = "kaimera_prefill_sycl"
    child_port = 11512

    def _launch_flags(self, model_path: str, **opts):
        flags = super()._launch_flags(model_path, **opts)
        s = get_settings()
        slot_dir = s.run_dir / "kaimera_slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        return flags + ["--slot-save-path", str(slot_dir)]


class _DecodeChild(LlamaCppVulkanEngine):
    name = "kaimera_decode_vulkan"
    child_port = 11513

    def _launch_flags(self, model_path: str, **opts):
        flags = super()._launch_flags(model_path, **opts)
        s = get_settings()
        slot_dir = s.run_dir / "kaimera_slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        return flags + ["--slot-save-path", str(slot_dir)]


# Measured break-even (docs/KAIMERA_ENGINE.md): at 4B the handoff pays for
# itself from ~600 prompt tokens; at 8B/820 it clearly wins. Below the line,
# save+restore costs more than SYCL prefill saves — go straight to decode.
ENGAGE_THRESHOLD_TOKENS = 600


class KaimeraEngine(Engine):
    """One logical engine; two backend children splitting prefill/decode."""

    name = "kaimera"

    def __init__(self) -> None:
        self._prefill = _PrefillChild()
        self._decode = _DecodeChild()
        self._model: str | None = None
        self.last_decision: str | None = None   # citable per-request routing

    def capabilities(self) -> EngineCapabilities:
        # Decode side serves the request; its capabilities are Kaimera's.
        return self._decode.capabilities()

    def is_available(self) -> bool:
        return self._prefill.is_available() and self._decode.is_available()

    @property
    def loaded_model(self) -> str | None:
        # Kaimera is loaded only while BOTH children are alive and serving.
        if self._prefill.loaded_model and self._decode.loaded_model:
            return self._model
        return None

    @property
    def is_loading(self) -> bool:
        return self._prefill.is_loading or self._decode.is_loading

    async def cancel_load(self) -> bool:
        a = await self._prefill.cancel_load()
        b = await self._decode.cancel_load()
        return a or b

    async def load(self, model_ref: str, **opts: Any) -> None:
        # Both children must hold the same model with identical KV settings —
        # a KV-type mismatch would corrupt the handoff.
        import os as _os
        if _os.environ.get("KAIMERA_V2") == "1":
            # v2 zero-copy: children exchange KV VRAM over this socket instead
            # of the tmpfs slot file (gated until the correctness gates pass).
            sock = str(get_settings().run_dir / "kaimera_kv.sock")
            self._prefill._kaimera_sock = sock
            self._decode._kaimera_sock = sock
        else:
            self._prefill._kaimera_sock = None
            self._decode._kaimera_sock = None
        await self._prefill.load(model_ref, **opts)
        try:
            await self._decode.load(model_ref, **opts)
        except EngineError:
            await self._prefill.unload()
            raise
        self._model = model_ref
        self.last_error = None

    async def unload(self) -> None:
        await self._prefill.unload()
        await self._decode.unload()
        self._model = None

    # ---- the handoff -----------------------------------------------------
    async def _rendered_prompt(self, req: GenerationRequest,
                               client: httpx.AsyncClient) -> tuple[str, int]:
        """(prompt_text, token_count). Raw completions skip the template;
        chat renders on the decode child (owner of the request) so both
        children process the byte-identical prompt string."""
        dec = f"http://127.0.0.1:{self._decode.child_port}"
        if req.prompt is not None:
            prompt = req.prompt
        else:
            r = await client.post(f"{dec}/apply-template",
                                  json={"messages": [self._decode._msg(m) for m in req.messages]})
            r.raise_for_status()
            prompt = r.json()["prompt"]
        r = await client.post(f"{dec}/tokenize", json={"content": prompt})
        r.raise_for_status()
        return prompt, len(r.json().get("tokens", []))

    async def _engage(self, req: GenerationRequest,
                      client: httpx.AsyncClient) -> None:
        """AUTO-ENGAGE: run the cross-backend handoff only past the measured
        break-even; below it the save/restore overhead exceeds what SYCL
        prefill saves, so the request goes straight to the decode child.
        Either way the decision is recorded, citable, per request."""
        try:
            prompt, n_tok = await self._rendered_prompt(req, client)
        except (httpx.HTTPError, KeyError) as e:
            self.last_decision = (f"engage check failed ({type(e).__name__}); "
                                  "direct decode")
            return
        if n_tok < ENGAGE_THRESHOLD_TOKENS:
            self.last_decision = (
                f"direct decode: prompt {n_tok} tok < break-even "
                f"{ENGAGE_THRESHOLD_TOKENS} (measured 4B/600, KAIMERA_ENGINE.md)")
            return
        try:
            await self._handoff(prompt, client)
            self.last_decision = (
                f"handoff engaged: prompt {n_tok} tok ≥ break-even "
                f"{ENGAGE_THRESHOLD_TOKENS} — SYCL prefill → zero/low-copy "
                "KV → Vulkan decode")
        except (httpx.HTTPError, KeyError) as e:
            # Fail-open to plain decode-side generation — never a dead end.
            self.last_error = f"handoff failed ({type(e).__name__}: {e}); direct decode"
            self.last_decision = self.last_error

    async def _handoff(self, prompt: str, client: httpx.AsyncClient) -> None:
        """Prefill on SYCL, save the KV slot, restore it into the Vulkan child."""
        pre = f"http://127.0.0.1:{self._prefill.child_port}"
        dec = f"http://127.0.0.1:{self._decode.child_port}"
        # 1) prefill only (n_predict=0) into slot 0 on SYCL
        r = await client.post(f"{pre}/completion", json={
            "prompt": prompt, "n_predict": 0, "cache_prompt": True, "id_slot": 0,
        })
        r.raise_for_status()
        # 2)+3) save then restore — sequential in both v0 and v2.
        fname = "kaimera_h0.bin"
        # v2: the exporter publishes to a persistent channel and returns, so
        # save completes fully before restore — clean sequential ordering.
        r = await client.post(f"{pre}/slots/0?action=save", json={"filename": fname})
        r.raise_for_status()
        r = await client.post(f"{dec}/slots/0?action=restore", json={"filename": fname})
        r.raise_for_status()

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        self.ensure_supports(req)
        async with httpx.AsyncClient(timeout=None) as client:
            await self._engage(req, client)
        return await self._decode.generate(req)

    async def stream(self, req: GenerationRequest) -> AsyncIterator[StreamDelta]:
        self.ensure_supports(req)
        async with httpx.AsyncClient(timeout=None) as client:
            await self._engage(req, client)
        async for d in self._decode.stream(req):
            yield d

    async def rerank(self, query: str, documents: list[str],
                     top_n: int | None = None) -> list[dict]:
        # Batch-class encoder work → the SYCL child (measured batch lane).
        return await self._prefill.rerank(query, documents, top_n)

    async def tokenize(self, text: str) -> list[int]:
        # Both children hold the same model, so either tokenizes identically;
        # use the decode child, which is the one always resident.
        return await self._decode.tokenize(text)

    async def detokenize(self, tokens: list[int]) -> str:
        return await self._decode.detokenize(tokens)

    async def embed(self, texts: list[str], model_ref: str | None = None):
        # Embeddings are prefill-class work (one forward pass, no decode phase)
        # — so Kaimera's phase-specialist rule applies here too: batches go to
        # the XMX/SYCL child (+48% measured at batch-32), single texts to the
        # Vulkan child (best single-shot). Crossover between 1 and 32 is
        # unmeasured; >1 is the working threshold.
        child = self._prefill if len(texts) > 1 else self._decode
        return await child.embed(texts, model_ref)
