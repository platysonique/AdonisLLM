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

v3 (shared weights, gated by kaimera_shared_weights / KAIMERA_V3=1): the two
children hold ONE weight copy. The SYCL child uploads the weights into
dma-buf-exportable VRAM and publishes them when the last one lands; the
Vulkan child imports those buffers as its own weight storage (same layout
rules, so ggml places every tensor at the same offset) and skips the file
read/upload entirely.

v3 also shares the KV CACHE (2026-09-18). "One weight copy + two KV caches" did
NOT fit: at long context the KV is the big allocation (measured: a 7 GiB 1-bit
27B at 204K holds 15.4 GiB on one engine, 8.3 GiB of it KV+compute), so two
private KV caches ran the 16 GB card out and the SYCL child died on its first
op (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY). Now the SYCL child exports its KV
buffers the same way and the Vulkan child imports them AS its KV storage: one
weight copy + ONE KV cache + two compute buffers. The slot handoff carries
metadata only. Cost: the children can no longer overlap (no v1 pipelining).
"""
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import ROOT, get_settings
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


# v3 shared KV: with ONE weight copy and ONE KV cache, what is left private to
# each child is mostly its compute reservation, which scales with the micro-batch.
# The single-engine default (1024) reserves ~1.8 GiB on the decode child for
# batches it never runs — after a handoff it evaluates exactly one token — and
# that private memory is what kept the full 204K context off a 16 GB card.
# Values measured in the app 2026-09-18; a caller-supplied ubatch still wins.
SHARED_KV_PREFILL_UBATCH = 512
SHARED_KV_DECODE_UBATCH = 128


class _PrefillChild(LlamaCppSyclEngine):
    name = "kaimera_prefill_sycl"
    child_port = 11512

    def _launch_flags(self, model_path: str, **opts):
        s = get_settings()
        # Prefill child can hold fewer GPU layers than decode: decode keeps the
        # full model, prefill offloads only kaimera_prefill_gpu_layers. At the 999
        # default this is a full 2nd copy (unchanged); lower it to fit big models.
        opts = {**opts, "gpu_layers": (999 if getattr(self, "_kaimera_full_offload", False)
                                        else s.kaimera_prefill_gpu_layers)}
        if getattr(self, "_kaimera_kv_role", None) and "ubatch" not in opts:
            opts["ubatch"] = SHARED_KV_PREFILL_UBATCH
        flags = super()._launch_flags(model_path, **opts)
        slot_dir = s.run_dir / "kaimera_slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        flags = flags + ["--slot-save-path", str(slot_dir)]
        if getattr(self, "_kaimera_kv_role", None) and "--cache-ram" not in flags:
            # SHARED KV: the server's host-RAM prompt cache must be OFF here too.
            # It parks an idle conversation and restores it when that conversation
            # returns — but a shared-KV state save carries metadata only, so the
            # restore brings back bookkeeping for cells another request has since
            # overwritten. Seen live 09-19: a 786-token side request took the slot,
            # then the 25K conversation came back having "needed" only 414 tokens,
            # its first ~800 cells holding the side request's keys/values. Silent:
            # the answer still read fine. With the cache off the conversation is
            # re-prefilled honestly instead.
            flags += ["--cache-ram", "0"]
        return flags


class _DecodeChild(LlamaCppVulkanEngine):
    name = "kaimera_decode_vulkan"
    child_port = 11513

    def _launch_flags(self, model_path: str, **opts):
        if getattr(self, "_kaimera_kv_role", None) and "ubatch" not in opts:
            opts = {**opts, "ubatch": SHARED_KV_DECODE_UBATCH}
        flags = super()._launch_flags(model_path, **opts)
        # The decode child only GENERATES from the KV it is handed; the vision
        # tower (mmproj) is used during PREFILL (image encoding), which runs on
        # the SYCL child. Loading mmproj here makes llama.cpp treat this server
        # as MULTIMODAL, which DISABLES prompt-KV reuse — so a restored slot is
        # re-prefilled in full (measured: prompt_n = whole prompt instead of the
        # ~1 token v2 verified on a text model). Drop it: text-only decode child
        # honors the restored KV and skips the re-prefill. Any image is already
        # baked into the KV by the prefill child, so decode needs no projector.
        if "--mmproj" in flags:
            i = flags.index("--mmproj")
            del flags[i:i + 2]              # remove the flag and its path arg
        s = get_settings()
        slot_dir = s.run_dir / "kaimera_slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        # Disable the server prompt cache on the DECODE child. It is on by
        # default and, on every new task, saves the idle slot and then CLEARS it
        # (server-context.cpp get_available_slot) — which wipes the KV we just
        # restored from the SYCL child, forcing a full re-prefill (measured:
        # prompt_n = whole prompt). With --cache-ram 0 the prompt_cache is never
        # created, the clobber path (gated on `&& prompt_cache`) never runs, and
        # the restored slot survives so decode reuses it (v2's verified prompt_n
        # ≈ 1). Only the decode child: the single-engine daily driver relies on
        # this cache for its own cross-turn reuse.
        return flags + ["--slot-save-path", str(slot_dir), "--cache-ram", "0"]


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
        # v1 PIPELINING: one lock per child, not one per engine. While the
        # decode child streams request N, the prefill child may ingest N+1 —
        # both halves of the card busy. A restore still waits for the decode
        # lock, so it can never clobber an in-flight generation.
        self._prefill_lock = asyncio.Lock()
        self._decode_lock = asyncio.Lock()
        self._seq = 0                           # unique handoff filenames
        # v3 SHARED KV: both children read and write ONE KV cache. Two rules follow.
        # (1) No pipelining — a prefill for request N+1 would write the cells
        #     request N is decoding from, so a request holds the decode lock end
        #     to end. (2) Each child's slot bookkeeping describes bytes the OTHER
        #     child can overwrite; whenever that happens outside a handoff the
        #     stale side is erased before it is used again.
        self._shared_kv = False
        self._prefill_stale = False             # decode child wrote outside a handoff
        self._decode_stale = False              # prefill child wrote without a restore following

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
    def loaded_ctx(self) -> int | None:
        # Surface the running children's actual -c so the console (and any
        # client reading /admin/engines) sees the true context, not its 32768
        # default. Both children load the SAME ctx; report the decode child's
        # (the generation lane), falling back to prefill.
        return self._decode.loaded_ctx or self._prefill.loaded_ctx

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
        s = get_settings()
        if s.kaimera_shared_weights or _os.environ.get("KAIMERA_V3") == "1":
            # v3 SHARED WEIGHTS: SYCL child exports its weight VRAM, Vulkan
            # child imports it as its own weight storage — one copy on the card.
            wsock = str(s.run_dir / "kaimera_weights.sock")
            # v3 children run the v3-built binaries; single-engine stays on v2.
            self._prefill.default_bin = ROOT / "vendor/llama.cpp/build-v3-sycl/bin/llama-server"
            self._decode.default_bin  = ROOT / "vendor/llama.cpp/build-v3-vulkan/bin/llama-server"
            self._prefill._kaimera_weight_role = ("export", wsock)
            self._decode._kaimera_weight_role = ("import", wsock)
            # ...and ONE KV cache. At long context the KV, not the weights, is the
            # big allocation (measured 09-18: a 7 GiB 1-bit model at 204K holds
            # 15.4 GiB — 8.3 GiB of it KV+compute). Two private KV caches is what
            # ran the card out of memory; the decode child imports the prefill
            # child's KV buffers as its own, exactly like the weights.
            kvsock = str(s.run_dir / "kaimera_kvshare.sock")
            self._prefill._kaimera_kv_role = ("export", kvsock)
            self._decode._kaimera_kv_role = ("import", kvsock)
            self._shared_kv = True
            self._prefill_stale = self._decode_stale = False
            self._prefill._kaimera_full_offload = True   # a shared layer must live in VRAM
            opts = {**opts, "gpu_layers": 999}
        else:
            self._prefill._kaimera_weight_role = None
            self._decode._kaimera_weight_role = None
            self._prefill._kaimera_kv_role = None
            self._decode._kaimera_kv_role = None
            self._shared_kv = False
            self._prefill._kaimera_full_offload = False
        # Order matters for v3: the exporter must be fully resident and serving
        # before the importer starts (awaited here), so the handshake never waits.
        await self._prefill.load(model_ref, **opts)
        try:
            await self._decode.load(model_ref, **opts)
        except EngineError:
            await self._prefill.unload()
            raise
        self._model = model_ref
        self.last_error = None

    def vram_used_mb(self) -> int:
        return self._prefill.vram_used_mb() + self._decode.vram_used_mb()

    async def unload(self) -> None:
        # decode (importer) first: it must release the shared VRAM before the
        # prefill child (exporter) frees the allocation underneath it.
        await self._decode.unload()
        await self._prefill.unload()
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
            # Render from the SAME body the decode child is about to receive —
            # not the messages alone. A real client (Kilo/Cline) sends its tool
            # schemas with every request and the template writes them into the
            # prompt: rendered without them, SYCL prefilled 5,874 tokens of a
            # 24,400-token prompt, the two diverged near the top, and Vulkan
            # re-processed nearly all of it (measured live 09-19). /apply-template
            # runs the same parser as /v1/chat/completions, so tools, tool_choice,
            # response_format and template kwargs all land identically.
            r = await client.post(f"{dec}/apply-template",
                                  json=self._decode._payload(req, stream=False))
            r.raise_for_status()
            prompt = r.json()["prompt"]
        # add_special mirrors how /completion tokenizes a string prompt, so the
        # ids prefilled on SYCL are the ids the decode child will be asked for.
        r = await client.post(f"{dec}/tokenize", json={"content": prompt, "add_special": True})
        r.raise_for_status()
        self._last_tokens = list(r.json().get("tokens", []))
        return prompt, len(self._last_tokens)

    async def _prepare(self, req: GenerationRequest,
                       client: httpx.AsyncClient) -> str | None:
        """Prefill half of the pipeline (call under _prefill_lock).

        AUTO-ENGAGE: past the measured break-even, prefill on SYCL and save
        the slot under a unique filename; below it, return None (straight to
        decode). Decision recorded either way, citable, per request."""
        try:
            prompt, n_tok = await self._rendered_prompt(req, client)
        except (httpx.HTTPError, KeyError) as e:
            self.last_decision = (f"engage check failed ({type(e).__name__}); "
                                  "direct decode")
            return None
        if n_tok < ENGAGE_THRESHOLD_TOKENS:
            self.last_decision = (
                f"direct decode: prompt {n_tok} tok < break-even "
                f"{ENGAGE_THRESHOLD_TOKENS} (measured 4B/600, KAIMERA_ENGINE.md)")
            return None
        pre = f"http://127.0.0.1:{self._prefill.child_port}"
        self._seq += 1
        fname = f"kaimera_h{self._seq}.bin"
        try:
            # 1) prefill only (n_predict=0) into slot 0 on SYCL — everything BUT
            # the last prompt token. The decode child must evaluate at least one
            # token to get logits; handed the whole prompt it has to step back
            # one, and a recurrent/hybrid state cannot step back, so llama-server
            # discards the restored cache and re-prefills all of it (measured
            # 09-18 on Bonsai: 5852 tokens redone on Vulkan). Leaving it exactly
            # one new token keeps the handoff.
            toks = getattr(self, "_last_tokens", None)
            body_prompt = toks[:-1] if toks and len(toks) > 1 else prompt
            r = await client.post(f"{pre}/completion", json={
                "prompt": body_prompt, "n_predict": 0, "cache_prompt": True,
                "id_slot": 0,
            })
            r.raise_for_status()
            # 2) save — completes fully before this returns (v2: the exporter
            # publishes to the persistent channel inside this call).
            r = await client.post(f"{pre}/slots/0?action=save",
                                  json={"filename": fname})
            r.raise_for_status()
        except (httpx.HTTPError, KeyError) as e:
            # Fail-open to plain decode-side generation — never a dead end.
            self.last_error = f"handoff failed ({type(e).__name__}: {e}); direct decode"
            self.last_decision = self.last_error
            return None
        self.last_decision = (
            f"handoff engaged: prompt {n_tok} tok ≥ break-even "
            f"{ENGAGE_THRESHOLD_TOKENS} — SYCL prefill → zero/low-copy "
            "KV → Vulkan decode")
        return fname

    async def _restore(self, fname: str, client: httpx.AsyncClient) -> bool:
        """Decode half of the handoff (call under _decode_lock). True = restored."""
        dec = f"http://127.0.0.1:{self._decode.child_port}"
        ok = False
        try:
            r = await client.post(f"{dec}/slots/0?action=restore",
                                  json={"filename": fname})
            r.raise_for_status()
            ok = True
        except (httpx.HTTPError, KeyError) as e:
            self.last_error = (f"restore failed ({type(e).__name__}: {e}); "
                               "decode child re-prefills")
            self.last_decision = self.last_error
        finally:
            # The slot file has served its purpose; leaving them behind fills
            # the slot dir (tmpfs) at ~60MB per v0 handoff.
            try:
                os.unlink(get_settings().run_dir / "kaimera_slots" / fname)
            except OSError:
                pass
        return ok

    async def _erase_slot(self, child, client: httpx.AsyncClient) -> None:
        """Forget a child's slot-0 bookkeeping (metadata only; no bytes move)."""
        try:
            r = await client.post(f"http://127.0.0.1:{child.child_port}/slots/0?action=erase")
            r.raise_for_status()
        except httpx.HTTPError as e:
            # A child that still believes in overwritten cells would answer from
            # garbage. Do not continue quietly.
            raise EngineError(f"kaimera shared KV: could not erase stale slot on {child.name}: {e}") from e

    async def _shared_prepare(self, req: GenerationRequest,
                              client: httpx.AsyncClient) -> str | None:
        """Shared-KV request prologue (caller holds the decode lock)."""
        async with self._prefill_lock:
            if self._prefill_stale:
                await self._erase_slot(self._prefill, client)
                self._prefill_stale = False
            fname = await self._prepare(req, client)
        restored = False
        if fname:
            restored = await self._restore(fname, client)
        elif self.last_error and "handoff failed" in (self.last_decision or ""):
            self._decode_stale = True    # the prefill child may have written before failing
        if fname and not restored:
            self._decode_stale = True    # prefill wrote the cells; decode's bookkeeping never caught up
        if not restored:
            if self._decode_stale:
                await self._erase_slot(self._decode, client)
                self._decode_stale = False
            self._prefill_stale = True   # a plain decode is about to write cells the prefill child trusts
        return fname

    # A handoff that worked leaves the decode child ONE prompt token to evaluate.
    # A few more is template noise; past this, the two children did not agree on
    # the prompt and the decode child quietly redid the prefill.
    HANDOFF_MISS_TOKENS = 32

    def _audit_handoff(self, fname: str | None) -> None:
        """Did the decode child actually USE the handoff? It is the only one who
        knows, and it says so in its own timings. Whatever the cause — a request
        field the render missed, a client quirk, a model the server cannot step
        back on — the engine must see it itself, not leave it to be felt as lag."""
        n = getattr(self._decode, "last_prompt_n", None)
        if not fname or n is None:
            return
        self.last_handoff_prompt_n = n
        if n > self.HANDOFF_MISS_TOKENS:
            self.handoff_misses = getattr(self, "handoff_misses", 0) + 1
            self.last_decision = (
                f"HANDOFF MISSED: the prefill child processed the prompt but the decode "
                f"child re-evaluated {n} tokens of it — the two children disagreed on the "
                f"prompt (miss #{self.handoff_misses})")
            self.last_error = self.last_decision
            import logging
            logging.getLogger("adonisllm.kaimera").warning(self.last_decision)
        else:
            self.last_decision = (self.last_decision or "handoff engaged") + f" — decode evaluated {n} prompt token(s)"

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        self.ensure_supports(req)
        if self._shared_kv:
            async with httpx.AsyncClient(timeout=None) as client:
                async with self._decode_lock:
                    fname = await self._shared_prepare(req, client)
                    self._decode.last_prompt_n = None
                    res = await self._decode.generate(req)
                    self._audit_handoff(fname)
                    return res
        async with httpx.AsyncClient(timeout=None) as client:
            async with self._prefill_lock:
                fname = await self._prepare(req, client)
            # v1 pipelining: the prefill lock is now free — the NEXT request
            # may prefill on SYCL while this one decodes on Vulkan.
            async with self._decode_lock:
                if fname:
                    await self._restore(fname, client)
                return await self._decode.generate(req)

    async def stream(self, req: GenerationRequest) -> AsyncIterator[StreamDelta]:
        self.ensure_supports(req)
        if self._shared_kv:
            async with httpx.AsyncClient(timeout=None) as client:
                await self._decode_lock.acquire()
                try:
                    fname = await self._shared_prepare(req, client)
                    self._decode.last_prompt_n = None
                    async for d in self._decode.stream(req):
                        yield d
                    self._audit_handoff(fname)
                finally:
                    self._decode_lock.release()
            return
        async with httpx.AsyncClient(timeout=None) as client:
            async with self._prefill_lock:
                fname = await self._prepare(req, client)
            await self._decode_lock.acquire()
            try:
                if fname:
                    await self._restore(fname, client)
                async for d in self._decode.stream(req):
                    yield d
            finally:
                self._decode_lock.release()

    async def rerank(self, query: str, documents: list[str],
                     top_n: int | None = None) -> list[dict]:
        # Batch-class encoder work → the SYCL child (measured batch lane).
        if self._shared_kv:
            async with self._decode_lock:        # it writes the one shared KV
                self._decode_stale = True
                self._prefill_stale = True       # and its own slot no longer holds the last prompt
                return await self._prefill.rerank(query, documents, top_n)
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
        if self._shared_kv:
            async with self._decode_lock:        # either child writes the one shared KV
                self._decode_stale = True
                self._prefill_stale = True
                return await child.embed(texts, model_ref)
        return await child.embed(texts, model_ref)
