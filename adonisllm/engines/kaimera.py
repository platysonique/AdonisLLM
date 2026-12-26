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
from ..brain import context_policy
from .llamacpp_sycl import LlamaCppSyclEngine, _fast_dir
from .llamacpp_vulkan import LlamaCppVulkanEngine
from . import kaimera_tidy


# v3 shared KV: with ONE weight copy and ONE KV cache, what is left private to
# each child is mostly its compute reservation, which scales with the micro-batch.
# The single-engine default (1024) reserves ~1.8 GiB on the decode child for
# batches it never runs — after a handoff it evaluates exactly one token — and
# that private memory is what kept the full 204K context off a 16 GB card.
# Values measured in the app 2026-09-18; a caller-supplied ubatch still wins.
SHARED_KV_PREFILL_UBATCH = 512
SHARED_KV_DECODE_UBATCH = 128
# conversations held at once in the one shared pool (a unified KV: they share the
# SAME cells, so this costs no extra KV memory — each takes what it uses)
SHARED_KV_SLOTS = 2



# The one shared signal with her voice (THE ORDER step 1, 2026-11-05). Layout in
# vendor/llama.cpp/tools/server/server-context.cpp, "KAIMERA HOLD GATE".
HOLD_FILE = "/dev/shm/rozi_gpu_hold"

class _PrefillChild(LlamaCppSyclEngine):
    slots = "kaimera_slots"       # this Kaimera's own handoff folder (a second Kaimera has its own)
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
        if getattr(self, "_kaimera_kv_role", None):
            opts["parallel"] = SHARED_KV_SLOTS
        flags = super()._launch_flags(model_path, **opts)
        if (getattr(self, "_kaimera_kv_role", None) and "-kvu" not in flags
                and not getattr(self, "_kaimera_split_cells", False)):
            flags = flags + ["-kvu"]     # ONE pool of cells for all slots
        slot_dir = _fast_dir(self.slots)      # in memory, never the SATA disk (2026-10-18)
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
    slots = "kaimera_slots"       # this Kaimera's own handoff folder (a second Kaimera has its own)
    name = "kaimera_decode_vulkan"
    child_port = 11513

    def _launch_flags(self, model_path: str, **opts):
        if getattr(self, "_kaimera_kv_role", None) and "ubatch" not in opts:
            opts = {**opts, "ubatch": SHARED_KV_DECODE_UBATCH}
        if getattr(self, "_kaimera_kv_role", None):
            opts = {**opts, "parallel": SHARED_KV_SLOTS}
        flags = super()._launch_flags(model_path, **opts)
        if (getattr(self, "_kaimera_kv_role", None) and "-kvu" not in flags
                and not getattr(self, "_kaimera_split_cells", False)):
            flags = flags + ["-kvu"]     # ONE pool of cells for all slots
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
        slot_dir = _fast_dir(self.slots)      # in memory, never the SATA disk (2026-10-18)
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


class _DecodeChildSycl(LlamaCppSyclEngine):
    """Kaimera on TWO SYCL children (his design 2026-10-18: "can we run two sycls on
    kaimera instead of s and k?"). The talking child is a second SYCL process that
    IMPORTS the reading child's weights and KV over dma-buf through Level Zero —
    the same one-copy shape as the Vulkan child, with no second runtime on the
    card. It runs the build that carries the SYCL importer (build-v3-sycl-ss), so
    her tagger's binaries are never touched."""
    name = "kaimera_decode_sycl"
    slots = "kaimera_slots"
    child_port = 11515          # 11514 is the CPU child

    def _launch_flags(self, model_path: str, **opts):
        opts = {**opts, "gpu_layers": 999}     # a shared layer must live in VRAM
        if getattr(self, "_kaimera_kv_role", None) and "ubatch" not in opts:
            # research knob 2026-10-18: ADONISLLM_TALKER_UBATCH overrides the small
            # micro-batch the Vulkan talker used (isolating the SYCL talker's loss)
            import os as _os
            opts = {**opts, "ubatch": int(_os.environ.get("ADONISLLM_TALKER_UBATCH") or SHARED_KV_DECODE_UBATCH)}
        if getattr(self, "_kaimera_kv_role", None):
            opts = {**opts, "parallel": SHARED_KV_SLOTS}
        flags = super()._launch_flags(model_path, **opts)
        if (getattr(self, "_kaimera_kv_role", None) and "-kvu" not in flags
                and not getattr(self, "_kaimera_split_cells", False)):
            flags = flags + ["-kvu"]     # ONE pool of cells for all slots
        if "--mmproj" in flags:          # text-only talker, same reason as the Vulkan child
            i = flags.index("--mmproj")
            del flags[i:i + 2]
        s = get_settings()
        slot_dir = _fast_dir(self.slots)      # in memory, never the SATA disk (2026-10-18)
        if "--slot-save-path" in flags:
            i = flags.index("--slot-save-path")
            del flags[i:i + 2]
        return flags + ["--slot-save-path", str(slot_dir), "--cache-ram", "0"]


# Measured break-even (docs/KAIMERA_ENGINE.md): at 4B the handoff pays for
# itself from ~600 prompt tokens; at 8B/820 it clearly wins. Below the line,
# save+restore costs more than SYCL prefill saves — go straight to decode.
ENGAGE_THRESHOLD_TOKENS = 600


def _build_knows(server_bin, word: bytes) -> bool:
    """True when a library beside this engine binary holds the word (a request field it reads)."""
    from pathlib import Path
    try:
        for lib in sorted(Path(server_bin).resolve().parent.glob("*.so")):
            if word in lib.read_bytes():
                return True
    except OSError:
        pass
    return False


class KaimeraEngine(Engine):
    """One logical engine; two backend children splitting prefill/decode."""

    name = "kaimera"
    slots = "kaimera_slots"
    # the children THIS Kaimera starts (a second copy has its own: kaimera_copy below)
    _P, _D, _DS = _PrefillChild, _DecodeChild, _DecodeChildSycl

    def __init__(self) -> None:
        self._prefill = self._P()
        self._decode = self._D()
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
        self._split_cells = False                 # each slot its own cells (true overlap)
        self._cell: dict | None = None            # step three: a fold parked in RAM
        self._evicted: dict | None = None         # Step 2: a conversation the guard parked in RAM
        # held-notes region (operator 2026-12-25): a SMALL SET of parked boundary states, one per
        # boundary of the held part (head; head+note1; head+note1+note2; ...), each the EXACT token
        # prefix it was read from. Separate from _cell and _evicted so the fold and the guard are
        # untouched. Keyed by a hash of the prefix tokens, so a changed head keys to nothing (stale
        # states are never swapped in). { key: {"file","tokens","n_tok","bytes","at"} }
        self._held: dict[str, dict] = {}
        self._bytes_ok = False
        self._park_slot: int | None = None        # the slot that keeps her head warm between folds
        self._busy_slot: int | None = None        # the slot a request is generating on
        self._slot_tokens: list[list[int] | None] = [None] * SHARED_KV_SLOTS   # what each slot holds
        self._slot_used = [0] * SHARED_KV_SLOTS
        self._tick = 0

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
        # State files only mean something to the children that wrote them. A server that
        # died mid-handoff left them in RAM (seen 2026-11-05: two 5 GB kaimera_h*.bin from
        # the morning's server, 10 GB of /dev/shm that the Step 2 guard's free-space check
        # then counts against a park). New children: start the folder empty.
        for _f in _fast_dir(self.slots).glob("kaimera_*.bin"):
            try:
                _f.unlink()
            except OSError:
                pass
        self._evicted = None
        self._drop_all_held()        # held-notes boundary states belong to the OLD children; new ones start clean
        if _os.environ.get("KAIMERA_V2") == "1":
            # v2 zero-copy: children exchange KV VRAM over this socket instead
            # of the tmpfs slot file (gated until the correctness gates pass).
            sock = str(get_settings().run_dir / f"{self.name}_kv.sock")
            self._prefill._kaimera_sock = sock
            self._decode._kaimera_sock = sock
        else:
            self._prefill._kaimera_sock = None
            self._decode._kaimera_sock = None
        s = get_settings()
        # Which child talks: Vulkan (the September shape) or a second SYCL child
        # (his 2026-10-18 design). Chosen per load: {"decode_backend": "sycl"}.
        want_sycl = str(opts.pop("decode_backend", "") or "").lower() == "sycl"
        want_build = str(opts.pop("kaimera_build", "") or "").lower()
        # TRUE OVERLAP (fold-and-flip step two, his design): kv_unified=false gives
        # each slot its OWN range of cells (llama.cpp: n_ctx / n_slots each), so a
        # read on one slot can never take cells the talking slot is growing into —
        # and the pre-read of a fold no longer waits for the request in flight.
        self._split_cells = (opts.pop("kv_unified", None) is False)
        if want_sycl and not isinstance(self._decode, _DecodeChildSycl):
            if self._decode.loaded_model:
                await self._decode.unload()
            self._decode = self._DS()
        elif not want_sycl and not isinstance(self._decode, _DecodeChild):
            if self._decode.loaded_model:
                await self._decode.unload()
            self._decode = self._D()
        # set AFTER the talker is chosen, so the flag lands on the child that launches
        # (seen live 2026-10-18 05:1x: the flag went to the old Vulkan child and the
        # SYCL talker came up with -kvu while the reader had split cells)
        self._prefill._kaimera_split_cells = self._split_cells
        self._decode._kaimera_split_cells = self._split_cells
        if s.kaimera_shared_weights or _os.environ.get("KAIMERA_V3") == "1":
            # v3 SHARED WEIGHTS: SYCL child exports its weight VRAM, the talking
            # child imports it as its own weight storage — one copy on the card.
            wsock = str(s.run_dir / f"{self.name}_weights.sock")
            # v3 children run the v3-built binaries; single-engine stays on v2.
            # ADONISLLM_KAIMERA_BUILD=s3 picks the step-three builds (the RAM cell:
            # slot save/restore with "bytes": true); unset = the live builds.
            # ADONISLLM_KAIMERA_BUILD=hold picks the builds with her voice's hold gate
            # (step three + the gate, THE ORDER step 1, 2026-11-05).
            # PROMOTED 2026-11-05 (Rozi's order, after both card passes): the hold builds
            # are the default when they exist; "kaimera_build": "live" (or the env) picks the
            # old pair, the escape hatch.
            _b = want_build or _os.environ.get("ADONISLLM_KAIMERA_BUILD")
            if not _b and (ROOT / "vendor/llama.cpp/build-v3-sycl-hold/bin/llama-server").exists() \
                    and (ROOT / "vendor/llama.cpp/build-v3-vulkan-hold/bin/llama-server").exists():
                _b = "hold"
            _suffix = {"s3": "-s3", "hold": "-hold"}.get(_b or "", "")
            # the step-three bytes mode (a slot saved WITH its K/V) is in these builds only;
            # the Step 2 guard parks a pushed-out conversation in RAM with it
            self._bytes_ok = _suffix in ("-s3", "-hold")
            self._prefill.default_bin = ROOT / f"vendor/llama.cpp/build-v3-sycl{_suffix}/bin/llama-server"
            self._decode.default_bin  = (ROOT / "vendor/llama.cpp/build-v3-sycl-ss/bin/llama-server"
                                         if want_sycl else
                                         ROOT / f"vendor/llama.cpp/build-v3-vulkan{_suffix}/bin/llama-server")
            # a line of three copied guesses on held replies, when this build of the writing half takes
            # the field (Adonis 2026-12-26 «get it going now»; llamacpp_sycl.py sends it)
            self._decode.tree_line = "0:0,1:0,2:0" if _build_knows(self._decode.default_bin, b"tree_copy") else None
            self._prefill._kaimera_weight_role = ("export", wsock)
            self._decode._kaimera_weight_role = ("import", wsock)
            # her voice's hold (one shared signal, /dev/shm/rozi_gpu_hold): each child
            # stops before its next batch while she holds the card, and says so
            self._prefill._kaimera_hold = (HOLD_FILE, "0")
            self._decode._kaimera_hold = (HOLD_FILE, "1")
            # ...and ONE KV cache. At long context the KV, not the weights, is the
            # big allocation (measured 09-18: a 7 GiB 1-bit model at 204K holds
            # 15.4 GiB — 8.3 GiB of it KV+compute). Two private KV caches is what
            # ran the card out of memory; the decode child imports the prefill
            # child's KV buffers as its own, exactly like the weights.
            kvsock = str(s.run_dir / f"{self.name}_kvshare.sock")
            self._prefill._kaimera_kv_role = ("export", kvsock)
            self._decode._kaimera_kv_role = ("import", kvsock)
            self._shared_kv = True
            self._slot_tokens = [None] * SHARED_KV_SLOTS
            self._slot_used = [0] * SHARED_KV_SLOTS
            self._prefill._kaimera_full_offload = True   # a shared layer must live in VRAM
            opts = {**opts, "gpu_layers": 999}
        else:
            self._prefill._kaimera_weight_role = None
            self._decode._kaimera_weight_role = None
            self._prefill._kaimera_hold = None
            self._decode._kaimera_hold = None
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
        """Arc VRAM this engine really holds.

        NOT the sum of the two children. Under v3 the decode child IMPORTS the
        prefill child's weights and KV, so the big allocations are the SAME
        physical memory mapped twice, and each child's fdinfo counts what it has
        mapped. `process_vram_mb` already takes a max across fds to avoid
        double-counting shared buffers WITHIN a process; the same shape applies
        ACROSS the pair.

        MEASURED 2026-09-22 with the Abliterated loaded: prefill 9,226 MB +
        decode 8,467 MB = 17,693 MB on a 16,288 MB card -- 3,405 MB more than
        the card physically has, while the model was loaded and serving at full
        speed. A number that cannot be true is not a number to report, and this
        one also feeds the VRAM admission guard, which refused two valid loads
        that day.

        The max is a lower bound (it misses the second child's own compute
        buffers) rather than an impossibility. When the children are NOT sharing
        (v2 slot handoff), the two allocations are genuinely separate and the
        sum is right.
        """
        a, b = self._prefill.vram_used_mb(), self._decode.vram_used_mb()
        return max(a, b) if getattr(self, "_shared_kv", False) else a + b

    # ---- managed context -------------------------------------------------
    # Kaimera is not a llama.cpp engine, it is a PAIR of them, so none of the
    # managed-context surface is inherited. It is delegated to the DECODE child
    # because that is the one that generates: the prefill child runs with
    # n_predict=0 and never rolls anything. Both children still carry the
    # preference so the flag reaches both argvs and the body builder pins
    # n_keep wherever the request is finally served.
    #
    # The shared-prompt refusal (server-context.cpp:2901) does NOT apply here:
    # it fires only for n_cmpl > 1 (:4305), and Kaimera's handoff is two
    # ordinary single tasks in two processes. Nothing about the handoff assumes
    # a growing prompt either -- every request re-renders and re-prefills from
    # scratch, so a condensed, shorter prompt is simply another prompt.
    @property
    def manage_context(self) -> bool:
        return getattr(self._decode, "manage_context", False)

    @manage_context.setter
    def manage_context(self, v) -> None:
        self._prefill.manage_context = bool(v)
        self._decode.manage_context = bool(v)

    @property
    def reserve_wanted(self):
        return getattr(self._decode, "reserve_wanted", context_policy.AUTO)

    @reserve_wanted.setter
    def reserve_wanted(self, v) -> None:
        self._prefill.reserve_wanted = v
        self._decode.reserve_wanted = v

    @property
    def reserve_resolved(self) -> int:
        return getattr(self._decode, "reserve_resolved", 0)

    @reserve_resolved.setter
    def reserve_resolved(self, v) -> None:
        self._prefill.reserve_resolved = int(v or 0)
        self._decode.reserve_resolved = int(v or 0)

    @property
    def reserve_note(self):
        return getattr(self._decode, "reserve_note", None)

    @reserve_note.setter
    def reserve_note(self, v) -> None:
        self._decode.reserve_note = v

    @property
    def _head_fp(self):
        return getattr(self._decode, "_head_fp", None)

    @_head_fp.setter
    def _head_fp(self, v) -> None:
        self._prefill._head_fp = v
        self._decode._head_fp = v

    @property
    def context_shift(self) -> str:
        return getattr(self._decode, "context_shift", context_policy.SHIFT_OFF)

    @property
    def loaded_slots(self) -> int:
        return SHARED_KV_SLOTS if self._shared_kv else getattr(
            self._decode, "loaded_slots", 1)

    @staticmethod
    def _msg(m) -> dict:
        return LlamaCppSyclEngine._msg(m)

    async def measure_head(self, payload: dict) -> int:
        return await self._decode.measure_head(payload)

    async def measure_prompt(self, payload: dict) -> int:
        return await self._decode.measure_prompt(payload)

    async def ensure_reserve(self, req) -> int:
        n = await self._decode.ensure_reserve(req)
        self._prefill.reserve_resolved = n     # both argvs pin the same head
        return n

    async def clear_context(self, slots: int = 0) -> dict:
        """Empty the shared pool. Both children hold the SAME cells, so both are
        erased -- clearing one and not the other leaves a half-truth behind."""
        if not self.loaded_model:
            raise EngineError("nothing is loaded on this engine")
        n = slots or SHARED_KV_SLOTS
        out = {"engine": self.name, "cleared_slots": [], "failed_slots": [], "forgot_tokens": None}
        for child in (self._prefill, self._decode):
            try:
                r = await child.clear_context(slots=n)
                out["cleared_slots"] = sorted(set(out["cleared_slots"])
                                              | set(r.get("cleared_slots", [])))
                out["failed_slots"] = sorted(set(out["failed_slots"])
                                             | set(r.get("failed_slots", [])))
                if r.get("forgot_tokens") is not None:      # both halves hold the same cells
                    out["forgot_tokens"] = max(out["forgot_tokens"] or 0, r["forgot_tokens"])
            except EngineError as exc:
                out["failed_slots"].append(f"{child.name}: {exc}")
        self._slot_tokens = [None] * SHARED_KV_SLOTS     # our own view, too
        self._drop_all_held()                            # the pool is empty; the boundary states are stale
        if not out["cleared_slots"]:
            raise EngineError(f"neither child erased its slots: {out['failed_slots']}")
        return out

    async def pool_report(self) -> dict:
        """Where every held token sits in the shared pool: per slot the cells it holds, then
        the highest cell in use and the dead span below it. A pass costs by the highest cell
        in use, not by the live tokens. Reads only; takes the lock so it never reads mid-reply."""
        if not (self._shared_kv and self.loaded_model) or self._split_cells:
            return {"skipped": "not shared-KV / split cells / nothing loaded"}
        async with self._decode_lock:
            async with httpx.AsyncClient(timeout=60) as client:
                try:
                    return await kaimera_tidy.report(client, self._decode.child_port,
                                                     _fast_dir(self.slots))
                except (kaimera_tidy.TidyError, httpx.HTTPError, OSError) as e:
                    return {"failed": f"{type(e).__name__}: {e}"}

    async def tidy(self, min_dead: int) -> dict:
        """The live tidy (his «defrag», 2026-12-25): move each held conversation down into the
        lowest free cells so the highest cell in use comes back to the live tokens. On request
        only; `min_dead` (the dead cells that make it worth running) is the caller's to give.
        A = the pool has dead cells under the highest cell; B = the placement read back shows
        them gone; C = `owed` stays true in the answer whenever they are not.
        Never waits on a reply or another gap job: if the pool is held it answers «skipped».
        The moves run as one unit a hang-up cannot cut in half (as _run_finish does)."""
        if not (self._shared_kv and self._bytes_ok and self.loaded_model) or self._split_cells:
            return {"ran": False, "skipped": "not shared-KV / no bytes mode / split cells / nothing loaded"}

        async def _unit() -> dict:
            if self._decode_lock.locked():
                return {"ran": False, "skipped": "a reply or another gap job holds the pool", "owed": True}
            async with self._decode_lock:
                async with httpx.AsyncClient(timeout=None) as client:
                    try:
                        return await kaimera_tidy.tidy(client, self._prefill.child_port,
                                                       self._decode.child_port,
                                                       _fast_dir(self.slots), min_dead)
                    except (kaimera_tidy.TidyError, httpx.HTTPError, OSError) as e:
                        # a move that failed left its slot erased on both children; our own
                        # view must not go on believing in it. One re-read, never a wrong answer.
                        try:
                            await self._forget_all_slots(client)
                        except EngineError as e2:
                            return {"ran": False, "failed": f"{e}; then {e2}", "owed": True}
                        return {"ran": False, "failed": f"{type(e).__name__}: {e}", "owed": True}

        return await asyncio.shield(asyncio.ensure_future(_unit()))

    async def unload(self) -> None:
        # decode (importer) first: it must release the shared VRAM before the
        # prefill child (exporter) frees the allocation underneath it.
        await self._decode.unload()
        await self._prefill.unload()
        self._model = None
        if self._evicted:                     # Step 2: a parked conversation dies with the load
            self._drop_state_file(self._evicted["file"])
            self._evicted = None
        self._drop_all_held()                 # the held-notes boundary states die with the load too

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
        self._last_prompt_text = prompt       # the exact text these ids came from; the held-notes park
        return prompt, len(self._last_tokens)  # cuts THIS, so its states are a true prefix of the request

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
                os.unlink(_fast_dir(self.slots) / fname)
            except OSError:
                pass
        return ok

    # ---- v3 shared KV: several conversations in ONE pool ------------------------
    # Both children run SHARED_KV_SLOTS slots over a unified KV (-kvu): one pool of
    # cells, shared by the conversations AND by the two children. A client's small
    # side requests (chat titles, summaries) then land on free cells instead of on
    # top of the main conversation. What keeps that sound is ONE rule:
    #
    #   between requests, both children's cell bookkeeping is IDENTICAL.
    #
    # The SYCL child is the only one that places prompt cells; every prefill is
    # mirrored to the same slot on the Vulkan child, cell for cell (the state file
    # carries the cell layout; the restore refuses if a named cell is taken). The
    # Vulkan child then adds cells for the tokens it generates — cells the SYCL
    # child knows nothing about — so after the generation the slot is mirrored
    # AGAIN, which drops them. Anything that cannot be mirrored erases that slot
    # on both sides. Equal again, always.

    async def _slot_action(self, child, sid: int, action: str, client: httpx.AsyncClient,
                           fname: str | None = None, bytes_: bool = False) -> None:
        url = f"http://127.0.0.1:{child.child_port}/slots/{sid}?action={action}"
        body = {"filename": fname} if fname else None
        if body is not None and bytes_:
            body["bytes"] = True          # KAIMERA step three: the RAM cell carries the K/V bytes
        r = await client.post(url, json=body)
        r.raise_for_status()

    async def _forget_slot(self, sid: int, client: httpx.AsyncClient) -> None:
        """Erase slot `sid` on BOTH children (bookkeeping only; no bytes move)."""
        self._slot_tokens[sid] = None
        for child in (self._decode, self._prefill):
            try:
                await self._slot_action(child, sid, "erase", client)
            except httpx.HTTPError as e:
                # a child still believing in cells the other has reused would answer
                # from someone else's memory. Never continue quietly.
                raise EngineError(f"kaimera shared KV: could not erase slot {sid} on {child.name}: {e}") from e

    async def _forget_all_slots(self, client: httpx.AsyncClient) -> None:
        for sid in range(len(self._slot_tokens)):
            await self._forget_slot(sid, client)

    def _evicts(self, sid: int, toks: list[int]) -> bool:
        """True when placing `toks` into `sid` throws away a different conversation.
        Then the slot must be ERASED ON BOTH CHILDREN first: the SYCL child frees its
        own cells when it reuses the slot, but the Vulkan child still books the old
        occupant's cells as taken and refuses the mirror (seen live 2026-10-18: the
        fold pre-read was refused with a 400, every slot was reset and 18,715
        tokens were read twice). Erasing first costs nothing and keeps the pair
        agreeing; a slot that already holds this conversation's prefix is kept."""
        held = self._slot_tokens[sid]
        if not held:
            return False
        n = 0
        for x, y in zip(held, toks):
            if x != y:
                break
            n += 1
        return n * 2 < len(held)

    def _pick_slot(self, toks: list[int]) -> int:
        """The slot already holding this conversation; else an empty one; else the
        slot holding the FEWEST tokens (least recently used breaks a tie). What is
        expensive to lose is the long conversation — a 12-token question must never
        evict a 25K-token chat when a chat-title request is sitting in the other slot."""
        best, best_lcp = None, 0
        for sid, held in enumerate(self._slot_tokens):
            if not held:
                continue
            n = 0
            for x, y in zip(held, toks):
                if x != y:
                    break
                n += 1
            # the same conversation continuing: most of what the slot holds is reused
            if n > best_lcp and n * 2 >= len(held):
                best, best_lcp = sid, n
        if best is None:
            empty = [i for i, h in enumerate(self._slot_tokens) if not h]
            best = empty[0] if empty else min(range(len(self._slot_tokens)),
                                              key=lambda i: (len(self._slot_tokens[i] or ()), self._slot_used[i]))
        self._tick += 1
        self._slot_used[best] = self._tick
        return best

    async def _shared_prepare(self, req: GenerationRequest,
                              client: httpx.AsyncClient) -> tuple[str | None, int]:
        """Prefill on SYCL into a chosen slot and mirror it to the Vulkan child.
        Returns (state file or None, slot). Caller holds the decode lock."""
        try:
            prompt, n_tok = await self._rendered_prompt(req, client)
            toks = list(self._last_tokens)
        except (httpx.HTTPError, KeyError) as e:
            toks, n_tok = [], 0
            self.last_decision = f"render failed ({type(e).__name__}); plain decode"
        swapped = False
        if n_tok >= 2 and self._cell_matches(toks):
            # step three: the parked fold becomes this conversation's cells now — in
            # the live slot (the fold replaces the conversation it folded); the park
            # slot keeps her warm head for the next fold
            park = getattr(self, "_park_slot", None)
            sid = [i for i in range(len(self._slot_tokens)) if i != park][0] if park is not None else self._pick_slot(toks)
            swapped = await self._swap_in(sid, client)
        elif n_tok >= 2 and self._evicted_matches(toks):
            # Step 2: the conversation the guard parked is back — make room, then swap
            # its bytes in (no re-read of what it already held)
            ev, self._evicted = self._evicted, None      # taken out FIRST: the guard may park another
            sid = self._pick_slot(toks)
            await self._guard_pool(sid, toks, req, client)
            swapped = await self._swap_in(sid, client, ev)
        else:
            sid = self._pick_slot(toks)
            if n_tok >= 2:
                await self._guard_pool(sid, toks, req, client)
                # held-notes: a parked boundary state restores a prefix the engine would otherwise LOSE.
                # When the slot's tokens are NOT a prefix of this prompt (a note was swapped, so the slot
                # diverges and _evicts below would forget it), swap the longest parked boundary that IS a
                # prefix of this prompt in from RAM (~0.5 s) so only the changed note and what follows are
                # read. We do NOT compare to the common-prefix length: on a swap the best boundary EQUALS
                # the common prefix, yet the divergent slot is forgotten, so the boundary is still the win.
                # On a plain continuation the slot IS a prefix, so this does not fire (natural reuse). Also
                # fire when a longer boundary exists than the slot holds. keep=True: the state stays parked.
                # Ordered AFTER the fold's and the guard's checks, which win.
                hp = self._held_pick(toks)
                slot_tok = self._slot_tokens[sid]
                slot_is_prefix = (slot_tok is not None and len(slot_tok) <= len(toks)
                                  and slot_tok == toks[:len(slot_tok)])
                if hp is not None and (not slot_is_prefix or len(hp["tokens"]) > len(slot_tok) + 256):
                    swapped = await self._swap_in(sid, client, hp, keep=True)
        self._decode._force_slot = sid
        self._busy_slot = sid
        if n_tok >= 2 and not swapped and self._evicts(sid, toks):
            await self._forget_slot(sid, client)          # both children agree: empty
        if n_tok < 2:
            # nothing to hand over. The Vulkan child will place this prompt itself,
            # so neither child may keep a belief about this slot.
            await self._forget_slot(sid, client)
            return None, sid
        fname = await self._place_tokens(toks, sid, client)
        if fname is None:
            return None, sid
        self.last_decision = (f"handoff engaged: prompt {n_tok} tok, slot {sid} — SYCL prefill → "
                              "shared KV (mirrored cell layout) → Vulkan decode"
                              + (f" — swapped from the RAM cell in {self.last_swap['seconds']} s" if swapped and getattr(self, "last_swap", None) else "")
                              + (f" — SYCL read {self.last_prefill_n} new token(s)" if getattr(self, "last_prefill_n", None) is not None else ""))
        return fname, sid

    async def _place_tokens(self, toks: list[int], sid: int, client: httpx.AsyncClient) -> str | None:
        """Read `toks` (all but the last) into slot `sid` on the SYCL child and mirror
        the cells to the Vulkan child. Returns the state file, or None after two
        failures (every slot forgotten on both sides). Used by the request path and
        by the gap pre-read of a fold (fold-and-flip, his design 2026-10-17)."""
        self._seq += 1
        fname = f"kaimera_h{self._seq}.bin"
        for attempt in (1, 2):
            try:
                async with self._prefill_lock:
                    # everything BUT the last prompt token (see _prepare: a recurrent
                    # state cannot step back, the decode child needs one token to evaluate)
                    r = await client.post(f"http://127.0.0.1:{self._prefill.child_port}/completion", json={
                        "prompt": toks[:-1], "n_predict": 0, "cache_prompt": True, "id_slot": sid})
                    r.raise_for_status()
                    # how much the SYCL child actually read: with the slot's prefix already
                    # in the cache this is the new tail only — the number that proves a flip
                    try:
                        # the reading half's own figures for this turn, kept whole: the speed test's
                        # "reading" is made of them (they were read for one number and dropped)
                        self.last_prefill_timings = r.json().get("timings") or {}
                        self.last_prefill_n = int(self.last_prefill_timings.get("prompt_n") or 0)
                    except Exception:
                        self.last_prefill_n = None
                        self.last_prefill_timings = None
                    await self._slot_action(self._prefill, sid, "save", client, fname)
                await self._slot_action(self._decode, sid, "restore", client, fname)
                break
            except (httpx.HTTPError, KeyError) as e:
                self._drop_state_file(fname)
                if attempt == 1:
                    # The decode child refused the layout: some cell the SYCL child
                    # placed is taken in ITS bookkeeping, i.e. the two disagree — and
                    # not necessarily about this slot. Forget EVERY slot on both
                    # sides (now they agree: both empty) and redo the handoff. That
                    # costs one SYCL re-read, not a Vulkan re-prefill at 65 tok/s.
                    self.mirror_resets = getattr(self, "mirror_resets", 0) + 1
                    import logging
                    logging.getLogger("adonisllm.kaimera").warning(
                        "kaimera shared KV: mirror refused (%s) — resetting all slots on both children and retrying (reset #%d)",
                        e, self.mirror_resets)
                    if self._split_cells and self._busy_slot is not None:
                        await self._forget_slot(sid, client)      # never touch the slot that is talking
                    else:
                        await self._forget_all_slots(client)
                    continue
                self.last_error = f"handoff failed twice ({type(e).__name__}: {e}); plain decode on slot {sid}"
                self.last_decision = self.last_error
                if self._split_cells and self._busy_slot is not None:
                    await self._forget_slot(sid, client)
                else:
                    await self._forget_all_slots(client)
                return None
        self._slot_tokens[sid] = toks[:-1]
        return fname

    # ---- FOLD-AND-FLIP, step one: pre-read the fold in the gap (his design 2026-10-17) --
    # The folded conversation (head + notes + recent tail) is read into the OTHER slot
    # while he reads the last reply, under the decode lock so it never races a
    # generation. The next request renders to the same prefix, _pick_slot lands it on
    # that slot, and the SYCL child reads only the new tail: no re-read at request
    # time. If a request arrives mid pre-read it waits for the lock — the one cost
    # left, and the reason step two (true overlap: per-slot cells) exists.
    async def preread(self, req: GenerationRequest) -> dict:
        if not (self._shared_kv and self.loaded_model):
            return {"skipped": "not shared-KV or nothing loaded"}
        import time as _t
        t0 = _t.monotonic()
        async with httpx.AsyncClient(timeout=None) as client:
            if self._split_cells:
                # TRUE OVERLAP: the fold is read on the slot that is NOT talking, while
                # the talker keeps streaming on its own cells. No decode lock.
                return await self._preread_body(req, client, t0, overlap=True)
            async with self._decode_lock:
                return await self._preread_body(req, client, t0, overlap=False)

    async def _preread_body(self, req: GenerationRequest, client: httpx.AsyncClient,
                            t0: float, overlap: bool) -> dict:
        import time as _t
        try:
            prompt, n_tok = await self._rendered_prompt(req, client)
            toks = list(self._last_tokens)
        except (httpx.HTTPError, KeyError) as e:
            return {"skipped": f"render failed ({type(e).__name__}: {e})"}
        if n_tok < 2:
            return {"skipped": "nothing to read"}
        sid = self._pick_slot(toks)
        if overlap and sid == self._busy_slot:
            others = [i for i in range(len(self._slot_tokens)) if i != self._busy_slot]
            sid = others[0]
            self._tick += 1
            self._slot_used[sid] = self._tick
        if self._evicts(sid, toks):
            await self._forget_slot(sid, client)      # both children agree: empty
        self.preread_running = True           # her side reads this (brain/loop.py working_quietly, side_job.idle)
        try:
            fname = await self._place_tokens(toks, sid, client)
        finally:
            self.preread_running = False
        if fname is None:
            return {"failed": self.last_error, "slot": sid}
        self._drop_state_file(fname)
        out = {"slot": sid, "tokens": n_tok, "read": getattr(self, "last_prefill_n", None),
               "seconds": round(_t.monotonic() - t0, 1), "overlap": overlap,
               "while_talking_on": self._busy_slot if overlap else None}
        self.last_preread = out
        self.last_decision = (f"fold pre-read: {n_tok} tok into slot {sid} in {out['seconds']} s "
                              f"(SYCL read {out['read']}){' beside the talker' if overlap else ''} — the next request lands on it")
        return out

    # ---- FOLD-AND-FLIP, step three: THE RAM CELL (his design 2026-10-18) -----------
    # "hold a copy of the conversation in actual RAM as an artificial cell; one engine
    #  runs compaction in memory and swaps it in right when it's needed."
    # PARK: the reader computes the fold in a slot, saves it WITH its bytes into a
    # file in RAM (/dev/shm), and the slot is erased on both children — the pool
    # holds nothing for the fold until it is due. SWAP: when a request renders to
    # the parked fold's prefix, the TALKER restores the bytes into cells it
    # allocates itself (no mirrored layout, so nothing it was growing into can be
    # touched), then the reader adopts the talker's placement through the usual
    # metadata handoff run in reverse. The pool stays shared (-kvu): the live
    # conversation can use nearly all of it; the fold costs cells only from the
    # moment of the swap. Needs the step-three builds (ADONISLLM_KAIMERA_BUILD=s3).
    async def park(self, req: GenerationRequest) -> dict:
        if not (self._shared_kv and self.loaded_model):
            return {"skipped": "not shared-KV or nothing loaded"}
        import time as _t
        t0 = _t.monotonic()
        async with httpx.AsyncClient(timeout=None) as client:
            async with self._decode_lock:                    # the compute still takes the lock (read gap)
                try:
                    prompt, n_tok = await self._rendered_prompt(req, client)
                    toks = list(self._last_tokens)
                except (httpx.HTTPError, KeyError) as e:
                    return {"skipped": f"render failed ({type(e).__name__}: {e})"}
                if n_tok < 2:
                    return {"skipped": "nothing to read"}
                # ONE PARK SLOT, HER HEAD KEPT WARM IN IT (worst case 2026-10-18: every
                # pre-read re-read her 22,736-token head because the other slot was
                # empty, 42K tokens in 112 s). The park slot is the one the live
                # conversation is not in; after the park it is trimmed back to the
                # head, not erased, so the next park reads only the note and the tail.
                live = self._busy_slot if self._busy_slot is not None else self._pick_slot(toks)
                sid = [i for i in range(len(self._slot_tokens)) if i != live][0]
                self._park_slot = sid
                held = self._slot_tokens[sid]
                if held and not (len(held) <= len(toks) and all(a == b for a, b in zip(held, toks))):
                    await self._forget_slot(sid, client)     # something else sits there: start clean
                self._seq += 1
                fname = f"kaimera_cell{self._seq}.bin"
                self.preread_running = True       # the park is a pre-read too, for her side
                try:
                  try:
                    async with self._prefill_lock:
                        r = await client.post(f"http://127.0.0.1:{self._prefill.child_port}/completion", json={
                            "prompt": toks[:-1], "n_predict": 0, "cache_prompt": True, "id_slot": sid})
                        r.raise_for_status()
                        try:
                            self.last_prefill_n = int((r.json().get("timings") or {}).get("prompt_n") or 0)
                        except Exception:
                            self.last_prefill_n = None
                        await self._slot_action(self._prefill, sid, "save", client, fname, bytes_=True)
                  except (httpx.HTTPError, KeyError) as e:
                    self._drop_state_file(fname)
                    await self._forget_slot(sid, client)
                    return {"failed": f"park failed ({type(e).__name__}: {e})", "slot": sid}
                  except asyncio.CancelledError:
                    # her words won: the half-read park slot is erased on both
                    # children (its cells go back to the pool) and the file dropped
                    self._drop_state_file(fname)
                    try:
                        async with httpx.AsyncClient(timeout=30) as c2:
                            await self._forget_slot(sid, c2)
                    except Exception:
                        pass
                    raise
                finally:
                    self.preread_running = False
                # trim the park slot back to her head (the cells of the note and the
                # tail are freed; the head's stay, warm, on both children)
                head_n = min(len(toks) - 1, int(getattr(self._prefill, "reserve_resolved", 0) or 0))
                kept = False
                if head_n >= 256:
                    try:
                        async with self._prefill_lock:
                            r = await client.post(f"http://127.0.0.1:{self._prefill.child_port}/completion", json={
                                "prompt": toks[:head_n], "n_predict": 0, "cache_prompt": True, "id_slot": sid})
                            r.raise_for_status()
                            self._seq += 1
                            mirror = f"kaimera_h{self._seq}.bin"
                            await self._slot_action(self._prefill, sid, "save", client, mirror)     # cells only
                        await self._slot_action(self._decode, sid, "restore", client, mirror)
                        self._drop_state_file(mirror)
                        self._slot_tokens[sid] = toks[:head_n]
                        kept = True
                    except (httpx.HTTPError, KeyError):
                        kept = False
                if not kept:
                    await self._forget_slot(sid, client)   # the pool holds nothing for the fold now
                size = 0
                try:
                    size = os.path.getsize(_fast_dir(self.slots) / fname)
                except OSError:
                    pass
                self._cell = {"file": fname, "tokens": toks[:-1], "n_tok": n_tok, "bytes": size}
                out = {"parked": fname, "tokens": n_tok, "read": getattr(self, "last_prefill_n", None),
                       "bytes": size, "seconds": round(_t.monotonic() - t0, 1),
                       "park_slot": sid, "head_kept_warm": kept}
                self.last_preread = out
                self.last_decision = (f"fold parked in RAM: {n_tok} tok, {size/1e6:.0f} MB, "
                                      f"{out['seconds']} s (SYCL read {out['read']})")
                return out

    # ---- held-notes region, step three for the held part (operator 2026-12-25) ----
    # Park a RAM-cell state at each boundary of the held part (head; head+note1; head+note1+note2; ...)
    # so swapping a note swaps the state before it back in (~0.5 s) and reads only that note and what
    # follows. Runs in the read gap AFTER an answer; never before the first word. Each state is the
    # EXACT token prefix of the full prompt up to that boundary (verified), so a changed head keys to
    # nothing and an old state is never swapped in.
    async def park_held_boundaries(self, messages, boundaries: list[int],
                                   full_text: str, full: list[int]) -> dict:
        # full_text + full are the EXACT text and token ids the request was placed with (the request
        # path's own render, captured at schedule time). The park cuts THESE, never a second render of
        # its own — a park-built payload rendered the head differently (the two parted at the first
        # tool-call, 2026-12-25), so its cuts were not prefixes of the request. One render, no divergence.
        if not (self._shared_kv and self.loaded_model and self._bytes_ok):
            return {"skipped": "not shared-KV / nothing loaded / no bytes mode"}
        if not boundaries or not full_text or len(full or []) < 2:
            return {"skipped": "no boundaries / no render handed in"}
        import time as _t, hashlib, json as _json
        msgs = list(messages or [])
        pinned = max(boundaries)                              # the held region is msgs[1:pinned]
        async with httpx.AsyncClient(timeout=None) as client:
            async with self._decode_lock:                 # the compute takes the lock, in the gap
                dec = f"http://127.0.0.1:{self._decode.child_port}"

                # The held notes in order: the tool-result messages in the region msgs[1:pinned].
                def _content(m): return (m.get("content") if isinstance(m, dict) else getattr(m, "content", "")) or ""
                def _role(m): return (m.get("role") if isinstance(m, dict) else getattr(m, "role", "")) or ""
                note_texts, note_names = [], []
                for m in msgs[1:pinned]:
                    if _role(m) == "tool":
                        txt = str(_content(m)); note_texts.append(txt)
                        try:
                            note_names.append(str(_json.loads(txt).get("name") or f"note{len(note_names)+1}"))
                        except (ValueError, TypeError, AttributeError):
                            note_names.append(f"note{len(note_names)+1}")

                # IDENTITY GUARD. The handed text+tokens are the engine's last render; a request that
                # rendered between this turn's end and the gap's capture would hand ANOTHER conversation's
                # render. These notes are this conversation's content, so every one of them must appear in
                # the handed text. If any is absent, the render is not ours — skip the WHOLE park and log;
                # nothing is parked for tokens that are not this conversation's.
                if not note_texts or any(full_text.find(nt) < 0 for nt in note_texts):
                    self.last_decision = ("held-notes: park skipped — the handed render is not this "
                                          "conversation's (a note's text is not in it)")
                    return {"skipped": "handed render does not match these notes"}

                # CONDITION 1: never disturb another live conversation. Park into the slot the live one
                # is NOT in, and only if it is free or already holds a prefix of THIS prompt.
                live = self._busy_slot if self._busy_slot is not None else self._pick_slot(full)
                sid = [i for i in range(len(self._slot_tokens)) if i != live][0]
                occ = self._slot_tokens[sid]

                def _is_prefix(a, b) -> bool:
                    return a is not None and len(a) <= len(b) and all(x == y for x, y in zip(a, b))

                if occ and not _is_prefix(occ, full):
                    self.last_decision = f"held-notes: park skipped — slot {sid} holds another conversation"
                    return {"skipped": "other slot busy", "slot": sid}

                # THE CUTS, from the rendered TEXT (his method): the head is everything before the first
                # note; each later boundary ends where that note's result text ends. Each char position is
                # found by an EXACT, unique plain-string search (no regex, house law); a note whose text is
                # not found exactly once is skipped by name. The token cut is the longest common prefix of
                # (text up to that char) with the full token list, so it is an exact prefix even where the
                # tokenizer joins characters across the boundary.
                cuts = []                                     # (label, char_pos or None)
                for i, nt in enumerate(note_texts):
                    at = full_text.find(nt)
                    if at < 0 or full_text.find(nt, at + 1) != -1:
                        cuts.append((note_names[i], None)); continue     # not found exactly once
                    if i == 0:
                        cuts.append(("head", at))                        # everything before the first note
                    cuts.append((f"after:{note_names[i]}", at + len(nt)))

                store = self._held_store()
                parked, skipped, valid = [], [], set()
                try:
                    seen_pos = set()
                    for label, pos in sorted(cuts, key=lambda c: (c[1] is None, c[1] or 0)):
                        if pos is None:
                            skipped.append([label, "note text not found exactly once"]); continue
                        if pos in seen_pos:
                            continue
                        seen_pos.add(pos)
                        try:
                            r = await client.post(f"{dec}/tokenize", json={"content": full_text[:pos], "add_special": True})
                            r.raise_for_status()
                            sub = list(r.json().get("tokens", []))
                        except (httpx.HTTPError, KeyError) as e:
                            skipped.append([label, f"tokenize {type(e).__name__}"]); continue
                        cut = 0
                        for x, y in zip(sub, full):           # longest common prefix with the full token list
                            if x != y:
                                break
                            cut += 1
                        if cut < 1 or cut >= len(full):
                            skipped.append([label, f"cut {cut} out of range"]); continue
                        pre = full[:cut]
                        key = hashlib.sha1("|".join(map(str, pre)).encode()).hexdigest()[:20]
                        valid.add(key)
                        if key in store:
                            store[key]["at"] = _t.monotonic(); continue   # already parked
                        need = cut * self.GUARD_BYTES_PER_TOKEN
                        try:
                            fr = os.statvfs(str(_fast_dir(self.slots))); room = fr.f_bavail * fr.f_frsize
                        except OSError:
                            room = 0
                        if (room < need * 1.5 or self._held_bytes() + need > self.HELD_MAX_BYTES
                                or len(store) >= self.HELD_MAX_STATES):
                            skipped.append([label, "RAM cap"]); continue
                        self._seq += 1
                        fname = f"kaimera_held{self._seq}.bin"
                        try:
                            async with self._prefill_lock:
                                r = await client.post(f"http://127.0.0.1:{self._prefill.child_port}/completion",
                                                      json={"prompt": pre, "n_predict": 0,
                                                            "cache_prompt": True, "id_slot": sid})
                                r.raise_for_status()
                                await self._slot_action(self._prefill, sid, "save", client, fname, bytes_=True)
                        except (httpx.HTTPError, KeyError) as e:
                            self._drop_state_file(fname); skipped.append([label, f"read {type(e).__name__}"]); continue
                        size = 0
                        try:
                            size = os.path.getsize(_fast_dir(self.slots) / fname)
                        except OSError:
                            pass
                        self._slot_tokens[sid] = list(pre)
                        store[key] = {"file": fname, "tokens": list(pre), "n_tok": len(pre) + 1,
                                      "bytes": size, "at": _t.monotonic()}
                        parked.append({"label": label, "tokens": cut, "bytes": size})
                except asyncio.CancelledError:
                    raise                                 # her words won; leave what is parked, it is valid
                finally:
                    # free the park slot: the states live in RAM, the card holds nothing for them
                    try:
                        await self._forget_slot(sid, client)
                    except Exception:
                        pass
                    # NO RAM WITH NO LINE OWNING IT: remove any held file on disk that no state tracks
                    # (an orphan from an interrupted park). Every live state's file is in `store`, so this
                    # only deletes files nothing owns. Runs even on cancel.
                    try:
                        tracked = {c["file"] for c in store.values()}
                        for _f in _fast_dir(self.slots).glob("kaimera_held*.bin"):
                            if _f.name not in tracked:
                                self._drop_state_file(_f.name)
                    except OSError:
                        pass
                # EACH PARK REMOVES THE STATES IT REPLACES: a parked state whose boundary is not one of
                # this park's (a note changed or left) is dropped NOW, file and all — not aged out — so
                # repeated parks (a swap, then another) never pile up RAM nothing uses.
                for k, cell in list(store.items()):
                    if k not in valid:
                        self._drop_state_file(cell["file"]); del store[k]
                self.last_decision = (f"held-notes: parked {len(parked)} boundary state(s), "
                                      f"{self._held_bytes()/1e6:.0f} MB in {len(store)} state(s)"
                                      + (f"; skipped {len(skipped)}" if skipped else ""))
                return {"parked": parked, "skipped": skipped, "held_states": len(store),
                        "held_bytes": self._held_bytes(), "park_slot": sid}

    def _held_pick(self, toks: list[int]) -> dict | None:
        """The parked boundary state that is the LONGEST true prefix of `toks` (and leaves a tail),
        or None. Ages out stale states as it looks."""
        import time as _t
        store = self._held_store()
        best, best_n = None, 0
        for k, cell in list(store.items()):
            if _t.monotonic() - cell.get("at", 0) > self.HELD_KEEP_S:
                self._drop_state_file(cell["file"]); del store[k]; continue
            if not os.path.exists(_fast_dir(self.slots) / cell["file"]):
                del store[k]; continue               # its file is gone (e.g. a failed swap): self-heal
            h = cell["tokens"]
            if len(h) < len(toks) and h == toks[:len(h)] and len(h) > best_n:
                best, best_n = cell, len(h)
        return best

    # ---- THE ORDER step 2 (2026-11-05): one conversation's memory is never pushed out ----
    # Measured: on the one 200K pool a second conversation that does not fit beside the
    # first made the reader clear the first on its own (10-31: Kilo re-read 171K, ~14 min;
    # 11-02: the purge was never told to the talker, the mirror was refused, every slot was
    # forgotten and 155K was read twice). With nothing in between the pool IS reused (11-05:
    # first word 3.76 s at 180K, 43 new tokens read). So before a request goes into a slot,
    # the engine itself makes room: a big conversation in another slot is PARKED in RAM with
    # its bytes (step three's RAM cell) and erased on both children; a small one is erased on
    # both. Nothing is ever cleared behind the talker's back, and the parked conversation is
    # swapped back (about a second) when it returns.
    GUARD_PARK_MIN = 8192          # smaller conversations are cheaper to re-read than to park
    GUARD_REPLY_RESERVE = 4096     # room kept for the reply (capped; a client's huge max_tokens is not cells)
    GUARD_BYTES_PER_TOKEN = 41_000 # measured 10-18: 88,503 tokens parked = 3,554,447,316 bytes
    GUARD_PARK_KEEP_S = 3600       # a parked conversation not back within an hour is dropped
    # held-notes region bounds (his sizes 2026-12-25: /dev/shm ~47 GB free, ~67 GB RAM). A boundary
    # state costs GUARD_BYTES_PER_TOKEN (41 KB) per token of its prefix.
    HELD_KEEP_S = 3600             # a boundary state unused for an hour is dropped
    HELD_MAX_STATES = 8            # a held set is a few notes; never more boundary states than this
    HELD_MAX_BYTES = 8_000_000_000 # 8 GB cap on the WHOLE parked set: one 180K-token state measured
                                   # 6.74 GB (11-05), so 8 GB holds the realistic worst case and stays
                                   # far under his ~47 GB free. Parking stops before the set exceeds it.

    def _evicted_matches(self, toks: list[int]) -> bool:
        ev = self._evicted
        if not ev:
            return False
        import time as _t
        if _t.monotonic() - ev.get("at", 0) > self.GUARD_PARK_KEEP_S:
            self._drop_state_file(ev["file"])     # it never came back: give the RAM back
            self._evicted = None
            return False
        held = ev["tokens"]
        n = 0
        for x, y in zip(held, toks):
            if x != y:
                break
            n += 1
        return n >= max(len(held) - 16, int(len(held) * 0.95))

    async def _guard_pool(self, sid: int, toks: list[int], req: GenerationRequest,
                          client: httpx.AsyncClient) -> None:
        if self._split_cells:
            return                     # each slot has its own cells: nothing can push another out
        pool = int(self.loaded_ctx or 0)
        if pool <= 0:
            return
        want = int(req.sampling.max_tokens or 0) or self.GUARD_REPLY_RESERVE
        need = len(toks) + min(want, self.GUARD_REPLY_RESERVE) + 256
        others = sorted(((i, len(h)) for i, h in enumerate(self._slot_tokens) if i != sid and h),
                        key=lambda x: x[1])
        used = sum(n for _, n in others)
        import logging
        log = logging.getLogger("adonisllm.kaimera")
        for i, n in others:                       # smallest first: free the least memory needed
            if used + need <= pool:
                break
            parked = False
            if self._bytes_ok and n >= self.GUARD_PARK_MIN:
                parked = await self._guard_park(i, client)
            if not parked:
                await self._forget_slot(i, client)
            used -= n
            self.guard_moves = getattr(self, "guard_moves", 0) + 1
            self.last_guard = {"slot": i, "tokens": n, "parked": parked, "for_tokens": len(toks)}
            log.warning("kaimera step 2 guard: slot %d (%d tokens) %s to make room for %d tokens in slot %d",
                        i, n, "parked in RAM" if parked else "erased on both children", len(toks), sid)

    async def _guard_park(self, i: int, client: httpx.AsyncClient) -> bool:
        held = self._slot_tokens[i]
        try:
            free = os.statvfs(str(_fast_dir(self.slots)))
            if free.f_bavail * free.f_frsize < len(held) * self.GUARD_BYTES_PER_TOKEN * 1.5:
                return False
        except OSError:
            return False
        if self._evicted:                          # one parked conversation at a time
            self._drop_state_file(self._evicted["file"])
            self._evicted = None
        self._seq += 1
        fname = f"kaimera_guard{self._seq}.bin"
        try:
            async with self._prefill_lock:
                await self._slot_action(self._prefill, i, "save", client, fname, bytes_=True)
        except (httpx.HTTPError, KeyError):
            self._drop_state_file(fname)
            return False
        size = 0
        try:
            size = os.path.getsize(_fast_dir(self.slots) / fname)
        except OSError:
            pass
        await self._forget_slot(i, client)
        import time as _t
        self._evicted = {"file": fname, "tokens": list(held), "n_tok": len(held) + 1, "bytes": size,
                         "at": _t.monotonic()}
        return True

    def _cell_matches(self, toks: list[int]) -> bool:
        cell = getattr(self, "_cell", None)
        if not cell:
            return False
        held = cell["tokens"]
        n = 0
        for x, y in zip(held, toks):
            if x != y:
                break
            n += 1
        # The parked fold is the head + notes + tail the next request will carry
        # verbatim; only its last token or two can differ (a question's end merges
        # differently with what follows). Seen live 2026-10-18: a one-token
        # difference at the end made the match fail and the fold was re-read in
        # full (10.5 s). Nearly all of it matching is the fold; the child's own
        # prefix reuse reads the rest.
        return n >= max(len(held) - 16, int(len(held) * 0.95))

    async def _swap_in(self, sid: int, client: httpx.AsyncClient, cell: dict | None = None,
                       keep: bool = False) -> bool:
        """The flip: the reader pulls the parked fold (or, for the Step 2 guard, the
        conversation it parked) from RAM into slot `sid` with its own allocator; the
        talker then adopts the reader's placement.

        `keep` (held-notes boundary states only): do not delete the parked file on success,
        so the same boundary can be swapped in again on the next swap. Default False keeps the
        fold's and the guard's one-shot behaviour exactly as before."""
        if cell is None:
            cell = self._cell
            self._cell = None
        import time as _t
        t0 = _t.monotonic()
        try:
            await self._forget_slot(sid, client)
            # THE READER brings the bytes back, never the talker (found 2026-12-25 on the card).
            # The pool is the reader's memory; the talker only imports it, and its card code drops
            # every write into imported memory without an error (ggml-vulkan.cpp
            # ggml_backend_vk_buffer_set_tensor: «if (buf_ctx->kaimera_imported) return;»). A restore
            # on the talker therefore placed the cells and left their old values in them: right only
            # when the same conversation had last used those very cells, wrong after anything else
            # had (seen: a held note gone from the model's sight; a moved count-down dropping numbers).
            # The reader's writes land. So: the reader restores the bytes with its own allocator and
            # the talker adopts the reader's placement — the same mirror direction every request uses.
            await self._slot_action(self._prefill, sid, "restore", client, cell["file"], bytes_=True)
            self._seq += 1
            mirror = f"kaimera_h{self._seq}.bin"
            await self._slot_action(self._prefill, sid, "save", client, mirror)      # metadata only
            await self._slot_action(self._decode, sid, "restore", client, mirror)    # the talker adopts it
            self._drop_state_file(mirror)
        except (httpx.HTTPError, KeyError) as e:
            self._drop_state_file(cell["file"])
            await self._forget_slot(sid, client)
            self.last_decision = f"swap failed ({type(e).__name__}: {e}); plain read"
            return False
        if not keep:                       # a held boundary state is reused; the fold/guard are one-shot
            self._drop_state_file(cell["file"])
        self._slot_tokens[sid] = list(cell["tokens"])
        self.last_swap = {"slot": sid, "tokens": cell["n_tok"], "bytes": cell["bytes"],
                          "seconds": round(_t.monotonic() - t0, 2)}
        return True

    async def _finish_and_release(self, fname: str | None, sid: int) -> None:
        """_shared_finish + release of the decode lock, as ONE un-cancellable unit.
        A client that hangs up cancels the request task; a clean-up awaited inside
        that task is cancelled with it (seen 09-19: the Vulkan child kept cells for
        tokens it had generated, and every later mirror was refused). This runs as
        its own task with its own client, and the lock is only released when the
        two children agree again."""
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                await self._shared_finish(fname, sid, client)
        finally:
            self._decode_lock.release()

    async def _run_finish(self, fname: str | None, sid: int) -> None:
        task = asyncio.ensure_future(self._finish_and_release(fname, sid))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            # we were cancelled; the clean-up task carries on by itself
            raise

    async def _shared_finish(self, fname: str | None, sid: int, client: httpx.AsyncClient) -> None:
        """Make the two children's bookkeeping identical again after a generation."""
        try:
            if fname:
                try:
                    # mirror the slot again: drops the cells the Vulkan child added
                    # for generated tokens, which the SYCL child never knew about
                    await self._slot_action(self._decode, sid, "restore", client, fname)
                except httpx.HTTPError:
                    await self._forget_all_slots(client)
            else:
                await self._forget_slot(sid, client)
        finally:
            self._decode._force_slot = None
            self._busy_slot = None
            if fname:
                self._drop_state_file(fname)

    def _drop_state_file(self, fname: str) -> None:
        try:
            os.unlink(_fast_dir(self.slots) / fname)
        except OSError:
            pass

    def _held_store(self) -> dict:
        """The parked boundary states, created lazily. A hot code-load (hot.py step 4) swaps the
        engine onto the new class WITHOUT re-running __init__, so an engine made before this field
        existed has no self._held; every access goes through here so first use creates it."""
        h = self.__dict__.get("_held")
        if h is None:
            h = {}
            self._held = h
        return h

    def _drop_all_held(self) -> int:
        """Drop every parked boundary state (RAM file + bookkeeping). Returns how many."""
        store = self._held_store()
        n = 0
        for cell in list(store.values()):
            self._drop_state_file(cell["file"])
            n += 1
        self._held = {}
        return n

    def _held_bytes(self) -> int:
        return sum(int(c.get("bytes") or 0) for c in self._held_store().values())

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

    # ---- a request with a picture --------------------------------------------------------------
    # Seen live 2026-12-20 21:01 (his Test Model vision run: 17 of 17 "request failed" in 0.05 s,
    # "image input is not supported"): Kaimera turns the chat into text on the DECODE child and
    # prefills from that text, and the decode child is started without the vision file, so no
    # picture ever reached the child that has it. A picture request is answered whole by the
    # PREFILL child, the one that holds the vision file. It takes its own slot and cells, so in the
    # shared pool every slot is forgotten on both children before and after (as embed and rerank
    # do); the next chat reads its prompt again. Requests without a picture are untouched.

    def _picture_child(self, req: GenerationRequest):
        # audio goes the same way: the audio file is the same kind of side file, held by the same child
        if not (req.has_images or req.has_audio):
            return None
        if not getattr(self._prefill, "_is_vision", False):
            raise EngineError("kaimera: this model was started without a vision or audio file, so it cannot "
                              "take a picture or audio")
        return self._prefill

    async def _picture_generate(self, child, req: GenerationRequest) -> GenerationResult:
        if not self._shared_kv:
            async with self._prefill_lock:
                return await child.generate(req)
        async with self._decode_lock:                # it writes the one shared KV
            async with httpx.AsyncClient(timeout=None) as client:
                await self._forget_all_slots(client)
                try:
                    return await child.generate(req)
                finally:
                    await asyncio.shield(self._forget_all_slots(client))

    async def _picture_stream(self, child, req: GenerationRequest) -> AsyncIterator[StreamDelta]:
        if not self._shared_kv:
            async with self._prefill_lock:
                async for d in child.stream(req):
                    yield d
            return
        async with self._decode_lock:                # it writes the one shared KV
            async with httpx.AsyncClient(timeout=None) as client:
                await self._forget_all_slots(client)
                try:
                    async for d in child.stream(req):
                        yield d
                finally:
                    await asyncio.shield(self._forget_all_slots(client))

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        self.ensure_supports(req)
        child = self._picture_child(req)
        if child is not None:
            return await self._picture_generate(child, req)
        if self._shared_kv:
            async with httpx.AsyncClient(timeout=None) as client:
                await self._decode_lock.acquire()
                fname, sid = None, 0
                try:
                    fname, sid = await self._shared_prepare(req, client)
                    self._decode.last_prompt_n = None
                    res = await self._decode.generate(req)
                    self._audit_handoff(fname)
                    return res
                finally:
                    await self._run_finish(fname, sid)      # releases the lock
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
        child = self._picture_child(req)
        if child is not None:
            async for d in self._picture_stream(child, req):
                yield d
            return
        if self._shared_kv:
            async with httpx.AsyncClient(timeout=None) as client:
                await self._decode_lock.acquire()
                fname, sid = None, 0
                try:
                    fname, sid = await self._shared_prepare(req, client)
                    self._decode.last_prompt_n = None
                    async for d in self._decode.stream(req):
                        yield d
                    self._audit_handoff(fname)
                finally:
                    await self._run_finish(fname, sid)      # releases the lock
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
                async with httpx.AsyncClient(timeout=None) as client:
                    try:
                        return await self._prefill.rerank(query, documents, top_n)
                    finally:
                        # the child chose its own slot and cells: forget every slot on
                        # both sides so the two stay identical (next chat re-prefills)
                        await self._forget_all_slots(client)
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
                async with httpx.AsyncClient(timeout=None) as client:
                    try:
                        return await child.embed(texts, model_ref)
                    finally:
                        await self._forget_all_slots(client)
        return await child.embed(texts, model_ref)


def kaimera_copy(n: int) -> type[KaimeraEngine]:
    """Kaimera number n (his question 2026-12-19: «can i not run two instances of kaimera?
    or more?»). The same engine, with its own child ports (+10 per copy), its own
    sockets, handoff folder, child logs and process names, so copies never collide.
    Copy 1 is the original "kaimera", untouched."""
    tag, off = f"kaimera{n}", 10 * (n - 1)
    P = type(f"_PrefillChild{n}", (_PrefillChild,), {"name": f"{tag}_prefill_sycl", "slots": f"{tag}_slots",
                                                     "child_port": _PrefillChild.child_port + off})
    D = type(f"_DecodeChild{n}", (_DecodeChild,), {"name": f"{tag}_decode_vulkan", "slots": f"{tag}_slots",
                                                   "child_port": _DecodeChild.child_port + off})
    DS = type(f"_DecodeChildSycl{n}", (_DecodeChildSycl,), {"name": f"{tag}_decode_sycl", "slots": f"{tag}_slots",
                                                            "child_port": _DecodeChildSycl.child_port + off})
    return type(f"KaimeraEngine{n}", (KaimeraEngine,), {"name": tag, "slots": f"{tag}_slots",
                                                        "_P": P, "_D": D, "_DS": DS})
