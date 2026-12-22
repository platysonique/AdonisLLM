# Kaimera v3 — shared weights (one model load, two runtimes)

**Status honesty (2026-09-07):** WRITTEN and COMMITTED — vendor commits `cbe849ccd` + fix-up `970241d1f` on
top of v2 FINAL `6af85ce70` (upstream base `458681e1d`). **Both backends COMPILE** into isolated dirs
(`vendor/llama.cpp/build-v3-vulkan`, `build-v3-sycl`); the v3 paths are present in the built
`libggml-vulkan.so`, `libggml-sycl.so` and `libllama.so`, and each v3 `llama-server` links its own
libraries — the live `build/` and `build-vulkan/` binaries are untouched. **NOT yet run. NOT verified.**
Gated OFF by default. Nothing below is claimed working until the gates at the bottom pass.

## What it is
Kaimera v0–v2 ran two llama.cpp children (SYCL prefill, Vulkan decode) each holding a
full weight copy — two copies of a 5.4 GB model plus two KV caches cannot fit next to
a 262k context on a 16 GB card. v3 makes the two children share **one** weight copy:

- **Exporter (SYCL child, `KAIMERA_WEIGHT_EXPORT=<sock>`):** every device buffer is
  allocated dma-buf-exportable (v2's allocator) and recorded in allocation order.
  When the model loader's last call completes, `ggml_backend_sycl_kaimera_export_weights`
  exports one fd per weight buffer and serves `{align, max_size, sizes[], fds[]}`
  forever on a unix socket (`kaimera_weights_serve_forever`).
- **Importer (Vulkan child, `KAIMERA_WEIGHT_IMPORT=<sock>`):** at its first buffer-type
  query it receives that message once (`kaimera_weights_recv`). While exported buffers
  are pending, the Vulkan buffer type answers with the **exporter's layout rules**
  (4096-byte alignment, the exporter's max alloc size, the same quantized-row padding),
  so `ggml_backend_alloc_ctx_tensors_from_buft` walks identically on both sides and
  buffer k here is buffer k there. Each `alloc_buffer` then imports fd k as a full-usage
  `VkBuffer` bound to the peer's VRAM (`ggml_vk_import_buffer_dmabuf`) — **strict
  size-matched; a mismatch refuses loudly** (importing anyway would silently misplace
  every tensor). The loader skips read+upload for imported tensors; every write path
  into an imported buffer returns early.
- **Reorder gate:** ggml-sycl rewrites Q4_K/Q4_0/… blocks in place at first matmul for a
  fused kernel. Shared bytes must stay canonical, so the device `opt_feature.reorder`
  flag is forced off when exporting (belt: `GGML_SYCL_ENABLE_OPT=0` in the child env).
- **Lifetime:** the engine unloads the decode (importer) child first so it releases the
  shared VRAM before the prefill (exporter) child frees it.

## Files
Vendor (`vendor/llama.cpp`, all marked `KAIMERA v3`, © Adonis Carcamo):
`ggml/src/ggml-sycl/ggml-sycl.cpp` (gate, registry, alignment, export proc) ·
`ggml/src/ggml-sycl/kaimera_arena.h` (multi-fd server) ·
`ggml/src/ggml-vulkan/ggml-vulkan.cpp` (import, layout rules, strict alloc, write guards,
is-imported proc) · `ggml/src/ggml-vulkan/kaimera_arena.h` (multi-fd receive) ·
`src/llama-model-loader.cpp` (importer skip, exporter trigger).
App: `adonisllm/engines/kaimera.py` (roles, full offload, unload order),
`llamacpp_sycl.py` / `llamacpp_vulkan.py` (child env), `config.py`
(`kaimera_shared_weights`), `server/app.py` (VRAM guard counts one copy).

## Enable (for testing only)
`KAIMERA_V3=1` in the server environment (or `ADONIS_KAIMERA_SHARED_WEIGHTS=true`), then
load with `engine=kaimera`. Point the engine at the v3 binaries WITHOUT touching the live
ones: `run/bin/adonisllm-kaimera_prefill_sycl -> build-v3-sycl/bin/llama-server` and
`run/bin/adonisllm-kaimera_decode_vulkan -> build-v3-vulkan/bin/llama-server`
(the plain `adonisllm-llamacpp_*` links can stay on the v2 builds).

## FIRST TEST (2026-09-07) — gate 1 FAILED SAFELY (layout drift)

Enabled via `ADONIS_KAIMERA_SHARED_WEIGHTS=true`, loaded OmniClaw-Qwen3.5-9B
(Q4_K_M) on `engine=kaimera`. The SYCL exporter and Vulkan importer computed
**different buffer splits**, and the strict size-match refused (no corruption):

    kaimera v3: weight buffer 0 size mismatch — exporter 4291686400 B (~3.997 GiB),
    importer 922435584 B (~0.859 GiB): layout drift, refusing

Root cause (open): the two backends do NOT pool weights into the same buffers.
SYCL packs up to its Level-Zero max single alloc (~4 GiB on Arc) into one
buffer; Vulkan split the first buffer at ~922 MB. My assumption that mirroring
`get_max_size` (I returned the exporter's max) + alignment + padding would make
`ggml_backend_alloc_ctx_tensors_from_buft` walk identically is WRONG — Vulkan's
alloc walk still broke the run at a different point (suballocation_block_size,
or the buffer-type max is consulted elsewhere / a per-tensor cap intervenes).
The safety worked exactly as designed: refused, no misplacement, child exited.

FIX ATTEMPT (0e2e82c2f, 2026-09-07): the split disagreed because SYCL pooled to
~4 GiB (L0 max) but Vulkan's max_buffer_size is ~880 MiB — a 4 GiB shared buffer is
un-importable. Both get_max_size now return a hardcoded 512 MiB cap while sharing, so
buffers are Vulkan-allocatable and split identically. Compiled (build-v3-*), UNVERIFIED
— run gate 1 when the card is free. If buffer 0 sizes now MATCH and it loads, gates 2-6
follow. If the handshake itself is the problem (importer never received sizes), the
Vulkan log will say so (kaimera v3: weight handshake failed / no messages).

## The gates — these decide when v3 is done
1. **Loads:** Vulkan log shows `kaimera v3: imported weight buffer k/n` for every weight
   buffer; SYCL log shows `exported n weight buffer(s)`; no `size mismatch`.
2. **One copy:** kaimera `vram_used_mb` ≈ one weight copy + two KV/overheads, measured
   against the two-copy baseline on the same model/ctx.
3. **Correctness:** greedy output (temp 0, fixed seed) on kaimera-v3 is byte-identical to
   the plain Vulkan child on the same prompt — proves the imported weights are read
   correctly and reorder-off did not corrupt them.
4. **Prefill speed:** SYCL-child pp512 vs its baseline (the reorder-off cost, measured).
5. **v2 still holds:** the v2 KV gates (5-request byte-identity, f_sim=1.000) pass on top.
6. **Stability:** a 50k-token prefill completes with no `GPU HANG` in `dmesg`.

## Resurrection
Onto upstream `458681e1d`: `git apply kaimera_v3/integration/kaimera_v2v3_vs_upstream.diff`.
Onto v2 FINAL `6af85ce70`: `git apply kaimera_v3/integration/kaimera_v3_vs_v2.diff`.
Rebuild both backends, then run the gates. The gates, not the apply, decide the port.

## Known risks (to retire at test time)
- Vulkan memory type for the import is chosen from the buffer's requirement bits (as v2
  proved on ANV) without `getMemoryFdPropertiesKHR`, to avoid a KHR entry point.
- `vkAllocateMemory` requests `mr.size` for a dma-buf of `size` bytes (v2 did the same).
- The exporter's max alloc (Level-Zero, 4 GiB on Arc) splits weights into ≤4 GiB buffers;
  the Vulkan device must accept a 4 GiB `VkBuffer` (`max_buffer_size`).
- `dpct::get_current_device().queues_wait()` / `default_queue()` in the export proc are
  compile-verified only.
- MoE/split-expert tensors take the loader's existing `weight == nullptr` path (unaffected);
  a vision `mmproj` loads after the main model (its buffers allocate normally).


## SECOND TEST SESSION (2026-09-07, vendor bef0ebe10) — real blocker: the load path

Fixed two real bugs: (1) the 4GiB-vs-880MiB cap → shared 512 MiB cap; (2) on a MULTIMODAL
model the vision mmproj loads first and my global registry exported ITS 16 KB buffer as
'buffer 0' → switched to exporting exactly the weight ctx's buffers in order.

**What I THOUGHT was the blocker (WRONG — see correction below):** the SYCL child loaded
an 8B in ~3.7s with NO `load_tensors` buffer report and NO `load_all_data` trace, so I
concluded the weight-load path never reaches the export hook and needs re-architecting.

## CORRECTION (2026-09-07, later same day) — it was a STALE BUILD, not the load path

The "no trace" symptom was a **stale-build trap**, not an architecture problem. Verified by
grepping the artifacts, not the source:

- The interrupted-at-link SYCL build (the pgrep self-match `exit 144` that kept firing) had
  compiled the new `.o` files but **never relinked the shared libraries**. `llama-server`
  loads `libllama.so` + `libggml-sycl.so` at runtime — and those stale `.so`s contained NO
  v3 code. So every "gate 1 test" ran a binary with the feature absent: no trace, two-copy
  fallback, exactly as if the hook were never reached — because the hook wasn't *in the
  running library*.
- Method error to remember: I first grepped `bin/llama-server` (the executable) for the
  trace/export strings and got 0 — but the loader and backend compile into the **shared
  libraries**, not the executable. Grep the `.so` the code actually lands in.

**After a clean incremental relink of `build-v3-sycl`, both sides now genuinely carry v3:**
- `libggml-sycl.so`: `ggml_backend_sycl_kaimera_export_weights` ×3, `KAIMERA_WEIGHT_EXPORT` ref ✓
- `libllama.so`: `kaimera_v3_export_weights` + `load_all_data` trace ✓
- `libggml-vulkan.so` (import side, build-v3-vulkan, was never interrupted): `KAIMERA_WEIGHT_IMPORT` + `ggml_vk_import_buffer_dmabuf` ×2 ✓

**Status: v3 has still NEVER been run with real v3 code loaded.** The two "real bugs" fixed
in the prior note (512 MiB cap, mmproj ordering) are legitimate and stay. But the load-path
re-architecture was chasing a ghost — do NOT start there.

Build hygiene going forward: always `strings libggml-sycl.so | grep KAIMERA_WEIGHT_EXPORT`
after building before trusting a v3 run.

## GATE 1, FIRST REAL RUN (2026-09-07) — v3 executes; fails on buffer-partition disagreement

With the relinked binaries + `ADONIS_KAIMERA_SHARED_WEIGHTS=1`, v3 ran for the first time.
Both children launched (SYCL exporter served on its port; Vulkan importer started). The
exporter loads and serves fine. The importer aborts during weight import:

```
run/kaimera_decode_vulkan.log:
  kaimera v3: weight buffer 0 size mismatch — exporter 16384 B, importer 536825856 B: layout drift, refusing
  alloc_tensor_range: failed to allocate Vulkan0 buffer of size 536825856
  ggml-backend.cpp:188: GGML_ASSERT(buffer) failed   (in clip/model load_tensors, on the NULL returned by the refused import)
```

**Reproduces on a TEXT-ONLY model (Qwen3.5-9B, no mmproj)** — so the earlier "mmproj
confounder" theory is WRONG. Root cause is fundamental:

- The exporter ([llama-model-loader.cpp:1507](../vendor/llama.cpp/src/llama-model-loader.cpp)) walks ONE weight ctx's device
  buffers in first-seen order and ASSUMES the Vulkan importer allocates the same ctx's
  buffers in the same order/sizes under the same 512 MiB cap.
- **That assumption is false.** SYCL and Vulkan are different ggml allocators; they
  partition the weight tensors into backend buffers DIFFERENTLY (different first buffer,
  different chunk boundaries). Exporter buffer 0 = 16 KB (a small tensor/ctx that landed
  first on SYCL); importer buffer 0 = ~512 MiB (first big chunk on Vulkan). `buffer k` is
  not the same bytes on both sides.
- The strict size-match guard correctly REFUSED (no corruption); the abort is just the
  ungraceful landing when the refused import returns NULL and the caller asserts on it.

**Fix fork (needs a design decision, do NOT blind-iterate):**
1. **Importer-driven-by-exporter sizes** — the exporter already serves `sizes[]`. Make the
   Vulkan importer allocate buffers of EXACTLY the exporter's sizes/order instead of
   computing its own partition. Requires intercepting the Vulkan weight-buffer allocation to
   consume the exporter's layout rather than ggml's own chunking. Keeps ggml's per-backend
   upload but forces one canonical partition.
2. **Per-TENSOR sharing** — match tensors by name/offset and share at tensor granularity
   instead of per-buffer. Most robust (partition-independent) but many more fds / a
   sub-buffer offset scheme.
3. **Force identical partition** — make BOTH backends use the same deterministic chunker for
   weight buffers (same cap, same order, same alignment). Fragile: any per-backend alignment
   difference reopens the drift.

Recommendation: (1) — the exporter is already the source of truth for the layout; the
importer should obey it. And make the refused-import path fail GRACEFULLY (return a clear
load error) instead of handing NULL to a caller that asserts.

## GATE 1 PASSES for TEXT-ONLY (2026-09-07) — v3 lives; the ONLY bug is mmproj

Correction to the section above: the "buffer-partition disagreement" was tested on models I
mis-identified as text-only — BOTH `OmniClaw-KL-Q4_K_M` AND `Qwen3.5-9B-Q4_K_M` ship an
mmproj sidecar and loaded as MULTIMODAL. When tested on a GENUINELY text-only model
(`Dolphin3.0-Llama3.2-3B.Q8_0`, no mmproj), **v3 works end to end:**

- load HTTP 200, warmup ok 0.27s; both children live (SYCL exporter :11512, Vulkan importer
  :11513, both "model loaded"); real inference correct ("kaimera v3 lives", 0.74s).
- Verified zero-copy (not a two-copy fallback): the importer child runs with
  `KAIMERA_WEIGHT_IMPORT=.../run/kaimera_weights.sock`, the handshake succeeded (no failure
  line), and it did NOT hit the size-mismatch refusal — the only non-crashing path past the
  import interception is a successful zero-copy import of every weight buffer.

So the core mechanism (byte-identical alloc walk on both backends: align 4096 + 512 MiB cap
+ mirrored quant padding) is SOUND. The #1/#2 per-tensor overhaul is NOT needed for the main
model, and would not fix the actual failure anyway.

**The real and only remaining bug: multimodal (mmproj / CLIP).** The crash is in
`clip_model_loader::load_tensors` (a SEPARATE loader from `llama_model_loader`, NOT covered
by the v3 export). On the importer the CLIP buffer allocations get intercepted by
`kaimera_weights_pending()` and checked against the main model's weight-buffer sizes → size
mismatch (`st.next == 0`: CLIP allocates before/instead of the main weights) → NULL → assert.

**Correct fix (supersedes the #1/#2 plan): scope v3 to the MAIN model only; let the mmproj
load its own (small) copy per child.** i.e., the Vulkan import interception must NOT capture
CLIP/mmproj buffer allocations, and the exporter must not be expected to cover them. Also
make the refused-import path fail gracefully instead of asserting on NULL. This is what
unblocks the operator's real model (OmniClaw is multimodal).

## MMPROJ FIX SHIPPED — crash gone, but OmniClaw now loads with GARBAGE output (2026-09-07)

Implemented the scoping fix in `ggml_backend_vk_buffer_type_alloc_buffer` (ggml-vulkan.cpp):
a buffer whose size != the next expected shared weight buffer is treated as NON-shared
(mmproj/CLIP or a probe alloc) and gets its own device copy; the shared-weight sequence
(`st.next`) is left untouched; no more NULL→assert. Rebuilt build-v3-vulkan; verified in
libggml-vulkan.so.

Result on OmniClaw (NEOCODE, multimodal) via kaimera:
- LOADS now (crash fixed): HTTP 200, warmup ok. The 3 vision buffers (536/385/260 MB)
  correctly fell through to own copies ("treating as non-shared").
- **But inference returns GARBAGE** — 16× "?" tokens. The SAME model + prompt on the plain
  `llamacpp_vulkan` engine returns COHERENT output. So the model/template are fine and
  **v3 is misplacing OmniClaw's shared main-model weights.**
- Text-only (Dolphin-3B, Llama arch) stays CORRECT on v3. So the corruption is specific to
  the larger / different-arch (Qwen3.5-9B) model.

**Most likely cause — size-coincidence misordering (this vindicates #2 after all):** the
import matches buffers by (order, size). A 9B model has many layer buffers of IDENTICAL
size, so a partition/order difference between the SYCL and Vulkan allocators can hand
importer buffer k the exporter's fd for a DIFFERENT same-sized buffer → right sizes, wrong
bytes → garbage. Dolphin is small/simple enough to avoid it; OmniClaw is not.

**Verified state:** v3 is CORRECT only for small text-only models. It is NOT correct for
OmniClaw (loads, wrong output). Do NOT trust HTTP 200 / warmup — verify actual generation.

**Next (the real robustness fix = #2, now justified):** stop matching weight buffers by
(order,size). Ship a per-tensor manifest from the exporter {tensor name → buffer index,
offset, nbytes}; on the importer, bind each tensor into the shared buffers by NAME, so
identical-size buffers can never be swapped. Belt: also verify a checksum/first-tensor-name
per buffer at import to catch drift loudly.

## GATE 1 PASSES for MULTIMODAL — per-tensor name binding SHIPPED & WORKING (2026-09-07)

Built the per-tensor name-based binding. **OmniClaw (Qwen3.5-9B multimodal) now loads AND
generates correctly on the kaimera engine** — "Paris", "Tokyo", coherent reasoning, no more
garbage. Verified end to end.

How it works:
- **Exporter** (`kaimera_v3_export_weights`, llama-model-loader.cpp): after building the
  exported buffer list, writes a sidecar manifest `<sock>.manifest` — one line per weight
  tensor `bufidx offset nbytes name`, where offset = `data - buffer_base` (intra-buffer).
  Written BEFORE serving fds (importer blocks on the socket, so it always finds it). Socket
  fd-passing protocol UNCHANGED (text-only path cannot regress).
- **Importer** (`ggml_backend_vk_kaimera_place_tensor` + `kaimera_v3_import_fixup`): indexes
  each imported buffer by exporter order (`kaimera_import_state::imported_buf`), then after
  each ctx loads, binds every shared tensor BY NAME to `imported_buf[bufidx]` at the
  exporter's offset (`data = vk_ptr_base + offset`; Vulkan's get_base is the constant
  vk_ptr_base, so that encodes the intra-buffer offset). mmproj/own-copy tensors are left
  untouched.

What the bug actually was: of OmniClaw's **426** weight tensors, ggml-alloc placed exactly
**4** at different intra-buffer offsets on Vulkan than SYCL did (same buffer sizes, so the
old order+size import imported the right bytes but the tensors inside read from the wrong
spots → garbage). The name-bind corrected precisely those 4. Dolphin (Llama-3.2-3B) had 0
divergences, which is why it worked before.

Placement bug found & fixed along the way: the fixup must run BEFORE `load_all_data`'s
final-cleanup block, which `return`s early via `progress_callback` on the very call that
carries the weights.

**Verified state:** v3 correct for BOTH text-only (Dolphin) AND multimodal (OmniClaw), one
shared weight copy, real inference correct. The mmproj still loads its own small copy per
child (by design). This is the durable fix — placement is name-driven, so backend allocator
divergences can no longer misplace a tensor.

## PERF CEILING: the decode side won't reuse a restored slot (2026-09-07)

Investigated why kaimera is SLOW on long prompts despite the SYCL fast lane. Findings:
- The handoff DOES engage: SYCL prefills the big prompt fast (~770 t/s), saves the KV slot,
  Vulkan restores it (`n_restored`=N, tens of MB read — the transfer works).
- BUT the Vulkan decode child RE-PREFILLS the whole prompt anyway (`prompt_n` = full prompt,
  ~160-240 t/s). Confirmed at the raw child API: SYCL prefill+save → Vulkan restore (28 tok,
  53 MB) → Vulkan /completion with the SAME prompt still reports `prompt_n=28` (re-evaluated
  all). Output is CORRECT — because Vulkan recomputes from scratch, ignoring the restored KV.
- Root: llama.cpp's server does not reuse a freshly-restored slot — get_available_slot's
  prompt-cache update (prompt_save/prompt_load/prompt_clear in server-context.cpp ~1636) and
  the LCP-reuse path do not honor the restored KV as already-computed, so n_past resets and
  it re-evals. Also `--cache-reuse` (n_cache_reuse) is force-DISABLED for multimodal models
  (server-context.cpp ~1180), so that lever is off for OmniClaw anyway.
- NET: kaimera double-prefills (SYCL then Vulkan) → slower than single-engine SYCL for
  interactive use. The one-copy weight VRAM saving is real; the speed win is not realizable
  until the decode side can TRUST a restored slot (skip re-eval), which is a real llama.cpp
  server-internals change AND would still need cross-backend KV-validity verification after.

DECISION PENDING (operator): pursue the deep server-reuse fix, or keep single-SYCL (fast,
correct, cache-reuse works via slot_prompt_similarity within a backend) as the interactive
driver and reserve kaimera for batch. Single-SYCL measured: 1556 t/s prefill; turn-2 of a
growing chat reused the prefix (re-prefilled 24 tok of 4658).

## FIGURED OUT: reuse works for TEXT; OmniClaw blocked by multimodal + 262k VRAM (2026-09-07)

Ran it down using docs/KAIMERA_ENGINE.md (v2 verified prompt_n≈1). The decode child was
double-prefilling because (a) it inherited --mmproj → multimodal context → reuse disabled,
and (b) the server prompt cache (default ON) saves+CLEARS idle slots on each new task,
wiping the just-restored KV. Fixed the decode child: drop --mmproj + --cache-ram 0.

DEFINITIVE RESULT (decode child's own prompt cache OFF, so any skip = the handoff):
- TEXT-only (Dolphin-3B) on kaimera → decode prompt_eval = **1 token**. THE HANDOFF REUSE
  WORKS. Mechanism intact, matches v2.
- MULTIMODAL (OmniClaw) → decode STILL re-prefills the full prompt even with decode text-only.
  The multimodal PREFILL child's saved slot isn't reused by decode (image-token handling in
  the saved state differs). Multimodal-specific, not a general regression.
- At 262k context, kaimera's SYCL prefill child OOMs (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY):
  two KV caches at 262k exceed 16GB. Runs only at moderate ctx (≤~98k for this 9B).

BOTTOM LINE: kaimera is fast for TEXT models at moderate context (fixes committed, proven).
For OmniClaw (multimodal) at 262k it hits BOTH a multimodal-reuse wall and a VRAM wall →
single-engine SYCL is the correct driver there (one KV fits 262k; 1556 t/s prefill;
cache-reuse via slot_prompt_similarity). Remaining kaimera work to serve OmniClaw fast would
be: make the multimodal prefill child's KV reusable by a text decode child (deep, model-
specific) AND fit two KV caches at high ctx (needs KV quant/partial-offload tuning).

---

## 2026-09-18/19 — SHARED KV: both walls above, addressed (llama.cpp `728ac173b`, engine `f0c1fdb`)

**The VRAM wall is gone.** The "two KV caches exceed 16GB" finding above was the whole
problem, and the fix is the one v3 already used for the weights: the SYCL child exports its
KV buffers as dma-bufs (`KAIMERA_KV_EXPORT`, socket `run/kaimera_kvshare.sock`), the Vulkan
child imports them AS its KV storage (`KAIMERA_KV_IMPORT`). One weight copy + ONE KV cache.
- The KV-cache constructor brackets its allocation (`ggml_backend_vk_kaimera_kv_phase`) so no
  other allocation can be taken for a KV buffer. No own-copy fallback: a half-shared cache
  refuses to load, loudly.
- KV tensors are bound by name. **The per-stream VIEW tensors carry their base tensor's
  name** — they are skipped in the manifest and re-derived after placement.
- Sequence save/restore moves metadata only; cells `[0, n)` enforced on both sides; the save
  drains the device queue first (nothing else waits for the prefill any more).
- Engine: one lock per request (both children write one KV → no v1 pipelining); a child's
  slot is erased before reuse whenever the OTHER child wrote outside a handoff.

**The "decode still re-prefills" wall was NOT multimodal — it is hybrid/recurrent.**
llama-server must re-evaluate the LAST prompt token; a recurrent state cannot step back one
token, so with the whole prompt handed over it discards the restored cache (`do_reset`,
server-context.cpp). Fix: the prefill child processes the prompt MINUS its last token, so the
decode child has exactly one new token. Measured on Ternary-Bonsai-27B (qwen35, hybrid):
Vulkan prompt-eval went 5852 tokens → **1 token**. OmniClaw is also Qwen3.5 — this is very
likely its wall too. **NOT yet re-tested on OmniClaw / with an image.**

**Private compute, not context, was the last obstacle to 204K.** Shared-KV micro-batches:
prefill 512, decode 128 (`SHARED_KV_*_UBATCH` in `engines/kaimera.py`; a caller's ubatch wins).

Measured IN THE APP, Ternary-Bonsai-27B Q2_0-g64, q8_0 KV (drm fdinfo):

| ctx | shared | SYCL private | Vulkan private | on the card |
|---|---|---|---|---|
| 131072 (ub 1024/1024) | 10.97 | 2.28 | 1.71 | 14.96 GiB |
| 163840 (ub 1024/1024) | 12.03 | 2.46 | 1.77 | edge — 0.75 GiB spilled |
| **208896 (ub 512/128)** | **13.50** | **1.44** | **0.42** | **15.36 GiB, all resident** |

KV = 33.9 KiB/token. Needle retrieval correct on: long handoff (13.4 s, was 92.6 s),
continued conversation (32 new tokens prefilled, 2.4 s), short unrelated, 483-token direct
decode, and a 60,627-token prompt (SYCL 391 tok/s → Vulkan 1 token, decode 9.9 tok/s).
SYCL prefill 475 tok/s at ub 512 (593 at ub 1024). Zero errors in either child log.

**Gates NOT yet run on the shared-KV build:** streaming responses, tool calls through a real
client (Kilo/Cline), embed/rerank under the shared lock, multimodal, the v2 byte-identity
gate, and a long soak. Regenerate the deltas in this directory with the two `git diff`
commands in `kaimera_v2/integration/README.md` (bases `458681e1d` / `6af85ce70`).

### 2026-09-19 — three things real traffic found (engine `03797da`, `8581e5c`, this commit)

1. **The handoff rendered its prompt from the messages alone.** A real client sends tool
   schemas with every request; the template writes them into the prompt. SYCL prefilled 5,874
   tokens of a 24,400-token prompt and Vulkan redid nearly all of it. Now rendered from the
   decode child's own payload. The engine also AUDITS every handoff from the decode child's
   `timings.prompt_n` (`HANDOFF MISSED` past 32 tokens) — a miss is no longer only felt as lag.
2. **Shared KV + the server's host-RAM prompt cache = silent stale KV.** A state save under
   shared KV carries metadata only. The prefill child's prompt cache parked the 25K
   conversation when a 786-token side request took the slot, then "restored" it — bookkeeping
   for cells the side request had overwritten. The answer still read fine. `--cache-ram 0` on
   the prefill child under shared KV (the decode child already had it). Verified: conversation
   → other request → conversation returns now re-prefills all 7,844 tokens, answers correct.
   **Cost, and the open design item:** with one slot per child, a client's small side requests
   (chat titles) evict the main conversation (~2 ms/token to re-read). The real fix is two
   sequences in the shared KV with the handoff carrying the cell layout (`sinfo_in` in
   `state_read_meta` already mirrors a slot layout) — NOT bringing the cache back.
3. **Vulkan FA read V from masked cells** — ported the scalar half of rdna-boosts block 00
   (llama.cpp `HEAD`); FLASH_ATTN_EXT 5156/5156 on the Arc.

Operational: `systemctl --user stop adonisllm` DELETES the unit (it is transient, made by
`run-adonisllm.sh` via systemd-run). Use `restart`; to start it fresh, run the launcher's
systemd-run line.

### 2026-09-19 (later) — TWO CONVERSATIONS IN THE ONE POOL (closes the open design item above)

Both children now run `-np 2 -kvu`: two slots over ONE unified KV. It costs no KV memory —
shared VRAM measured 12.70 GiB with one slot and 12.70 GiB with two (+~0.1 GiB private each).
The state stream carries the sequence's cell ranges; the importer restores onto exactly
those cells and refuses if one is taken (llama.cpp `HEAD`).

**The invariant (engine, `kaimera.py`): between requests both children's cell bookkeeping is
IDENTICAL.** SYCL is the only one that places prompt cells; every request is prefilled on
SYCL (no direct-decode threshold under shared KV) into a slot the ENGINE picks and mirrored
to the same slot on Vulkan. Vulkan adds cells for generated tokens that SYCL never sees, so
after the generation the slot is mirrored AGAIN, dropping them. Found by test, not by design:
- a client HANG-UP cancels the request task and any clean-up awaited in it → the clean-up is
  its own shielded task with its own client, and it releases the lock itself;
- a refused mirror means the children disagree, not necessarily about this slot → forget ALL
  slots on both and redo the handoff once (one SYCL re-read, not a 65 tok/s Vulkan re-prefill);
- slot choice: the slot holding this conversation (LCP ≥ half of what it holds), else empty,
  else the one holding the FEWEST tokens — a 12-token question must not evict a 25K chat;
- embed/rerank let the child pick its own slot/cells → forget all slots afterwards.

Measured in the app @184320: main chat (8K, with tools) → side request → returns **1.6–3.1 s**
(was 17 s re-read), through three different side requests and two mid-stream hang-ups; every
answer and the tool call correct; every decode evaluated 1 prompt token; 0 refused mirrors.
NOT yet run: 204K with two slots (expect ~15.6 GiB), three-plus live conversations, a soak.

## 2026-10-18 — Kaimera moved onto upstream `547208dca` (2026-10-17); children rebuilt with the 2026 shader compiler

What changed and why: the A/B benches of 2026-10-18 on the A770 showed the box's 2023 shader compiler compiled the
integer-dot shaders out of every Vulkan build (Qwen3.5-9B Q8_0: 272 → 651 pp512, 22.5 → 33.4 tg128 with the LunarG
SDK 1.4.363 `glslc`), and upstream's Q1_0 Vulkan kernels had moved since 09-19 (Bonsai-27B-Q1_0 tg128 24 tok/s on
plain Vulkan). His order: "update kaimera when we get the best numbers."

The vendored tree (`vendor/llama.cpp`, git-ignored here, its own git) is now on branch `kaimera-on-547208d`, commit
`ecf45add4` — the eleven Kaimera commits of `dfa94cf41` squashed onto upstream `547208dca`. Upstream had split
`ggml-vulkan.cpp` into six files, so the Vulkan hunks were re-placed: `kaimera_imported` → `ggml-vulkan-types.h`;
importer helpers, the extern "C" entry points and `get_proc_address` → `ggml-vulkan.cpp`; device extensions in
`ggml_vk_get_device`; guards in memset/set/set_2d/cpy/clear/set_2d_async; `alloc_buffer`/alignment/max_size/alloc_size.
SYCL merged with upstream's DNNL detection and BMG-G31 max-alloc workaround (the `kaimera_weight_export_on()` cap first).
`flash_attn.comp` masked-cells fix and the llama-side state/KV/loader changes applied clean three-way. The September
source is kept on branch `kaimera-sep19-dfa94cf41`; its builds are parked as `build-v3-sycl.sep19` / `build-v3-vulkan.sep19`.

The authoritative delta, kept in THIS repo (the vendor tree is ignored): `kaimera-on-547208dca.patch` (diff against
upstream `547208dca`) and `kaimera-on-547208dca.mbox` (the commit, `git am`-able).

Rebuild (both children into their FINAL folder names — the RUNPATH bakes the absolute build dir, so never build-then-rename):
```
cd vendor/llama.cpp && git checkout kaimera-on-547208d          # or: git checkout 547208dca && git am ../../kaimera_v3/kaimera-on-547208dca.mbox
# Vulkan child — clean env, SDK glslc
env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin bash -c "cmake -S . -B build-v3-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON -DGGML_RPC=OFF -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DVulkan_GLSLC_EXECUTABLE=$HOME/Projects/tools/vulkan-sdk/1.4.363.0/x86_64/bin/glslc && cmake --build build-v3-vulkan --config Release -j 10 --target llama-server llama-bench"
# SYCL child — compiler, MKL and TBB pinned to ONE oneAPI release (2026.1); never 'latest'
source /opt/intel/oneapi/compiler/2026.1/env/vars.sh; source /opt/intel/oneapi/mkl/2026.1/env/vars.sh; source /opt/intel/oneapi/tbb/2023.1/env/vars.sh
cmake -S . -B build-v3-sycl -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON -DGGML_RPC=OFF -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icx -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.1/bin/icpx -DMKL_DIR=/opt/intel/oneapi/mkl/2026.1/lib/cmake/mkl -DMKL_ROOT=/opt/intel/oneapi/mkl/2026.1
cmake --build build-v3-sycl --config Release -j 8 --target llama-server llama-bench
```
Proven live 2026-10-18 08:35: her tagger reloaded on `kaimera`, both children's `/proc/<pid>/exe` = the final folders, a
completion answered, dmesg clean; same commit earlier loaded Bonsai-27B-Q1_0 at ctx 32768 with the slot handoff in both
children's logs, 10,547 MiB on the card vs 10,531 on the September pair, identical greedy answer. NOT checked: the
"kaimera v3: imported/exported" lines — neither build prints them at the server's child log level. Full record in his
memory database (tags kaimera, 2026-10-18) and in an earlier private project's `docs/offline-lane/2026-10-18/`.
