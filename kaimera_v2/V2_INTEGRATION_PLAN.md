# Kaimera v2 — Full Integration Plan (grounded in the llama.cpp source)

**Status honesty (2026-08-31):** the *mechanism* is proven and reduced to
practice; the *llama.cpp integration* is a scoped multi-step patch set, mapped
against real code anchors below, **not yet landed-and-verified in the app.**
Nothing is claimed working that has not run. This file is the engineering plan,
not a completion notice.

## What IS proven (runs, byte-verified)
| Artifact | Proves | Result |
|---|---|---|
| `dmabuf_bridge.c` | L0→Vulkan zero-copy, one process | import 0.031 ms, bytes match, 1746× vs tmpfs |
| `test_two_process.c` + `arena.c` | Same across TWO processes via SCM_RIGHTS fd passing | import 0.040 ms, IPC 0.10 ms, bytes match across processes |

The two-process result is the load-bearing one: Kaimera's SYCL child and Vulkan
child are separate processes, and this shows one can hand a live VRAM handle to
the other and have it read the same bytes — no copy, no file.

## The three integration patches (anchors verified in-tree)

### Patch A — core io interception (WRITTEN, saved as `core_io_interception.patch`)
`src/llama-context.cpp :: state_seq_get_data / state_seq_set_data`.
Env-gated on `KAIMERA_KV_SOCK`; swaps the host io for a kaimera io that
collects `(tensor, offset, size)` ranges instead of memcpying, then calls a
backend proc-address (`ggml_backend_{sycl,vk}_kaimera_{export,import}`) to move
the payload device-side. Meta (types, row sizes, cell ranges) still flows the
normal host path — only tensor bytes are intercepted. *Reverted from the tree
to protect the proven binary; re-apply when B+C compile.*

### Patch B — SYCL export-capable KV allocator + export proc
`ggml/src/ggml-sycl/ggml-sycl.cpp :: ggml_backend_sycl_buffer_type_alloc_buffer`
(line ~932) and `ggml_backend_sycl_buffer_context` (line ~546).
- **The real work:** the current allocator calls `ggml_sycl_malloc_device`
  (SYCL USM). To export dma-buf, allocate through **Level-Zero native interop**:
  `sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue)` → get the L0
  context+device → `zeMemAllocDevice` with `ze_external_memory_export_desc`
  (exactly as `dmabuf_bridge.c` does) → wrap the L0 pointer back as a SYCL
  pointer via `sycl::make_ptr<..., ext_oneapi_level_zero>`. Store the export
  capability on `ggml_backend_sycl_buffer_context`.
- Gate on a `KAIMERA_KV_SOCK` env so normal buffers are unchanged.
- **Export proc** (registered via `ggml_backend_sycl_reg_get_proc_address`,
  line ~6895): given the ranges, export the *whole KV buffer's* fd once
  (tensors are sub-regions of one pooled buffer — confirmed at
  `llama-kv-cache.cpp` where each layer's k/v are tensors in shared bufts),
  send fd + per-range offsets over the socket via `kaimera_fd_send`.

### Patch C — Vulkan whole-buffer import + range device-copy + import proc
`ggml/src/ggml-vulkan/ggml-vulkan.cpp`: device-extension list (line ~6619 — add
`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`), `vk_buffer_struct`
(line ~1247), `ggml_vk_create_buffer` (line ~3486).
- **Import proc** (`ggml_backend_vk_kaimera_import`): `kaimera_fd_recv` the fd,
  import the whole source buffer as a `VkBuffer` (as `dmabuf_bridge.c` does),
  then for each range `vkCmdCopyBuffer(src_imported, dst_kv_buffer, {srcOff,
  dstOff, size})` — device-to-device, the KV tensor lands in Vulkan's own KV
  buffer with zero host traffic. Map dst via `vk_tensor_offset` (line ~2484).
- The copy is *device-local→device-local*: microseconds, not the 25 ms staging
  read in the primitive (that was host-visible read-back for verification only).

## Correctness gates before claiming done (measure-in-the-app law)
1. **Quantized KV**: q8_0/q4_0 KV rows must survive the byte-exact copy — they
   will (opaque bytes), but verify greedy output identical to v0 handoff.
2. **v_trans path**: the transposed-V branch in `state_write_data` copies
   element ranges, not row ranges — the range list already encodes this; verify.
3. **Lifetime**: the SYCL child must hold the export allocation until the Vulkan
   child finishes the import copy (the two-process test's 10 s hold models this;
   production uses an ack over the socket).
4. **The proof that matters**: load an 8B on the real Kaimera engine with
   `KAIMERA_KV_SOCK` set, run the 820-token prompt, confirm f_sim=1.000 AND
   end-to-end beats v0's 3.12 s — the handoff's ~50 ms should vanish.

## Effort estimate (honest)
**KEYSTONE PROVEN 2026-08-31** (`sycl_export_keystone.cpp`): a sycl::queue
yields a dma-buf-exportable L0 allocation, writable via SYCL, fd exported —
the one open unknown behind Patch B is closed; B is now mechanical.
B is the SYCL↔L0 native interop (keystone done). C is mechanical against the proven primitive (~1 session). A is
written. Integration + the four correctness gates: ~1 session. Total ≈ 3
focused sessions, each ending on a verified checkpoint (checkpoint-and-go).

*© 2026 Adonis Carcamo. Proprietary.*
