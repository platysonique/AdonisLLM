# KAIMERA ENGINE — cross-backend prefill/decode disaggregation on ONE Arc GPU

**The operator's Venn diagram, made an engine.** Measured on this A770 (Qwen3-4B
Q8, warm): SYCL prefill 101 t/s / decode 26 t/s · Vulkan prefill 94 / decode 38.
Each backend is great at one half. Kaimera = one logical engine that runs
**prefill on SYCL (XMX/oneDNN)** and **decode on Vulkan (leaner dispatch on
Alchemist/ANV)**, same model, same card.

## Where this sits in the literature (paper MCPs, 2026-08-31)
- **Nexus** (arXiv:2507.06608) — intra-GPU prefill/decode disaggregation, but
  within ONE runtime. Closest prior art.
- **SPAD** (arXiv:2510.08544) — shows prefill/decode want *different hardware*;
  proposes new silicon.
- **Disaggregation payoff simulation** (arXiv:2608.03741) — when the split wins.
- **White space (ours):** disaggregating across *APIs/backends* on one GPU —
  treating one card's two software personalities as SPAD's two chips. No prior
  art found for cross-runtime KV handoff on a single consumer GPU.

## The engineering ladder (head start → invention)
1. **v0 — slot handoff (no invention):** two llama-server children of the SAME
   build tree (KV layouts identical): SYCL child prefills, `POST /slots/0?action=save`
   → Vulkan child `action=restore` → decodes. KV travels through a tmpfs file.
   Cost: one host round-trip (~tens of MB, ~10-50ms). Router exposes it as
   engine `kaimera`.
2. **v1 — RAM handoff:** shared-memory slot files (already tmpfs) + pipelining:
   while Vulkan decodes request N, SYCL prefills N+1 — the card's XMX and
   dispatch paths overlap; single-GPU "both halves busy."
3. **v2 — the science:** zero-copy KV via dma-buf: Level-Zero exports the KV
   buffer, Vulkan imports (`VK_EXT_external_memory_dma_buf`). Same VRAM, no
   round trip. This is publishable/patentable territory — cross-API tensor
   sharing for LLM inference on consumer GPUs.

## Honest gates before building
- [x] Real benchmark DONE: pp512 SYCL 2489/1662 vs Vulkan 512/276 (4.9-6x); tg128 Vulkan 41.4/35.9 vs SYCL 28.6/30.6 — `llama-bench` pp512/tg128 both backends, 4B AND a big
  model (prefill gap grows with prompt length; tiny prompts hid it).
- [x] Verified: f_sim=1.000 restore; 8B A/B Kaimera 3.12s vs SYCL 3.32s (measured), ~40% vs Vulkan (projected).
- [x] Payoff math VALIDATED: break-even at 4B/600tok; wins at 8B/820tok (3.12s vs 3.32 SYCL / ~5.2 Vulkan-projected). Auto-engage threshold for the router: prompt-length-based, from these curves.

## Embeddings note (2026-08-31)
Embeddings have no decode phase — the handoff is irrelevant — but Kaimera's
phase-specialist rule still applies: `embed()` routes batches (>1 text) to the
SYCL/XMX child (+48% measured at batch-32) and single texts to the Vulkan
child (best single-shot). Verified live at engine-native throughput both ways.

## Priority note (verification pass, 2026-08-31)
Independent re-search confirmed the v0 white space (no cross-API single-GPU
KV handoff found). Watch item: llama.cpp #21266 proposes inter-instance P/D
disaggregation — the field is walking toward this neighborhood. **v2 (dma-buf
zero-copy cross-API KV) is promoted to the top of the research queue**: it is
the rung that remains ours after general P/D disaggregation arrives elsewhere.

## v2 PRIMITIVE PROVEN (2026-08-31 23:11 CDT)
`kaimera_v2/dmabuf_bridge.c` — the load-bearing mechanism, reduced to practice
on the A770 (i915/xe + Level-Zero + Mesa ANV):

| Step | Result |
|---|---|
| L0 device alloc w/ dma-buf export | ✅ fd exported |
| 64MB pattern written via immediate command list | 58.9 ms |
| **Vulkan import of the SAME VRAM** | **0.031 ms — zero bytes copied** |
| Read-back through Vulkan | **BYTES MATCH** (25.2 ms staging copy) |
| v0 tmpfs round-trip (same 64MB) | 53.3 ms |
| **Handoff-cost ratio** | **1746× — effectively eliminated** |

What remains is engineering, not feasibility: teach ggml's SYCL backend to
allocate KV slots exportable, teach the Vulkan backend to import them, keep
llama.cpp's identical-layout property. The physics question is answered.

## v2 ZERO-COPY: VERIFIED IN-APP (2026-09-01)
Persistent-channel design: the SYCL child runs a server thread owning the
socket and the exported arena fd for the model's lifetime; saves publish
ranges and return (never block); orchestration is plain sequential.

**5 consecutive requests, 8B, ~820-token prompt, temperature-0:**

| | result |
|---|---|
| requests succeeded | **5 / 5**, byte-identical output every run |
| warm end-to-end | **2.68 - 2.76 s** (v0 = 3.12 s, SYCL-only = 3.32 s) |
| slot file | **13,916 B (metadata only)** vs **63,701,084 B** in v0 — **4,578x less** |
| restore errors | **0** |
| prefix reuse | **f_sim_best = 1.000** |
| decode child prompt-eval | **1 token** (the other 812 arrived as KV state) |

The KV tensor bytes never touch the host: they cross the API boundary as
VRAM via dma-buf. v2 is faster than both of its parents and than v0.

## v1 verdict (2026-09-01) — pipelined overlap

Mechanism shipped: per-child asyncio locks (prefill lock covers render+count+
prefill+save under a unique filename; decode lock covers restore+generation,
so a restore can never clobber an in-flight stream; slot files unlinked after
restore). Auto-engage shipped the same day: <600 prompt tokens bypasses the
handoff entirely, with the decision recorded per request.

Measured with DISTINCT prompts (an earlier run with near-identical prompts
showed a fake 77% win — pure prompt-cache warmth; discarded):

| scale | sequential pair | concurrent pair | delta |
|---|---|---|---|
| 1B / ~1200 tok | 1.30 s | 1.52 s | **−17%** |
| 8B / ~820 tok | 5.27 s | 5.31 s | **−1%** |

On one physical card, SYCL prefill saturates the GPU and steals from a
concurrent Vulkan decode; the loss shrinks as the model grows because decode
spends more time dispatch-idle (the 41W wall). Trend says parity at 8B and
possible real gains ≥20B — unmeasured, so unclaimed. v1's delivered value is
correctness: before the locks, two concurrent requests raced slot 0.

## v3 — shared weights (written 2026-09-07; gates passed, verified on A770, running live)

The next rung above v2. v2 shared the **KV** across the SYCL and Vulkan children
zero-copy; v3 shares the **weights**: one model load, two runtimes, routed by
phase. The SYCL child uploads the weights into dma-buf-exportable VRAM and, when
the loader's last weight lands, exports one fd per weight buffer; the Vulkan
child imports each buffer as its own weight storage and never reads the file or
uploads for those tensors. Layout parity is by construction (the importer adopts
the exporter's alignment / max-alloc / padding rules, so ggml-alloc places every
tensor at the same offset), every import is strict size-matched, and SYCL's
in-place quant reorder is gated off at the source so the shared bytes stay
canonical. Result on paper: Kaimera costs one weight copy + two KV caches, so it
fits at a model's full context on a 16 GB card — the case a 60k-token Cline turn
at 262k context put in front of us.

Status honesty: vendor commits `cbe849ccd` + `970241d1f` (on v2 FINAL
`6af85ce70`); both backends compile into isolated `build-v3-*` dirs; **gated
ON by default** (`kaimera_shared_weights` / `KAIMERA_V3=1`; set
`ADONIS_KAIMERA_SHARED_WEIGHTS=0` to fall back). The record, the preserved
deltas, and the six gates live in `kaimera_v3/README.md`; the gates passed —
a byte-identical answer on the A770 gate run — so v3 is the verified Kaimera
and the default engine.
