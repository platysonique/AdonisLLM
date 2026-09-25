# Kaimera prior-art & literature scan — 2026-09-07

**Question I researched:** where does the Kaimera engine sit in the published
work on splitting LLM inference into prefill + decode phases — and specifically,
has anyone done Kaimera's exact move: **prefill and decode on two different GPU
compute APIs (SYCL/Level-Zero ↔ Vulkan) on the *same physical* Intel Arc,
handing the KV cache and the weights across zero-copy via a Linux dma-buf fd?**

Tools: OpenAlex + arXiv (paper indices) + Perplexity (web-grounded novelty
check). Semantic Scholar was in an account-wide cooldown, so it's not in this
pass.

---

## Headline finding

**The exact Kaimera design is unattested in the technical literature and in
open source.** No paper and no open-source project runs prefill on one GPU API
and decode on another API on one physical GPU, sharing KV or weights zero-copy
through dma-buf. This is a *technical* observation about what I could locate —
not a legal novelty opinion; that's counsel's call. But as engineering prior
art: **there is no reference implementation to copy. Kaimera is in open
implementation space.**

> **Correction appended later same day:** the v3 gate-1 "grind" below turned out
> to be a *stale-build trap*, not a load-path architecture problem — the SYCL
> shared libraries were never relinked after an interrupted build, so the tested
> binary had no v3 code. See `README.md` → "CORRECTION". The prior-art findings
> here are unaffected; the paragraph just below is left as written but its
> premise ("the load path is the wall") was wrong.

That cuts both ways, and it explains the v3 gate-1 grind:
- **Good:** the idea is genuinely yours; nobody upstream has solved it for you.
- **Hard:** which is *why* there's no worked example of "make ggml tensor
  ownership cross a backend boundary" to lean on. Perplexity named exactly the
  missing pieces we've been fighting — "a new interop allocator, explicit
  cross-API synchronization, compatible buffer allocation/export, and changes
  to ggml so that tensor ownership can cross backend boundaries." That is the
  v3 weight-load blocker in one sentence.

---

## The field, mapped (what actually exists)

Everyone else disaggregates prefill/decode across **nodes or separate GPUs**,
within **one** compute stack (almost always CUDA), and pays a **KV transfer**
cost over network/interconnect. Three axes:

### A. Foundational prefill/decode disaggregation (cross-node, one API)
- **DistServe** (2401.09670, 2024) — the canonical "disaggregate prefill and
  decode for goodput" paper. Separate GPU pools per phase; KV shipped between
  them. Establishes the whole premise Kaimera rests on.
- **Splitwise / Mooncake** (Mooncake 2407.00079, 2024; ToS 2025) — Mooncake is
  KVCache-*centric*: a distributed KV store is the center of gravity, with
  RDMA transfer between prefill and decode nodes.
- **Sarathi-Serve** (2403.02310, 2024) — chunked prefill; the "monolithic but
  batched" baseline Nexus argues against.
- **WindServe**, **ShuffleInfer**, **KVDirect**, **FlowKV**, **ServerlessPD** —
  variations on scheduling and RDMA-codesigned KV transfer. All cross-node.

### B. Intra-GPU disaggregation — the closest neighbor
- **Nexus: Proactive Intra-GPU Disaggregation** (2507.06608, Zhihao Jia's
  group, 2025). This is the nearest thing to Kaimera *by name* — prefill and
  decode on **one** GPU. **But the mechanism is completely different:** Nexus
  stays inside a **single CUDA context** and dynamically **partitions SMs and
  memory bandwidth** between the two phases. Because it's one context, the KV
  never has to move — there is no handoff problem to solve, and no second API.
  Reports up to 2.2× throughput, 20× lower TTFT, 2.5× lower TBT vs vLLM.
  - **Why this matters for us:** Nexus's approach (SM/resource partitioning +
    NVIDIA MPS-style multiplexing) is essentially *unavailable* on Arc — Intel
    doesn't expose CUDA-MPS-grade intra-context partitioning. Going **cross-API
    (SYCL for XMX-heavy prefill, Vulkan for decode)** is a rational way to get
    two specialized engines on one Arc die *precisely because* the Nexus route
    isn't open to us. The dma-buf handoff is the price of that choice — and the
    thing nobody's published.

### C. KV-transfer minimization (validates v2's zero-copy goal)
- **SmartGen** (2607.28150, 2026) — *selective* KV transfer: only move the KV
  entries that matter, up to 4.3× faster time-to-second-token vs full-KV
  transfer. The whole paper exists because KV handoff is expensive over a
  network. **Kaimera v2 sidesteps the entire problem class** by making the
  handoff zero-copy on one GPU — there's no network to saturate. SmartGen is
  the strongest evidence that the transfer cost you designed out is real and
  worth designing out.
- **LMCache** (2510.09665, 2025) — enterprise KV cache layer; same premise.

### D. Heterogeneous hardware (different axis, not cross-API-on-one-GPU)
- **Cronus** (2509.17357, 2025) — heterogeneous *GPU clusters*, partial prefill
  disaggregation. Heterogeneous **boxes**, not heterogeneous **APIs on one die**.
- **Hybe** (GPU-NPU hybrid, 2025) and **H²-LLM** (hybrid-bonding hardware) —
  split across **device types**. Again: different silicon, not two APIs sharing
  one allocation.
- **SPAD** (2510.08544, 2025) — *specialized* prefill vs decode **hardware**.
  Same intuition as Kaimera ("the two phases want different engines"), taken to
  custom silicon rather than two software backends on commodity Arc.

---

## The cross-API / dma-buf axis — the actual novelty

Perplexity's web-grounded verdict, point by point:

| Capability | Publicly demonstrated? |
|---|---|
| Vulkan importing a generic Linux dma-buf | Yes — as a raw API capability (`VK_EXT_external_memory_dma_buf`) |
| Level-Zero exporting a device alloc as an fd Vulkan imports (for inference) | **Not located** |
| Prefill in SYCL/L0 + decode in Vulkan on one GPU | **Not located** |
| Zero-copy KV handoff between those phases | **Not located** |
| Zero-copy shared weights across two API contexts | **Not located** |
| llama.cpp combining its Vulkan + SYCL backends into one pipeline | **No known implementation** — upstream treats them as *alternative* backends with separate memory managers; two instances = two weight copies unless you add a sharing layer |

The named obstacles (all of which we've hit): the exporting driver must expose
a compatible external-memory handle; the importer must accept that handle type;
both need compatible **tiling/layout, cache coherency, and explicit sync**. "A
buffer valid for Level-Zero/SYCL is not automatically a Vulkan-compatible
external-memory allocation." — which is exactly the strict size-match wall v3
kept (safely) refusing on.

Sources it leaned on: llama.cpp SYCL backend docs, the llama.cpp backend
discussion (#5138), LocalAI's backend-integration tracker (#1647).

---

## What this changes for the v3 blocker

1. **We're not missing a trick everyone else knows.** There is no upstream
   pattern for "ggml tensor ownership crosses a backend boundary." The reason
   the weight-load path doesn't route through a clean export hook is that ggml
   was never built to hand a device buffer to a *different API*. That's design
   work, not a bug we're failing to find.
2. **The next session's target is confirmed correct.** Perplexity independently
   named "changes to ggml so tensor ownership can cross backend boundaries" as
   the required piece — same conclusion as the README's next-step plan (trace
   where device weight buffers are actually created in `alloc_buffer`, hook
   *there*, not at `load_all_data`'s end).
3. **v2 (KV) is the stronger, more defensible half.** SmartGen + Mooncake show
   the KV-transfer cost is the thing the whole field spends effort on; Kaimera
   v2 removes it by construction on one GPU. If v3 (weights) stays hard, v2
   alone is already the novel, valuable result.

## What this changes for the invention register

Per the standing "protect his code / prior-art awareness" job: **on this scan,
the cross-API dma-buf prefill/decode + zero-copy KV/weight design has no located
prior art in the systems literature or open source.** The nearest public
neighbors and how Kaimera is distinct from each are catalogued above — that
distinction table is the useful thing to hand counsel if this ever goes to a
filing. Flagging, not concluding: novelty is their determination.

---

## Reading list (the ones worth actually pulling)
- Nexus — 2507.06608 (the must-read neighbor; read §on intra-GPU partitioning)
- DistServe — 2401.09670 (the premise)
- Mooncake — 2407.00079 (KV-centric transfer)
- SmartGen — 2607.28150 (validates the transfer-cost thesis)
- SPAD — 2510.08544 (the "two phases want different engines" argument in HW)
- Cronus — 2509.17357 (heterogeneous, for contrast)

---

## Citation crawl — the intra-GPU lineage (added same day)

Ran the crawl. Two mechanical notes first: **OpenAlex has not parsed Nexus's
bibliography** (`referenced_works: []`, `cited_by: 0` — too new an arXiv
preprint), so the *backward* graph can't come from OpenAlex; and **S2 is in an
account-wide cooldown (~51 min)**, so the systematic S2 graph pass is still
pending. I got the actual predecessors straight from Nexus's related-work (§7),
which is more authoritative than a graph guess anyway — the paper names and
characterizes each one.

### The intra-GPU prefill/decode lineage (Kaimera's true nearest neighbors)
Every one of these splits prefill and decode **on one GPU inside a single CUDA
context, by partitioning or multiplexing SMs** — NVIDIA MPS/MIG-style. **None
uses two GPU APIs; none does a cross-API buffer handoff. The KV never leaves the
context, so none needs (or has) a dma-buf transfer.**

- **Nexus** (Shi/Cai/Du/Jia, 2025) — *proactive* joint partitioning of compute +
  memory footprint + bandwidth.
- **Drift** (Cui et al., 2025) — adaptive gang scheduling + contention-free perf
  model + SLO-aware dispatch.
- **Bullet** (Lin et al., 2025) — profile-augmented latency models, SLO feedback
  loop to tune SM partitioning *reactively*.
- **semi-PD** (Hong et al., 2025) — inverse-linear latency curves, runtime
  SM-ratio feedback control.
- **POD-Attention** (Kamath et al., ASPLOS 2025) — full prefill/decode overlap
  via *fused attention kernels* (kernel-level, not two engines).
- **MuxServe** (Duan et al., ICML 2024) — flexible spatial-temporal multiplexing
  for multiple LLMs.
- **NanoFlow** (Zhu et al., 2024) — kernel-level parallelism for concurrent
  compute/memory-bound ops.
- Older GPU-sharing roots it cites: **Choi et al.** (spatio-temporal sharing,
  ATC'22), **Han et al.** (microsecond preemption, OSDI'22), **Liger** (Du et
  al., PPoPP'24).

**Verdict:** the closest prior-art cluster is entirely single-context SM
partitioning/multiplexing on NVIDIA. Kaimera's cross-API (SYCL↔Vulkan) dma-buf
handoff sits *outside* this cluster — it's the mechanism you reach for precisely
because Intel Arc doesn't expose the MPS/MIG SM-partitioning these all depend on.
The distinction from Section B holds and is now sharper: **same problem (two
phases, one GPU), fundamentally different mechanism (two APIs + zero-copy
external memory, vs. SM slices of one context).**

### DistServe forward-citers (OpenAlex, cross-node/heterogeneous neighbors)
Of the 15 works citing DistServe's arXiv record, the ones in our neighborhood:
- **Helix** (2025) — serving LLMs over *heterogeneous GPUs* + network via
  max-flow. Heterogeneous **boxes**, not heterogeneous APIs on one die.
- **Dilu** (2025) — GPU resourcing-on-demand for serverless DL serving.
- **TAPAS** (2025) — thermal/power-aware scheduling for LLM inference.
- **COMET** (2025) — W4A4KV4 low-precision serving.
None cross-API; all confirm the field's center of gravity is cross-device
scheduling, not cross-API sharing on one device.

### Still open (needs S2, ~51 min cooldown)
A systematic S2 backward+forward crawl on Nexus + DistServe would cross-check
this hand-read and could surface anything Nexus's §7 omitted. The three fresh
names worth pulling in full when S2 clears: **Drift, Bullet, semi-PD** (2025) —
the direct SM-partitioning competitors. On current evidence none threatens the
cross-API distinction, but they're the papers to read closely for a filing.

---

# SECOND PASS — 2026-09-07 evening ("find anything else at all to help my case, and papers")

Tools this pass: Perplexity deep research x2 (web + literature), arXiv search,
OpenAlex, `gh` against ggml-org/llama.cpp (live issue/PR state), one full-text
PDF read. Semantic Scholar was again in account-wide cooldown (429, ~1h) and is
NOT in this pass. Everything below is checked at the cited source, not from
memory. Same caveat as the morning: technical prior-art map, not a legal
opinion.

## Headline, second pass

**Still unattested.** After a much wider net (nearly 800 URLs crawled by the
web pass), the exact combination — prefill on SYCL/Level Zero, decode on
Vulkan, ONE Intel Arc, weights and/or KV shared zero-copy through a dma-buf fd
— has no public implementation, no GitHub issue or PR, and no paper.
Perplexity's own closing line: *"integrating it into the SYCL and Vulkan ggml
buffer types — and making the two inference implementations agree on tensor
layouts, quantization, KV format and ownership — appears to be new work rather
than already-published llama.cpp prior art."*

What the wider net DID find is a set of **nearest analogs**, each of which
has one or two of Kaimera's five properties but never all five:
(1) ggml/llama.cpp, (2) SYCL/Level Zero + Vulkan specifically, (3) one Intel
Arc GPU, (4) shared WEIGHTS and/or KV (not I/O images), (5) prefill/decode
phase split.

## A. Cross-API zero-copy for inference — what exists (the analog table)

| Project | Two APIs, one GPU? | Zero-copy? | Shares what? | Inference? | Missing vs Kaimera |
|---|---|---|---|---|---|
| **MoerEngine** (NJUCG) — Vulkan textures imported by CUDA, TensorRT denoise/upscale | yes (Vulkan↔CUDA) | yes | I/O textures | yes | not weights/KV, no phase split, Windows-only, NVIDIA |
| **Arm style-transfer on mobile** — Vulkan → AHardwareBuffer → OpenCL (`cl_arm_import_memory`) → ACL inference → Vulkan | yes (Vulkan↔OpenCL) | yes | I/O images | yes | not weights/KV, vendor-specific ext, Mali |
| **OpenVINO SYCL→GPU remote tensor** — SYCL preprocess wraps a `cl::Buffer` as an OpenVINO GPU tensor | yes, one Intel GPU (SYCL↔OpenCL) | yes | one input buffer | yes | OpenCL not Vulkan, no weights/KV, no phase split |
| **Intel media pipeline** — VA-API dma-buf surface imported into Level Zero/SYCL | yes (VA-API↔L0) | yes | video surfaces | no | media, opposite direction, not ML |
| **oneAPI 2025.2 SYCL bindless images** — SYCL imports a Vulkan/DX12 allocation | mechanism, Vulkan→SYCL | yes | images | no LLM example | opposite direction; Linux/L0 path weaker than CUDA path |
| **NVIDIA vk_optix_denoise / nvk-optix-denoiser / Holoscan** | yes (Vulkan↔CUDA) | yes | buffers/images | yes (denoise/vis) | NVIDIA, I/O only |
| **ONNX Runtime graphics-interop API** | API declared | declared | tensors | designed for | Linux dma-buf listed as TODO, no working sample |
| **OpenVINO NPU Remote Tensor API** — NPU buffers shared with OpenCL/Vulkan/L0 via dma-buf | NPU↔GPU APIs | yes | tensors | inference-oriented | NPU not GPU, no P/D example |
| **ROCm HIP↔Vulkan external memory** | yes (AMD) | yes | generic | no ML project found | — |
| PyTorch issue #155986 (CUDA↔Vulkan zero-copy request) | no — open request | — | — | — | nobody built it |

**Reading:** the industry has the *primitive* (external memory across APIs) and
uses it for **pictures in and out**. Nobody has pointed it at the model's own
state. Kaimera's v2 (KV) and v3 (weights) are the first to put weights/KV
behind the fd. That is the sentence to hand counsel.

## B. llama.cpp / ggml — live state (gh, 2026-09-07)

- **#21266 "server: disaggregated prefill/decode support"** (ggerganov, opened
  2026-04-01, OPEN, 34 comments, last activity 2026-09-06). Design: separate
  `llama_model`/context per phase, RPC devices for remote prefill, KV moved via
  `llama_state_get_data()` through host memory. **Cross-machine, serialize-and-
  transfer.** The thread's own PoCs: RTX 5090 prefill → RTX PRO 6000 decode over
  10GbE; Mac Studio + DGX Spark; one contributor writing a Mellanox RoCE driver
  (MelonDMA) to get RDMA between them. Everyone in that thread is paying the
  transfer cost Kaimera v2 removed by construction.
- **PR #25675 "disaggregated prompt prefill over RPC"** (felix314159) —
  CLOSED, not merged. Also referenced: #24901, #27004, #27058. None same-GPU,
  none cross-API.
- **ggml backend scheduler** (`ggml_backend_sched`) runs one graph across
  CPU/CUDA/Vulkan/SYCL but *copies* tensors between backends. No aliasing
  facility. Vulkan buffer types: device-local + pinned host only, no dma-buf
  import type. SYCL: device alloc + queue memcpy, no Vulkan wrapping.
- **PR #22098 "[SYCL] Zero-Copy path with Cache Flushing for Intel UMA"**
  (OPEN, student + AI assistant) — dma-buf-based zero-copy of *host mmap'd
  weights into the iGPU* on Lunar Lake/Meteor Lake (from issue #21827). This is
  the nearest ggml-internal dma-buf work: **host↔iGPU on unified memory, one
  API (SYCL)**. Not cross-API, not discrete VRAM, not phase-split. Worth
  watching: it proves dma-buf is entering the SYCL backend's vocabulary.
- **PR #18467 "vulkan: support buffer_from_host_ptr"** — MERGED. Vulkan can
  wrap host memory; still host, still one API.
- Search terms with **zero hits** in llama.cpp issues/PRs: "share buffer
  between backends", "prefill decode disaggregation" (as a same-GPU item),
  "zero-copy KV backend". "sycl vulkan same gpu" hits are unrelated eval bugs.

## C. New papers this pass (not in the morning file)

Single-GPU phase-split lineage, all single-API (CUDA), all SM-partition or
multiplex — the cluster Kaimera sits outside of:
- **DuetServe** — 2511.04791 (Gao, Jiang, Zarch, Wong, Hill, Annavaram).
  "disaggregation-level isolation within a single GPU… adaptive SM
  partitioning… interruption-free execution engine that eliminates CPU-GPU
  synchronization overhead." 1.3x throughput. One CUDA context.
- **RAPID-Serve** — 2601.11822. Concurrent same-GPU P/D for SLOs.
- **Prefill-Decode Aggregation or Disaggregation? Unifying Both** —
  2508.01989 (Wang, Zuo et al.). Goodput-driven switch between modes.
- **SLO-Aware Compute Resource Allocation for P/D Disaggregated Inference** —
  2603.04716 (2026).

Heterogeneous-vendor axis (the "two different stacks" idea, but across
separate GPUs):
- **Disaggregated P/D on Multi-Vendor GPUs** — 2509.17542 (Chen, Shi, Zhao et
  al.). Read in full. Vendors anonymised as "GPU A" (decode) and "GPU B"
  (prefill). Their "heterogeneous compatible transmission module" = a VRAM-
  management alignment component (page-attention block size + tensor layout
  conversion) + RDMA (Mooncake transfer engine) with the KV **staged through
  the P instance's CPU buffer, then the D instance's CPU buffer, then the GPU**.
  Two host copies and a layout conversion. **This is the field's answer to
  "two stacks": convert and ship. Kaimera's answer is alias.** Strongest
  contrast paper for a filing after Nexus.

Other 2026 neighbours (for completeness): Trinity 2512.02281 (vector search
disaggregated from P/D), PDTrim 2509.04467, PrefillShare 2602.12029, DUET
2603.15530 (hybrid Mamba-Transformer, phase-specific packages), Load-Aware
Prefill Deflection 2607.02043, Not-All-Prefills-Are-Equal 2603.13358, and the
simulation paper already on file, When Does Disaggregation Pay 2608.03741.

## D. The plumbing constraints the web pass surfaced (engineering, not prior art)

- Level Zero export requires `ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF`
  (optional, must be queried); OPAQUE_FD and DMA_BUF are distinct flags.
- Vulkan import requires same-device UUID/DRM node match; import **transfers
  fd ownership** (dup it if the exporter still needs it).
- Vulkan single-allocation ceiling (~4 GiB class) — llama.cpp already splits
  for this; v3's per-weight-buffer export is the right grain.
- Level Zero spec warns there is **no free coherence for concurrent access**
  across contexts — explicit fences on every KV handoff; v2's sequential
  orchestration is why it was byte-identical 5/5.
- **No Mesa ANV "byte-for-byte size equality" rule exists in any doc** the
  pass could find — the strict size match v3 enforces is a Vulkan
  `VkMemoryAllocateInfo` requirement plus our own safety, not an ANV law.
- Xe kernel driver observation (llama.cpp fork commit): `sycl::malloc_device`
  on Xe took a dma-buf/TTM path that **mirrored VRAM into system RAM**, while
  direct `zeMemAllocDevice` did not. "dma-buf-backed" does not guarantee
  no host mirror — measure RSS when v3 lands.

## E. Explicit NOT-FOUND list (verbatim from the web pass, for counsel)

1. Level Zero dma-buf export → Mesa ANV Vulkan import, in any ML workload — not found.
2. llama.cpp SYCL + Vulkan sharing a buffer on one GPU — not found ("no shared model-weight arena, shared KV cache or SYCL-prefill/Vulkan-decode implementation").
3. A ggml API letting two native GPU backends alias one VRAM allocation — not found.
4. Any LLM mapping the same weights or KV into both CUDA and Vulkan — not found.
5. `cl_khr_external_memory` used by an actual ML application — not found.
6. Backend-A prefill / backend-B decode on one consumer GPU (Intel, AMD, NVIDIA) — not found.
7. IPEX-LLM or OpenVINO splitting phases across SYCL/Vulkan on one Intel GPU — not found.
8. Qualcomm Vulkan-GPU prefill + HTP decode — not found.

Raw citation blocks (≈800 URLs) preserved in the session tool-results; the
digest above keeps every URL that mattered.

## F. Literature pass — the four axes the morning file did not cover

Perplexity deep-research over arXiv/ACM/USENIX/IEEE, digested in full. Its own
bottom line: *"I found no paper through 7 September 2026 that implements your
complete design point: one consumer Intel GPU, SYCL/Level Zero for prefill,
Vulkan for decode, with weights and KV cache shared zero-copy between the two
runtimes through dma-buf."* And its novelty sentence, the one to keep: *"the
novel intersection in your proposal is not merely single-GPU P/D
specialization — Bullet, semi-PD, Nexus, DuetServe and RAPID-Serve cover that —
but phase-selecting two independently optimized GPU runtime stacks while
preserving one external-memory allocation and explicit cross-API
synchronization."*

### F1. Intra-GPU P/D — the full lineage with ids and mechanisms
| Paper | id | mechanism | why it matters |
|---|---|---|---|
| **Bullet** (ASPLOS'26) | 2504.19516 | two PROCESSES under NVIDIA MPS, `libsmctrl` SM masks; weights/KV allocated once, mapped into both via **CUDA IPC** (copy-free P→D) | **closest architectural neighbour**: two engines, one weight/KV allocation. Same-API IPC where Kaimera is cross-API dma-buf. |
| **semi-PD** | 2504.19867 | MPS per-context SM split; unified memory manager, no KV migration | "disaggregated computation, unified storage" — same slogan, CUDA-only |
| **Drift / MuxWise** (one record) | 2504.14489 | CUDA Green Context SM flow, common KV pool | single ecosystem |
| **Nexus** | 2507.06608 | Green Context streams + analytical partition model | central prior art (morning file) |
| **DuetServe** | 2511.04791 | aggregated by default; SM split on predicted TBT miss; **decode captured as a CUDA Graph** | intra-GPU split + low-dispatch decode path in one system |
| **RAPID-Serve** | 2601.11822 | AMD CU masks; weights/KV via **ROCm IPC**; HIP Graphs | the AMD twin of Bullet |
| POD-Attention | 2410.18038 | one fused attention kernel, P and D thread-blocks on the same SM | kernel-level alternative to two stacks |
| NanoFlow | 2408.12757 | nano-batch op overlap | overlap, not disaggregation |
| MuxServe | 2404.02015 | multi-LLM spatial-temporal multiplex | adjacent |

Pattern: every single-GPU system keeps ONE allocation and shares it through
the SAME runtime (streams, MPS, CUDA/ROCm IPC). *"Your dma-buf design is the
heterogeneous-API analogue of these CUDA/HIP IPC approaches."*

### F2. Decode as a dispatch-latency problem — the "41W wall" has a literature
The literature does NOT support "decode is dispatch-bound, not bandwidth-bound"
as a blanket claim; large-model decode stays HBM-bound. The defensible claim,
in the source's words: *"At batch 1, for small or highly optimized kernels,
dispatch and synchronization become a first-order or even dominant residual
cost; the crossover depends heavily on GPU speed, model size and backend."*
That is exactly the shape of our measurements (v1 loss shrinks as the model
grows).
| Paper | id | the number |
|---|---|---|
| **Characterizing WebGPU Dispatch Overhead for LLM Inference** (2026) | 2604.02344 | true API overhead **24–36 µs per dispatch on Vulkan** (NVIDIA/AMD/Apple/Intel), ~95 µs framework total; cutting Vulkan dispatches 876→564 gave **+53% throughput**. The strongest cross-vendor Vulkan evidence. |
| **The Physical AI Inference Gap in Batch-1 Decode** (2026) | 2605.30571 | CUDA Graphs: 1.259× on H100 but 1.028× on L4 — launch-bound behaviour depends on how fast the GPU is |
| **Ada-MK** (2026) | 2605.11581 | launch overhead = **14.6% of end-to-end** on Ada/L20; thousands of launches per token |
| **Pushing the Envelope of LLM Inference on AI-PC and Intel GPU** (2026) | 2508.06753 | **Arc B580**: kernels ~3× faster but end-to-end only 1.1× because "CPU scheduling/sync exposed" — Intel's own paper hitting the dispatch wall on Battlemage |
| MPK / Mirage Persistent Kernel (OSDI'26) | 2512.22219 | megakernel, GPU-resident scheduler, up to 1.7× |
| Fleet (2026) | 2604.15379 | persistent kernel 1.34× over vLLM at batch 1 from launch removal |
| Hybrid JIT–CUDA Graph (2026) | 2604.23467 | graph replay + JIT for dynamic shapes |
| AutoMegaKernel (2026) | 2606.09682 | whole forward pass as one cooperative launch |
| FlashDecoding++ (MLSys'24) | 2311.01282 | batch-1 launch overhead regime |

**Not found:** any LLM paper measuring Level Zero immediate command lists, or
Vulkan command-buffer replay as the decode analogue of CUDA Graphs. Both exist
only as vendor/spec guidance. That is open measurement territory — and the
Level-Zero-immediate-list / graph-replay rung on the AdonisLLM ladder would be
the first published number.

### F3. Heterogeneous-runtime inference on one device
| Paper | id | what | gap vs Kaimera |
|---|---|---|---|
| **HeteroLLM** (2025) | 2501.14794 | Snapdragon: OpenCL on Adreno + QNN on Hexagon; QNN shared memory mapped into OpenCL via `CL_MEM_USE_HOST_PTR`, stable mappings to the same physical memory | *"closest zero-copy heterogeneous-runtime paper"* — but GPU+NPU on a UMA SoC, and KV sharing across the mappings is not documented |
| ELLIE (ASAP'25) | no arXiv | dynamic phase-to-device mapping on edge SoCs, 1.8× energy | no zero-copy implementation found |
| FusionML: Prefill, Not Decode (2026) | 2607.22785 | Apple: CPU+GPU split of prefill ops, decode GPU-only | unified memory, one vendor |
| llm.npu (2024) | 2407.05858 | NPU prefill chunks, CPU/GPU outliers | prefill offload only |
| PowerInfer-2 (2024) | 2406.06282 | NPU prefill, CPU–NPU decode | different processors, not two APIs on one GPU |
| NITRO (2024) | 2412.11053 | OpenVINO CPU/iGPU/NPU on Core Ultra | backend selection, no sharing |
| Dovetail (2024/25) | 2412.18934 | CPU draft + GPU verify | speculative, not phase split |

### F4. KV-transfer cost — what the field pays, and what v2 skipped
Scale point from the source: Llama-3-8B, 2K context ≈ **512 MB of KV per
request** in a disaggregated setting. The whole cluster of papers below exists
to move or shrink that: MemServe 2406.17565, Mooncake 2407.00079, KVDirect
2501.14743 (GPU-RDMA, −55% latency), FlowKV 2504.03775 (0.944 s → 0.053 s),
LMCache 2510.09665 (CUDA IPC / POSIX SHM between engines), TransferEngine
2510.27656, TraCT 2512.18194 (CXL shared KV), NIKA (CLOSER'26), Tutti
2605.03375, CacheTune 2605.24022, SpectrumKV 2606.08635, SmartGen 2607.28150,
TopKV 2607.28633, Revisiting Disaggregation for Energy 2601.08833. Our v2
slot file is **13,916 bytes of metadata** for an 8B/820-token handoff because
the KV never moves. Every paper in this list is a measurement of the cost we
designed out.

### F5. Intel Arc in the literature — thin, and that is an opening
- **2508.06753** (2026, Arc B580/Battlemage, XeTLA SYCL INT2 kernels in vLLM)
  — *"the only strong academic Battlemage result found."* No Vulkan or
  OpenVINO comparison.
- 2401.05391 (Intel, fused decoder ops, IPEX) — does not name the GPU, no
  backend comparison.
- 2405.01814 lists an A770 in a cost table but runs on A100s.
- Community Arc Pro B70 llama.cpp: tg128 Vulkan **102** vs SYCL **229** t/s on
  Qwen2.5-1.5B — the opposite ordering to our A770 (Vulkan wins decode here).
  Backend choice is empirical per silicon, which is the router's whole premise.
- **NOT FOUND:** any peer-reviewed SYCL-vs-Vulkan-vs-OpenVINO comparison on one
  Arc card with identical model/quant/workload; any thesis with controlled
  Arc/Xe-HPG LLM backend comparisons. Our `llama-bench` pp512/tg128 tables on
  the A770 are, as far as this pass can see, unpublished territory.

## What this second pass changes
1. **Nearest neighbour is now Bullet (2504.19516), not Nexus.** Bullet is two
   engines sharing one weight/KV allocation through CUDA IPC. The distinction
   to write down: same-API IPC (CUDA↔CUDA) vs cross-API external memory
   (Level Zero↔Vulkan). Semi-PD and RAPID-Serve are the same shape.
2. **The dispatch-wall thesis has citations now** (2604.02344, 2605.30571,
   2605.11581, 2508.06753). Use the qualified form, not the blanket one.
3. **Two measurement gaps nobody has filled:** Level Zero immediate lists /
   Vulkan command replay for decode; and a controlled SYCL/Vulkan/OpenVINO
   comparison on Arc. Both are things this repo already has the harness for.
4. The register entry for Kaimera should cite the negative-findings list (E)
   and the F1 table as the two exhibits. Counsel decides what they mean.
