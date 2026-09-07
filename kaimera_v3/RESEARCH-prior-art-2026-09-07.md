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
