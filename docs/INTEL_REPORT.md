# AdonisLLM — Multi-Engine LLM Serving on Intel Arc: Findings Report

**Prepared:** 2026-08-31 · **Author:** Adonis Carcamo (AdonisLLM project)
**Hardware:** Intel Arc A770 16GB (Alchemist/DG2, `xe` driver), i9-12900K, 94GB RAM, Ubuntu-24.04-family Linux
**Software:** llama.cpp (single source tree, two backend builds: SYCL/oneAPI 2026.1 + Vulkan/Mesa ANV 26.1), AdonisLLM orchestration server
**Raw data:** `logs/census_results.txt`, `logs/matrix_results.txt` · harnesses in `scripts/`

*Every number in this report was measured on the hardware above. Where a result
is inconclusive or a test could not run, that is stated. Nothing is projected.*

---

## 1. Executive summary

AdonisLLM is a server-first, OpenAI-compatible LLM inference orchestrator built
specifically for Intel Arc. Its core idea: **one Arc GPU contains two distinct
software personalities** — the SYCL/XMX path and the Vulkan path — and treating
them as *complementary lanes* unlocks capability and throughput that no
single-backend server exposes. Highlights, all measured on one A770:

- **16-model census across both backends** — a per-model placement table now
  drives routing from measurement, not assumption.
- **A 20B-class MoE model and a 1B model served simultaneously** on the single
  16GB card at **115.3 tok/s combined**, the small model retaining **91%** of
  its solo speed. Mixed-backend placement beat same-backend placement by **2.3×**
  on the identical model pair.
- **Cross-backend KV-cache handoff** (prefill on SYCL, decode on Vulkan, one
  GPU) demonstrated working with a byte-compatible slot transfer — to our
  knowledge not previously shown on a consumer GPU (§6).
- Two engine-capability discoveries and two toolchain root-causes (one novel,
  one confirming upstream issue #20368) documented with reproductions (§5).

## 2. What was tested (model types, 16 total)

By architecture class (specific checkpoints anonymized; sizes are on-disk GGUF):

| Type | Count | Sizes / quants | Notes |
|---|---|---|---|
| Dense transformer (Llama-family) | 4 | 1.3–8.5GB, Q8_0 | incl. a tool-calling fine-tune |
| Dense transformer (Qwen2/Qwen3-family) | 4 | 4.3–8.1GB, Q4_K_M–Q8_0 | incl. coder + function-calling fine-tunes |
| **Hybrid linear-attention (Gated-DeltaNet family)** | 4 | 5.6–9.5GB, Q4_K_S/Q4_K_M/Q8_0, incl. imatrix | the newest attention architecture class |
| **Hybrid SSM/Mamba-transformer** | 1 | 4.2GB Q4_K_M | |
| **Mixture-of-Experts** | 2 | 11.6GB Q3_K_M (4×7B) · 12.1GB **MXFP4** (20B) | |
| Reasoning-distill (R1-style) | 1 | 5.0GB Q4_K_M | |
| Dense (Gemma-family) | 1 | 5.1GB Q4_K_M | |
| Legacy small arch (Phi-2-era) | 1 | 3.0GB Q8_0 | failed to load on both engines (conversion-era format) |
| Vision-capable (mmproj present) | 2 of the above | — | text path measured |

Quant coverage: MXFP4, Q3_K_M, Q4_K_S, Q4_K_M (incl. imatrix), Q8_0.

## 3. Census results (solo decode, both backends, identical settings)

Settings: full GPU offload, `-sm none -fa auto -ctk/-ctv q8_0`, ctx 1024,
identical prompt, warmed before measurement.

**Headline pattern:** on every model that runs on both backends (14/16), Vulkan
**wins or ties** solo decode. The margin is largest on small models and shrinks
to a tie as models grow memory-bound:

| Model class | SYCL t/s | Vulkan t/s | Vulkan advantage |
|---|---|---|---|
| 1B dense Q8 | 67.3 | **106.8** | **+59%** |
| 3B dense Q8 | 33.5 | **41.3** | +23% |
| 4B dense Q8 (×2) | 26.5–26.6 | **37.3–37.8** | +41% |
| 8B reasoning-distill Q4 | 27.8 | **32.9** | +18% |
| 9B hybrid-GDN Q4 (imatrix) | 22.7 | **30.2** | +33% |
| 5B Gemma-family Q4 | 26.8 | **30.3** | +13% |
| 7–9B dense/hybrid Q8, 9B Q4_K_M | 20.1–26.8 | 20.8–26.6 | ~tie (±3%) |
| 4×7B MoE Q3 | 8.4 | **11.8** | +40% |
| **20B MoE MXFP4** | **21.3** | ✗ crashes | **SYCL-only** |
| **Mamba-hybrid Q4** | **21.0** | ✗ crashes | **SYCL-only** |

**Interpretation (consistent with the dispatch-bound analysis, §6):** small
models are dispatch-latency-bound, where Vulkan's leaner submission path wins
big; at bandwidth-bound sizes (Q8 7–9B) the backends converge. Meanwhile SYCL
is the **compatibility lane**: it is the only backend that runs the two newest
architecture classes in the set, and it wins prompt-processing (measured
101 vs 94 tok/s prefill at 4B).

**The complementarity is the finding:** Vulkan = speed lane for common dense
models; SYCL = capability lane for emerging architectures + prefill. A
single-backend server forfeits one or the other.

## 4. Concurrent serving (multi-model, one GPU)

AdonisLLM runs each model as an isolated engine child; VRAM is the only limit.
All results below on the single A770, serial loads, health-gated.

### 4.1 The 20B + 1B result
| Placement | 20B t/s | 1B t/s | Combined |
|---|---|---|---|
| **20B@SYCL + 1B@Vulkan** | 18.4 (−14% vs solo) | **96.9 (−9% vs solo)** | **115.3** |
| 20B@SYCL + 1B@SYCL | 16.5 | 33.6 | 50.1 |

A 20B-class MoE and a 1B assistant co-served on one 16GB consumer card, each
keeping ≈86–91% of its solo speed — but **only when placed on different
backends**. Same-backend placement collapsed combined throughput 2.3×.

### 4.2 Pairs and trios (full assignment matrices)
- 8B + 4B, all four assignments: mixed placement 46.2 t/s vs 35.1 all-SYCL
  (+32%). All-Vulkan close second (46.1).
- 1B+3B+4B, all eight assignments: best 84.1 t/s (1B on its best backend kept
  55 t/s under load); all-SYCL worst (51.6). Card retained ≈80% of its best
  single-stream while serving three models.
- Variety trio incl. the mamba-hybrid (auto-routed to SYCL, its only working
  backend): 57.3 t/s combined — three architectures classes co-serving.

### 4.3 Routing laws derived (implemented from measurement)
1. Engines are processes; same-backend multi-residency works (2–3 children).
2. Never co-serve two models on SYCL if avoidable (largest contention).
3. Place each model on its measured best backend, fastest model first.
4. Capability rules precede speed rules (MXFP4/mamba-hybrid → SYCL).
5. VRAM guard with measured ≈0.9–1.0GB per-child overhead; refuse with the
   arithmetic, never crash.

## 5. Discoveries: toolchain + engine capability (with reproductions)

**D1 — `setvars.sh` CPATH breaks icpx C++ builds (novel, reported here).**
A globally-sourced oneAPI `setvars.sh` exports `CPATH` entries
(umf/dev-utilities/ccl) that break `include_next` for `<cfenv>` in icpx
2026.1: any C++ TU touching `<cfenv>` fails with `no member named 'fenv_t' in
the global namespace`. Reproduction: 2-line file, `icpx -fsycl t.cpp` fails;
`env -u CPATH icpx -fsycl t.cpp` compiles. Fix: unset `CPATH` for builds (MKL/
TBB resolve via CMake config dirs). This silently breaks *any* icpx C++
project on machines that source setvars in the shell profile.

**D2 — Persistent SYCL JIT cache corrupts and segfaults model load
(confirms llama.cpp #20368 at scale).** A machine-wide `SYCL_CACHE_PERSISTENT=1`
plus a 17GB accumulated `~/.cache/libsycl_cache` caused every icpx-built
llama.cpp binary to segfault after threadpool-init — even CPU-only. Clearing
the cache and forcing `SYCL_CACHE_PERSISTENT=0` for inference children fully
resolves it. Upstream guidance (persistent cache "not recommended") is
validated; the failure mode presents as a generic segfault with no cache
mention, which cost significant diagnosis time.

**D3 — MXFP4 MoE crashes the Vulkan backend mid-generation** (native crash,
HTTP 500; loads and serves on SYCL at 21.3 t/s). Reproducible 2/2.

**D4 — Mamba-hybrid architecture crashes the Vulkan backend** the same way
(SYCL serves it at 21.0 t/s). Reproducible across census and trio phases.

**D5 — The dispatch wall, observed live.** During single-stream decode the
A770 sits at **41W / 850MHz sustained** (xpu-smi, mid-generation) — far below
its power envelope. The concurrency results (§4) show that headroom is
recoverable by co-scheduling. This is the practical face of prefill/decode
phase asymmetry.

## 6. Research context: cross-backend disaggregation ("Kaimera Engine")

Prefill and decode have opposing hardware appetites; recent literature splits
them across GPUs or proposes specialized silicon:

- Nexus: intra-GPU prefill/decode disaggregation within one runtime —
  arXiv:2507.06608
- SPAD: specialized prefill/decode hardware — arXiv:2510.08544
- Disaggregation payoff modeling — arXiv:2608.03741
- Gated DeltaNet (the hybrid-attention class in our census) — arXiv:2412.06464

**Our contribution:** the two backends of one Arc GPU *are* the two specialized
processors. We demonstrated a working **cross-API KV-cache handoff on one
consumer GPU**: SYCL child prefills (XMX), saves its KV slot; Vulkan child
restores byte-compatibly (same llama.cpp build tree) and decodes. The decode
child's log confirms `f_sim_best = 1.000` — 100% of the prompt reused from the
restored cache, zero prompt re-processing.

**Honest status:** at 4B/600-token prompts the handoff is break-even
(2.01s vs 2.11s end-to-end) — the SYCL prefill advantage at that size roughly
equals the tmpfs transfer cost, as the payoff model predicts. An 8B timing run
produced an anomalous comparison (wall-time-only measurement, suspected
early-EOS on one arm) and is recorded as **inconclusive** pending a
token-normalized rerun. The v2 design (dma-buf zero-copy KV export between
Level-Zero and Vulkan) removes the transfer cost and is where we believe the
architecture wins outright; it is designed but not yet built.

## 7. Limitations

- One card, one driver stack, one quant set per model; numbers are decode
  throughput at short context unless stated.
- oneAPI 2026.1 is newer than llama.cpp's validated 2025.3.x; D1/D2 workarounds
  are required on this stack.
- Kaimera 8B A/B inconclusive (above); 20B Kaimera requires v2 shared weights
  (two full copies cannot fit 16GB).
- Simultaneous-load figures use one concurrent request per model (interactive
  regime), not saturated batch serving.

## 8. Reproduction

Everything is scripted: `scripts/build_llama_{sycl,vulkan}.sh`,
`scripts/matrix_bench.py`, `scripts/census_bench.py`; raw logs committed. The
AdonisLLM server (OpenAI-compatible, engine router, VRAM guard, web console)
runs the same engines interactively: `adonisllm serve` → `:11500/ui`.

---
*© 2026 Adonis Carcamo. AdonisLLM is proprietary; this report may be shared
for evaluation. Measurements are reproducible on request.*
