# AdonisLLM — Multi-Engine LLM Serving on Intel Arc: Findings Report

**Prepared:** 2026-08-31 · **Author:** Adonis Carcamo (AdonisLLM project)
**Hardware:** Intel Arc A770 16GB (Alchemist/DG2, `xe` driver), i9-12900K, 94GB RAM, Ubuntu-24.04-family Linux
**Software:** llama.cpp (single source tree, two backend builds: SYCL/oneAPI 2026.1 + Vulkan/Mesa ANV 26.1), AdonisLLM orchestration server
**Raw data:** `logs/census_results.txt`, `logs/matrix_results.txt` · harnesses in `scripts/`

*Every number in this report was measured on the hardware above unless
explicitly marked "projected" (one figure, §6, derived from measured phase
splits). Where a test could not run, that is stated.*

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
- **The two backends are phase specialists, quantified:** SYCL/XMX prefill is
  **4.9–6.0× faster** than Vulkan (pp512: 2489 vs 512 t/s at 4B; 1662 vs 276
  at 8B) while Vulkan decode is 1.2–1.4× faster (§6).
- **Kaimera Engine — cross-backend KV-cache handoff on one GPU** (prefill on
  SYCL, byte-compatible slot transfer, decode on Vulkan) — no closer prior
  art found, independently re-verified by a second search pass (2026-08-31). Measured at 8B/820-token prompts:
  **3.12s vs 3.32s SYCL-only (−6%)** on identical token-normalized output,
  ≈40% faster than pure Vulkan (projected from the phase splits above) (§6).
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
| **Dedicated embedder (BERT-family encoder)** | 1 | 0.7GB F16 | embeddings-only; validated separately (§3, end) |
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
architecture classes in the set, and it dominates prompt-processing —
**4.9–6.0× faster prefill** (pp512: 2489 vs 512 t/s at 4B; 1662 vs 276 at 8B; §6).

**The complementarity is the finding:** Vulkan = speed lane for common dense
models; SYCL = capability lane for emerging architectures + prefill. A
single-backend server forfeits one or the other.

**Dedicated embedders (validated separately — encoders cannot decode, so they
are excluded from the census above by design).** The BERT-family embedder is
detected from its typed GGUF architecture field and launched embedder-aware:
no chat templating, the model's own declared pooling honored (forcing a
causal-LM pooling default onto an encoder silently degrades vectors — a
fail-open class we closed), and chat requests refused with an honest 400.
Measured through `/v1/embeddings` (1024-dim output):

| Engine | Single (1 text/req) | Batch-32 |
|---|---|---|
| Vulkan | **23.8 req/s** | 19 texts/s (batching *hurt*) |
| SYCL | 21.0 req/s | **31 texts/s (+48%)** |

**The founding model runs (homecoming, 2026-08-31).** The 27B
hybrid-linear-attention model (Gated-DeltaNet class, IQ3_M importance-matrix
quant, 14.1GB, 262k declared context) — the checkpoint this project was
started to serve — loads and generates on BOTH backends on the 16GB card:
SYCL **7.0 t/s** decode / 17.0s long-prompt e2e vs Vulkan 5.9 t/s / 18.7s.
Two findings: (1) no capability edge — the newest attention class runs on
both lanes; (2) **the first dual-runner where SYCL wins decode** — the
differentiator is the IQ (importance-matrix) quant format, whose dequant
favors XMX → new placement rule: I-quants → SYCL (implemented, citable to
this run). Kaimera at 27B is not attemptable in v0 (two full weight copies);
this is the concrete case for v2 shared-weights/zero-copy.

**MTP speculative decode: measured, not beneficial on Alchemist (at this
size).** The founding model's MTP variant (embedded draft heads,
`--spec-type draft-mtp`, draft 2) vs plain decode, same model, temperature-0,
SYCL: **6.87 vs 7.18 t/s — MTP is 4% slower.** On a dispatch-bound GPU the
draft-verification overhead exceeds the speculation savings at 27B/IQ3_M —
consistent with pre-project research predicting neutral-to-negative MTP on
Arc. Recommendation: serve the non-MTP quant on Alchemist; revisit on
Battlemage and after Kaimera v2 (fewer dispatches changes the equation).

**Kaimera v2 (zero-copy cross-API KV) VERIFIED IN-APP, 2026-09-01.** The
full llama.cpp integration now runs: exportable KV arena in ggml-sycl,
dma-buf import + device copy in ggml-vulkan, persistent channel owned by an
exporter server thread. Five consecutive 8B requests at ~820-token prompts,
temperature-0: **5/5 succeeded with byte-identical output**, warm end-to-end
**2.68-2.76 s vs 3.12 s for v0 and 3.32 s SYCL-only**, restore errors **0**,
**f_sim_best = 1.000**, and the decode child performed prompt-eval on **1
token**. The handoff file shrank from **63,701,084 B to 13,916 B (metadata
only, 4,578x)** — the KV tensor bytes crossed the backend boundary as VRAM,
never through the host. This is the deep rung of the I-1 ladder, reduced to
practice in the product.

**Model-correctness layer (2026-09-01).** Serving a model right is more than
kernels: reasoning models emit `<think>` traces and families disagree on tool
dialects. AdonisLLM now passes `--reasoning-format` so thought traces land in
`message.reasoning_content` instead of masquerading as the answer (verified on
an R1-distill: content empty, reasoning populated), exposes
`--chat-template`/`-kwargs` overrides per load, and serves
`GET /admin/models/template` reporting the live chat template, the family's
tool dialect (e.g. Qwen = Hermes-XML) and reasoning tags. Uncertified families
have tools withheld rather than mis-dialected (fail-closed).

**Adopted from the sibling estate, upgraded.** Two components were carried
over from an earlier private project (the operator's other engine) rather than reinvented: the
family reasoning-control convention and the live streaming tool/prose scanner.
One is a strict improvement on the source: that project's own docs note it *could not*
flip Qwen's `enable_thinking` template switch (llama-cpp-python exposes no
passthrough) and fell back to a model-trained `/no_think` prompt suffix kept
opt-in for honesty. AdonisLLM drives raw `llama-server`, which accepts
`--chat-template-kwargs`, so the real template switch is available:
`reasoning: on|off|auto` per load emits `{"enable_thinking": ...}` for
families whose templates declare the key, and leaves the template's own
default alone on `auto`.

**Chat-template library (70).** A GGUF with a missing or wrong embedded chat
template produces a subtly mis-prompted model that looks like a quality
problem. AdonisLLM ships 69 canonical per-family templates (vendored from
llama.cpp `models/templates/`, MIT) plus a multimodal reference, queryable at
`GET /admin/chat_templates?q=` with each entry reporting whether it validates
input, declares tools, and carries a thinking switch (61 declare tools, 37
carry a thinking switch, 22 validate). Any of them applies per load via
`chat_template_file` — a one-field fix for a class of failure that otherwise
looks like the model being bad.

**Automatic template selection.** The library is only useful if the server
knows when to reach for it. The registry now reads `tokenizer.chat_template`
from each GGUF and records whether a usable one is present — **4 of 22 chat
models on the test box carry none**. When such a model loads, a matcher scores
the library against the model's own typed metadata (architecture, then
name-token overlap; digits split from letters so a family match does not
require a version match, and no regex per house law) and applies the best
template automatically, reporting `template_reason` with the score and the
tokens it matched on. Example, measured: a template-less llama-arch model
loaded with *"auto-selected 'meta-llama-Llama-3.3-70B-Instruct' (score 0.6):
GGUF carries no embedded chat template; matched on ['3','b','llama']"*.
Explicit `chat_template_file` always wins; the match is a floor, not a
capture. Known limitation: a base (non-instruct) model receives an instruct
template — better than none, and visible in the reason so it can be overridden.

**Template selection is vocabulary-validated, not name-guessed.** A research
pass (2026-09-01) established that name matching is the weakest available
signal and that llama.cpp's `llm_chat_detect_template` classifies templates
that already exist rather than identifying a nameless model's format. The
resolver was rebuilt on that finding: candidate templates are parsed for the
control tokens they emit, and any candidate emitting a token **absent from the
model's actual GGUF vocabulary is rejected as impossible** — on a Qwen-family
model, 33 of 70 library templates are eliminated this way before ranking.
Survivors rank by control-token agreement (with a bonus for emitting the
model's real EOS), name overlap serving only as a weak tiebreaker. A tie
between differing candidates returns **ambiguous rather than a silent pick**,
and when no vocabulary evidence exists the reason string says so explicitly.
Precedence: embedded template → explicit override → vocabulary-validated
match → honest refusal.

**A health probe that trusts a port, not a process, reports loads that never
happened.** Found 2026-09-01 while testing `/v1/completions`. Killing the
AdonisLLM server left its llama-server child orphaned (reparented to init) and
still listening. On restart, the new child could not bind — the log says
plainly `couldn't bind HTTP server socket, port: 11511` / `exiting due to HTTP
server error` — but `_wait_healthy()` then GET `/health` on that port and the
ORPHAN answered 200. The load returned success, `/admin/engines` showed a
model, and the very first request was served by a process the server did not
own; every request after it 409'd. The proc-liveness check that existed lost a
race: on the first poll the child had not yet been reaped, so `returncode` was
still `None` when the foreign 200 arrived.

Two root fixes, no patching. `port_owner(port)` resolves the listening PID by
reading `/proc/net/tcp` for the LISTEN row's socket inode and scanning
`/proc/<pid>/fd` for it — no subprocess, no output parsing, no patterns. Load
now refuses outright to start on a port held by anyone else and names the PID
in the error; and `/health` is only accepted while our own child is still
alive. A shutdown hook terminates children so orphans stop being produced at
all. Verified: the refusal fires and is carried verbatim into
`fallback_errors` (the router degraded to SYCL and said why), and zero
children survive a server shutdown.

The general lesson, which applies to any supervisor of a networked child: **a
port answering is not evidence your process is running.** Liveness must be
tied to process identity, or a stale listener will impersonate a healthy load.

**A capability table authored as intent will be read as fact.** The
`EngineCapabilities` flags were written at project start to what llama.cpp can
do, before the paths were wired — so the server advertised `completion`,
`tokenize` and `lora` without delivering them. Fixed by delivering the first
two and retracting the third. The table and the code are both static: keeping
them honest is an authorship discipline, not a runtime concern.

**Reranker lane validated.** A BERT-family reranker served llama-server's
native `/v1/rerank`: 3 documents scored, correct top document, sane scores —
the retrieval trio (embed → rerank → generate) is now proven end-to-end at
the child level; first-class engine lane is queued.

Routing law #6 (§4.3) extends to embeddings: Vulkan for interactive
single-text calls, SYCL for bulk vectorization. **Kaimera applies this
automatically**: embeddings are prefill-class work (no decode phase, so the
KV handoff is moot), and its phase-specialist rule routes batches to the
SYCL child and single texts to the Vulkan child — measured through Kaimera:
both lanes hit their engine-native throughput.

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
6. Under concurrent requests to ONE model the ranking flips: SYCL with 4
   parallel slots reached **84.7 tok/s aggregate (3.2× its single-stream)**
   and beat Vulkan (≈62 t/s plateau) — SYCL is the throughput lane, Vulkan
   the latency lane (§7).
7. **I-quants → SYCL**: the 27B IQ3_M was the first dual-runner where SYCL
   won decode (7.0 vs 5.9 t/s) *and* long-prompt e2e — importance-matrix
   dequant favors XMX (§3, homecoming).

All seven laws are implemented in the router (`engines/placement.py`); every
auto-placement returns a `routing_reason` citing the measurement behind it.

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
- Disaggregation payoff modeling — arXiv:2608.03741 (Forys et al.,
  provenance verified in-session via the arXiv API)
- **v2 primitive proven (2026-08-31):** a standalone bridge program
  allocated Level-Zero device memory with dma-buf export, imported the same
  VRAM into Vulkan (`VK_EXT_external_memory_dma_buf`), and byte-verified 64MB
  written by L0 and read by Vulkan — import cost **0.031 ms, zero copies**,
  vs 53.3 ms for the v0 file handoff (**1746×**). Cross-API zero-copy sharing
  works on Alchemist with the standard Linux driver stack; the remaining v2
  work is llama.cpp KV-allocator integration.
- *Watch item:* llama.cpp #21266 proposes inter-instance prefill/decode
  disaggregation (separate/RPC devices — different shape, same neighborhood).
  The field is converging on this space, which raises the priority of our
  v2 zero-copy ladder — the claim that survives others' arrival.
- Gated DeltaNet (the hybrid-attention class in our census) — arXiv:2412.06464

**Our contribution:** the two backends of one Arc GPU *are* the two specialized
processors. We demonstrated a working **cross-API KV-cache handoff on one
consumer GPU**: SYCL child prefills (XMX), saves its KV slot; Vulkan child
restores byte-compatibly (same llama.cpp build tree) and decodes. The decode
child's log confirms `f_sim_best = 1.000` — 100% of the prompt reused from the
restored cache, zero prompt re-processing.

**The phase-split measurement (llama-bench pp512/tg128, both backends):**

| Model | Prefill (pp512) SYCL | Prefill Vulkan | Decode (tg128) SYCL | Decode Vulkan |
|---|---|---|---|---|
| 4B Q8 | **2489 t/s** | 512 t/s | 28.6 t/s | **41.4 t/s** |
| 8B Q4 | **1662 t/s** | 276 t/s | 30.6 t/s | **35.9 t/s** |

**SYCL/XMX prefill is 4.9-6.0× faster than Vulkan; Vulkan decode is 1.2-1.4×
faster than SYCL.** This is the quantified case for cross-backend
disaggregation: each backend is decisively better at one phase.

**Three-way comparison — same 8B model, ~820-token prompt, 80-token output
(temperature=0, end-to-end through the server, warm):**

| Engine | Time | Vs Kaimera | Basis |
|---|---|---|---|
| **Kaimera** (SYCL prefill → KV handoff → Vulkan decode) | **3.12s** | — | measured, 3 runs, identical output |
| SYCL only | 3.32s | +6% slower | measured, 3 runs, identical output |
| Vulkan only | ≈5.2s | ≈40% slower | **projected**: 819 tok ÷ 276 t/s prefill + 80 ÷ 35.9 t/s decode; direct measurement impossible — its greedy run deterministically stops at 13 tokens (D6) |

Kaimera beats both of its own parents at this prompt length: it borrows SYCL's
5× prefill and Vulkan's faster decode, paying only the slot-transfer cost. At
4B/600 tokens the handoff was break-even (2.01s vs 2.11s Vulkan, measured),
matching the payoff model: the win grows with prompt length and model size. The v2 design (dma-buf
zero-copy KV between Level-Zero and Vulkan) removes the remaining transfer
cost; it is designed, not yet built.

**D6 — Cross-backend numerical divergence changes greedy output.** Under
temperature=0/top_k=1, the same model produced an 80-token completion on SYCL
and Kaimera but deterministically stopped at 13 tokens on Vulkan (reproduced
3/3). Backend kernel numerics differ enough to flip token choices — meaning
backend selection affects *output*, not just speed, for deterministic
workloads. Practical implication: reproducibility-sensitive deployments must
pin the backend; routers should treat backend as part of the generation
contract. The effect extends to KV-cache quantization: q8_0 KV flipped the greedy output vs f16 on the same backend (§7) — cache precision is part of that contract too. *Attribution note (verification pass 2026-08-31): the general nondeterminism doctrine was published Sept 2025 (Thinking Machines, "Defeating Nondeterminism in LLM Inference"); our contribution is the first controlled cross-backend and cache-precision measurements of the effect — no published demonstration of either flip was found.*

## 7. Reliability: the hardening campaign

Two waves of adversarial self-testing against the running server (raw logs
committed: `logs/harden_results.txt`, `logs/harden2_results.txt`).

**Bugs found and fixed (each verified live after the fix):**
- A killed engine child was still reported as a loaded model with no error —
  a green light on a dead process. Fixed: liveness is now part of loaded-state.
- `/v1/embeddings` was dead end-to-end behind three stacked causes: the child
  lacked `--embeddings`; llama-server's batch ≤ ubatch embeddings constraint;
  and generative models' `pooling=none` being rejected by the OAI endpoint.
  Fixed (`--pooling last` default, per-load override); returns correct
  hidden-size vectors (dim 2560 at 4B).
- One wave-1 harness result (cycling) was self-audited as invalid and redone
  with per-cycle timing plus generation-proof.

**Certifications (all pass):**
- Lifecycle: 8 timed load/unload cycles (2.57–3.13s real loads), each cycle
  generation-verified, zero orphan processes after.
- Crash recovery: child killed mid-generation → in-flight request fails
  honestly, reload + generate clean.
- Constrained decoding: GBNF grammar and JSON-schema outputs conform exactly,
  on both backends.
- Soak: 15 minutes, **384 consecutive generations, zero failures**, throughput
  flat (37.4–38.3 t/s) — no thermal or leak drift.

**Measurement-driven defaults now shipped:** `-b/-ub 1024` (SYCL ~10% prefill
gain, satisfies the embeddings constraint), flash attention on (2.3× on
Vulkan; neutral on SYCL at 4B), q8_0 KV retained for memory with its +3% cost
and determinism caveat documented.

**Stated limitation:** live VRAM *usage* telemetry is not exposed by xpu-smi
on this driver stack; the VRAM guard runs on static arithmetic calibrated
against allocation-failure boundaries.

## 8. Limitations

- One card, one driver stack, one quant set per model; numbers are decode
  throughput at short context unless stated.
- oneAPI 2026.1 is newer than llama.cpp's validated 2025.3.x; D1/D2 workarounds
  are required on this stack.
- 20B Kaimera requires v2 shared weights (two full copies cannot fit 16GB).
- Kaimera-vs-pure-Vulkan at 8B is projected from phase measurements, not
  directly measured (D6 divergence prevents identical-output comparison).
- Simultaneous-load figures use one concurrent request per model (interactive
  regime), not saturated batch serving.

## 9. Reproduction

Everything is scripted: `scripts/build_llama_{sycl,vulkan}.sh`,
`scripts/matrix_bench.py`, `scripts/census_bench.py`; raw logs committed. The
AdonisLLM server (OpenAI-compatible, engine router, VRAM guard, web console)
runs the same engines interactively: `adonisllm serve` → `:11500/ui`.

---
*© 2026 Adonis Carcamo. AdonisLLM is proprietary; this report may be shared
for evaluation. Measurements are reproducible on request.*


---

## Addendum — 2026-09-01 (frontier deliveries, measured)

**Rerank lane.** Typed detection (cls.* classifier tensors — the marker
llama.cpp keys rank pooling on), `--reranking` child flag, SYCL batch-lane
placement rule. In-app: "how do I cook rice?" ranks the cooking-steps
document +1.73 with distractors at −7.4/−11.0.

**Download persistence.** Job table mirrored to run/downloads.json; boot
resumes interrupted jobs. Proven by kill -9 mid-639MB-download → restart →
auto-resume → file complete on disk. The verification itself exposed a
tmp-file rename race between the worker thread and boot restore (first
restart crashed); fixed by serializing write+rename under the table lock.

**Kaimera auto-engage.** Per-request token count vs the measured 600-token
break-even; below = direct decode, above = handoff; decision recorded
verbatim in /admin/engines. Verified both sides (11 tok direct / 1216 tok
engaged).

**Kaimera v1 pipelined overlap — honest verdict.** Per-child locks let
request N+1 prefill on SYCL while N decodes on Vulkan. First measurement
showed +77% and was DISCARDED — near-identical prompts, pure prompt-cache
warmth (the warmup-confound class). With distinct prompts: 1B pair −17%,
8B pair −1%. On one card the phases contend; the loss shrinks toward parity
as decode goes dispatch-idle. No speedup claimed at ≤8B; ≥20B remains an
open hypothesis. v1's delivered value is correctness — the prior path had
no locks and concurrent requests would have raced slot 0.

**Auto-params provenance chain.** GGUF-embedded author settings (4 models on
this box carry them, incl. the 27B Fable-Fusion: T=1.0/top_k=20/top_p=0.95,
and rnj-1-instruct whose author says T=0.2 where the arch default would say
1.0) → generation_config.json → trainer lineage from typed identity fields
(DeepSeek-R1 distill on Qwen arch → DeepSeek's 0.6/0.95) → vendor family
defaults → honest none. Fleet-swept 21/21 with zero mismatches; near-miss
cases (OmniClaw, Dolphin) confirm no false lineage positives.
