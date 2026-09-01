# AdonisLLM

**A server-first, Intel Arc-native, OpenAI-compatible LLM inference engine.**
Multi-engine, fully parameterized, any-model — built for Arc from the first line.

© 2026 Adonis Carcamo. Proprietary — see [LICENSE](LICENSE).

---

## Why it exists

Every desktop LLM tool treats an Intel Arc GPU as "a GPU with one backend."
It isn't. One Arc card carries **two distinct software personalities** —
SYCL/XMX and Vulkan — with opposite strengths. AdonisLLM is the first server
built on that fact:

- **Measured, per-model engine routing.** A 16-model census on real silicon
  drives placement: Vulkan for speed (up to **+59%** decode on small models),
  SYCL for capability (the *only* backend running MXFP4-MoE and mamba-hybrid
  architectures here) and prefill.
- **Multi-model on one card.** A 20B MoE + a 1B assistant co-served on a single
  16GB A770 at **115.3 tok/s combined** — the 1B keeping 91% of its solo speed.
  Mixed-backend placement beat same-backend by **2.3×**.
- **Kaimera Engine (research lane).** Cross-backend prefill/decode
  disaggregation on ONE GPU: SYCL prefills, the KV slot transfers
  byte-compatibly, Vulkan decodes — demonstrated with 100% prompt-cache reuse
  across the API boundary. See [docs/KAIMERA_ENGINE.md](docs/KAIMERA_ENGINE.md).
- **Every knob reachable.** The full llama.cpp sampler surface (min_p, DRY,
  XTC, mirostat, dynatemp, GBNF grammar, JSON-schema decode, ordered sampler
  chains) as first-class API fields — knobs most tools hide.
- **Nicknames (roles).** Map a purpose-name ("coder", "rozi-main") to any
  model; every API accepts the nickname as the model id, aliases appear as
  first-class `/v1/models` cards, and PATCH supports live rename and
  **hot-swap** — repoint the role and the new model takes over the same engine
  mid-session. Your software calls the role; you decide who holds the job.
- **A router that cites its sources.** Placement is measurement-driven
  (capability crashes, workload lanes, co-serving, I-quant and embedder rules —
  the seven laws of INTEL_REPORT §4.3); every auto-load returns a
  `routing_reason`, and each model card shows "router says" with the reason.
- **A real app on the system.** `adonisllm-server` and `adonisllm-<engine>`
  in ps/top (never a generic process); systemd user unit included. Model list
  self-refreshes when downloads finish (↻ button for manual).
- **Honest by construction.** Explicit load/unload (nothing loads behind your
  back), cancel-mid-load, a VRAM guard that refuses with arithmetic instead of
  crashing, per-engine error memory surfaced in the UI, and every claim in the
  docs backed by a committed log.

## Quick start

```bash
uv venv .venv && source .venv/bin/activate && uv pip install -e .
scripts/build_llama_vulkan.sh && scripts/build_llama_sycl.sh
adonisllm serve                 # http://127.0.0.1:11500
```

Web console at `/ui` (HuggingFace browse-and-download, model cards, explicit
load with engine choice, playground with the full parameter panel). Any OpenAI
SDK works against `http://127.0.0.1:11500/v1`.

Full guide: [docs/INSTALL.md](docs/INSTALL.md).

## Engines

| Engine | Role | Status |
|---|---|---|
| `llamacpp_vulkan` | speed lane (dense models) | ✅ verified on A770 |
| `llamacpp_sycl` | capability + prefill lane | ✅ verified on A770 |
| `kaimera` | cross-backend prefill/decode split | ✅ v0 working (research) |
| `openvino_ir`, `vllm_xpu` | serving/training lanes | planned |

`auto` walks the preference chain with capability rules first, VRAM guard
always, and falls through runtime failures with the reason reported.

## The evidence

| Document | Contents |
|---|---|
| [docs/INTEL_REPORT.md](docs/INTEL_REPORT.md) | The findings report: 16-model census, concurrency matrices, toolchain discoveries, research references |
| [docs/INVENTION_INVENTORY.md](docs/INVENTION_INVENTORY.md) | What's OURS — independently verified by a second search pass (2026-08-31): core claims held or sharpened; IP holder Adonis Carcamo |
| [docs/MATRIX_BENCH_REPORT.md](docs/MATRIX_BENCH_REPORT.md) | Multi-model × multi-engine matrix (24 combos) |
| [docs/KAIMERA_ENGINE.md](docs/KAIMERA_ENGINE.md) | Cross-backend disaggregation design + ladder |
| [docs/RESEARCH_FINDINGS.md](docs/RESEARCH_FINDINGS.md) | The locked research base (engines, Arc tuning, reuse map) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design + the dispatch-wall thesis |
| [docs/BUILD_MANIFEST.md](docs/BUILD_MANIFEST.md) | The work queue, honest state |

Raw benchmark logs are committed under `logs/` and reproducible via
`scripts/matrix_bench.py` and `scripts/census_bench.py`.

## API surface (v0)

OpenAI-compatible: `/v1/models` (incl. nickname cards), `/v1/chat/completions`
(SSE, tools, grammar, JSON-schema, full sampler set), `/v1/embeddings`
(generative: last-token pooling; dedicated embedders auto-detected with native pooling — measured: SYCL +48% on batch, Vulkan best single-shot). Admin: hardware/engines/models,
HF search + per-file quant download, explicit load/unload/cancel, nicknames
CRUD + rename/hot-swap (`/admin/aliases`), server info. Swagger at `/docs`.

Reliability: certified by a two-wave hardening campaign — 384-generation soak
with zero failures, honest crash recovery, constrained-decode conformance on
both engines (INTEL_REPORT §7).
