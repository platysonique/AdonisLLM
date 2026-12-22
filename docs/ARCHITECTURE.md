# AdonisLLM — Architecture

> A server-first, Intel Arc-native, OpenAI-compatible inference engine.
> LM Studio's worst nightmare: multi-engine, fully parameterized, any-model,
> and actually built for Arc.

**Owner:** Adonis Carcamo · **Status:** v1 — engines live, hardened, documented · **Primary target:** Intel Arc A770 (Alchemist) → Battlemage next.

---

## 1. The thesis (why this can win)

Every desktop LLM app on Arc today (LM Studio, Ollama, Jan) is a **single-engine
wrapper** — they bundle one build of `llama.cpp` (usually Vulkan) and hide the
knobs. That leaves three things on the table, and those three things are our moat:

1. **No single engine is best on Arc.** Research census (2026) shows:
   - `llama.cpp SYCL` — fastest single-stream on A770, only stack with an
     Arc-specific Gated-DeltaNet / MTP fix (Qwen3.6 lives here today).
   - `llama.cpp Vulkan` — broadest compat, sometimes beats SYCL on token-gen.
   - `OpenVINO IR` (GenAI / OVMS) — batched-throughput king: ~316 tok/s
     aggregate on 2×A770; officially lists `Qwen3NextForCausalLM`.
   - `vLLM XPU` / `IPEX` — serving-at-scale and the fine-tuning / LoRA path.
   → **AdonisLLM runs all of them behind one API and picks the right one.**

2. **Arc is dispatch-bound, not compute-bound.** Token generation on Alchemist
   stalls on kernel-dispatch overhead / low occupancy at batch=1 (the operator's
   own measured "A770 dispatch wall ~41W"). The winning move is not a bigger
   model — it's amortizing dispatch: larger ubatch, graph capture on Level Zero,
   continuous batching, and choosing the engine whose scheduling fits the
   workload. AdonisLLM treats dispatch-amortization as a first-class tuning axis.

3. **The parameter surface is a product.** Power users want every knob
   (min_p, DRY, XTC, mirostat, GBNF grammar, JSON-schema decode, KV-cache
   quant, speculative/MTP draft, rope/yarn, device selector). We expose all of
   them — per request and per loaded model — where LM Studio exposes a slice.

## 2. The shape

```
                       ┌───────────────────────────────────────────┐
   OpenAI clients ───▶ │  HTTP API  (FastAPI, :11500)               │
   (any SDK, curl)     │  /v1/chat|completions  /v1/embeddings      │
                       │  /v1/tokenize|detokenize  /admin/*  /ui    │
                       └───────────────┬───────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────┐
                    │            THE BRAIN                 │  (ported/adapted from an earlier private project)
                    │  chat-template translator ·          │
                    │  system-prompt assembly ·            │
                    │  memory + embeddings substrate ·     │
                    │  streaming lanes                     │
                    └──────────────────┬──────────────────┘
                                       │
                    ┌──────────────────▼──────────────────┐
                    │          ENGINE ROUTER               │  arc-aware selection:
                    │  model arch + quant + VRAM +         │  (model, workload, hw) → engine
                    │  workload(latency|throughput) → pick │
                    └───┬───────┬───────────┬───────────┬──┘
                        │       │           │           │
                  ┌─────▼──┐ ┌──▼─────┐ ┌───▼──────┐ ┌──▼──────┐
                  │llama   │ │llama   │ │openvino  │ │vllm-xpu │  (pluggable Engine ABC)
                  │cpp-sycl│ │cpp-vulk│ │  ir/ovms │ │ + ipex  │
                  └────────┘ └────────┘ └──────────┘ └─────────┘
                                       │
                    ┌──────────────────▼──────────────────┐
                    │   MODEL MANAGER  (HF Hub download,   │
                    │   registry, arch-detect, quant-size, │
                    │   engine recommendation)  → models/  │
                    └─────────────────────────────────────┘
```

## 3. Modules

| Module | Path | Responsibility |
|---|---|---|
| **Config** | `adonisllm/config.py` | Settings, ports, paths, hot-reloadable. |
| **Hardware** | `adonisllm/models/hardware.py` | Detect Arc GPUs, VRAM, oneAPI/Level-Zero, dispatch profile. |
| **Model registry** | `adonisllm/models/registry.py` | Catalog of local + known models; arch detection; quant-vs-VRAM sizing; engine hint. |
| **Downloader** | `adonisllm/models/downloader.py` | Pull any repo from HuggingFace into `models/`. Streaming progress. |
| **Nicknames** | `adonisllm/models/aliases.py` | Persistent role-names → model ids; rename + hot-swap; resolves at the `_get_model` chokepoint. |
| **Engine ABC** | `adonisllm/engines/base.py` | `load / unload / generate / stream / embed / tokenize` contract. |
| **Router** | `adonisllm/engines/router.py` | Engine selection + fallback chain; surfaces idle_seconds. |
| **Placement brain** | `adonisllm/engines/placement.py` | The seven measured routing laws as pure logic; returns (engine, citable reason). |
| **Engines** | `adonisllm/engines/*.py` | LIVE: `llamacpp_sycl`, `llamacpp_vulkan`, `kaimera` (cross-backend prefill/decode). Planned: `openvino_ir`, `vllm_xpu`. |
| **Brain** | `adonisllm/brain/*.py` | Chat-template translator, system-prompt, memory, embeddings. |
| **Server** | `adonisllm/server/*.py` | FastAPI app + OpenAI-compatible routers + schemas. |
| **UI** | `adonisllm/ui/` | Simple web console: browse/download models, load, playground, all params. |

### brain/projects.py — the prompt reference network
Projects (system prompt + named refs as plain files), [[name]] expansion at
request time (str.find scanner, recursive, cycle-safe), model↔project
bindings with the none law, trash-not-delete. UI: 🕸 network map.

## 4. Design laws (non-negotiable)

- **Server-first.** Every capability is an API before it is a button. The UI is
  just a client of our own public API.
- **OpenAI-compatible by default**, with clearly-namespaced native extensions
  (`x_adonis_*` fields) so no client breaks.
- **Any model.** Arch detection + a pluggable template/engine registry. We start
  with **Qwen** (incl. Qwen3.6 Gated-DeltaNet + MTP) and generalize outward.
- **Streaming everywhere.** SSE for text; chunked for audio; event-driven, no
  blocking waits.
- **Every knob reachable.** If an engine supports a parameter, AdonisLLM exposes
  it — per-request override and per-model default.
- **Permissive deps only.** MIT / Apache-2.0 / BSD. The product itself is
  proprietary © Adonis Carcamo.
- **Arc truth.** Never trust generic "Intel GPU" claims; measure on *this* A770.

### Port ownership law (added 2026-09-01)
A child port is adopted only if WE bound it. `port_owner()` resolves the
listening PID straight from `/proc/net/tcp` + `/proc/<pid>/fd` (no subprocess,
no parsing of tool output); load refuses a squatted port by PID, `/health`
counts only while our own child is alive, and shutdown reaps every child.
Lesson class: a port answering is not evidence your process is running.

## 5. Media / model surface (target)

Text · chat · embeddings · reranking · vision (image input) · audio in
(transcription) · audio out (TTS) · image generation — each an OpenAI-shaped
endpoint, each routed to whatever engine/model can serve it. Model manifests
declare which modalities a given model supports; the router refuses or adapts.

## 6. Port map (chosen to avoid live services on this box)

| Service | Port | Note |
|---|---|---|
| AdonisLLM API + UI | **11500** | free; next to Ollama's 11434 neighborhood |
| (reserved) UI dev server | 11501 | only if UI split out |
| AVOID | 1234 | LM Studio |
| AVOID | 11434 | Ollama |
| AVOID | 8766–9024, 5000, 8000, 5432, 3847 | Rozi / SeisMEC / Postgres / rzbrowse bridge |

See `BUILD_MANIFEST.md` for the live work queue.
