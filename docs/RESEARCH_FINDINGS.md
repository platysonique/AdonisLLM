# AdonisLLM — Research Findings (locked)

Distilled from three deep-research passes (2026-08-31): an earlier private project's brain reuse-map,
reference-app + OpenAI endpoint/parameter spec, and Intel Arc optimization.
This is the durable decision record so we never re-research the basics.

---

## A. The moat — the Arc dispatch wall

Token generation (batch=1 decode) on Arc A770 is **dispatch/latency-bound, not
compute-bound**. Each layer issues several tiny GEMV kernels; every kernel is a
separate Level-Zero submission with fixed host overhead. At batch=1 occupancy is
single-digit % — the A770 sits ~40-50W while "busy." **Throughput ≈ kernels/token
× submission-overhead**, not FLOPs.

**llama.cpp's SYCL graph-capture path is runtime-disabled and currently no faster
than non-graph** (unsupported nodes like MUL_MAT force fallback). That is the open
opportunity. AdonisLLM's custom-engine thesis:

1. Record the decode graph once into a **Level-Zero immediate command list**;
   replay with **one submit per token**.
2. **Fused XMX attention** (oneDNN SDPA / flash-attn) — one kernel, not many.
3. **Fused SwiGLU** (gate+up), fused norm+matmul — cut kernels/token.
4. **In-order queue** — no inter-kernel event overhead.
5. **MTP / speculative decode** — more tokens per dispatch directly attacks the wall.
6. Always offer **continuous batching** to raise occupancy for multi-user.

Track "kernels dispatched per token" as a first-class metric.

## B. Engine ranking on A770 (today)

1. **llama.cpp SYCL** — default. Best-supported, fastest-moving, only path with
   **both** Qwen3.6 Gated-DeltaNet ops **and** MTP speculative decode. Needs
   tip-of-tree master.
2. **llama.cpp Vulkan** — close 2nd; **wins on Battlemage** (coopmat on Mesa ANV
   ≥26.1). On Alchemist SYCL still leads (ANV lacks mature Xe coopmat).
3. **OpenVINO** (GenAI / OVMS / `GGML_OPENVINO`) — native IR, INT4 NNCF, continuous
   batching / paged attention for serving. ⚠️ Qwen3.5 fails in stateful mode →
   Qwen3.6 Gated-DeltaNet **not yet reliable** on OpenVINO.
4. **PyTorch XPU + IPEX / vLLM-XPU** — fine-tuning (LoRA/QLoRA) + multi-card TP serving.

Backend choice is **empirical per silicon + driver** — always benchmark both.

## C. llama.cpp SYCL build + run recipe (validated)

**Build:**
```
cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_F16=ON \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-cli
```
(Our `scripts/build_llama_sycl.sh` does this + MKL/TBB dirs.)

**Runtime env:**
```
export ZES_ENABLE_SYSMAN=1                 # REQUIRED for free-VRAM / correct offload
export ONEAPI_DEVICE_SELECTOR=level_zero:0 # pin the Arc; ";level_zero:1" for 2 GPUs
```

**Run flags (single A770):**
```
llama-server -m MODEL.gguf -ngl 99 -sm none -mg 0 -fa auto \
  -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -c 8192
```
- `-sm none` — single-GPU default (no cross-tile split). **Key Arc flag.**
- `-fa auto` — oneDNN XMX flash-attn; **required for on-GPU quantized KV**. Up to
  4.26× prefill at long ctx. (Verify output correctness — FA corruption bug class
  exists on some Intel silicon.)
- `-ub 512+` — larger micro-batch amortizes dispatch (raise for prompt-heavy).
- `-ctk/-ctv q8_0` — near-lossless KV, ½ the memory. Values: f16,bf16,q8_0,q5_1,q4_0,...

**Verified A770 SYCL:** 7B Q4_0 ≈ **55 tok/s** decode after the 2025.2 MUL_MAT opt.

## D. Qwen3.6-27B specifics

- Architecture: **48 Gated-DeltaNet + 16 full-attention layers** (of 64). Only 16
  layers carry a conventional KV cache → **KV memory is tiny → long context on 16GB
  is feasible.**
- Quant sweet-spot on 16GB A770: **IQ4_XS (~14.4GB)** or **Q3_K_M (~13.2GB, more
  ctx)**. Q4_K_M (~16.2GB) leaves no KV/context headroom fully offloaded.
- I-quants dequant slower on GPU than K-quants → trade tok/s for fit; benchmark
  IQ4_XS vs Q3_K_M.
- **MTP GGUF** variant enables speculative decode (needs tip-of-tree). Publisher:
  abandon MTP below ~50% draft acceptance.
- KV cache: keep `q8_0` (KV is small here anyway).

## E. An earlier private project's brain — what to lift (repo: <project-root>)

**Lift directly:**
- `services/ai_providers/*` — provider abstraction + `ProviderCapabilities`
  (declare-capabilities-before-invoke). → our `engines/base.py` EngineCapabilities.
- `services/ai_models/*` — **Model-Family Translator**: `detect_family()`, per-family
  codecs (`translate_tools/format_history/parse_tool_calls/extract_text`), `FamilyCaps`,
  tool dialects (`openai-json | hermes-xml | dotted-text | anthropic`). **Qwen uses
  Hermes-XML `<tool_call>{...}</tool_call>`.** → our `brain/templates.py`.
- `_LiveToolScanner` (`services/claude_code_backend.py:321`) — regex-free single-pass
  state machine splitting prose vs tool-call; fail-open. → our streaming tool split.
- `services/claude_code_backend.py` — a working stdlib OpenAI-compat server *shape*
  (we use FastAPI instead, same wire).
- `services/reference_file_loader.py` — lazy prompt-reference (5-min TTL, load-on-demand).
- **Prompt-cache separation** (`client._build_messages`): keep `system_prompt`
  **byte-identical as messages[0]**; put volatile per-turn context in a **separate
  system message after history**. Copy exactly (bug cost: 325k cache-write tokens, $0.68/turn).
- `services/learning_substrate.py` (embedder: all-MiniLM-L6-v2, 384-dim) +
  `services/memory_identity.py` (scope reconciler: writes → precise person scope,
  reads → `None` = span all scopes; without it the split-brain returns).
- `infra/config_key_meta.py` + `config_live_reload.py` — settings hotload w/ owner-confirmed status.

**Correction:** that project's memory is **Postgres/pgvector**, not sqlite_vec. For AdonisLLM
reuse the *design* (role/content/embedding/scope + cosine recall) but implement on
**sqlite-vec** (embeddable, no external DB — server-first).

**Learn-from only:** the dual_ai_coordinator, Guardian/warrant authority stack,
`tool_registry.py` — deeply app/trading-specific.

## F. Endpoint + parameter surface (from spec pass)

- **OpenAI-compatible**: `/v1/models`, `/v1/chat/completions` (byte-exact SSE +
  `[DONE]`, tool-call streaming, `response_format.json_schema` strict, vision +
  audio message parts, logprobs), `/v1/completions`, `/v1/embeddings`,
  `/v1/audio/{transcriptions,translations,speech}`, `/v1/images/generations`,
  `/v1/moderations`, `/v1/files`.
- **Native**: `/v1/rerank` (Cohere/Jina/vLLM convention) + `/v1/score`, plus
  llama.cpp-style `/tokenize`, `/detokenize`, `/props`, `/slots`, `/metrics`, `/health`.
- **Full sampler chain** (this is how we beat LM Studio/Ollama — they hide most):
  temperature, dynatemp, top_k, top_p, **min_p**, top_n_sigma, typical_p, penalties
  (repeat/presence/frequency + penalize_newline), **DRY**, **XTC**, **mirostat v1/v2**,
  logit_bias (both encodings), **GBNF grammar** + JSON-schema + regex constrained
  decode, ordered `samplers` chain. (All captured in `engines/base.py:SamplingParams`.)
- **Platform**: headless daemon + CLI, JIT load, TTL auto-unload + auto-evict,
  per-request model load, model download/registry (HF pull), Prometheus metrics.
- **RAG/media (from AnythingLLM)**: collector-style ingestion (PDF/office/web/YouTube/
  audio-Whisper), pluggable vector DBs (embedded default + Chroma/Qdrant/pgvector),
  workspaces w/ embedding namespaces, `query` vs `chat` mode with mandatory citations,
  chunk-size/overlap/top-N/similarity-threshold/rerank knobs.

## G. Box facts (this machine)

- GPU: **Arc A770 (Alchemist, DG2)**, ~15.1GB usable VRAM, `xe` driver, XMX, oneAPI +
  Level-Zero present. CPU i9-12900K, ~94GB RAM.
- Installed: `ollama`, `vllm 0.8.5 xpu`, `transformers 4.51.3`, `sentence-transformers`,
  `huggingface-hub`, `openvino-telemetry`. No raw `llama-server` yet (building).
- Existing GGUFs to test with (no download needed): Qwen3.5-9B (OmniClaw, +vision
  mmproj), Qwen2.5-Coder-7B-Q8, Llama-3.2-1B tool-calling, Dolphin-3B.
- **Ports in use** (avoid): 1234 (LM Studio), 11434 (Ollama), 8766-9024 (Rozi/SeisMEC),
  5432 (pg), 3847 (rzbrowse). **AdonisLLM → :11500.**


---

## ADDENDUM (2026-08-31): measurement superseded parts of this base
The live campaign refined this document — where they differ, MEASUREMENT wins:
- Prefill/decode splits, census, concurrency laws, hardening: see
  `INTEL_REPORT.md` (official findings, §§3-7).
- Engine defaults now: `-b/-ub 1024`, FA on (per-backend truth in §7),
  `--pooling last` for embeddings, SYCL_CACHE_PERSISTENT=0 forced.
- D6: backend + KV-quant numerics are part of the generation contract.
