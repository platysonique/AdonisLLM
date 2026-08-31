# AdonisLLM

**A server-first, Intel Arc-native, OpenAI-compatible LLM inference engine.**
LM Studio's worst nightmare: multi-engine, fully parameterized, any-model, and
actually built for Arc.

© 2026 Adonis Carcamo. Proprietary — see [LICENSE](LICENSE).

---

## Why

Every desktop LLM app on Arc is a single-engine wrapper (one `llama.cpp` build,
knobs hidden). AdonisLLM is different on three axes that are its moat:

1. **Arc-aware multi-engine router** — runs each model on the *optimal* Arc engine
   (llama.cpp SYCL for newest-arch single-stream, OpenVINO-IR for batched
   throughput, vLLM/IPEX for scale + training) behind one OpenAI API.
2. **Attacks the Arc dispatch wall** — Arc decode is dispatch/latency-bound, not
   compute-bound. We target fewest Level-Zero submissions per token
   (immediate-command-list graph replay, fused SwiGLU + XMX attention, MTP).
3. **Every knob reachable** — the full llama.cpp sampler chain (min_p, DRY, XTC,
   mirostat, GBNF grammar, JSON-schema decode, logit_bias, ordered samplers) that
   LM Studio and Ollama hide.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/RESEARCH_FINDINGS.md](docs/RESEARCH_FINDINGS.md).

## Status (v0)

Bootable OpenAI-compatible server, Arc hardware detection, model registry +
HuggingFace downloader, engine abstraction + Arc-aware router. First engine
(llama.cpp SYCL) wired; binary build in progress. Starts with **Qwen**.

## Run

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e .
adonisllm serve            # http://127.0.0.1:11500  (docs at /docs)
adonisllm hardware         # Arc detection + dispatch profile
adonisllm models           # discovered local models
adonisllm engines          # engines + availability
```

## API (v0)

| Endpoint | Purpose |
|---|---|
| `GET /v1/models` | OpenAI model list (local registry) |
| `POST /v1/chat/completions` | chat, SSE streaming, full sampler surface |
| `POST /v1/embeddings` | embeddings |
| `GET /admin/hardware` | Arc detection + dispatch profile |
| `GET /admin/engines` | engine availability + capabilities |
| `GET /admin/models` | full registry (sizes, quants, VRAM fit) |
| `POST /admin/models/search` | search HuggingFace |
| `POST /admin/models/download` | pull a repo/file into `models/` |
