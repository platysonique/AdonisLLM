# AdonisLLM — BUILD MANIFEST (the work queue)

The manifest IS the queue. Each capability is delivered whole (built + wired +
verified in the running server), then checked off. Newest status at top.

## Legend
`[ ]` todo · `[~]` in progress · `[x]` done+verified · `[!]` blocked

---

## Phase 0 — Foundation
- [x] Project scaffold, git init, proprietary LICENSE (© Adonis Carcamo)
- [x] Architecture doc + thesis (Arc-aware multi-engine router)
- [x] pyproject (uv/hatchling), .gitignore, port map (:11500)
- [~] `hardware.py` — Arc/oneAPI/VRAM/dispatch detection
- [ ] `config.py` — settings + hot-reload
- [ ] Bootable FastAPI server shell (`adonisllm serve`) with `/health`, `/v1/models`

## Phase 1 — Model manager (download any model)
- [ ] `downloader.py` — HF Hub pull into `models/`, streaming progress, resume
- [ ] `registry.py` — scan local models, arch-detect (GGUF metadata / config.json),
      quant-vs-VRAM sizing for A770 16GB, engine recommendation
- [ ] Admin API: `POST /admin/models/download`, `GET /admin/models`, delete, load/unload
- [ ] UI: model browser + downloader (search HF, pick quant, pull with progress bar)

## Phase 2 — First engine (Qwen on Arc, end to end)
- [ ] `engines/base.py` — Engine ABC (load/unload/generate/stream/embed/tokenize)
- [ ] `engines/llamacpp_sycl.py` — drive llama-server (SYCL) as managed subprocess
- [ ] `engines/router.py` — pick engine by (arch, quant, VRAM, workload)
- [ ] `/v1/chat/completions` (+ SSE stream) wired to Qwen3.x on the A770
- [ ] Full sampling param surface passthrough (temp/top_p/top_k/min_p/penalties/
      mirostat/DRY/XTC/grammar/JSON-schema/seed/stop/spec-decode-MTP)
- [ ] VERIFY: download a Qwen GGUF → load → stream a completion on GPU, measure tok/s

## Phase 3 — Multi-engine + brain
- [ ] `engines/llamacpp_vulkan.py`, `engines/openvino_ir.py`, `engines/vllm_xpu.py`
- [ ] Router auto-selection + fallback chain; per-workload (latency|throughput)
- [ ] Brain: chat-template translator (ported/adapted from earlier-project)
- [ ] `/v1/embeddings` (+ sentence-transformers / engine-native)
- [ ] `/v1/rerank` (Cohere/Jina/vLLM convention)

## Phase 4 — Full media surface
- [ ] Vision input (image message content) → VLM routing
- [ ] `/v1/audio/transcriptions` (whisper on Arc), `/v1/audio/speech` (TTS)
- [ ] `/v1/images/generations`
- [ ] Files API + document ingestion (AnythingLLM-style RAG, optional)

## Phase 5 — The nightmare features (beyond LM Studio)
- [ ] Per-model persistent configs + hot-swap without restart
- [ ] Dispatch-amortization auto-tuner (ubatch/graph-capture sweep, pick best)
- [ ] Multi-model concurrent serving + smart VRAM eviction
- [ ] Live metrics dashboard (tok/s, VRAM, dispatch %, queue depth)
- [ ] Memory substrate (earlier-project-derived) for stateful sessions
- [ ] Speculative/MTP auto-enable when acceptance > threshold

---

## Research feeding this manifest (in flight)
- earlier-project brain reuse-map (provider abstraction, template translator, streaming, memory)
- Reference-app + OpenAI endpoint/parameter spec (LM Studio / Ollama / AnythingLLM / llama-server)
- Intel Arc optimization playbook (SYCL/Vulkan/OpenVINO/IPEX build + dispatch mitigation)
