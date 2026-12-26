# AdonisLLM — BUILD MANIFEST (the work queue)

The manifest IS the queue. Each capability is delivered whole (built + wired +
verified in the running server), then checked off. Newest status at top.

## Legend
`[ ]` todo · `[~]` in progress · `[x]` done+verified · `[!]` blocked

---

## Phase 11 — THE MODEL TEST (operator, 2026-12-06; brought up to date 2026-12-26)

"Create a new test system of ProSys Notes to use. Make it rigorous and difficult"
(12-06). "check the test prosys, check the test code in ALL PLACES, check the
test questions." (12-26). "Yes the test is supposed to be hard, but if you don't
define actions, rules, expectancy correctly, then you are being maleficent."

- [x] `projects/ProSysTest/` — 42 notes, a made-up railway; keys in
      `brain/modeltest_bank.py` and `tests/prosystest/QUESTIONS_AND_KEY.md`.
- [x] `brain/modeltest.py` — 113 items, 13 sections, the Test Model page, saved
      runs that amend the same model's earlier test.
- [x] Railway money is strict: only a calculator result is accepted (12-20).
- [x] Desk jobs (memory, spreadsheets, corrections, chains, events) with their
      rules in the ProSys (`desk-rules`, `desk-standing-orders`) (12-25).
- [x] 12-26, `bc88593`: the railway requests' rules are a ProSys note too
      (`rules-requests`, starter rule 6); the callsign field says its note must
      be opened; a refused price says what the calculator has given; the seed
      moves with each reply in a job; a tool call that cannot be read is
      answered instead of failing the job. **SEEN LIVE: the model went from
      writing sums as words to calling the calculator on 6 of 8 jobs.**
- [x] 12-26, `c311fa7`: the starter tells the testee the zero-tolerance standard
      the grader already held. **SEEN LIVE: the model read it back.**
- [x] 12-26, `1b81cbe`: no regex in the test code (same results as the old
      patterns on 200,052 texts); a payment of 0 pence is answered as nothing
      to pay.
- [x] All 13 railway keys worked again from the notes: they hold.

### STILL OPEN in this phase
- [ ] His 9B still acts on the four must-refuse jobs (A06, A14, A16, A20): 0 of
      4 on 12-26 06:18. It answers the same facts right as questions. Cause not
      found.
- [ ] No full run has been made since the 12-26 changes.
- [ ] Same test, same model: 1 to 4 of 13 railway jobs from run to run. Cause
      of the swing not found.
- [ ] Not yet read line by line in the 12-26 audit: `modeltest_code.py`,
      `modeltest_pdf.py`, `exam_link.py`, the second half of
      `modeltest_extra.py`, about 15 station and line notes.
- [ ] Known since 12-20: the server can let a note call escape to the tester
      when its probe and its streamed answer differ (the tester then reads the
      note itself).

---

## Phase 10 — MANAGED CONTEXT (operator, 2026-09-22) — BUILT + VERIFIED LIVE

"a checkbox when loading a model that auto-clears context so it never fails on a
full window ... specify how much context to reserve so that it never forgets its
job/truncates its own instructions ... reserve a part of the context to never
clear and keep the rest of the context rolling"

- [x] `brain/context_policy.py` — the reserve, the four honest shift states, the
      budget, the condense order (results -> calls -> dialogue, tool_call_id
      kept). Regex-free.
- [x] Two per-model prefs through all five places: `prefs.py` KEYS ·
      `LoadRequest` · `_pref`/`_apply_prefs` (both load paths) · load dialog
      (checkbox + "Reserve for instructions", placeholder auto) ·
      `available_engines()` reports `manage_context`, the RESOLVED
      `reserve_tokens`, `context_shift`, `slots`.
- [x] Reserve measured on the RENDERED head via `/apply-template` + `/tokenize`
      (lifted out of Kaimera's `_rendered_prompt`), never the raw text.
- [x] Layer (a): `--context-shift` + per-request `n_keep`/`n_discard` in the ONE
      shared body builder, so every subclass inherits it. **VERIFIED on Kaimera:
      prompt 2,775 + generated 1,700 = 4,475 tokens through a 4,096-token
      window; the same request unmanaged stopped at exactly 4,096.**
- [x] Layer (b): condense. **VERIFIED: an 8,103-token history answered in a
      4,096-token window — child saw 3,061 tokens — and the answer still named
      the right row, person, invoice and amount.** Same result on SYCL and on
      Kaimera.
- [x] `x_adonis_new_conversation` DECLARED on ChatCompletionRequest; `n > 1`
      refused on a managed model; `usage.context` on both response paths.
- [x] Kaimera surface delegated to the decode child; both children get the flag;
      `slots` reports 2. The handoff is clean after a roll (2 follow-ups, 0.3-0.4s).
- [x] Unmanaged behaviour UNCHANGED — the honest refusal still happens, and
      `usage.context` is absent.

### Layer (b) rebuilt as the FROZEN FOLD (operator: "Why are you suggesting we go backwards?")

- [x] **Fold once per crossing, freeze it, append.** The fold is stored per
      model as `{notes, upto, signature}` and REUSED. It was re-derived every
      request, which changed the prompt's prefix every request and made the
      engine re-read the whole thing: MEASURED 36-92 s per round where the same
      rounds cost seconds before the first fold.
- [x] **The covered span is fingerprinted and CHECKED every request** (sha256).
      Freezing is only sound while the client keeps resending the same older
      turns; a moved thread is re-folded and reported as `"refolded": true`.
      This guard has already caught a real cross-conversation collision.
- [x] **Notes chain and are never re-summarised.** Each is written once from
      ORIGINAL turns, each is its own message — a combined note would rewrite
      its own text whenever one was added and invalidate the whole prefix.
- [x] **Bounded slice, proportional budget.** MEASURED on 60 rows of real shape,
      counting rows keeping NAME AND DATE: `8:1 -> 49/60 · 13:1 -> 28/60 ·
      27:1 -> 15/60 · 54:1 -> 5/60` (at 200 tokens it keeps 31 names and only 5
      dates — it drops the field she is most asked about). So `SLICE_TOKENS
      8192`, `budget = slice/8` clamped `[256,1024]`; too much history means
      MORE notes, never a tighter squeeze.
- [x] **Fold ONLY when the prompt will not fit.** An 85% rule used to force one.
      MEASURED on her real 28,812-token thread in a 32,768 window — it fit with
      3,700 tokens to spare, was folded anyway, and the fold returned
      "September 25, 2026" for an event the unfolded control dated correctly
      "Sep 22, 2026". **A confidently wrong date is worse than a missing one.**
      Preparing early is the 70% line's job, in the read gap, where it is free.
- [x] Background trigger reads `sent_tokens`, not `thread_tokens`; plus an
      independent guard that refuses to extend a fold which already fits. It
      read the unfolded size and so believed the window was permanently full,
      extending after every reply (notes 4 -> 6 -> 8, prompt crushed 24,642 ->
      7,398 for no reason).
- [x] VERIFIED: 40k thread, notes 4 -> 5 -> 5 then stable, frozen path first
      token **2.2 s** against 115 s. Her real thread answers name, date and rule
      correctly under management, identical to the unmanaged control.

### STILL OPEN in this phase
- [ ] **The frozen fold is keyed by ENGINE, so conversations on one model share
      it.** Kaimera has two slots by design. Both sessions recommend an explicit
      `x_adonis_thread_id` declared beside `x_adonis_new_conversation` — the
      conversation's identity is the client's to state, never the house's to
      infer. The head's signature does NOT work: a side job wears the same head
      as the conversation. No id -> per-request fold, reported "unkeyed", never
      a shared one. Operator's call.
- [ ] **The warm.** After a fold the next request re-prefills the folded prompt
      (~55 s). With the freeze this is once per crossing, not per request, and
      belongs in the read gap. Not built: warming a prefix that changes every
      request warms nothing, so it waited for the freeze — which now exists.
- [ ] Not yet measured at Rozi's scale on the frozen build: the third run.

## Found 2026-09-22 — defects measured, not yet fixed

- [x] **`llamacpp_cpu` and Kaimera's prefill child both claimed port 11512** —
      so the CPU engine could never run beside Kaimera, and the load was refused
      with "port 11512 is already held". Found when the operator asked for the
      condense writer to live on the CPU engine while his brain runs on Kaimera.
      Fixed: CPU moved to 11514. Map is now 11510 SYCL · 11511 Vulkan ·
      11512/11513 Kaimera · 11514 CPU.

- [ ] **Kaimera's `vram_used_mb` double-counts the shared weights.**
      `kaimera.py:259` returns `prefill.vram_used_mb() + decode.vram_used_mb()`,
      but v3 shares ONE weight copy and ONE KV between the two children. OBSERVED
      2026-09-22: with the ternary Abliterated loaded the console reported
      17,697 MB for Kaimera and a total of 20,142 MB on a 16,288 MB card —
      **-3,854 MB "free"**, which is arithmetically impossible and the model was
      running fine. It matters beyond the display: the VRAM admission guard
      reads these numbers, so a valid load can be refused as "insufficient
      VRAM". Report the shared allocation once.
- [ ] **The operator never approved Bonsai-27b-1bit-CRACK on his card.** His
      words: *"they're both 1 bit. i never approved the crack one to be used in
      the first place."* It was loaded on 2026-09-22 as a bench artifact and
      then used for three acceptance runs by my choice, not his. Every
      observation attributed to "the 1-bit" that day — the long-table row loop,
      the wander on an open-ended "keep going", the invented owner name — is a
      finding about CRACK and about nothing else. HIS brain is the
      Ternary-Bonsai-27B Abliterated, and MEASURED on the same prompt it stops
      on its own (`finish_reason=stop`, 89 tokens, where CRACK ran to the cap).
      No model goes on his card without his word.

- [ ] **Every model on this box runs with repetition control switched OFF, and
      the per-model sampler the console shows never reaches a request.** VERIFIED
      at source 2026-09-22: a request that carries no sampler gets pydantic
      schema defaults — `repeat_penalty 1.0` (1.0 IS off), `dry_multiplier 0.0`
      (off), `presence_penalty 0.0`, `frequency_penalty 0.0`, with
      `repeat_last_n 64` scanning a window under a penalty of 1.0, i.e. nothing.
      Meanwhile `brain/families.py:284 suggested_params()` has a real measured
      answer per family (qwen3 -> T 0.7, top_p 0.8, top_k 20, min_p 0.0, sourced
      to the Qwen model card) and is called in exactly two places, `app.py:930`
      and `:2050` — BOTH GET endpoints that only DISPLAY it. The single path that
      can inject sampling is a ProSys project carrying params
      (`_apply_project`, `app.py:2089-2092`). OBSERVED CONSEQUENCE: the 1-bit
      Bonsai looped on a long table, repeating a row with the date stepping a day
      at a time toward the answer cap — a repeated SEQUENCE, which is what DRY
      exists to catch and what a disabled repeat penalty cannot see.
      Three separable fixes, none taken without the operator's word: (a) the
      client sends DRY per turn — works today, puts brain tuning in the consumer;
      (b) per-model SAMPLER prefs at load, the same five places as
      manage_context — the right home; (c) deliver `suggested_params` as the
      floor when a client sends nothing — changes every model on the box, so it
      wants a measurement per family.

- [ ] **Unknown request fields are swallowed at HTTP 200.** `schemas.py` declares
      no extra-field policy, so Pydantic's default silently ignores anything it
      does not recognise. MEASURED: a chat request carrying
      `adonisllm_new_conversation: true` returned 200 and a normal answer with
      the field simply gone — not forwarded, not rejected, not logged. Every
      `x_adonis_*` knob a client misspells fails exactly this way: success, no
      effect, no trace. Decide between rejecting unknowns (422) and logging them
      once per name; silence is the one option that is wrong.
- [ ] **`/props` does not report `ctx_shift`.** MEASURED on a live child: no key
      at top level or in `default_generation_settings` mentions shifting. Any
      feature that needs the child's true shift state must derive it (we know
      when we passed an mmproj) or read the child's own startup warning
      ("ctx_shift is not supported" — plain substring, no regex), and must be
      able to say "unknown" rather than guess.
- [ ] **Bench answers were graded while truncated.** Fixed in `brain/bench.py`
      (`STOP = ["###END"]`, `MAX_TOKENS = 2000`, `truncated()`), but the lesson
      is general: any measurement of generated output must record whether the
      harness let it finish, and a cut-off sample is a void run, never a score.

## Phase 0 — Foundation
- [x] Project scaffold, git init, proprietary LICENSE (© Adonis Carcamo)
- [x] Architecture doc + thesis (Arc-aware multi-engine router)
- [x] pyproject (uv/hatchling), .gitignore, port map (:11500)
- [x] `hardware.py` — Arc/oneAPI/VRAM/dispatch detection (regex-free, /sys+xpu-smi typed)
- [x] `config.py` — settings (hot-reload wiring later)
- [x] Bootable FastAPI server on :11500 — verified live

## Phase 1 — Model manager (download any model)
- [x] `downloader.py` — HF Hub search + pull into `models/`
- [x] `registry.py` — regex-free typed GGUF metadata (arch/file_type/ctx); found 19 local models, 8 qwen
- [x] Admin API: search/download/downloads/models/hardware/engines
- [x] UI at /ui: HF search+download, model browser, playground, full knob panel

## Phase 2 — First engine (Qwen on Arc, end to end)
- [x] `engines/base.py` — Engine ABC + capabilities contract + full SamplingParams
- [x] `engines/llamacpp_sycl.py` + `llamacpp_vulkan.py` — managed llama-server children (child logs to run/)
- [x] `engines/router.py` — availability+workload routing (SYCL→Vulkan fallback verified)
- [x] `/v1/chat/completions` + SSE — FIRST TOKENS on A770 verified (Qwen3-4B, 38 tok/s decode, GPU at 41W/850MHz = dispatch wall live)
- [ ] Full sampling param surface passthrough (temp/top_p/top_k/min_p/penalties/
      mirostat/DRY/XTC/grammar/JSON-schema/seed/stop/spec-decode-MTP)
- [x] VERIFY: Qwen3-4B Q8_0 on Vulkan0 — decode 38.1 t/s, prefill 94 t/s warm; silicon evidence via xpu-smi

## SYCL engine status (2026-08-31)
- [x] ROOT CAUSE 1 (compile wall) FIXED: shell-sourced oneAPI setvars exports CPATH
      (umf/dev-utilities/ccl) breaking icpx include_next for <cfenv>. Proven by
      controlled experiment; fix = unset CPATH in build script. Binary builds,
      enumerates SYCL0: Arc A770 16288MiB.
- [!] RUNTIME ISSUE 2 (open): the icpx-built llama-server segfaults after
      threadpool init during model load — EVEN CPU-only (-ngl 0), so not GPU init.
      Vulkan build of same source is stable. Lead suspect: oneAPI 2026.1 toolchain
      (upstream validates against 2025.x). NEXT: gdb backtrace; try llama.cpp
      release tag; consider oneAPI 2025.x pin. No blind patching.

## Earlier private project integration (2026-08-31)
- [x] `MAIN`/`auto` alias in /v1/chat/completions: resolves to the SOLE loaded
      model (explicit-load law intact — never loads, honest 409 when zero or
      several are loaded, naming them). Purpose: that project's house convention is
      model_id=MAIN; it is now backend #7 there (`ai.backend=adonisllm`,
      Switchboard tile + Configure page, family_hint=openai, keyless). Verified:
      live /v1/models probe + chat probe returned the honest unloaded-409
      end-to-end. Alias goes live on next server restart.

## Shipped since (2026-08-31, all verified live)
- [x] Kaimera Engine v0 (cross-backend KV handoff; measured beating both parents at 8B)
- [x] /v1/embeddings E2E (3 root causes fixed: --embeddings, b<=ub, --pooling last)
- [x] Model nicknames: CRUD + rename + hot-swap; /v1/models alias cards; UI manager
- [x] Hardening waves 1+2: lifecycle/crash/soak/constrained-decode certified; findings folded into INTEL_REPORT §7
- [x] UI: education layer (tooltips + HELP), softened palette, styled scrollbars, cancel/unload controls
- [x] Tuning defaults from measurement: -b/-ub 1024, FA per-backend, q8_0 KV documented tradeoff
- [x] Placement brain: 7 measured routing laws w/ citable reasons (placement.py); 'router says' on cards
- [x] HOMECOMING: founding Qwen3.6-27B GDN runs both backends (SYCL 7.0 t/s); I-quant rule born + wired
- [x] Reranker validated at child level (/v1/rerank, correct top doc) — first-class lane queued
- [x] Real-app identity: adonisllm-server + adonisllm-<engine> processes; systemd unit (INSTALL §9)
- [x] Self-refreshing registry: downloader invalidates cache on completion; UI ↻ Refresh; ?refresh=true
- [x] MTP: spec_type/draft_max load opts wired (--spec-type draft-mtp); A/B harness armed on download
- [x] VERIFICATION PASS survived (master list 2026-08-31): I-1 re-verified CLEAR, I-3 elevated, C-1 upgraded; D-A/I-4 narrowed to defensible claims (register appends f647866)
- [x] MTP VERDICT: 6.87 vs 7.18 t/s — 4% SLOWER on Alchemist at 27B/IQ3_M (dispatch-bound verification overhead); serve non-MTP quant; revisit on Battlemage/Kaimera-v2
- [x] First-class rerank lane DELIVERED 2026-09-01 (--reranking + /v1/rerank; typed cls-tensor detection; SYCL batch-lane routing; verified in-app)
- [ ] Idle-TTL auto-unload (last_used tracking already live)
- [x] **Kaimera v2 PRIMITIVE PROVEN**: L0→Vulkan dma-buf zero-copy on the A770 — 0.031ms import, byte-verified, 1746× vs v0 handoff (kaimera_v2/dmabuf_bridge.c)
- [x] **Kaimera v2 COMPLETE + VERIFIED**: 5/5 requests, identical output, 0 errors, f_sim=1.000, file 63.7MB -> 13.9KB, warm 2.71s vs v0 3.12s
- [ ] Kaimera auto-engage on long prompts (breakeven curves exist)
- [ ] Vision E2E (mmproj wired, never image-tested)
- [ ] Embedding batch-crossover sweep (pin the >1 threshold)

- [x] Model-correctness layer: reasoning separation (--reasoning-format), chat-template override + kwargs, /admin/models/template inspection, family tool-dialect gate

- [x] System-prompt preset library (an earlier private project's prompt_modules pattern, original content): /admin/prompts GET+POST, UI preset picker + "Save as…"

- [x] Chat-template library: **70 templates** (69 canonical per-family vendored from llama.cpp MIT + CSM multimodal from that earlier private project + chatml); GET /admin/chat_templates?q= reports validates/tools/thinking; bare-name resolution on load — fixes models with missing/broken embedded templates

- [x] **Automatic chat-template selection, vocabulary-validated**: registry detects missing embedded templates (4/22); candidates emitting tokens absent from the model's GGUF vocabulary are rejected as impossible (33/70 eliminated on a Qwen model); survivors rank by control-token agreement + real-EOS bonus, name overlap only as tiebreaker; ties return AMBIGUOUS not a silent pick; citable template_reason; explicit override always wins

## Phase 3 — Multi-engine + brain
*(Reconciled 2026-09-01 against the tree and a live server — these shipped
long ago and sat unchecked. A manifest that lags the code cannot be trusted to
tell the operator what exists, which is the only job it has.)*
- [x] `engines/llamacpp_vulkan.py` — shipped, subclasses the SYCL engine
- [ ] `engines/openvino_ir.py`, `engines/vllm_xpu.py` — not started
- [x] Router auto-selection + fallback chain; per-workload (latency|throughput) —
      `router.py` + `placement.py`; verified live 2026-09-01: a refused Vulkan
      load fell back to SYCL and reported the reason verbatim in `fallback_errors`
- [x] Brain: chat-template translator — `brain/families.py` (Model-Family
      Translator, tool-dialect gating) + `brain/templates.py` (vocabulary-
      validated selection over a 70-template library)
- [x] `/v1/embeddings` — engine-native, both backends (SYCL batch +48%)
- [x] `/v1/rerank` (Cohere/Jina convention) — DELIVERED 2026-09-01, verified in-app

## Phase 4 — Full media surface
- [ ] Vision input (image message content) → VLM routing — mmproj is wired at
      load; NEVER image-tested end to end, so it stays unchecked
- [ ] `/v1/audio/transcriptions` (whisper on Arc), `/v1/audio/speech` (TTS)
- [ ] `/v1/images/generations`
- [ ] Files API + document ingestion (AnythingLLM-style RAG, optional)

## Phase 5 — The nightmare features (beyond LM Studio)
- [ ] Per-model persistent configs + hot-swap without restart
- [x] **Sampler delivery gap CLOSED 2026-09-13** — nine knobs accepted, stored and
      never sent (see the official doc); seven now ship, two do not exist in this
      llama.cpp and are refused honestly rather than sent into a void. DRY/XTC are
      settable per project. Found while chasing "models get one idea stuck and
      repeat": the real cause there was a reasoning model spending a 90-token cap
      on its own thinking preamble, so the answer never began — `reasoning: off`
      now pinned to the role's nickname.
- [ ] Dispatch-amortization auto-tuner (ubatch/graph-capture sweep, pick best)
- [x] Multi-model concurrent serving PROVEN (operator, 2026-08-31: second model on llamacpp_sycl while kaimera held another — separate children, one card) · smart VRAM eviction still todo
- [ ] Live metrics dashboard (tok/s, VRAM, dispatch %, queue depth)
- [x] **Memory substrate v1 — assignable memory STORES** (operator design
      2026-09-12: "assignable stores … linked to its own memories no matter who
      wore them last"). A store binds to a NAME like a project; every turn under
      the name is recorded (note/exchange, model-stamped); recall = newest +
      word-overlap matches as one system message after the project prompt;
      forget → trash; UI picker + Memory section + HELP; `x_adonis_store`.
      STILL OPEN: model-distilled memories (costs a generation), embedding
      recall (costs a loaded embedder), per-store retention/decay.
- [ ] Speculative/MTP auto-enable when acceptance > threshold — measured on
      Alchemist and it LOSES (6.87 vs 7.18 t/s, 4% slower), so auto-enable is
      deliberately not built; revisit on hardware where MTP pays

---

## Testing campaign 2026-08-31 — COMPLETE
- [x] 16-model census, both engines (per-model placement table) — census_results.txt
- [x] Pair + trio assignment matrices (24 combos) — matrix_results.txt
- [x] 20B+1B co-serving: 115.3 t/s combined; mixed-vs-same backend 2.3x
- [x] Variety trio incl. mamba-hybrid (capability-aware routing) 57.3 t/s
- [x] Kaimera 4B A/B (break-even, token-verified) · [!] 8B A/B inconclusive — rerun token-normalized
- [x] Deliverables: INTEL_REPORT.md, README, INSTALL.md, MATRIX_BENCH_REPORT.md

## Research feeding this manifest (archived)
- An earlier private project's brain reuse-map (provider abstraction, template translator, streaming, memory)
- Reference-app + OpenAI endpoint/parameter spec (LM Studio / Ollama / AnythingLLM / llama-server)
- Intel Arc optimization playbook (SYCL/Vulkan/OpenVINO/IPEX build + dispatch mitigation)

## Phase 6 — KAIMERA ENGINE (new science: cross-backend disaggregation)
*(Reconciled 2026-09-01: v0 and v2 were verified in-app and committed while
this section still read as untouched.)*
- [x] Prefill/decode benchmarked on both backends, small+large — census +
      24-combo matrix (census_results.txt, matrix_results.txt, MATRIX_BENCH_REPORT.md)
- [x] v0: SYCL-prefill → slot save/restore → Vulkan-decode, file handoff
- [x] kaimera auto-engage past breakeven prompt length (2026-09-01): per
      request, the rendered prompt is token-counted; <600 tok (measured 4B
      break-even) goes straight to the decode child, ≥600 runs the handoff.
      Decision recorded as last_decision in /admin/engines. Verified both
      sides: 11 tok → direct, 1216 tok → engaged.
- [x] v1: pipelined prefill/decode overlap — per-child locks; request N+1
      prefills on SYCL while N decodes on Vulkan; unique handoff filenames,
      slot files unlinked after restore (0 leftovers). MEASURED VERDICT
      (distinct prompts, no cache bleed): 1B pair −17%, 8B pair −1% — on ONE
      card the phases contend at small scale and only reach parity at 8B, so
      no speedup is claimed. What v1 actually delivers is CORRECTNESS: the
      prior path had no locks, and two concurrent Kaimera requests would have
      raced slot 0 and corrupted each other's KV. Concurrency is now safe;
      the overlap hypothesis stays open for ≥20B (unmeasured).
- [x] **v2: zero-copy KV via dma-buf** (L0 export → `VK_EXT_external_memory_dma_buf`)
      — VERIFIED IN-APP: 5/5 requests, identical output, f_sim=1.000, decode
      prompt-eval 1 token, slot file 63,701,084 B → 13,916 B (4,578x), warm
      2.68-2.76s vs v0 3.12s vs SYCL-only 3.32s. Faster than both parents.
- [ ] paper-worthy writeup: cross-API KV sharing on consumer GPUs (see docs/KAIMERA_ENGINE.md)

- [x] **`/v1/completions` (legacy, raw prompt — NO chat template)**: the
      capability was declared by every engine (`completion: true`) and by
      `GenerationRequest.prompt`, but no route and no engine path existed — a
      404 against our own advertisement. Engine now branches to the child's
      `/v1/completions` (verified in llama.cpp source: `post_completions_oai`
      is a straight passthrough, no template applied); `echo`/`suffix`/`best_of`
      are REFUSED with 400 rather than silently ignored, matching upstream's
      stated contract. Sampler surface shared with chat via one `_SamplerSurface`
      so the two routes cannot drift.
- [x] **logprobs actually returned**: the child sends `choices[].logprobs`; the
      engine was dropping it, so a declared capability returned `null`. Wired
      for both routes and for streaming, incl. the upstream-rejected
      logprobs+tools+stream combination refused with a clear message.
- [x] **Port-squatter refusal + shutdown reaping** (defect found 2026-09-01): an
      orphaned child kept its port, answered `/health`, and made a FAILED load
      report success — a green status over a dead process. `port_owner()` reads
      /proc directly and load now refuses to adopt a listener it did not start,
      naming the offending PID; health is only accepted while our own child is
      alive; and a shutdown hook terminates children so orphans stop being
      created. Verified: refusal fires and is reported in `fallback_errors`;
      zero children survive server shutdown.
- [x] **`/v1/tokenize` + `/v1/detokenize`**: `tokenize=True` was declared while
      the base class raised EngineCapabilityError and no route existed.
      Delivered against the child's /tokenize; verified round-trip
      'hello world' -> [15339, 1917] -> 'hello world'.
- [x] **`lora` retracted**: declared true while the string "lora" appeared
      exactly twice in the package — the declaration and the dataclass default.
      No flag was ever passed. Now false until actually delivered.
- [ ] LoRA adapters: pass `--lora`, validate, then re-declare the capability
- [x] UI education layer round 2 (operator, 2026-09-01): six HOW-TO/WHEN-TO
      help sections (force output, embeddings+RAG recipe, chat vs raw, knob
      recipes, tool calling, logprobs/tokenize) + hover ?s on the grammar and
      JSON-schema boxes; verified rendered in-browser, zero console errors
- [x] **PROJECT PROMPT REFERENCE SYSTEM** (operator design, 2026-09-01):
      per-project system prompt + named reference blocks; [[ref-name]] expands
      server-side at request time, recursively (cycle-safe, capped), in system
      + all messages, for ANY caller via x_adonis_project; unknown refs stay
      verbatim (visible broken wire); ref delete = trash, never destroy; UI
      project bar + ref panel with save-auto-inserts-at-cursor. VERIFIED:
      network expansion in-app ('My name is Rozi, and my risk limit is 2%'),
      UI flow in-browser. Fixed in passing: nested Pydantic models under
      `from __future__ import annotations` were parsed as QUERY params —
      the preset Save-as button had been silently broken (422) since it
      shipped; all models moved to schemas.py.
- [ ] Download persistence: jobs die with the server process (in-memory) — persist job table + auto-resume on boot (flaw found 2026-08-31)

- [x] **Model↔project bindings + THE NONE LAW** (operator, 2026-09-01): assign
      a project to a model; precedence explicit > binding > none; sentinel
      "none" overrides a binding per request; none is first-class everywhere.
      VERIFIED: bound model answered as Rozi with no request field; sentinel
      restored the plain assistant.
- [x] **Auto-set parameters from typed sources** (operator ask "is there a
      way?" — yes): tier 1 = the GGUF's own general.sampling.* (the 27B
      Fable-Fusion embeds T=1.0/top_k=20/top_p=0.95 — read, not guessed);
      tier 2 = generation_config.json; tier 3 = vendor family defaults;
      else honest none. Provenance cited in every response; UI applies on
      model pick and names the source.
- [x] **🕸 NETWORK MAP** (operator vision, 2026-09-01): the prompt network as
      a living graph in its own popup — draggable nodes, curved wires,
      RED DASHED wires to referenced-but-missing refs that you click to
      create (the wire heals on save), edit-in-place, insert-into-prompt.
      Verified in-browser end to end.
- [x] Composer keys fixed: Enter sends; Shift/Ctrl+Enter = new line.
- [x] **Trainer-lineage tier for auto-params** (root fix, 2026-09-01): the
      arch-keyed vendor lookup gave DeepSeek-R1-0528-Qwen3-8B Qwen's numbers —
      wrong, because a recommendation follows the TRAINER, not the silicon.
      New tier reads the model's own typed identity (general.name/basename/
      organization); exactly-one foreign known vendor = the trainer, whose
      card outranks the arch default. Fleet re-swept: 21/21 OK, only the
      wrong model changed, no false positives (OmniClaw/Dolphin untouched).
- [x] **Kaimera v2 source PRESERVED as integrated code** (2026-09-01): the
      invention's changes existed only as uncommitted edits in the git-ignored
      vendor tree + stale dev snapshots — one vendor update from destruction.
      Now: committed inside vendor/llama.cpp (b0c461455 + 6af85ce70 on base
      458681e1d), authoritative machine-generated full diff tracked in OUR
      repo (kaimera_v2/integration/, 8 files, with rebuild+gate instructions),
      dev snapshots archived for provenance. The invention is integrated
      source with a durable record — not a folder of patches.
- [x] **PER-PROJECT HOST TOOL GRANTS** (operator call, 2026-09-05): "each
      project can be assigned to individual models — there should be no reason
      why my model was reading another's stuff." He was right, and the
      asymmetry was in the code: prompt refs were gated on the resolved
      project, host tools were not, so all 50 ran global. A model bound to
      "General Use" got the sdnext/rzstudio toolkit — measured 31 -> 2,961
      prompt tokens on an identical request, and the model answered with a
      `<tool_call>` instead of words. Now `projects/<project>/tools.json`
      declares the grant (bare name, or `namespace_*` by prefix — no regex);
      enforced at BOTH the attach site and the dispatch site; default
      everywhere is nothing (no file, or no binding, grants none).
      DELIVERED WHOLE: API (`GET`/`POST /admin/projects/{name}/tools`, with a
      namespace-grouped catalogue) + UI (🔧 Tools, 11 checkboxes not 50) +
      HELP entry + OFFICIAL doc. VERIFIED: sdnext keeps 49/49 with zero
      behaviour change, "General Use" and unbound get 0; UI save round-trip
      in-browser, zero console errors.
- [x] **Header fallbacks for the `x_adonis_*` knobs** (2026-09-05): editor
      extensions can set headers but cannot add JSON body keys, so the knobs
      were unreachable from VS Code-family clients — every coding turn got the
      host tools forced on and an unloaded slot was a hard 409 with no opt-in.
      `X-Adonis-Tools`/`X-Adonis-Autoload`/`X-Adonis-Project` now fall back
      from the body (body still wins). VERIFIED live: 409 -> 200.
- [x] **SYCL engine was dead under systemd** (root cause, 2026-09-05):
      `_arc_env()` never carried the oneAPI environment, so the child died at
      exec with "libsvml.so: cannot open shared object file". Because
      `llamacpp_sycl` is FIRST in engine_preference, EVERY autoload picked the
      corpse and answered 503; it only ever worked when the server was started
      by hand from a shell that had already sourced setvars. Now the real
      setvars environment is captured once (via the previously-unused
      `Settings.oneapi_setvars`) and merged for SYCL children only
      (`needs_oneapi_runtime`; the Vulkan subclass is a separate build and
      sets it False). NOTE the intermediate trap: adding only the compiler
      libs made the 503 vanish while llama.cpp fell back to CPU **silently** —
      a load that looks successful and answers at a crawl. VERIFIED on the
      full env: RSS 1.4 GB for a 14.5 GB model (weights in VRAM), zero "no
      usable GPU" warnings, prefill 2 -> 16.4 tok/s.
- [x] **llama-server's error reason surfaced** (2026-09-05):
      `raise_for_status()` discarded the child's body, so an editor showed a
      bare 400 and the one actionable sentence never reached anyone. Both
      generation paths now raise `EngineError` carrying it. VERIFIED
      end-to-end through SSE: "llama-server 400: request (36016 tokens)
      exceeds the available context size (32768 tokens)".
- [x] **Nicknames carry their load settings** (operator, 2026-09-05: "the point
      of having a nickname is to make it whatever we want, and that's what the
      app calls — not to hard code MAIN"). A role now means model AND context:
      aliases.json accepts {"model": …, "opts": {"ctx": 98304}} alongside the
      bare-string form. Applied by BOTH load paths (autoload and explicit; an
      explicit body value wins), and kept when the nickname is repointed.
      Closes the hole that made a client's context setting unreliable: every
      autoload previously fell back to default_ctx=32768 while the client still
      believed it had the larger window, so it broke on the next reload.
      VERIFIED: unload to empty, then a cold autoload through the nickname came
      up at -c 98304 and streamed. Partially delivers the Phase 5 item
      "per-model persistent configs".

## Phase 7 — UI: make the machine's real state visible (operator, 2026-09-07)
*(Ordered. Each item exists because a REAL failure hid behind the current UI.)*

- [x] **Nickname load settings apply by MODEL, not just by name** (defect found
      2026-09-07): `resolve_opts()` only fired when the caller NAMED the
      nickname. The UI and most clients load by the model's real id, so the
      operator's stored ctx was silently dropped and `default_ctx` (32768) took
      over — a load that reported success with the wrong context. Found live:
      NEOCODE carried ctx 131072 while the running child had `-c 32768` and a
      client believing 98000 was about to 400 again. `opts_for_model()` now
      resolves settings from the nickname(s) TARGETING a model; exactly one
      match wins, disagreeing matches yield none rather than guessing (same
      honesty as the MAIN/auto ambiguity law). VERIFIED: load by real model id
      -> `-c 131072`.
- [x] **Registry: capture the KV-cache metadata.** DONE 2026-09-07 — n_head_kv + head_dim typed from the GGUF. `registry.py` reads
      `block_count` only. The sizer below cannot exist without
      `{arch}.attention.head_count_kv` and `{arch}.attention.key_length`
      (or `embedding_length`/`head_count`). Typed GGUF fields, never filename
      guesses — the no-regex law applies.
- [x] **CONTEXT SIZER — MEASURED, not derived** (operator ask, DONE 2026-09-07). The plan said formula; the formula was WRONG. Measured on a qwen35 9B: the child held 4.23 GiB of KV+buffers at 131,072 where the formula demanded 8.50 GiB — archs that skip the cache on some layers make it run ~2x high, and it would have refused a 262k context that fits in 12.3 GB. So every load now records its real cost and the sizer interpolates: predicted 8,659 MB at 65,536, actual 8,660 MB. `basis` is measured/sampled/unknown, and unknown shows NO number. Original plan text kept below for the record: adjustable context
      that computes the space it will take as you move it —
      `KV bytes = 2 x n_layers x n_ctx x n_head_kv x head_dim x bytes_per_elem`,
      with bytes_per_elem from the chosen `-ctk/-ctv` (f16 2, q8_0 ~1.06,
      q4_0 ~0.56). Shows weights + KV + overhead against real VRAM, clamps to
      what fits, and greys out what does not. Kills the whole class where a
      load fails, or silently under-sizes, for arithmetic the server already
      had the numbers to do.
- [ ] **Load dialog shows the settings it is ABOUT to use**, pre-filled from
      what is stored for that model, so a chosen number is never silently
      replaced by a default.
- [x] **Engine card tells the truth about GPU vs CPU.** DONE 2026-09-07 — `gpu_active` from the child's own startup markers; card reads GPU or ⚠ CPU FALLBACK. 2026-09-06: a SYCL
      child started, reported success, and served from the CPU because
      ggml_sycl_init failed — nothing in the UI said so, and only the token
      rate ever revealed it. A load that fell back to CPU is not a healthy
      load; say so on the card.
- [x] **Client context-mismatch warning.** DONE 2026-09-07 — /admin/alerts, repeats counted not duplicated; verified live with a 120,016-token request against a 65,536 model. The server sees every request and
      knows its own limit. One line — "a client sent 100,459 tokens; this model
      holds 98,304" — replaces an entire evening of a client retrying on a
      40-second timer with nothing on screen explaining it.
- [x] VRAM shown per engine on the card (GB held), alongside the device badge
- [ ] Recent-errors panel (`last_error` is already tracked per engine, buried)
- [ ] Nickname editor showing target AND load settings together (the project
      tool-grants panel is the pattern to copy)
- [ ] STILL OPEN from this phase: load dialog pre-filled from stored settings;
      recent-errors panel; nickname editor showing target AND load settings.
- [x] **The running context is stated, everywhere** (operator, 2026-09-07:
      "i have nothing that actually tells me the current context window
      value"). Correct and my fault: the sizer's box showed 32768 because that
      was the slider's DEFAULT, while the child ran at 98,304 — a number that
      reads like the live value and is not. Engines now carry `loaded_ctx`,
      read back out of the flags actually passed to the child so it cannot
      drift from reality, and cleared when nothing is loaded. Shown on the
      engine card ("ctx 98,304"), in the model card's state row, and above the
      slider as "running now: 98,304 tokens", with an explicit "slider proposes
      131,072 — reload to apply" whenever the two differ. Fixed in passing: the
      sizer markup lives INSIDE the model card, which pick() rebuilds on every
      selection, so seeding it before the render was silently wiped — sizerInit
      now runs after innerHTML. VERIFIED in-browser: box 98,304, slider 98,304,
      card "context 98,304", child `-c 98304`, zero console errors.
- [x] **Left column split into module cards** (operator, 2026-09-07). One
      scrolling column meant a long HuggingFace search pushed the on-disk list
      off screen. Now four independent cards — HF access, Search (scrolls in
      place), Downloading (own card, per-job progress bar, live count, honest
      "nothing downloading" empty state), On disk (own card, count, scrolls in
      place). Each body scrolls INSIDE itself with overscroll containment, so
      no panel can shove another away.
- [x] **The loaded model in Engines is clickable** — fills the information
      card. `loaded_model` is a PATH, so it resolves through MODELS (id+path)
      rather than guessing an id from the filename, and says so plainly when a
      model was loaded from outside the models dir. VERIFIED: click populated
      the card, state row "loaded on llamacpp_vulkan · context 262,144", and
      the sizer seeded to 262,144.
- NOTE for future UI work: `/ui` is a FileResponse re-read per request, so UI
  edits need NO server restart. Restarting to see a CSS change unloads the
  operator's model for nothing.
- [x] **Live log card + export** (operator ask): in-app tail via a bounded ring
      buffer on the logging tree (server/logbuf.py), plus per-engine child logs
      — where llama.cpp says "no usable GPU" and we never see it. Pause, clear,
      source switch, and an export that saves WHAT YOU ARE LOOKING AT, not a
      fresh tail. Diagnostics belong in the app; journalctl in a second
      terminal is a side channel the operator should not need.
- [x] **API keys actually enforced** — `api_keys` was configurable and REPORTED
      as api_key_required while nothing ever checked it: a declaration waiting
      to be believed. Now a middleware gates /v1/* (Bearer or X-API-Key).
      Scope stated on purpose: /admin stays open, because the console is a
      browser page with no key and locking the operator out of his own box
      remotely is the worse failure.
- [x] **Fonts eased** (operator: "the mono compacts everything so tight its
      straining"). Mono now only where character alignment earns it — logs,
      ids, paths, numeric knobs; a real UI face with 1.6+ line-height
      everywhere else.
- [x] **Downloader: real progress, real cancel.**
      * Progress: jobs carried only a STATUS WORD. They now carry total_bytes
        (from the hub's own file metadata) and done_bytes measured off disk.
        FIRST ATTEMPT WAS WRONG and read 0 forever: huggingface_hub does not
        name its partial after the file, it writes hash-named blobs under
        .cache/huggingface/download/. Fixed to measure that cache.
      * Cancel: ✕ used to mean "stop watching and let it finish", because a
        thread blocked in hf_hub_download cannot be interrupted. Downloads now
        run in a spawned CHILD PROCESS, so terminate() means it. Cancel kills
        the transfer and removes the partial; finished files are never touched.
      * Deadlock fixed the hard way: forget() called _save() while holding
        _LOCK, which _save() also takes. threading.Lock is not reentrant — the
        whole server hung. Save outside the lock.
- [x] **Full Card** (operator ask): a floating window with the model's own
      HuggingFace README, rendered — headings, bold, lists, code, links,
      images resolved to absolute repo URLs. Everything is escaped FIRST and
      only tags we generate are reintroduced, so a model card cannot inject
      script into the console.
- [ ] **RESUME IS BROKEN — operator was right.** 15.64 GB of orphaned
      .incomplete blobs in one repo dir: each server restart abandons the
      partial and starts a new one instead of resuming. Not yet root-caused
      (candidates: per-attempt token in the blob name, xet chunking). Until
      fixed, a restart during a large download costs the whole transfer.
- [x] **Model trace in the live log** (operator ask, 2026-09-07): "show exactly
      what the model is doing - verbatim. every thought, what it intakes, and
      what its says in final." New log source **model**, colour-coded:
        ▶ IN    model | N msgs, N chars | project | tools — plus the human's
                actual last line (capped; a 100k editor prompt would bury the
                rest, and he said a name is enough)
        … THINK the reasoning channel, VERBATIM
        ⚙ CALL  tool name + full arguments
        ◀ SAY   the final answer, VERBATIM
        · usage prompt/completion tokens
      Three defects found and fixed while verifying, none of which the first
      version showed: (1) EVERY line was duplicated, because the ring handler
      sat on both "adonisllm" and root and the record propagated to both;
      (2) streamed tool calls arrive as FRAGMENTS, so each delta logged its own
      "None(" line — merged by index now; (3) req.model can be an absolute path
      once MAIN/an alias resolves, so the label is shortened.
      VERIFIED against the operator's own live session: thought, exact
      execute_command with arguments, and final answer all captured.

## Phase 8 — The console is the project editor (operator, 2026-09-10)
- [x] **NAMES → PROJECT EDITOR** (operator design, verbatim): "So at the top
      right you can click the loaded model. There should be a module underneath
      that loads its names. You can click one and it brings up the already
      existing project editor window. that's where everything else lives."
      Built exactly that. The loaded model in Engines was already clickable;
      underneath it a NAMES module lists that model's model id plus every
      nickname on it, each showing the project it carries. Click a name and the
      existing 🕸 window opens ON that name — its header binds the name to a
      project (or none, + New), and the prompt, the reference map and the
      per-project sampler parameters live in that one window. The two "assign a
      project to a model id or nickname" dropdowns are gone: they are exactly
      what clicking a name replaces. Per-project params (`/admin/projects/
      {name}/params`) had existed since the params work and NOTHING in the UI
      ever showed them — declared, never delivered, now delivered.
      VERIFIED in the app on :11500: two temporary nicknames on the loaded
      TinyLlama, three names listed, two bound to DIFFERENT projects at once,
      temperature 0.25 / max_tokens 2048 written and read back off the server;
      test nicknames, bindings and the throwaway project removed after.
- [x] **HOST TOOL LOADER REMOVED** (operator call, 2026-09-10): "I already
      decided that the tool loader has no business being in this server." It is
      out. Deleted `brain/host_tools.py` and every caller: the schema-attach
      block in `/v1/chat/completions`, the host branch of the server-side
      dispatcher, the `X-Adonis-Tools` header and `x_adonis_tools` field, the
      `host_tools` setting, and the whole per-project grant machinery that
      existed only to gate it (`tools.json`, `get_project_tools`,
      `save_project_tools`, `grants_tool`, `filter_tools`, `ToolGrantSave`, and
      both `/admin/projects/{name}/tools` routes). This SUPERSEDES the
      2026-09-05 "PER-PROJECT HOST TOOL GRANTS" entry above — the grants were
      the right fix for a tool set that should not have been here at all.
      KEPT, deliberately: client-supplied OpenAI `tools:[...]` round-trip
      untouched (that is the caller's job), and the two prompt-web tools
      `list_prompt_refs` / `read_prompt_ref`, which read this project's own
      refs and are governed by `lazy_refs`. `brain/sd_lore.py` and
      `data/sd_lore.json` were left in place — a learned-lore store is not a
      tool loader — but nothing imports sd_lore now. Existing
      `projects/*/tools.json` files are inert and were not deleted.
- [x] **THE DOUBLED GENERATION** (found while measuring role switching,
      2026-09-10): a request bound to a project generated the ENTIRE answer
      twice. `_resolve_server_tools` probes the model to see whether it wants
      to open a [[ref]], and that probe is a full generation; if no tool call
      comes back it is discarded and the caller generates again. For a project
      with NO refs the probe was pure waste -- `tools_for()` returns [] there,
      so the model never even receives the ref tools and cannot emit a call.
      MEASURED (Qwen3.5-4B, "General Use", 0 refs, max_tokens=64): 2 child
      tasks, 64 tokens generated EACH, 3.69 s -> 1 task, 64 tokens, 1.98 s.
      Fix: probe only when the ref tools are actually attached to the request.
      Projects that HAVE refs are deliberately unchanged (rozi-brain, 4 refs,
      still runs the probe) -- the model can genuinely call, so it must be
      given the chance. That remaining doubled generation is the price of lazy
      refs and is the operator's call to spend or not.
- [x] **WHOLE PROMPT SYSTEM FOR MULTI-NAME MODELS** (operator call,
      2026-09-10): "Make logic load the whole prompt system if it detects
      multiple model ids for itself." Done. `_apply_project` now counts the
      names a model answers to (`_names_of`: its model id plus every nickname)
      and picks the strategy from that: ONE name keeps lazy refs (manifest +
      two tools, opened on demand), MANY names expands every [[reference]] into
      the system prompt up front and attaches no tools at all -- which also
      means no probe generation, since the probe only runs when the ref tools
      were actually handed over. Several names = several roles on one model,
      and role switching is what pays for eager: llama.cpp's RAM prompt cache
      holds each role's KV state and restores it (measured: 26 and 30 tokens
      re-prefilled out of 460 and 418 switching back and forth), so the full
      prompt is paid once per role instead of a doubled generation every turn.
      DELIVERED WHOLE: the rule + the expansion logged with its size + the
      console's Names module stating which way the loaded model loads + the
      OFFICIAL doc. Known edge: a large project inlined into a small context is
      a hard 400 from the child -- loud in the log, deliberately not silently
      downgraded, because a silent fallback would hide which prompt the model
      actually got.
- [x] **THINKING ON/OFF AT LOAD** (operator call, 2026-09-10): a Qwen3.5-4B
      answered lmv with 8192 tokens of `<think>` and no answer at all --
      completion=8192, no SAY line, a blank chat window on a 200 OK. The loader
      now passes llama-server's own `--reasoning on|off|auto`. The old path
      derived `--chat-template-kwargs {"enable_thinking":...}` from our family
      table, which knew only "qwen" and "deepseek": every other reasoning
      family asked for thinking off and silently got nothing. That form is also
      deprecated in this llama.cpp and logs a warning. An explicit
      `chat_template_kwargs` on the load still wins. VERIFIED: child argv
      carries `--reasoning off`, and the same prompt that produced 8192 thinking
      tokens and no words now answers in content with reasoning_content empty.
- [x] **PROJECT PARAMETERS NEVER APPLIED** (found 2026-09-10 from the
      operator's "I made the max output down to 80 and its still put out like
      600 toks"): they never reached a single generation. `_apply_project`
      tested `hasattr(req, key)` against the GenerationRequest, whose fields are
      model/messages/prompt/sampling/tools/... -- the sampler lives on
      `req.sampling`. Every sampler key failed the test and was dropped in
      silence, so a project could hold parameters, the route stored and returned
      them, the UI showed them, and nothing ever used them. My own earlier
      "verified" on this feature checked the SAVE round-trip only -- storage
      round-tripping is not delivery. Now applied to req.sampling, with the
      caller's real payload keys (body.model_fields_set) deciding precedence,
      because by that point the sampler already carries schema defaults and the
      runaway cap, so "absent" and "sent the default" are indistinguishable at
      the apply site. VERIFIED: General Use max_tokens=80, an lmv-shaped request
      that sends no max_tokens stops at 80 (finish_reason length); an explicit
      max_tokens=200 still gets 200.
- [x] **THINKING CONTROLS IN THE CONSOLE** (operator call, 2026-09-10): "make
      the checkbox available as i different models that reason or think and i'd
      like to make sure that i can turn them on/off/or change the value in
      effort". Model card now carries three controls that ride the Load:
      thinking auto|on|off (`--reasoning`), effort default..max
      (`--reasoning-effort`), and a thinking token budget
      (`--reasoning-budget`; empty = unrestricted, 0 = end thinking at once).
      Plumbed through LoadRequest, the per-alias remembered opts, the engine
      flags, and back out again: the engine reads the values off the child's OWN
      argv the same way loaded_ctx does, /admin/engines reports them, and the
      console seeds its controls from what is RUNNING rather than from whatever
      was last clicked -- a panel that shows the box you ticked instead of the
      flag in force is a panel that lies. Vulkan and kaimera inherit.
      VERIFIED: load with off/low/256 puts `--reasoning off --reasoning-effort
      low --reasoning-budget 256` on the child and reports all three back; a
      load with only `reasoning: off` reports off with effort and budget clear.
- [x] **RIGHT-CLICK DELETE A REFERENCE** (operator call, 2026-09-10): on the
      project map, right-click a reference node to delete it. Goes through the
      same DELETE route the panel uses, so it lands in .trash and stays
      recoverable. SYSTEM declines (it is the project's own prompt, not a
      reference) and a ghost declines (nothing to delete yet). VERIFIED on a
      throwaway project: the ref is gone from the server, and the node comes
      back RED because the system prompt still cites it -- the broken wire is
      the point, not a bug.

## Phase 9 — The processor is the second lane (operator, 2026-09-11)
- [x] **THE CPU WAS NEVER A LANE** (operator: "why are you ignoring the fact
      that we could be using cpu?!" — he was right, and it was a real blind
      spot: a whole session of "it will not run on the Arc" while a 27B ternary
      is ~7 GB against 94 GB of system RAM). Two findings and one engine:
      (1) THE "7x" WAS THE SEISMIC FLEET, NOT THE BUILD. First measured with
      the operator's 81 SeisMEC services on the box (load ~24). Re-measured
      after he ordered them down, same model, same flags, interleaved:
                                        QUIET      under SeisMEC
          SYCL (icpx/libiomp5)          16.04          0.76
          SYCL + OMP_WAIT_POLICY=passive 12.7          4.29
          Vulkan (gcc/libgomp)          14.14          5.39
      Intel's libiomp5 spin-waits: FASTEST of the three when cores are free,
      catastrophic when they are not. The engine still ships the gcc binary,
      but for the real reason — it gives up ~12% at peak to lose a third under
      load instead of twenty-one twentieths, on a box whose life-safety fleet
      is normally up. Not SIMD either way: icpx carries MORE AVX2 (37,908 ymm
      references against 16,292); neither build has AVX-512.
      (2) THREADS: 16, not 12 and not 24. Measured quiet at 6/8/10/12/16/24 ->
      14.71 / 14.84 / 15.35 / 14.94 / 16.04 / 6.91. Every hyperthread collapses
      it. The earlier "12" was a load artifact too.
      (3) `llamacpp_cpu` ENGINE: gcc-built llama-server, its own child port
      (11512), GPU flags subtracted from the parent's set rather than a fresh
      list (so ctx, KV quant, template, reasoning and cache-reuse cannot drift
      between engines), `-ngl 0 --device none -t 12`, and OMP_WAIT_POLICY
      passive so a waiting decode thread is not stolen from the Arc engines.
      The VRAM guard skips it — refusing a load for the capacity of a device it
      never touches. Never chosen by `auto`: the processor is a lane you ask
      for on purpose.
      VERIFIED in the app: child argv carries `-ngl 0 --device none -t 12` and
      zero `-sm`/`-mg`, vram_used_mb 0.0, and 78 tokens decoded at 18.7 tok/s
      on a box already at load 24 with the Arc loaded beside it.
- [x] **SEISMEC'S TARGET STOPS NOTHING** (found 2026-09-11 while shutting the
      fleet down on the operator's order): `systemctl --user stop
      seismec.target` left all 81 services running. The units sit in
      seismec.slice but are not `PartOf=` the target, so the unit generated
      "from the unit census" to represent "the whole detection fleet" starts
      and stops nothing. They had to be stopped by globbing
      `seismec-*.service`. Worth fixing before anyone reaches for that target
      in an emergency. Stopping them took load 14-28 -> 7.8, RAM 44G -> 21G.
- [x] **A 27B TERNARY RUNS ON THE PROCESSOR** (operator: "lets try this").
      Downloaded, loaded and answering on the i9-12900K with the Arc untouched.
      Four things had to be true and only one of them was obvious:
      (1) WHICH FILE. `Ternary-Bonsai-27B-Q2_0.gguf` will NOT load in stock
      llama.cpp: `output.weight` is 1,271,398,400 weights in 337,715,200 bytes
      = 2.125 bpw = 34 bytes per block of 128. llama.cpp's Q2_0 is 18 bytes per
      block of 64 = 2.25 bpw, and asks for 357,580,800. Same type id (42),
      different block size — that is what "Q2_0_g128" means. The repo also
      ships `Q2_g64`, whose header carries exactly 357,580,800. That one loads.
      (2) THE STOP TOKENS. Straight off mentria.ai/assets/learn/engine-facts
      (station 64) and confirmed in the GGUF: eos_token_id 248046 <|im_end|>,
      bos 248044 <|endoftext|>. The 4B's fallback ids 151643/151645 are, in
      this vocabulary, ' 내용' and 'หนัง' — a model that never stops.
      (3) THINKING. The first replies were empty: 100 tokens, all of it THINK,
      no content. Thinking off is not a flag but a forged empty <think></think>
      (station 44) — our --reasoning off sets exactly that, and it fixed it.
      (4) THE KERNEL, which was the whole performance story. Q2_0 has NO
      x86-specialised vec_dot in this tree — 0 files under ggml-cpu/arch/x86,
      only the scalar generic. Q4_K and TQ2_0 both have AVX2 ones. So:
      requantized Q2_g64 -> TQ2_0 (llama.cpp's own ternary type, 496 weight
      tensors converted, 29 seconds, --allow-requantize).
      MEASURED, same prompt, same box, thinking off, 16 threads:
          Q2_0  (scalar kernel)   1.00 tok/s
          TQ2_0 (AVX2 kernel)     5.27 / 5.32 / 5.25 tok/s    5.3x
      The answer also improved — TQ2_0 correctly separates P-waves from S-waves
      where the Q2_0 run gave a vaguer answer. 7.6 GB resident in system RAM,
      vram_used_mb 0.0, Arc free the whole time.
- [x] **A RELOAD SILENTLY IGNORED EVERY OPTION** (found while doing the above):
      `load()` returned early on `self._model == model_ref` alone, so changing
      ctx, threads or the thinking switch on an already-loaded model returned
      200 and changed nothing — the first `reasoning: off` reload did exactly
      that and cost an hour of chasing a flag that was never applied. Now the
      argv the child WOULD get is compared against the argv it was started with
      (`_launch_argv`): identical means a genuine no-op, different means
      relaunch. VERIFIED: identical opts reuse the child, a changed ctx or
      thinking switch relaunches it.
- [x] **`template_reason` WAS STICKY ACROSS LOADS**: only ever set, never
      cleared, so a stale "GGUF carries no embedded chat template" from an
      earlier load was reported for a model that has one — while no
      --chat-template-file was actually being passed. Reset per load. NOTE: the
      registry itself was never wrong; only the message was. Recorded because
      the wrong diagnosis was two steps long.
- [x] **THE CONSOLE WAS BLIND TO DOWNLOADS IT DID NOT START** (operator: "why
      is the 1b not on my adonisllm list"). It was on disk and in
      /admin/models; only the open page had not heard. `pollJobs` refreshes the
      on-disk list when the last job lands, but it only ran while already
      watching a job THIS page had begun — it is kicked off by page load and by
      the download button, and stops as soon as nothing is live. A model pulled
      from a terminal, or from a second tab, therefore stayed invisible until
      someone pressed ↻ Refresh. The 8-second heartbeat now polls downloads too,
      guarded by a JOBCHAIN flag so it cannot start a second chain racing the
      first. VERIFIED: both Bonsai models listed on a fresh load, no console
      errors.
