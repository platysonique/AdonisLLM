# THE OFFICIAL ADONISLLM DOCUMENTATION

**The canonical reference. If this document and any other document disagree,
measure; then fix whichever one is wrong.**

AdonisLLM is a server-first, Intel Arc-native, OpenAI-compatible LLM inference
engine. One server process orchestrates specialized backend engines on a single
Arc GPU and exposes everything through the standard OpenAI API plus an admin
surface and a self-teaching web console.

Proprietary. © Adonis Carcamo. Private repository, no remote.

---

## Part I — Orientation

### What it is
- **A model runner**: download GGUF models from HuggingFace, load them onto the
  Arc card, chat/complete/embed/rerank against them.
- **A router**: two backends (SYCL/XMX and Vulkan) with measured, opposite
  strengths; every placement decision cites the measurement that justifies it.
- **An invention platform**: the Kaimera Engine performs cross-backend
  prefill/decode disaggregation on one consumer GPU — the SYCL child reads the
  prompt, hands its KV cache across the API boundary (zero-copy in v2), and the
  Vulkan child writes the answer.

### The laws (non-negotiable, enforced in code)
1. **Explicit load** — nothing loads unless asked (`x_adonis_autoload` is the
   only exception, per request, opt-in).
2. **Honest errors** — a dead child is never "loaded"; a failed handoff is
   recorded; refusals name the reason and, where relevant, the PID.
3. **No regex in product code** — identification uses the file's own typed
   metadata (GGUF fields, tensor names, /proc records).
4. **Declared = delivered** — a capability flag ships in the same commit as its
   implementation, or it ships as `False`.
5. **Measure in the app** — performance claims come from this server serving,
   not from isolated benchmarks.

### The machine it runs on
Intel Arc A770 (Alchemist), 16GB VRAM, `xe` driver, oneAPI 2026.1. Port
**11500** (chosen clear of LM Studio 1234, Ollama 11434, and the 8766-9024
estate range). Children occupy 11510-11513.

---

## Part II — Operating it

### Start / stop
```bash
cd ~/Projects/AdonisLLM && .venv/bin/python -m adonisllm serve
```
Console: **http://127.0.0.1:11500/ui** · Swagger: `/docs` · Health: `/health`.
Shutdown reaps every child process — no orphans. On boot, interrupted
downloads resume automatically.

### The console (restructured 2026-09-15)
Five tabs, each a whole workspace rather than a column competing for height:

| Tab | What lives there |
|---|---|
| **Chat** | The conversation, full height. You talk to a **name**, and the bar above says exactly what is in force — name, model, engine, context, project, memory store. Reasoning streams into its own collapsible block. The right rail holds the sampler, structured output, and an optional per-conversation system override. |
| **Models** | On-disk registry (filterable), engine strip, the model card, load controls with the measured context sizer, HuggingFace search and downloads, token and API key. |
| **Names** | Every name the server answers to — every model id and every nickname — with the project and memory store bound to each, in one table. **Stale** rows are bindings on names nothing answers to any more; `clear` removes them. |
| **Projects** | The prompt web: project library, the reference map, the editor, per-project sampler defaults, and which names answer with the project. Reachable with nothing loaded. |
| **Logs** | The model / server / per-child log tail, full height, with export. |

What this replaced, and why: the console was three fixed columns plus an overlay.
The prompt web could only be opened from a row that rendered when a model was
loaded, so with nothing up there was no way into it; bindings on any name other
than the loaded model's were invisible, and bindings on names that no longer
existed were invisible *and* permanent; the chat area was whatever height the
model card and log card left over; and the reasoning channel the server has
always streamed was dropped on the floor, so a thinking model looked hung.

### Getting models
UI: search → pick repo → pick quant file → Download. API:
`POST /admin/models/search` `{query}` · `POST /admin/models/files` `{repo_id}` ·
`POST /admin/models/download` `{repo_id, filename}` · progress at
`GET /admin/models/downloads`. Jobs persist in `run/downloads.json` and
**survive server restarts** (kill-mid-download verified). Gated repos: save an
HF token once in the UI; it lives server-side in `.env`.

### Loading
`POST /admin/models/load`:

| field | meaning |
|---|---|
| `model_id` | id from `GET /admin/models` |
| `engine` | `auto` (router decides, reason returned) · `llamacpp_sycl` · `llamacpp_vulkan` · `kaimera` |
| `ctx` | context window override |
| `cache_type_k/v` | KV quant (default q8_0 — part of the generation contract, see D6) |
| `draft_model` | speculative decoding draft |
| `pooling` | embeddings pooling override |
| `reasoning_format` | `<think>` handling (default auto) |
| `reasoning` | `on`/`off`/`auto` — flips the template's thinking switch (Qwen/DeepSeek) |
| `model_id` = `"last"` | restore the last-loaded model **with the settings it had** (engine, ctx, KV…) — one explicit call brings the session back after a restart |
| `chat_template` / `chat_template_file` | template override (bare names resolve against the 70-template library) |
| `force` | bypass the VRAM guard |

The VRAM guard refuses over-budget loads **showing its arithmetic**. The
response carries `routing_reason` (citable) and `fallback_errors` (verbatim).
A load also refuses to start on a port another process holds — naming the PID
— because a health probe against a foreign listener would fake a success.

Unload: `POST /admin/models/unload` `{engine}` (omit engine = everything).
Cancel a stuck load: `POST /admin/engines/cancel`.

### Nicknames (models as roles)
`POST /admin/aliases` maps a purpose-name ("MAIN", "coder") to a model.
Callers ask for the role forever; you repoint it, optionally `hot_swap`. "MAIN"
and "auto" also resolve to the sole loaded model automatically. Ambiguity
(two models loaded) → honest 409 listing the candidates.

---

## Part III — The API

All OpenAI SDKs work: point `base_url` at `http://127.0.0.1:11500/v1`.

### POST /v1/chat/completions
Standard chat + streaming (SSE). Superset knobs accepted natively:
temperature, top_k/top_p/min_p, typical_p, top_n_sigma, dynatemp_*,
repeat/presence/frequency penalties, DRY (`dry_*`), XTC (`xtc_*`), mirostat
(1/2, tau, eta), seed, stop, logit_bias, `samplers` order, grammar (GBNF),
`json_schema`, `response_format`, `logprobs`+`top_logprobs`, tools +
tool_choice. Reasoning models return the trace in `reasoning_content`,
separate from `content`. Tool calling is family-gated: certified families
(Qwen→Hermes-XML, Llama→JSON) get their dialect; uncertified get no tools
(fail-closed). `logprobs+tools+stream` is refused with a clear message
(backend limitation, surfaced honestly). `x_adonis_store: "<store>"` (or the
`X-Adonis-Store` header) names the memory store this turn recalls from and
records to; `"none"` switches memory off for the turn even when the name is
bound to a store (see *Memory stores* below).

### POST /v1/completions
Legacy raw completion — **no chat template**; the model continues your text
from the last character. For code tools and fill-in work. Same sampler surface
as chat (shared definition — the routes cannot drift). `echo`, `suffix`,
`best_of` → 400, never silently ignored. `logprobs` here is a count (OpenAI
legacy convention).

### POST /v1/embeddings
Vectors from the loaded model. Dedicated embedders (bge/nomic/mxbai) are
auto-detected and use their native pooling; generative models pool last-token.
Measured: SYCL +48% on batches, Vulkan best single-shot; Kaimera routes both
automatically. Encoders cannot chat and chat models with `pooling=none`
cannot embed — both refusals are explicit.

### POST /v1/rerank
`{model, query, documents[], top_n?}` → `results[{index, relevance_score}]`
sorted best-first (Cohere/Jina convention). Rerankers are detected by their
own `cls.*` classifier tensors — typed, no name matching — and route to the
SYCL batch lane. A non-reranker model → 400 naming why.

### POST /v1/tokenize · /v1/detokenize
`{model, content}` → token ids and back, using the loaded model's own
tokenizer. Use it to check context fit before sending a long document.

### GET /v1/models
Loaded + local models as OpenAI cards, nickname roles included.

### Admin surface
`/admin/hardware` (Arc detection + dispatch profile) · `/admin/engines`
(live state: loaded model, loading flag, idle seconds, `last_error`,
`last_decision`) · `/admin/models` (registry) · `/admin/models/card` ·
`/admin/models/template` (inspect a model's embedded template) ·
`/admin/chat_templates` (browse the 70-template library) · `/admin/prompts`
(system-prompt presets) · `/admin/settings` · `/admin/server`.

---

### Projects & the prompt reference system
A **project** is a named workspace: one system prompt + a library of named
reference blocks, stored as plain files under `projects/<name>/`. Any prompt
may embed `[[ref-name]]`; the server expands references **at request time,
recursively** (refs may contain refs; cycle-safe, depth 16, 512KB cap) in the
system prompt and in every message. Unknown names remain verbatim — a visible
broken wire, never a silent deletion. Ref deletion moves the file to
`.trash/`, never destroys it.

API: `GET/POST /admin/projects` · `GET /admin/projects/{name}` ·
`POST .../system` · `POST .../refs` · `DELETE .../refs/{ref}` ·
`POST .../expand` (preview with used/unknown/cycles report). Any generation
request opts in with `x_adonis_project: "<name>"` — chat AND raw completions.
In the UI: Project bar → + New, + Ref (list-or-create; saving a new ref
auto-inserts `[[name]]` at the cursor), clickable pills.

**Model bindings & the none law.** A project can be assigned to a model
(`POST /admin/projects/bindings {model_id, project}`); every request for that
model then inherits the network with no field set. Precedence: explicit
`x_adonis_project` > binding > none. **None is always first-class** — a model
with no binding gets no project, and the sentinel `"none"` force-disables even
an existing binding for that one request. Nothing is ever forced on a system
that arrives already designed.

**The network map.** The console's **Projects** tab opens the project as a
living graph: nodes for the system prompt and every reference, curved lines
showing what plugs into what, a draggable layout that wraps to the width of the
canvas. A `[[name]]` that doesn't exist yet is a **red dashed wire to a red
node — click it, write the content, Save, and the wire heals**. Select a node
to edit it in place or insert it into the system prompt.

Projects are reachable with **nothing loaded** (restructured 2026-09-15). They
used to live in an overlay opened from a row that only rendered when a model was
already up, and the 🕸 button this document described was never wired to
anything — so with no model loaded there was no way into the prompt web at all.

**Every sampler a role carries actually reaches the model (fixed 2026-09-13).**
Nine knobs were accepted by the schema, stored on a project, returned by the API
and never put in the request body: `dry_penalty_last_n`, `dry_sequence_breakers`,
`dynatemp_range`, `dynatemp_exponent`, `top_n_sigma`, `min_keep`, `ignore_eos`,
`penalize_newline`, `tfs_z`. A role could carry dynatemp and sample exactly as if
it carried nothing. Seven are now sent, each verified present in this build's own
server schema first; `penalize_newline` and `tfs_z` are **not in this llama.cpp**
(zero hits in its source) and are deliberately not sent. `dry_penalty_last_n` is
translated on the way out: our API documents `-1` as "the whole context", but this
build hard-limits it to `[0, INT32_MAX]` (0 = disabled) and 400s on a negative, so
a negative becomes the context the child actually got.

**A project can carry DRY and XTC.** `PARAM_KEYS` now includes `dry_multiplier`,
`dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `xtc_probability`,
`xtc_threshold`, `min_keep`. DRY is the knob that actually stops a model replaying
a phrase it already used — the repetition complaint is a DRY problem far more often
than a `repeat_penalty` one, and until now a role could not set it at all.

**Auto-set parameters.** `GET /admin/models/params?model_id=` returns
suggested sampling settings with provenance, in tiers: (1) the GGUF's own
embedded `general.sampling.*` keys — the model author's declared settings;
(2) `generation_config.json` beside the model; (3) **trainer lineage** — the
model's own typed identity fields (`general.name`/`basename`/`organization`);
when exactly one known vendor appears there that is not the architecture's
vendor, that trainer's card outranks the arch default (a DeepSeek-R1 distill
on a Qwen architecture gets DeepSeek's numbers, not Qwen's); (4)
vendor-published family defaults; otherwise an honest none. The UI applies suggestions when you pick
a model and prints the source; your hand-set knobs are never silently
overwritten mid-session.

**A model with several names loads its whole prompt system.** A project's
`[[references]]` reach a model one of two ways, and AdonisLLM picks by counting
the names the model answers to -- its model id plus every nickname on it.

    one name    -> lazy. The system prompt carries a MANIFEST of ref names plus
                   two tools (list_prompt_refs / read_prompt_ref), and the model
                   opens only what a turn needs. Cheap in prompt tokens, but it
                   costs a probe generation every turn: the model must be allowed
                   to answer once just to see whether it wants a ref.

    many names  -> eager. Every reference is expanded into the system prompt up
                   front, and no tools are attached, so there is no probe at all.

The rule is the MODEL's, not the project's. Several names means several roles on
one loaded model, and switching between roles is what makes eager the cheaper
strategy: llama.cpp keeps each role's KV state in its RAM prompt cache
(`--cache-ram`, 8 GiB, on by default) and restores it on a switch rather than
re-prefilling. Measured switching back and forth between two roles on one model:
26 and 30 tokens re-prefilled out of prompts of 460 and 418. So a many-named
model pays each role's full prompt once and nothing after, where lazy would pay a
doubled generation forever.

A single-named model keeps lazy for the opposite reason: it has one prompt, it
never switches, and inlining a large project would cost it prompt tokens on every
turn with nothing to amortise them against.

Eager expansion is not free of consequence: a large project inlined into a small
context is a hard 400 from the child. The expansion is logged when it happens --
project, name count, characters and approximate tokens -- so the cause is visible
in the server log rather than buried in a stack trace. The console's **Names** tab
says which way a model is loading before you send anything.

**This server does not act on the box.** Host tools -- `sdnext_*`, `studio_*`,
`fs_*`, `note_*`/`recipe_*`/`lore_*`, the model-slot tools and `tools_search` --
were removed on the operator's call (2026-09-10): a model server serves models.
The per-project grant file `projects/<project>/tools.json` and the
`/admin/projects/{name}/tools` routes went with them. Existing grant files are
inert; nothing reads them.

**Client tools are untouched.** OpenAI-style `tools:[...]` on
`/v1/chat/completions` round-trip exactly as before -- certified families get
their native dialect, uncertified families get none (fail-closed), and parsed
`tool_calls` come back to the caller to execute. That was always the client's
job and still is.

**The two prompt-web tools remain.** `list_prompt_refs` and `read_prompt_ref`
read this project's own `[[refs]]` off this box, so the server dispatches them;
they are the lazy alternative to inlining every ref (measured on 'sdnext':
14,158 tokens eager vs 1,452 lazy) and are governed by `lazy_refs`, not by any
grant.

`GET /admin/projects/<name>/tools` returns the grants, a namespace-grouped
catalogue for pickers, and the `effective` tool list. `POST` the same path
with `{"tools": [...]}` to set them. In the UI: **🔧 Tools** on the project
row — eleven namespace checkboxes rather than fifty individual ones.

**Editor clients.** VS Code-family extensions can set custom HEADERS but
cannot add custom JSON body keys, which put the `x_adonis_*` knobs out of
their reach. Each therefore has a header fallback — `X-Adonis-Tools`,
`X-Adonis-Autoload`, `X-Adonis-Project` (accepting `true/false/1/0/yes/no/
on/off`). The BODY still wins; the header is only consulted when the body
left the field unset. `X-Adonis-Autoload` can only turn autoload ON, since
its body default of `false` is indistinguishable from "unset".

**A nickname can carry its load settings.** A nickname is the handle an app
calls, so it is where a role is defined — not just WHICH model, but at what
context:

    "NEOCODE": {"model": "…", "opts": {"ctx": 98304}}

`POST /admin/aliases/<alias>/opts` with load options (`ctx`, `gpu_layers`,
`cache_type_k/v`, `draft_model`, `pooling`, `reasoning*`, `chat_template*`);
`{}` strips them. Every path that brings the model up honours them — autoload,
the UI, any client — and an explicit value in a load request still wins.
Repointing the nickname keeps its settings, because they define the role.
Without this, autoload fell back to `default_ctx` (32768), so a client
configured for the larger window failed the moment anything reloaded.

### Nicknames are anchors — nothing is reserved (2026-09-15)
A nickname is **only an anchor tying a model to whatever app is looking for
that model id**, so a model wears as many as you want and **no name is
withheld**. `MAIN`, `auto` and the three engine names used to be refused
outright, which meant an app hardcoded to ask for `MAIN` could never be
pointed at a chosen model: `MAIN` only ever meant *"whichever model happens to
be the only one loaded"*, and with two loaded it was a hard 409.

* Any name may now be assigned, `MAIN` included.
* `MAIN` / `auto` keep their dynamic "sole loaded model" meaning **only while
  unassigned**, so every client written against the old behaviour keeps
  working. An actual assignment simply wins over it, and the ambiguity error
  now tells you how to pin it.
* Engine names are safe to assign because engines are named in their own field
  (`engine` on `/admin/models/load`, `source` on `/admin/logs`), never in
  `model`.

**Conflicting nickname settings: largest context wins.** Two nicknames on one
model with different load settings used to cancel out — `opts_for_model`
returned `{}` rather than guess, so adding a second role silently threw away
*both* roles' settings and the load fell to `default_ctx`. Refusing to choose
is not neutral when the fallback is worse than either answer. Settings are
merged instead: `ctx` takes the **maximum**, because a window large enough for
the greediest role serves every other role too; any other key that disagrees
keeps the first value set, and the conflict is logged.

### Eager vs lazy is priced on the PROJECT, not the name count (2026-09-15)
This used to be decided by how many nicknames a model happened to wear (2+ →
inline the whole prompt system). That made an *anchor* change how every turn
was prompted, which is not what an anchor is for. It is now decided by the
project's own size against **the context the child is actually running**:

> expanded system prompt ≤ `eager_prompt_ctx_fraction` (default **0.25**) of
> the loaded window → **eager**; larger → **lazy**.

Eager is the better deal whenever the project fits: it is paid once and then
held in llama.cpp's prompt cache (measured: 26 and 30 tokens re-prefilled out
of 460 and 418 when switching between two roles), where lazy costs a probe
generation on *every* turn (measured 2.1× wall time). Lazy exists for the case
that made it necessary — inlining a large project into a small window is a hard
400 from the child. The decision, its arithmetic and the window it was priced
against are written to the server log every time.

Measured on this box at the two extremes:

| Project | 2,048-token window (budget 512) | 143,360-token window (budget 35,840) |
|---|---|---|
| `General Use` (~183 tok) | eager | eager |
| `SDNXT` (~450 tok) | eager | eager |
| `chatroom` (~1,174 tok) | **lazy** | eager |
| `dgaf` (~2,779 tok) | **lazy** | eager |

**Eager never hides a reference.** Expansion inlines only the refs the system
prompt actually *links* with `[[name]]`. A project whose refs are linked from
nothing (the `SDNXT` shape: ten orphan notes) would otherwise go eager and
leave every one of them unreachable — no inline copy, no manifest, no tools,
where lazy would at least have offered them. Whatever is not inlined now still
gets a manifest and the two navigation tools. The modes differ in **how** a
reference arrives, never in **whether** it can be reached; the log says how
many were inlined and how many are offered on demand.

**Last-used settings are remembered.** Every successful load is recorded in
`run/last_load.json` — per model (what it was last brought up with) and the
last model overall. On the next load, unset fields fill in this order:
explicit request → nickname settings → **the model's last-used settings** →
defaults. The remembered set covers every load flag the console offers,
`reasoning_effort` and `reasoning_budget` included (both were offered, applied
on Load, and then silently dropped on the next reload until 2026-09-15). A reload therefore comes back the way it was instead of silently
falling to `default_ctx`. `model_id: "last"` (or the console's **↺ Restore
last** button) reloads the previous session in one explicit call — the
explicit-load law is untouched; nothing loads by itself.

Renaming or removing a nickname keeps every other nickname's settings intact
(an earlier `rename()` saved the *flattened* alias→model view and wiped all
pins store-wide — fixed). `hot_swap` now carries the new occupant's settings
too, instead of loading it bare at defaults.

**Runaway guard.** `max_output_tokens` (env `ADONIS_MAX_OUTPUT_TOKENS`,
default 8192; 0 disables) is the default `max_tokens` for a request that
**omits** it — the only way a generation ran to the full window and hung the
single `-np 1` slot. It is **not a ceiling**: an explicit `max_tokens` is
always honoured, never clamped, so the full context window is always
reachable when you ask for it.

**Context sizer — measured, not derived.** `GET /admin/models/vram?model_id=&ctx=&cache_type=`
returns the VRAM a context will cost and, critically, `basis`: `measured`
(two or more real loads), `sampled` (one), or `unknown` — and when it is
unknown there is NO number, because a confident wrong figure is worse than
none. Every successful load records its real cost (`cache/vram_profile.json`,
keyed by model + KV quant) from `/proc/<pid>/fdinfo` `drm-total-local0`.

The textbook KV formula is returned as `formula_mb` for reference only. It
overestimates this fleet badly: on a qwen35 9B (32 layers, 4 KV heads,
key_length 256) it demands 8.50 GiB of KV at 131,072 where the child actually
held 4.23 GiB including compute buffers — modern architectures do not carry a
cache on every layer, and the GGUF keys we can read do not say which do. A
sizer built on that formula refuses contexts that fit. Measured: 32,768 ctx =
8,050 MB, 131,072 ctx = 9,878 MB → 19.0 KB/token; predicted 8,659 MB at
65,536, actual 8,660 MB.

`registry.py` now also reads `attention.head_count_kv` and
`attention.key_length` (falling back to `embedding_length / head_count`),
typed from the GGUF as the no-regex law requires.

**Engine device honesty.** `/admin/engines` reports `gpu_active`: true, false,
or null when undetermined. It is read from the child's own startup log. A
llama.cpp child that cannot reach the accelerator does not fail — it loads,
answers, and serves from the CPU, which is exactly what happened on
2026-09-06 with nothing on screen to say so.

**Alerts.** `GET /admin/alerts` returns operator-facing problems detected while
serving; `DELETE` clears them. The first is context mismatch: a client sending
more tokens than the loaded model holds. Repeats are counted, not duplicated.

### Memory stores — assignable, role-bound
Operator design, 2026-09-12, verbatim: *"create assignable stores for
adonisllm. so when a model id is applied - its linked to its own memories no
matter who wore them last."*

A **memory store** is a named, append-only memory that belongs to a **name**
(a nickname or a bare model id) the way a project does. The name carries the
role; the role carries its memories; **whichever model file is loaded behind
that name inherits them**. Swap the model, keep the memories.

What it holds — plain files under `stores/<store>/`: `memories.jsonl` (one
memory per line), `settings.json` (`recall`, `recall_chars`, `record`), and
`.trash/memories.jsonl` (forgotten memories, never destroyed). Two kinds of
memory: a **note** written on purpose ("remember this") and an **exchange**
recorded automatically after each turn — what was said to the name, what it
answered, and which model answered.

At request time the server **recalls**: the newest `recall` memories plus up
to `recall` older ones that share words with the latest user message (word
overlap, no regex, glue words ignored), in time order, trimmed oldest-first to
`recall_chars`, injected as **one system message after the project's system
prompt**. The block names the store and the counts; the model log's intake
line says `memory <store> (N recalled)` and the recorded exchange is logged as
`· memory <store>: +1 exchange (<model>)`. Raw `/v1/completions` carries no
messages and therefore no memory.

API: `GET/POST /admin/stores` · `GET /admin/stores/{name}?limit=` ·
`POST .../memories {text, tags?}` (a note) · `DELETE .../memories/{id}`
(forget → trash) · `POST .../settings {recall, recall_chars, record}` ·
`GET/POST /admin/stores/bindings {name, store|null}`. Precedence, as for
projects: explicit `x_adonis_store` > binding on the name as asked > none;
the sentinel `"none"` force-disables a binding for one request. **None is
first-class** — a name with no store remembers nothing.

In the UI: the **Names** tab lists every name this server answers to — every
model id and every nickname — with its project and its memory store in one
table, each settable from its own dropdown. Opening a name's memory gives the
**remembers in** picker (+ New store creates one), what the name remembers
newest-first, a note (**Remember**), forgetting (✕ → the store's trash) and the
recall settings. In **Chat** you talk to a *name*, so the project and the store
that name carries are applied by the server itself and shown in the bar above
the conversation.

Not built yet, deliberately: model-distilled memories (a summarising pass
costs a generation on a shared GPU) and embedding recall (`/v1/embeddings`
exists; a second loaded model costs VRAM) — see BUILD_MANIFEST.

---

## Part IV — The engines

| | SYCL (XMX) | Vulkan (Mesa) |
|---|---|---|
| prompt reading (prefill) | **4.9–6.0× faster** | — |
| answer writing (decode) | — | **1.2–1.4× faster** (+59% at 1B) |
| exclusive archs | MXFP4-MoE, mamba-hybrid | — |
| I-quants | **wins both phases** | — |
| lane law #6 | throughput (np=4 → 3.2×) | latency |

Placement is measurement-cited: every decision returns the report section
that justifies it. Never double-park SYCL. Co-serving works (separate child
processes; 20B+1B measured 115.3 t/s combined, mixed beats same-backend 2.3×).

### Kaimera
One logical engine, two children: SYCL prefills, KV crosses the backend
boundary, Vulkan decodes. v0 = slot save/restore via file. **v2 = zero-copy
dma-buf** (Level-Zero export → `VK_EXT_external_memory_dma_buf`): handoff
file 63,701,084 B → 13,916 B (4,578×), 5/5 byte-identical, warm 2.68-2.76s
vs 3.32s SYCL-only. Gated behind `KAIMERA_V2=1` until promoted.

**Auto-engage**: each request is token-counted; <600 tokens (measured
break-even) skips the handoff, ≥600 engages it. The decision is recorded in
`/admin/engines.last_decision`. **v1 concurrency**: per-child locks — safe
concurrent requests, prefill of N+1 overlaps decode of N. Measured verdict:
no speedup at ≤8B on one card (contention ≈ overlap); the claim is
correctness, not speed.

---

## Part V — Model correctness

- **Identification is typed**: family/quant from GGUF header fields, embedders
  from architecture ids, rerankers from `cls.*` tensors. No filename guessing.
- **Chat templates**: the model's embedded template wins. Models without one
  (4/22 on this box) get **vocabulary-validated auto-selection**: candidates
  emitting control tokens the model's vocabulary lacks are rejected as
  impossible (33/70 on a Qwen); survivors rank by token agreement + real-EOS
  bonus; ties return *ambiguous* rather than a silent pick; the chosen
  template and reason are citable. Explicit override always wins.
- **Reasoning separation**: `<think>` traces go to `reasoning_content`, never
  into the answer. Per-load `reasoning=on/off` flips the real template switch.
- **D6 (science)**: backend numerics and KV quant are part of the generation
  contract — same seed on a different backend can produce different output.
  Pin backend + KV type for reproducibility.

---

## Part VI — Troubleshooting

| symptom | cause | fix |
|---|---|---|
| 409 "not loaded" | explicit-load law | load first, or `x_adonis_autoload:true` |
| 409 "insufficient VRAM: need X, free Y" | budget guard | unload something / smaller quant / `force` |
| load refused naming a PID | foreign process on a child port | kill that PID (the error tells you) |
| SYCL segfault on load | corrupt persistent JIT cache (llama.cpp #20368) | we force `SYCL_CACHE_PERSISTENT=0`; if another app segfaults, clear `~/.cache/libsycl_cache` |
| icpx build fails on `<cfenv>` | oneAPI setvars exports a poisoned CPATH | `unset CPATH` (scripts/build_llama_sycl.sh does) |
| gibberish from a template-less model | wrong chat format | check `template_reason`; override via `chat_template` |
| thinking text in the answer | reasoning format off | load with `reasoning_format:"auto"` (default) |
| slow small model | wrong lane | let `engine:"auto"` route it (Vulkan wins small-model decode) |

Child logs: `run/<engine>.log`. Server identity in `ps`: `adonisllm-<engine>`.

---

## Part VII — Document map

| document | role |
|---|---|
| **this file** | canonical reference (operate + integrate) |
| README.md | front door / elevator pitch |
| docs/INTEL_REPORT.md | the measurements — every number's provenance |
| docs/BUILD_MANIFEST.md | the work queue (done/open, with reasons) |
| docs/ARCHITECTURE.md | module shape + design laws |
| docs/KAIMERA_ENGINE.md | the invention ladder v0→v1→v2 + verdicts |
| docs/INVENTION_INVENTORY.md | claims register (tiered, append-only) |
| docs/INSTALL.md | build recipes (SYCL toolchain traps included) |
| docs/RESEARCH_FINDINGS.md · MATRIX_BENCH_REPORT.md | archived research + raw matrices |

*Established 2026-09-01. Maintained under the same-commit discipline: a
behavior change lands with its documentation or it does not land.*
