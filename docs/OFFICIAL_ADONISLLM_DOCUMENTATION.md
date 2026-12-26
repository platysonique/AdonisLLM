# THE OFFICIAL ADONISLLM DOCUMENTATION

**The canonical reference. If this document and any other document disagree,
measure; then fix whichever one is wrong.**

AdonisLLM is a server-first, Intel Arc-native, OpenAI-compatible LLM inference
engine. One server process orchestrates specialized backend engines on a single
Arc GPU and exposes everything through the standard OpenAI API plus an admin
surface and a self-teaching web console.

Proprietary. © Adonis Carcamo. Private GitHub remote.

---

## What this is

AdonisLLM is a server you run on your own computer that lets you use local AI
models — the kind you download and run yourself, with nothing sent to anyone
else's cloud. It's built specifically for **Intel Arc graphics cards**, so it
runs the model efficiently on hardware most tools treat as an afterthought.

**Bring any model you've got.** Models come as downloadable files (the common
`GGUF` format); point AdonisLLM at one, load it, and see what it actually is
and what it can do — its size, what it's good at, how much it remembers at
once. Try a few, find the one that fits what you're trying to do, and get to
work. One server handles any of them; you don't reinstall a different app for
every model family.

**How it runs your model.** Under the hood, AdonisLLM can drive the same Arc
card two different ways — one engine built for raw speed, one built for
handling the trickiest model formats — and picks whichever fits the model and
the job. There's also a CPU-only mode for machines without a supported GPU,
and an experimental engine (Kaimera) that splits the work across both Arc
engines at once for an extra edge. You don't have to understand any of this to
use it — it's explained in full, with the measurements behind it, later in
this document.

**Give a model standing instructions.** A **ProSys** is a saved setup: one
main instruction (a "system prompt") plus a library of reusable text blocks
you can pull into it by name. Write it once — how you want a model to behave,
what it should know, what it should never do — and reuse it across sessions
instead of retyping it every time.

**The console.** Everything above has a point-and-click home at `/ui` in your
browser: browse and download models, load one, chat with it, build a ProSys,
and watch it run. (The console's exact page layout is being redesigned; see
the note under *The console* below — this section describes what it DOES, not
what it currently looks like.)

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
estate range). Children occupy 11510-11514: the SYCL child, Vulkan 11511,
Kaimera's pair 11512/11513, and the CPU lane 11514.

---

## Part II — Operating it

### Start / stop
```bash
adonisllm serve               # foreground -> http://127.0.0.1:11500
```
Console: **http://127.0.0.1:11500/ui** · Swagger: `/docs` · Health: `/health`.
Shutdown reaps every child process — no orphans. On boot, interrupted
downloads resume automatically.

**As a real service.** `packaging/adonisllm.service` is a systemd **user** unit
(`Restart=always`); install it per [docs/INSTALL.md §9](INSTALL.md#9-run-as-a-real-service-systemd)
and manage it the normal way: `systemctl --user start|stop|restart adonisllm`,
`journalctl --user -u adonisllm -f` for the live log. The server also shows in
ps/top as `adonisllm-server` (never a generic process name).

**Stopping it.** Use the console's **Restart** and **Shut down**, or
`systemctl --user restart adonisllm` / `stop adonisllm` under the systemd unit
above.

### The console
> **PENDING — a UI redesign is in progress (card+bar layout across all pages).
> The page list and layout below are from before that redesign and are known
> stale; this section is held, not refreshed, until the new console ships, so
> fixing it now would only make it stale again. Treat everything under this
> heading as historical until that note is removed.**

A side rail of five pages. This replaced the 2026-09-15 tab layout when
bindings were retired (see *Model ID and preferences*):

| Page | What lives there |
|---|---|
| **Chats** | The conversation, full height, with the model's reasoning streamed into its own collapsible block. |
| **Models** | The on-disk registry, the model card, and the **Start dialog**: engine, context with the measured sizer, and the model's own preferences, each with its own **Remember for next load** tick. |
| **ProSys** | The prompt web: the ProSys library, the reference map, the editor, and per-ProSys sampler defaults. Reachable with nothing loaded. |
| **Activity** | The model / server / per-child log tail, full height. |
| **Speed test** | The standard bench — one real prompt, timed (see *The standard bench*). The page shows speed only; answers are judged on the Model test. |

The page lays out for a phone as well as a desktop (2026-09-24). It had no phone
layout at all before: at 375 px the fixed columns left the ProSys pane 145 px
wide, rows ran off the right edge, and a tap landed on nothing.

### Getting models
Through the API — the console no longer carries a download screen:
`POST /admin/models/search` `{query}` · `POST /admin/models/files` `{repo_id}` ·
`POST /admin/models/download` `{repo_id, filename}` · progress at
`GET /admin/models/downloads`. Jobs persist in `run/downloads.json` and
**survive server restarts** (kill-mid-download verified). Gated repos need an
HF token, kept server-side in `.env`.

### Loading
`POST /admin/models/load`:

| field | meaning |
|---|---|
| `model_id` | id from `GET /admin/models` |
| `engine` | `auto` (router decides, reason returned) · `llamacpp_sycl` · `llamacpp_vulkan` · `kaimera` · `llamacpp_cpu` |
| `ctx` | context window override |
| `cache_type_k/v` | KV quant (default q8_0 — part of the generation contract, see D6) |
| `draft_model` | speculative decoding draft |
| `pooling` | embeddings pooling override |
| `reasoning_format` | `<think>` handling (default auto) |
| `reasoning` | `on`/`off`/`auto` — flips the template's thinking switch (Qwen/DeepSeek) |
| `reasoning_effort` · `reasoning_budget` | effort `minimal`…`max`; budget in thinking tokens (`-1` = no limit, `0` = answer immediately) |
| `model_id` = `"last"` | restore the last-loaded model **with the settings it had** (engine, ctx, KV…) — one explicit call brings the session back after a restart |
| `chat_template` / `chat_template_file` | template override (bare names resolve against the 70-template library) |
| `force` | bypass the VRAM guard |
| `model_id_as` | the Model ID apps ask for; blank = the file's own id |
| `prosys` | the ProSys this model answers with (`"none"`/`""` = none) |
| `memory` | the memory store it recalls from and records to (`"none"`/`""` = none) |
| `manage_context` · `reserve_tokens` | keep the conversation inside the window; how much of it is pinned for the instructions (see *Managed context*) |
| `remember` | `{"prosys": true, …}` — which preferences to keep for next time |

**Fill-in order.** A field the request leaves unset is filled from the model's
saved preferences, then its alias settings, then what it was last loaded with,
then defaults.

The VRAM guard refuses over-budget loads **showing its arithmetic**. The
response carries `routing_reason` (citable) and `fallback_errors` (verbatim).
A load also refuses to start on a port another process holds — naming the PID
— because a health probe against a foreign listener would fake a success.

Unload: `POST /admin/models/unload` `{engine}` (omit engine = everything).
Cancel a stuck load: `POST /admin/engines/cancel`.

### Model ID and preferences
Operator law, 2026-09-19: *"No binding. No more of that bullshit. It saves to
whatever i save it to."* There is no table mapping names to prompt systems or
memory stores any more. **A model carries its own preferences**, set in the
Start dialog before it starts:

- **Model ID** (`model_id_as`) — the name apps ask for. Blank = the file's own
  id. It must be unique only among the models **currently loaded**; the same ID
  may be saved on several models and reused over time. A clash is refused:
  *"Unique ID already loaded. Please choose another ID or leave blank to load."*
- **ProSys** — the prompt system it answers with. A ProSys is owned by nothing:
  two models may use the same one at once.
- **Memory** — the store it recalls from and records to.
- **Managed context** and its **reserve** — see *Managed context*.

Each has its own **Remember for next load** tick. Ticked, the value is saved in
`model_prefs.json` and comes back next start; unticked, it is removed and the
field starts empty. Presence in the file *is* the remember flag — there is no
separate switch to drift out of sync. `GET /admin/models/prefs` returns what
every model carries.

**Aliases remain** as plain routing anchors: `POST /admin/aliases` points a
purpose-name ("coder") at a model, optionally `hot_swap`, and an alias can carry
load settings (below). "MAIN" and "auto" resolve to the sole loaded model while
unassigned; with two loaded that is an honest 409 listing the candidates.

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
records to; `"none"` switches memory off for the turn even when the model was
started with a store (see *Memory stores* below).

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
Loaded + local models as OpenAI cards, alias roles included.

### Admin surface
`/admin/hardware` (Arc detection + dispatch profile) · `/admin/engines`
(live state: loaded model, loading flag, idle seconds, `last_error`,
`last_decision`) · `/admin/engines/{name}/clear_context` (start the
conversation over without reloading) · `/admin/models` (registry) ·
`/admin/models/card` · `/admin/models/hf_card` · `/admin/models/template`
(inspect a model's embedded template) · `/admin/models/prefs` ·
`/admin/models/params` · `/admin/models/vram` · `/admin/chat_templates`
(browse the 70-template library) · `/admin/params/meta` ·
`/admin/context/folds` · `/admin/bench/prompt` · `/admin/bench/grade` ·
`/admin/alerts` · `/admin/logs` (+ `/admin/logs/export`) · `/admin/loadavg` ·
`/admin/settings` · `/admin/api_keys` · `/admin/server` ·
`/admin/server/restart` · `/admin/shutdown`.

The system-prompt preset library (`/admin/prompts`) is gone: a system prompt
belongs to its ProSys and never transfers to another.

---

### ProSys — the prompt reference system
A **ProSys** (prompt system) is a named workspace: one starter system prompt +
a library of named reference blocks, stored as plain files under
`projects/<name>/`. The console says ProSys; the API paths and the folder keep
their original name, `projects`. Any prompt may embed `[[ref-name]]`; the
server expands references **at request time, recursively** (refs may contain
refs; cycle-safe, depth 16, 512KB cap) in the system prompt and in every
message. Unknown names remain verbatim — a visible broken wire, never a silent
deletion. Ref deletion moves the file to `.trash/`, never destroys it.

API: `GET/POST /admin/projects` · `GET /admin/projects/{name}` (+ `/map`,
`/params`) · `POST .../system` · `POST .../refs` · `POST .../refs/{ref}/move` ·
`POST .../refs/{ref}/retire` · `DELETE .../refs/{ref}` · `POST .../expand`
(preview with used/unknown/cycles report).

**Which ProSys a request gets.** Explicit request value > the ProSys the model
was started with > none. A request names one with `x_adonis_project: "<name>"`
(or the `X-Adonis-Project` header) — chat AND raw completions. **None is always
first-class:** `"none"` or `""` on the request force-disables even the ProSys
the model was started with. Nothing is ever forced on a system that arrives
already designed.

**The network map.** The console's **ProSys** page opens a ProSys as a
living graph: nodes for the system prompt and every reference, curved lines
showing what plugs into what, a draggable layout that wraps to the width of the
canvas. A `[[name]]` that doesn't exist yet is a **red dashed wire to a red
node — click it, write the content, Save, and the wire heals**. Select a node
to edit it in place or insert it into the system prompt.

The ProSys page is reachable with **nothing loaded**. (Until 2026-09-15 the
prompt web lived in an overlay that only opened when a model was already up.)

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

**Editor clients.** VS Code-family extensions can set custom HEADERS but
cannot add custom JSON body keys, which put the `x_adonis_*` knobs out of
their reach. Each therefore has a header fallback — `X-Adonis-Autoload`
(accepting `true/false/1/0/yes/no/on/off`), `X-Adonis-Project`,
`X-Adonis-Store`. The BODY still wins; the header is only consulted when the body
left the field unset. `X-Adonis-Autoload` can only turn autoload ON, since
its body default of `false` is indistinguishable from "unset".

**An alias can carry load settings.** An alias is a handle an app calls, so
it can define a role — not just WHICH model, but at what context:

    "NEOCODE": {"model": "…", "opts": {"ctx": 98304}}

`POST /admin/aliases/<alias>/opts` with load options (`ctx`, `gpu_layers`,
`cache_type_k/v`, `draft_model`, `pooling`, `reasoning*`, `chat_template*`);
`{}` strips them. Every path that brings the model up honours them — autoload,
the UI, any client — and an explicit value in a load request still wins.
Repointing the alias keeps its settings, because they define the role.
Without this, autoload fell back to `default_ctx` (32768), so a client
configured for the larger window failed the moment anything reloaded.

### Aliases are anchors — nothing is reserved (2026-09-15)
An alias is **only an anchor tying a model to whatever app is looking for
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

### Eager vs lazy is priced on the ProSys, not the name count (2026-09-15)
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
explicit request → **the model's saved preferences** → alias settings →
**the model's last-used settings** → defaults. The remembered set covers every load flag the console offers,
`reasoning_effort` and `reasoning_budget` included (both were offered, applied
on Load, and then silently dropped on the next reload until 2026-09-15). A reload therefore comes back the way it was instead of silently
falling to `default_ctx`. `model_id: "last"` reloads the previous session in one explicit call — the
explicit-load law is untouched; nothing loads by itself.

Renaming or removing an alias keeps every other alias's settings intact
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

### Memory stores
Operator design, 2026-09-12, verbatim: *"create assignable stores for
adonisllm. so when a model id is applied - its linked to its own memories no
matter who wore them last."* Since bindings were retired (2026-09-19) a store is
chosen the way a ProSys is: it is one of the **model's own preferences**, set in
the Start dialog and optionally remembered for next time.

What it holds — plain files under `stores/<store>/`: `memories.jsonl` (one
memory per line), `settings.json` (`recall`, `recall_chars`, `record`), and
`.trash/memories.jsonl` (forgotten memories, never destroyed). Two kinds of
memory: a **note** written on purpose ("remember this") and an **exchange**
recorded automatically after each turn — what was said, what was answered, and
which model answered.

At request time the server **recalls**: the newest `recall` memories plus up
to `recall` older ones that share words with the latest user message (word
overlap, no regex, glue words ignored), in time order, trimmed oldest-first to
`recall_chars`. The block is **merged into the request's system message** (or
becomes it, when there is none) — strict templates (Qwen3.5, Nemotron) refuse a
second system message, so one is never added. The model log's intake line says
`memory <store> (N recalled)` and the recorded exchange is logged as
`· memory <store>: +1 exchange (<model>)`. Raw `/v1/completions` carries no
messages and therefore no memory.

**Which store a turn uses:** explicit `x_adonis_store` (or `X-Adonis-Store`) >
the store the model was started with > none; `"none"` force-disables memory
for one request. **None is first-class** — a model started with no store
remembers nothing.

API: `GET/POST /admin/stores` · `GET /admin/stores/{name}?limit=` ·
`POST .../memories {text, tags?}` (a note) · `DELETE .../memories/{id}`
(forget → trash) · `POST .../settings {recall, recall_chars, record}`.

Not built yet, deliberately: model-distilled memories (a summarising pass
costs a generation on a shared GPU) and embedding recall (`/v1/embeddings`
exists; a second loaded model costs VRAM) — see BUILD_MANIFEST.

### Managed context — instructions are never rolled away
Operator spec, 2026-09-22: a tick at load that keeps a model working on a full
window instead of failing, while reserving enough of it that the model never
*"forgets its job/truncates its own instructions."*

The window is two parts:

    [ reserved — the head, pinned, never rolled ][ rolling — everything else ]

The head is the system prompt **as the chat template renders it, tool schemas
included**. Three layers keep a conversation inside the window, cheapest first:
(a) mid-generation, the child's own context shift, pinned so it never discards
the head; (b) between requests, old tool results are condensed into a short
state note; (c) between tasks, an explicit boundary — never a guess.

The reserve is **measured on the rendered prompt**, not the raw text: llama.cpp
counts rendered tokens, so a reserve sized on raw text comes out short and the
back of the instructions rolls away with no error at all. Measured on a live
child: a 17-token system prompt renders to 35 tokens. Tool schemas widen the gap
far more — on a 66-tool assistant they are four fifths of the head.

Load fields: `manage_context` (the tick) and `reserve_tokens` (`"auto"` =
measure the rendered head, or a number you choose; absent means auto, never 0 by
accident). `GET /admin/context/folds` shows what each managed model has folded
away and what the notes say; `POST /admin/engines/{name}/clear_context` starts
the conversation over without reloading the model.

### The standard bench
Operator, 2026-09-19: *"create a test prompt that matters both in input and
output."* The console's **Speed test** page runs it (`GET /admin/bench/prompt`,
`POST /admin/bench/grade`).

- **Input that matters** — ~1,500 tokens of real code. Short prompts do not
  measure prefill; fixed per-request overhead dominates (measured: a 27-token
  prompt reported 46.9 tok/s on a lane that really runs 467).
- **Output that matters** — the task cannot be answered in a sentence: the
  model must hold the whole file, find the one real defect among three
  plausible decoys, and answer in a fixed shape.
- **The Speed test page shows speed only** (operator, 2026-12-25: *"its not the
  speed test's job to see if the model is right or wrong"*): reading and writing
  in tokens a second and words a second, the wait for the first word, how much
  of the prompt was already held, and where the time went. The first run of a
  press is read cold so reading is really timed. The page warns when the engine
  still holds earlier conversations, because writing reads across everything it
  holds. Whether an answer is right is judged on the Model test.
- **The grade route still exists** (`POST /admin/bench/grade`) for callers that
  want the standard prompt's answer scored; the page no longer calls it. Grading
  is containment, no regex.

### The Model test
Operator, 2026-12-06: *"Create a new test system of ProSys Notes ... Make it
rigorous and difficult."* The console's **Test Model** page puts a loaded model
through 113 items in 13 sections and says what it is good and weak at. The test
is "as rigorous as Rozi's system but watered down" (operator, 2026-12-25) and it
tests an offline model's capability, under his fair-chance rule (2026-12-26):
*"Yes the test is supposed to be hard, but if you don't define actions, rules,
expectancy correctly, then you are being maleficent."*

- **Its mind is one ProSys**, `projects/ProSysTest/`: a made-up island railway
  in 42 notes, so no model can answer from what it already knows. The starter
  states the standard, *"The OVR has zero tolerance for error. An answer or a
  request with one detail wrong is a failed one"*, then eight rules. How answers
  are written (`rules-format`), how a passenger's request is carried out
  (`rules-requests`), and how desk work is done (`desk-rules`,
  `desk-standing-orders`) are notes in that ProSys: an instruction the model
  must follow lives in its mind, never only on a line after a request
  (operator, 2026-12-25: *"How is the model to know what to ... do if its
  instructions aren't in its ... mind?"*).
- **Sections:** questions 22 and arithmetic 8 (eight options each, one right);
  coding 10 (the code is really run); tools 10; railway actions 13; memory 5,
  spreadsheets 7, corrections 4, chains 5, events 6 (a working desk every call
  really changes, read afterwards step by step); vision 6, markers 11,
  puzzles 6.
- **Railway actions are strict.** A reply with no tool call is refused and sent
  back, up to three times. A price or refund must be exactly a result the
  calculator gave in that job; the refusal says what the calculator has given,
  or that it was never called. A payment of 0 pence is answered as nothing to
  pay (call decline). Any action the key does not ask for scores the job 0.
- **Runs.** `POST /admin/modeltest/start` (`engine`, `suite`, optional `items`
  such as `"A01,A14"`), `GET /admin/modeltest/status`, `POST
  /admin/modeltest/stop`. Sampling: seed 1234 for the first reply of a job, one
  more for each reply after it, so a retry is not a replay. Every finished run
  is saved in `run/modeltests/` and joins that exact model's earlier results
  (the newest answer to each item counts).
- **What "Following format" measures:** that a letter and a Sources line were
  written, or that a well-formed known tool was called. It is not a measure of
  following instructions.
- **One run does not judge.** The same model on the same 13 railway jobs has
  scored 1 to 4 from run to run (measured 2026-12-26).
- **The key** is `adonisllm/brain/modeltest_bank.py` and
  `tests/prosystest/QUESTIONS_AND_KEY.md`; neither is ever delivered to a model.
- No regex anywhere in the test code.

---

## Part IV — The engines

**Remote engine (optional).** Runs models on another computer's card over SSH. It exists
only when `ADONIS_REMOTE_HOST` is set in `.env`; its name comes from `ADONIS_REMOTE_NAME`
and `/admin/engines` marks it `"remote": true`. Settings: [INSTALL.md §7](INSTALL.md#7-configuration).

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

**The CPU lane — `llamacpp_cpu`.** A fourth engine runs a model entirely on the
processor (`-ngl 0 --device none`, 16 threads by default, `threads` per load),
on its own child port, so it can sit beside the GPU engines. It holds no VRAM
and the VRAM guard skips it. It uses the GCC/Vulkan build for robustness over
peak, with OpenMP's passive wait policy. **Measure it on a quiet box:** the
first reading here put the SYCL build 7× slower, and the cause was the seismic
fleet loading the machine, not the build — re-measured quiet, it reversed.
Intel's OpenMP runtime spin-waits and collapses under contention.

### Kaimera
One logical engine, two children: SYCL prefills, the conversation crosses the
backend boundary, Vulkan decodes. v0 = slot save/restore via file. **v2 =
zero-copy dma-buf** for the handoff (Level-Zero export →
`VK_EXT_external_memory_dma_buf`): handoff file 63,701,084 B → 13,916 B
(4,578×), 5/5 byte-identical, warm 2.68–2.76 s vs 3.32 s SYCL-only.

**v3 = one model in memory, shared by both runtimes.** The Vulkan child imports
the SYCL child's **weights** and, since 2026-09-18/19, its **KV cache** as its
own storage — one weight copy and one KV cache on the card instead of two of
each. Tensors are bound by name; a half-shared load refuses rather than fall
back. Both children run two slots over the one cache, so a side request no
longer evicts the main conversation, at no extra KV memory.

Measured in the app (Ternary-Bonsai-27B, q8_0 KV): **208,896-token context,
all resident, 15.36 GiB**; needle retrieval correct across a long handoff
(13.4 s, was 92.6 s) and a 60,627-token prompt (SYCL 391 tok/s, then the decode
child evaluates 1 prompt token). At 184,320 with tools, a main chat interrupted
by side requests returns in 1.6–3.1 s (was 17 s). Hybrid/recurrent models
(the Qwen3.5 family) work because the prefill child stops one token short — a
recurrent state cannot step back a token. Every handoff is audited from the
decode child's own prompt count (`HANDOFF MISSED` past 32 tokens).

**Not yet run on the shared build:** streaming responses, tool calls through a
real editor client, embed/rerank under the shared lock, multimodal, the v2
byte-identity gate, 204K with two slots, three or more live conversations, and
a soak.

Switches: `KAIMERA_V2=1` (v2 handoff) · `kaimera_shared_weights` /
`KAIMERA_V3=1` (v3 weights + KV) — **off by default**. Build notes,
measurements and the full gate list: `kaimera_v3/README.md`.

**Auto-engage**: each request is token-counted; <600 tokens (measured
break-even) skips the handoff, ≥600 engages it. The decision is recorded in
`/admin/engines.last_decision`. **v1 concurrency**: per-child locks — safe
concurrent requests, prefill of N+1 overlaps decode of N. Measured verdict:
no speedup at ≤8B on one card (contention ≈ overlap); the claim is
correctness, not speed. Under v3's shared KV both rules change: every request
is prefilled on SYCL (no threshold), and one lock covers the request, since
both children write the one cache.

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
| `systemctl --user start adonisllm`: unit not found | the unit is transient; stopping removed it | run `adonisllm` |
| 409 "Unique ID already loaded…" | another loaded model already answers to that Model ID | choose another ID, or leave it blank |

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
| kaimera_v3/README.md | v3: shared weights + shared KV — build, measurements, gates |
| docs/INSTALL.md | build recipes (SYCL toolchain traps included) |
| docs/RESEARCH_FINDINGS.md · MATRIX_BENCH_REPORT.md | archived research + raw matrices |

*Established 2026-09-01. Last refreshed 2026-10-04 against the code at
`7c29ae3`. Maintained under the same-commit discipline: a
behavior change lands with its documentation or it does not land.*
