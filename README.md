<div align="center">

<img src="docs/screenshots/adonisllm-icon.png" alt="AdonisLLM" width="170">

# AdonisLLM

### A server-first, Intel Arc-native, OpenAI-compatible LLM inference engine

*Multi-engine, fully parameterized, any-model — built for Arc from the first line.*

![Platform](https://img.shields.io/badge/platform-Intel%20Arc-0071C5?style=for-the-badge)
&nbsp;![API](https://img.shields.io/badge/API-OpenAI--compatible-412991?style=for-the-badge)
&nbsp;![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?style=for-the-badge)
&nbsp;![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-3fb950?style=for-the-badge)

<br>

<img src="docs/screenshots/console-models.jpg" alt="The AdonisLLM console — a model loaded and running on an Intel Arc A770" width="840">

</div>

Bring any model you've got. Drop it in, see what it actually is and what it
can do, and find the one that fits what you're trying to do — then get to
work. No separate app per model family, no reinstalling a different stack to
try the next one: one server, any model, hit the ground running.

© 2026 Adonis Carcamo. Free for noncommercial use; commercial use needs a license — see [LICENSE](LICENSE).

---

## A note from Adonis

In these hard times where I can't even afford to get groceries most of the time,
I still felt compelled to give. Here is my gift you all - a compilation of things
i learned how to create along my journey to somewhere. The Intel community has
been well underserved for a long time but today is the day when all that changes.
Just read the docs, get yourself familiar, I tried to make it as simple yet
powerful as possible. Plus i make a new engine hybrid called Kaimera you'll
probably love! There may be some bugs here and there but fear not - i'll get to
them. This has been a passion project of mine over the course of this last year.
Have fun. I really cannot wait to see what good this will do for many of you.

P.s. I'm not kidding about being broke. I'll always be working on this for the
"little guy" but as we all know - good deeds don't pay the bills. If you could
please help support me and my family through this hardship - i promise you this
thing is only going to get cooler. Cashapp **$thereisnofork** - seriously,
anything helps. Thank you all for taking a look. I'll see you all around.

---

> **The canonical reference is [docs/OFFICIAL_ADONISLLM_DOCUMENTATION.md](docs/OFFICIAL_ADONISLLM_DOCUMENTATION.md)** — operate, integrate, troubleshoot. This README is the front door.

## Requirements / reference system

**GPU — Intel-first.** Built for and tested on **Intel Arc** discrete GPUs
(Alchemist A-series — A770/A750/A580/A380/A310 and their mobile variants).
Battlemage (Arc B-series) is in the hardware-detection table but **expected to
work, not verified** on real silicon yet. There is no CUDA engine (see
[docs/ADONISLLM_FLEET_OFFICIAL.md](docs/ADONISLLM_FLEET_OFFICIAL.md) for what
runs where) — an Nvidia or AMD card still works through the portable Vulkan
and CPU engines, just not at Arc-native speed. A CPU-only fallback engine
exists for machines with no supported GPU at all.

**OS.** Linux, Ubuntu/Debian-family (developed and verified on Ubuntu
24.04-family; other distros with a current kernel + Mesa/oneAPI packaging
should work but aren't verified).

**Python.** `>=3.11` ([pyproject.toml](pyproject.toml) — this is the real
floor the package enforces, not a suggestion).

**Full install** (AdonisLLM installs as one complete system, so set up the
toolchain for every wired engine below — see
[docs/INSTALL.md §1](docs/INSTALL.md#1-gpu-prerequisites) for the exact
packages):
| Engine | Needs |
|---|---|
| `llamacpp_vulkan` | Vulkan loader + a Vulkan-capable GPU driver — no oneAPI. Portable to any vendor. |
| `llamacpp_sycl` | Intel oneAPI Base Toolkit (SYCL/Level-Zero) — Intel Arc only. |
| `llamacpp_cpu` | Nothing beyond the Vulkan build tools — runs on the processor, no GPU needed. |
| `kaimera` | Both of the above (it drives a SYCL child and a Vulkan child together) — Intel Arc only. |
| `openvino_ir`, `vllm_xpu` | Intel OpenVINO / IPEX-XPU runtimes — **planned lanes, not yet wired** (see Engines table below). |

**RAM / VRAM / disk.** Sized by the model you load, not a fixed number:
your Arc card's VRAM must hold the model's weights plus its context window —
the server's load guard computes this from the model's own GGUF metadata
before loading and refuses (with the arithmetic shown) rather than crashing.
As a real, measured reference point: a 16GB Arc A770 has co-served a 20B MoE
model **and** a 1B assistant at once. System RAM beyond a few GB is mainly for
the OS, Python, and model-file caching, not inference itself. Disk: plan for
each GGUF model file's own size (quantized 7–8B models commonly run
4–8GB; larger/less-quantized models scale up accordingly) plus headroom for
downloads-in-progress.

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
scripts/build_kaimera_v3.sh     # the kaimera engine (shared weights + shared KV)
adonisllm serve                 # http://127.0.0.1:11500
```

Web console at `/ui` (HuggingFace browse-and-download, model cards, explicit
load with engine choice, playground with the full parameter panel). Any OpenAI
SDK works against `http://127.0.0.1:11500/v1`.

Full guide: [docs/INSTALL.md](docs/INSTALL.md).

## The console

A self-teaching web console at `/ui` — browse and download models, load one with the
engine of your choice, chat, build a ProSys, and watch it run.

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/screenshots/console-models.jpg" alt="Models page"><br><b>Models</b> — load, nickname, hot-swap; the running model owns the controls.</td>
    <td width="50%" valign="top"><img src="docs/screenshots/console-chat.jpg" alt="Chat page"><br><b>Chat</b> — the full sampler panel one click away.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/screenshots/console-prosys.png" alt="ProSys page"><br><b>ProSys</b> — standing instructions for a model: one starter plus reusable blocks that link to each other.</td>
    <td width="50%" valign="top"><img src="docs/screenshots/console-tests.jpg" alt="Tests page"><br><b>Tests</b> — a model test that judges answers, a speed test that shows speed only, and the Kaimera probability drive.</td>
  </tr>
</table>

### Loading a model

Pick a model, pick where it runs, and press Start. The load window holds that model's own preferences:

- **Model ID** — the name your apps ask for. Leave it blank and the file name is used. A blank you leave
  on purpose stays blank.
- **ProSys** and **Memory** — the standing instructions and the notebook this model works with.
- **Manage context automatically** — keeps the model inside its window instead of refusing when a
  conversation fills it. Its instructions are pinned and never rolled away; the older part of the
  conversation is shortened as needed.
- **One "Remember for next load" box.** Ticked, everything above comes back next time. Unticked, the next
  load starts blank.

## The Tests page

### Model test

A 113-item test that judges what a model can actually do, taken under a ProSys of its own (a small railway's
rulebook plus an enquiries desk), so every instruction the model needs is in its notes and never tacked onto
the request. A model that cannot see pictures takes 92 of the items.

| Section | What it asks |
|---|---|
| Questions | answers that are in the notes, including two buried in long notes |
| Arithmetic | sums, with a calculator offered |
| Coding | code that is run and checked |
| Tool use | pick the right tool and fill it in correctly |
| Railway actions | sell, refund, radio or refuse, by the rules |
| Memory | save, update and delete what the desk remembers |
| Spreadsheets | read and change rows, with totals |
| Corrections | fix something that was entered wrong |
| Multistep chains | several tools in the right order |
| Events | something goes off (a stock alert, a cancelled appointment, a door alarm): does it do the right thing |
| Vision, Markers, Puzzles | reading pictures, following exact formats, solving checks |

- **The desk is real.** Memory, two spreadsheets, a schedule, contacts and messages: every tool call changes
  it, and a job is marked step by step from the state the desk ends in. No tool call scores nothing.
- **Each section runs easy to hard**, so you can see where a model falls off.
- **A notice tells you how much context the test needs** and whether the loaded model has it.
- **Stopping keeps everything answered so far.** A stopped run stays on screen with a Continue button.
- **Retest any part and the whole test updates.** Every finished run joins that exact model's earlier
  results (matched by the file itself, not its name) and the scores are worked out again.
- **Right-click a saved test to delete it.** Results can be saved as a PDF.

### Speed test

One standard prompt, run three times with the first thrown away. It shows tokens a second and words a
second, the wait for the first word, how much of the prompt the engine already had in memory, and where the
time went between reading and writing. It shows speed only; whether an answer is right is the model test's
job.

## Engines

| Engine | Role | Status |
|---|---|---|
| `llamacpp_vulkan` | speed lane (dense models) | ✅ verified on A770 |
| `llamacpp_sycl` | capability + prefill lane | ✅ verified on A770 |
| `kaimera` | cross-backend split — shared weights + shared KV, one model copy + one KV cache on the card | ✅ v3 working (verified on A770) |
| `openvino_ir`, `vllm_xpu` | serving/training lanes | planned |

`auto` walks the preference chain with capability rules first, VRAM guard
always, and falls through runtime failures with the reason reported.

## Tools

A loaded model can *do* things, not just talk. On the ProSys page, **Tools** slides in a sidebar with two
tabs: **Assigned** (what this ProSys's model is offered) and **Shared** (the shelf every ProSys can reach).

- A tool is one Python file with one function of the same name. Its card — name, what it does, its inputs —
  is written from the function itself.
- A ProSys is given a shared tool by naming it in a note, the way it links a note: `[[tool:read_file]]`.
- **Starter tools:** `vault`, `read_file`, `write_file`, `list_folder`, `search_files`, `run_command`,
  `read_page`, `time_now`, `calculator`, `make_tool`.
- **Vault** is the permanent first tool: a ProSys's keys and logins, sealed with a password. A model sees key
  names, never values; a tool is handed a key only while it runs.
- **`make_tool`** lets the model build its own tools from chat. A tool it makes is real and usable at once.
- Tools carry tags, and the tags sort them into **drawers**. A lazy-loaded ProSys hands the model a short
  list of drawers and two tools (`list_tools`, `use_tool`) instead of one card for every tool. A tool with
  no tag goes in the drawer "other".
- Tools run on the server with the machine's full reach. Assign `run_command` and `make_tool` only to a
  ProSys you would trust with a terminal.

Your own tools live in `tools/` (shared) and `projects/<name>/tools/` (one ProSys's own).

## Giving a local model a fair chance

A local model reads everything you put in front of it, on every message, and has no way to skim. Text it
does not need for the job at hand is not free: it makes the model slower and it makes it wrong more often.
This is the single biggest thing a serious user can get right, so here is how AdonisLLM handles it and what
to do about it.

**What a model carries on every message.** A ProSys's starter page, plus every note it links with
`[[name]]`, plus every note *those* link, is handed to the model whole on every message, as long as it all
fits in a quarter of the model's context window. If it does not fit (or you tick **Lazy load** on the ProSys
page), the model gets the starter and a list of note names instead, and opens the notes it needs.

**What to do.**

- **Link only what every job needs.** Rules, formats, the facts used all the time.
- **Name long background without linking it.** Write "the procedures are in the note operations-manual"
  with no brackets. The note stays out of the model's way and the model opens it when a question calls for
  it. Manuals, histories, archives and long reference tables belong here.
- **Keep instructions in the ProSys, not in the request.** A model follows what is in its notes far more
  reliably than a rule tacked onto the end of a message.
- **Give it a window that fits.** The Tests page shows how much context a test needs and whether the loaded
  model has it. Each answer needs room on top of the notes.
- **Do not hand it a pile of tools.** Tag your tools so they sort into drawers; a lazy-load ProSys then
  hands the model a short list of drawers instead of every tool card (see Tools above).
- **Read the map.** The ProSys page draws every note and its links. A long note hanging off the starter is a
  note the model reads on every message.

**What we measured on our own test.** The model test's ProSys was 7,214 words. The fare rules a ticket job
needs were 456 of them. Two long background notes (a staff manual and a history, 2,195 words together,
almost a third of everything) were linked, so a 9B model carried them on every ticket job, and one ticket
took five minutes. Those two notes are there to test finding a fact in a long text; they had no business
being in front of the model while it sold a ticket. If our own test can make that mistake, so can your
ProSys.

### Two things that cost speed without telling you

Both were found on our own system, by measuring.

**Put what changes last, and keep it short.** On the Qwen3.5 family the engine cannot go back to any point
in what it has read; it can only go back to a snapshot, and those are taken just before the end of a prompt.
So a prompt whose early part changes is read again from the top.

| What changed in a 14,000-token prompt | Read again |
|---|---|
| One note, with the notes inside the system prompt | all of it |
| The last note, after the head and notes were each read as their own step | 3,717 tokens |
| The first note, same preparation | 5,540 tokens (the head never re-read) |

The rule for anyone building on the API: what never changes goes first, what changes goes last, and a
standing head is worth reading once on its own before the conversation starts.

**Check how your SYCL build was compiled.** 16-bit maths on the card is a compile setting
(`-DGGML_SYCL_F16=ON`), and a build made without it reads at about half speed with no warning. On the
reference card, the same model and the same batch read at 822 tokens a second with it off and 1,645 with it
on. The scripts in `scripts/` set it; a build you configure by hand might not. To check one:

```bash
grep GGML_SYCL_F16 vendor/llama.cpp/<your-build-folder>/CMakeCache.txt
```

Batch size matters too: the same read ran at 1,685 tokens a second at batch 512, 2,060 at 1024 and 2,215 at
2048. A bigger batch needs more card memory, which is why Kaimera's reader uses 512.

## Coming soon

Planned, not yet shipped — listed so you know where this is headed, not as
things that work today:

- **Browser driver** — the model goes online straight away. AdonisLLM will ship
  with the RZBrowse bridge + extension (Chrome-family browsers) so a loaded
  model can navigate and act on the web.

## Measured on the `xe` kernel driver (Arc A770)

Public numbers for the A770 on the `xe` kernel driver are thin, so here are
ours. This machine runs the card on `xe` (not `i915`) and every figure below
was measured on it. Each line says when it was taken.

**The stack.** Intel Arc A770 16GB (Alchemist / DG2) on the `xe` kernel
driver, i9-12900K, Linux kernel 7.2.15, Mesa 26.3.3 (ANV, Vulkan), Intel
compute runtime 26.44.40734.11 (Level Zero / SYCL).

**The card by itself** (2026-12-26, nothing else on the card):

| What | Result |
|---|---|
| Reading memory, 256 MB to 3 GB at a time | 417 – 431 GB/s, about 140 W, clock at 2,400 MHz |
| 16-bit matrix products | up to 94.9 TFLOPS at 225 W |
| 32-bit matrix products | 17.8 TFLOPS at the card's 230 W limit |
| One 1.07 GB 16-bit weight times 1 / 8 / 32 rows | 3.58 / 3.73 / 4.45 ms |

The clock: the driver asks for 2,400 MHz the whole time. The card delivers
2,000 MHz only while 16-bit matrix products run; 32-bit products and plain
reads stay at 2,400. On `xe` the clock is read at
`/sys/class/drm/cardN/device/tile0/gt0/freq0/act_freq` and the limit flags
under `freq0/throttle/`.

**A 9B model at Q4_K on the `kaimera` engine, 80,000-token window:**

| What | Result | Taken |
|---|---|---|
| Reading a cold prompt of about 7,100 tokens | about 1,500 tok/s (4.5 – 4.75 s) | 2026-12-26 |
| Reading a cold prompt of 32,573 tokens | 1,428 tok/s (22.8 s) | 2026-12-26 |
| Reading, SYCL half alone, 7,913-token prompts | 1,586 – 1,596 tok/s | 2026-12-25 |
| Writing, one word a pass, 2,048 / 8,192 tokens held | 48.1 / 41.2 tok/s | 2026-12-26 |
| Writing, one word a pass, 32,500 tokens held | 33 tok/s | 2026-12-26 |
| Writing tool calls, three checked guesses a pass, 2,048 / 8,192 held | 121.5 / 109.8 tok/s, the same text as one word a pass in 96 of 96 replies | 2026-12-26 |
| Writing ordinary prose, two checked guesses a pass | 65.7 tok/s against 52.5 | 2026-12-26 |
| A 145-token tool call through the server's front door | 102 – 105 tok/s against 42.6 – 43.7 before | 2026-12-26 |

Same text, same setting, timed minutes apart, the card repeats itself to
within 0.54% (2026-12-21).

## The evidence

| Document | Contents |
|---|---|
| [docs/INTEL_REPORT.md](docs/INTEL_REPORT.md) | The findings report: 16-model census, concurrency matrices, toolchain discoveries, research references |
| [docs/MATRIX_BENCH_REPORT.md](docs/MATRIX_BENCH_REPORT.md) | Multi-model × multi-engine matrix (24 combos) |
| [docs/KAIMERA_ENGINE.md](docs/KAIMERA_ENGINE.md) | Cross-backend disaggregation design + ladder |
| [docs/RESEARCH_FINDINGS.md](docs/RESEARCH_FINDINGS.md) | The locked research base (engines, Arc tuning, reuse map) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design + the dispatch-wall thesis |
| [docs/BUILD_MANIFEST.md](docs/BUILD_MANIFEST.md) | The work queue, honest state |

Raw benchmark logs are committed under `logs/` and reproducible via
`scripts/matrix_bench.py` and `scripts/census_bench.py`.

## API surface (v0)

OpenAI-compatible: `/v1/models` (incl. nickname cards), `/v1/chat/completions`
(SSE, tools, grammar, JSON-schema, full sampler set, per-token logprobs),
`/v1/completions` (legacy raw-prompt — NO chat template, for code tools and
continuation; `echo`/`suffix`/`best_of` refused with 400 rather than silently
ignored), `/v1/embeddings` (generative: last-token pooling; dedicated
embedders auto-detected with native pooling — measured: SYCL +48% on batch,
Vulkan best single-shot), `/v1/tokenize` + `/v1/detokenize` (the loaded
model's own tokenizer), `/v1/rerank` (Cohere/Jina convention; rerankers
detected by their own cls.* classifier tensors, routed to the SYCL batch
lane). Chat and completions share one sampler-surface
definition, so the routes cannot drift on what they accept. Admin:
hardware/engines/models, HF search + per-file quant download, explicit
load/unload/cancel, nicknames CRUD + rename/hot-swap (`/admin/aliases`),
chat-template browser (`/admin/chat_templates`), server info. Swagger at `/docs`.

**Try it** — with a model already loaded (console `/ui`, or `POST /admin/models/load`):

```bash
curl http://127.0.0.1:11500/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say hi in one word."}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11500/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Say hi in one word."}],
)
print(resp.choices[0].message.content)
```

`model` takes a model id, a nickname (`/admin/aliases`), or `auto` for the sole
loaded model. Any OpenAI SDK works the same way — just point `base_url` here.

Model correctness: a 70-template chat-format library; models shipping without
an embedded template get one selected automatically by **vocabulary
validation** — candidates whose control tokens the model's GGUF vocabulary
lacks are rejected as impossible; ties return *ambiguous* rather than a silent
pick; every auto-selection carries a citable reason. Reasoning models get
their `<think>` trace separated from the answer (`reasoning_content`), with a
per-request thinking on/off switch for families whose template supports it.

Reliability: certified by a two-wave hardening campaign — 384-generation soak
with zero failures, honest crash recovery, constrained-decode conformance on
both engines (INTEL_REPORT §7). Process honesty: children are reaped on
shutdown, and a load refuses to adopt a port it did not bind (naming the
squatting PID) — a health probe against a foreign process can never report a
load that did not happen.

**The prompt network** (operator design): per-project system prompts + named
reference blocks; `[[ref-name]]` expands server-side at request time,
recursively, for ANY caller via `x_adonis_project` — or automatically via
model↔project bindings (none always first-class). The 🕸 network map renders
the whole thing as a draggable graph where a missing reference is a red
dashed wire you click to create. **Auto-params**: knob suggestions from typed
sources (the GGUF's own embedded settings → repo config → trainer lineage →
vendor defaults), provenance cited every time.

The UI teaches itself: every knob hovers a nerd-truth → plain-language →
example card, and HELP carries HOW-TO/WHEN-TO guides (forcing output shape,
embeddings + the RAG recipe, chat vs raw completion, knob recipes by job,
tool calling, logprobs/tokenize).

## Third-party software

AdonisLLM is built on open-source software under permissive licences (MIT /
BSD / Apache / OFL) — every dependency, its version, and its licence are
listed live in the console's **About & credits** section (`/admin/about`,
reachable from Settings), read from each package's own installed metadata so
it never goes stale.
