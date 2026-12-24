# AdonisLLM — Fleet, Locations & Distribution (Official)

*The official, living record of this build. It states the PRESENT — what is built
and proven, and what is planned — and is written into as each piece lands. Design
detail lives in [ADONISLLM_FLEET_AND_LOCATIONS_PLAN.md](ADONISLLM_FLEET_AND_LOCATIONS_PLAN.md);
this is the status-of-record on top of it.*

Started 2026-12-21. Author: Claude (Opus 4.8), building to Adonis's design.

---

## Who this is for, and what runs where

AdonisLLM is made by an Intel/Linux enthusiast, for an underserved community —
people running local inference on Intel Arc and on Linux, who rarely get
first-class tools. That is the heart of the project.

But it is not Intel-only, where it can help it. Precisely which engine runs where:

- **Portable (Intel, AMD, Nvidia):** the **Vulkan** engine (`llamacpp_vulkan`, no
  oneAPI dependency) and the **CPU** engine. An Nvidia box joins the fleet and
  serves models through Vulkan.
- **Intel-only:** `llamacpp_sycl`, `openvino_ir`, `vllm_xpu` (oneAPI / Level-Zero /
  XPU), and **Kaimera** — the Arc-specific invention (cross-backend prefill/decode
  disaggregation on a single Arc GPU).
- **No CUDA engine yet:** AdonisLLM builds SYCL + Vulkan, so on Nvidia you get
  Vulkan speed, not native CUDA. A `llamacpp_cuda` engine is a possible future add
  for full Nvidia performance.

Kaimera is the Arc-native heart; the Vulkan and CPU lanes are the portable ones.

---

## The ethos: SEAMLESS SEPARATION

Every server is self-contained — its own models, its own ProSys notes — so a model
never waits on files or notes dragged across the network; the lines stay tight and
controlled. Yet the whole fleet feels like one: reach any server, see every
server's models, move models or ProSys between them on command. Separated
underneath, seamless on top.

---

## BUILT (live and proven)

### Model locations + Import — DONE (backend + console UI)
Bring models scattered across the computer into one place. Settings → **Model
locations**: add folders (each a row with a ✕, a "+ Add" to add another) or just
**Scan** — with no folders added it looks in the model homes it knows. Found models
show as a checklist (vision-tagged, with family · size · source); **Import** copies
the ticked ones into this app's own `models/` folder.

- **Copy, not move** by default (move breaks LM Studio / ollama and is destructive);
  a "move & reclaim space" toggle is opt-in.
- Each copy writes `<name>.part` and renames on completion, so a half copy is never
  seen as a finished model; a vision model's `mmproj` sidecar travels with it;
  imports show as jobs with live byte-measured progress and Cancel.
- Code: [models/locations.py](../adonisllm/models/locations.py); endpoints under
  `/admin/models/locations` in [server/app.py](../adonisllm/server/app.py); UI in
  the Settings cog in [ui/static/index.html](../adonisllm/ui/static/index.html).
- Proven live (code-load, no restart): scan found a seeded vision model + its mmproj,
  Import copied both into `models/` with exact byte accounting, source left intact.

---

### Peer model auto-surface — DONE (Phase 2)
Any AdonisLLM you enrol shows its models on this one's Models page, grouped under that
machine's name — generalising how the remote engine appears, with nothing hardwired to one
person's network.

- The peer list lives in `run/peers.json` and **starts empty**, so a fresh install
  behaves exactly as before until the owner enrols a peer (proven: empty list → model
  count and page unchanged). No IP, host, or user is baked into the code.
- Peers are read through a new light `/admin/models/brief` (static fields + cheap
  capability flags, no engine planning or `/props` calls) — fast (~0.16 s) and it does
  no side work on the peer. The heavy `/admin/models` is never the peer target.
- Peer models are **console view only**: they carry `remote_peer`/`loadable:false`,
  are tagged with the peer's name as their location, and are **not** added to
  `/v1/models` (which routes and loads), because a peer's file cannot be loaded here
  yet — remote load is Phase 4. The UI shows them with their capabilities and
  "on <machine> · view only for now", no Start button that would fail.
- A slow or down peer is skipped (short timeout, caught per peer); it never breaks the
  Models page.
- Code: [models/peers.py](../adonisllm/models/peers.py); `/admin/peers`,
  `/admin/peers/remove`, `/admin/models/brief` in [server/app.py](../adonisllm/server/app.py);
  UI guard in [ui/static/index.html](../adonisllm/ui/static/index.html).
- Proven live: a peer pointing at this server surfaced its 48 models grouped under its
  name, all marked view-only with no Start; `/v1/models` unchanged; empty list = no change.

---

## PLANNED (designed, not built — in dependency order)

0. **Master account = the EXISTING root of trust, reused.** AdonisLLM already has
   it (first-registered-device master, `pubkey.seal_to` / `signed_by`, `vault.seal`).
   No second master; the fleet signs/seals with the existing owner identity. Only a
   per-node key for unattended machine-to-machine auth is new.
3. **Remote Setup** — PARTLY BUILT. Its own Settings section with the friendly
   three-way SSH gate (Have SSH? / here's the checklist / not sure, try anyway) is
   built, plus a **read-only reach-check** (`/admin/remote/preflight`) that confirms a
   named host is reachable and speaking SSH without logging in, and **link-to-Self**
   (`/admin/remote/link`) that enrols a remote already running AdonisLLM as a peer
   (Phase 2). Proven live: preflight against a real SSH host returns its banner; an
   unreachable port returns a plain "is SSH open?" note.
   - **STILL OPEN — one real definition gap:** how the AdonisLLM code reaches a fresh
     remote (copied from this machine over the encrypted channel, pulled from a public
     release, or an installer URL) is an owner decision that sets the security root, so
     the install-over-SSH step is deliberately NOT guessed. Once that transport is
     decided, the installer (with the subnet scan, SSH login, Debian/Linux install, and
     the live `You are here >` step marker) is added on top of the preflight.
   - Code: [server/remote_setup.py](../adonisllm/server/remote_setup.py); endpoints
     `/admin/remote/preflight`, `/admin/remote/link`; UI in the Settings cog.
3b. **Tailscale path + the help document.** Tailscale join reuses `server/lan.py`
   discovery; on any missing prerequisite or failure, a plain-text (NOT .md)
   copy-paste help document opens in the system File Manager, carrying a live
   `You are here >` marker the installer edits as it moves through steps.
4. **Encrypted model transfer.** Send/retrieve a model between servers over the
   encrypted channel; a received model lands ONLY in the remote's `models/`.
   Includes **download + transfer** and **download-to-remote via the main as a
   transfer node** (main downloads from Hugging Face, then forwards to the remote).
4b. **ProSys, remote and local, kept separate.** A model always uses the ProSys on
   its own server (no cross-network note fetch at run time). Moving ProSys is an
   explicit, between-runs action: create a ProSys on a remote, send one to a remote,
   or retrieve one — a folder copy over the Phase 4 channel.
5. **Notifications bell** with a badge for long jobs, exposed as an **open API** the
   user and the local model can both use, defined in the Starter ProSys and shared
   tools.

### Also committed to
- **About & credits — DONE.** A section in Settings crediting the open-source software
  AdonisLLM is built on. Each Python library's version and licence are read **live from
  its installed metadata** (not a hand-kept table that could drift), so the credit is
  always accurate for whatever ships; the inference engines (llama.cpp MIT, OpenVINO
  Apache-2.0, vLLM Apache-2.0) are credited by upstream. Carries the made-by line and
  notes the system-OpenSSL crypto. Code: [server/credits.py](../adonisllm/server/credits.py),
  `/admin/about`, UI in the Settings cog. Proven live: all 13 deps show permissive
  licences (MIT / BSD / Apache).
- A later **batch pass** appending a licensing comment at the end of each file that
  is OURS (not vendored/third-party). *(Not yet built.)*

---

## Change log
- **2026-12-21** — Model locations + Import built end-to-end (backend + UI), proven
  live. `requirements.txt` pinned (13 core deps, all permissive; crypto on system
  OpenSSL, no new dependency). Plan corrected so the fleet reuses the existing
  master instead of a second one. This official doc started.
