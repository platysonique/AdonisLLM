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

## PLANNED (designed, not built — in dependency order)

0. **Master account = the EXISTING root of trust, reused.** AdonisLLM already has
   it (first-registered-device master, `pubkey.seal_to` / `signed_by`, `vault.seal`).
   No second master; the fleet signs/seals with the existing owner identity. Only a
   per-node key for unattended machine-to-machine auth is new.
2. **Peer model auto-surface.** Any enrolled server's models show on the Models
   page under that machine's name (generalising how remote already appears).
3. **Remote Setup** (its own Settings section) — a friendly three-way SSH gate
   (Have SSH? / here's the checklist / not sure, try anyway), then scan the subnet,
   pick an IP, log in over SSH, install AdonisLLM (Debian/Linux), link-to-Self to
   enroll, and both machines auto-see each other. The remote needs SSH; the four
   steps people miss (openssh-server, a way in, reachable on the chosen network,
   sudo-over-SSH done right) are checked at Connect.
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

### Also committed to (not yet built)
- An **About section** crediting the open-source software used (built from the
  pinned permissive deps in `requirements.txt`).
- A later **batch pass** appending a licensing comment at the end of each file that
  is OURS (not vendored/third-party).

---

## Change log
- **2026-12-21** — Model locations + Import built end-to-end (backend + UI), proven
  live. `requirements.txt` pinned (13 core deps, all permissive; crypto on system
  OpenSSL, no new dependency). Plan corrected so the fleet reuses the existing
  master instead of a second one. This official doc started.
