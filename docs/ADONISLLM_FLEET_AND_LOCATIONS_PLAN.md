# AdonisLLM — Model Locations, Fleet Install, and the Master Account

Plan of record for: the "Model locations" Settings section + Import, network
models auto-surfacing, painless network install of AdonisLLM onto other
machines, and the Master account that all encryption hangs from.

His words (2026-12-21), captured verbatim as the spec this plan serves:

> In the main settings window you can have a section for "model locations" and a
> button to do a scan, or a button to add a specific directory, with plus button
> that adds a new line with the same button to add another directory. Final
> button at bottom of that modal "Import" when you click it it'll import those
> models into a "Models" directory inside the AdonisLLM local repo. if no
> directory is added, then scan must happen first to find all the models on the
> computer and create an itemized list of them. then you can hit import. Network
> models will automatically show up in the models page. I want to also be able to
> setup and install AdonisLLM on the local network and make it as painless as
> possible. ... Non-tailscale: We have to be able to scan the network. We have to
> have architecture there to be able to try to install the AdonisLLM repo on a
> machine that is picked. This mean it must be able to be logged into remotely.
> This will have a specific focus on Linux/Debian OS systems. ... the user picks
> the ip, puts in the login info, connects, and then installs. AdonisLLM should
> automatically see the new install and vice versa. Before any of this is done -
> the Master account must be made. This is where all our encryption stuff comes in.

---

## The ordering rule: Master account FIRST

Nothing encrypted — model transfer, vault exports, stored remote logins, fleet
trust — can exist before there is a key to encrypt it with. So the Master
account is Phase 0 and everything else depends on it.

## The ethos: SEAMLESS SEPARATION (his coin, 2026-12-21)

Every server is self-contained — its own models, its own ProSys notes — so a
model NEVER waits on notes or files dragged across the network; the lines stay
tight and controlled. Yet the whole fleet feels like one: you reach any server,
see every server's models, and move models or ProSys between them on command.
Separated underneath, seamless on top. This governs every phase below.

---

## Phase 0 — The Master account (the encryption root) — REUSE WHAT EXISTS

**Correction (2026-12-21):** AdonisLLM ALREADY has this root of trust. The earlier
draft described a fresh passphrase→keypair master; that would have been a second,
competing master. It is dropped. The fleet reuses the existing one.

**What already exists in the repo (your 2026-12-21 build):**
- **The master** = the first registered device; only the master adds devices, and
  it can delete anything, even password-protected — `brain/devices.py`.
- **Owner key pair + per-device + recovery-code sealing** of the private half; the
  server never holds the owner private key (opened in the browser after a
  fingerprint) — `brain/devices.py`, `brain/pubkey.py`.
- **Seal to a public key**: `pubkey.seal_to(owner_spki, scope, key)` seals so only
  the owner's private key opens it, needing no fingerprint (public key only).
- **Sign / verify identity**: `pubkey.signed_by(spki, signature, message)`.
- **At-rest sealing**: `vault.seal` / `vault.unseal` (AES-256-GCM), `key_from(
  password, salt)`, in-memory `hold` / `drop`. Crypto rides the system OpenSSL, so
  there is NO new dependency.

**How the fleet uses it (no new master):**
- **Link this Server to Yourself / enroll a peer** → the master is present at the
  console for that action (fingerprint or password), so enrollment is signed under
  the existing owner identity; a peer joins only if the master vouches.
- **Encrypted model transfer** → seal to the destination's owner public key with
  `pubkey.seal_to`, opened only by that owner.
- **Models at rest / vault exports / stored remote logins** → `vault.seal` under a
  held key, matching the "exports leave encrypted" law.

**New, only where the existing system has a real gap:** a server-to-server *node*
identity for UNATTENDED fleet actions (no browser present) — a per-node key the
master signs once at enroll time, so nodes prove themselves to each other without a
fingerprint every time. A node key under the master, NOT a second master.

## Phase 1 — Model locations + Import (local, one machine)

**Settings → "Model locations" section:**
- **Scan** button — find models on this computer.
- **Add a directory** button — adds one directory line; a **+** on each line adds
  another line with the same button, so you can list several directories.
- **Import** button at the bottom of the modal — copies the found models into the
  `Models/` directory inside the AdonisLLM repo, so your files live in one place.

**Behaviour:**
- If directories were added → Import pulls models from exactly those.
- If **no** directory was added → a **Scan runs first**, walking the known model
  homes on the computer (the AdonisLLM `models/` dir, LM Studio's tree, ollama,
  the Hugging Face cache, the user's home), and builds an **itemised list** of
  every model found. Then Import becomes available.
- **Copy, not move** (default): moving would break LM Studio and ollama, which
  point at those files where they sit — your "can't break anything" law decides
  this. Import shows the disk cost first, skips anything already under `models/`,
  and runs in the background with progress, reusing the downloader's job machinery.
  A **Move / reclaim space** switch is offered for when you knowingly want the
  originals gone.

**Reuse / new:** mostly reuse. `registry.scan(extra_paths)` already walks
`models_dir` + extra paths for `*.gguf` ([registry.py:387]), and the downloader
already writes the `org__repo` layout and runs background copy jobs with
pause/resume. New: the directory-list UI, persisting the list in settings so it
feeds `extra_paths` on every scan, and the Import copy pass.

---

## Phase 2 — Network models auto-surface

Already true in miniature: a remote machine's models appear on the Models page tagged
with its name, because it is a registered remote engine whose files are scanned
over SSH and location-tagged ([app.py] `_scan()` + `available_engines()`).

**Generalise it:** any enrolled peer (Phase 3) is a remote engine too; its models
are scanned and shown on the Models page under that machine's name, grouped by
the location separation already built. "Network models automatically show up" =
a peer, once enrolled, is just another location in the list — no extra step.

---

## Phase 3 — Painless fleet install over the LAN (the advanced section, non-Tailscale)

**This lives in Settings as its own section: "Remote Setup."** It is the friendly
front door to everything in Phase 3 / 3b, written so a newbie never hits a wall.
The opening gate is one question with three ways forward — all of them move on:

- **"Have SSH installed?"  → Click Next.** Straight into picking a machine.
- **"Don't?  → Here's a checklist."** The copy-paste SSH prerequisites (install
  openssh-server, enable it, a way in, reachable on the chosen network) — plain
  text, opened in the File Manager, copy-paste easy.
- **"Not sure?  → Click Next anyway and we'll see how far we get."** The wizard
  tries, proves what it can at Connect, and if something's missing it hands back the
  exact checklist for just that piece. Either way we've got you covered.

Tone: friendly and helpful throughout — no jargon walls, no dead ends, every "no"
or "not sure" still has a next step.


The flow you described, as a step-by-step wizard. Linux/Debian focus.

1. **Scan the network.** A ping/ARP sweep of the local subnet lists live hosts;
   we then probe each for port 11500 (`/health` → an existing AdonisLLM) and port
   22 (SSH → an installable candidate). Pure-Python socket probes so there's no
   nmap dependency; nmap used only if already present, for speed.
2. **Pick the IP.** The user chooses a machine from the found list (or types an IP).
3. **Put in the login info.** Username + password or key. Stored sealed under the
   Master key (Phase 0), never plaintext.
4. **Connect.** SSH in, confirm it's Debian/Ubuntu-family (apt), confirm sudo, and
   report what's there (Python, an Intel Arc card, disk).
5. **Install.** Run the install step: system deps via apt, clone the AdonisLLM
   repo, create the venv, build/link llama.cpp as needed, install a `systemd
   --user` unit, start it on :11500. Progress streams back line by line.
6. **Link this Server to Yourself.** Once the install is up and recognised,
   AdonisLLM asks: *link this Server to Yourself?* Saying yes is what establishes
   the **security-protocol hierarchy** — the new box is signed under your Master
   identity (Phase 0), so it sits beneath you in the chain of trust, not as a
   stranger. This is the enrollment step; nothing trusts the new machine until you
   say yes.
7. **Then stock it, no terminal.** Right after linking, the easy path is one more
   button:
   - **Scan machine** — scans the remote box for the models already on it.
   - **Import** — same import steps as the local flow, but it imports into the
     **remote's** `models/` repo **only** (nothing is pulled back to this machine).
   - **Advanced** (a small hyperlink) — opens the same add-a-directory picker as
     the local flow, but pointed at the remote box, so you choose exactly which
     remote directories to pull from. Still **no terminal** anywhere in it — it
     just works.
8. **Auto-see.** Both instances register each other as peers, so AdonisLLM sees
   the new install and the new install sees this one — their models cross-surface
   on each other's Models page with no further setup.

**The remote needs SSH — the step people miss.** The install reaches the other
machine over SSH, so before anything can happen the remote must have it. The
wizard checks each of these and, if one is missing, writes it into the copy-paste
help document (NOT .md) and opens the File Manager at it — these exact items, drawn
from the record of your own tailnet:

1. **openssh-server installed and running** on the remote (`sudo apt install
   openssh-server`; `sudo systemctl enable --now ssh`). Without it there is nothing
   to log in to.
2. **A way in** — either a password the user types in the wizard, or the
   controlling machine's public key already in the remote's
   `~/.ssh/authorized_keys` (so it logs in with no password).
3. **Reachable on the chosen network.** If the user has locked sshd to the tailnet
   (`AllowUsers youruser@100.64.0.0/10` in `sshd_config.d`), then the controller must
   connect FROM a tailnet address or it gets "Permission denied" from a plain LAN
   IP — a silent, confusing block the help-doc calls out by name.
4. **sudo on the remote** for the install step (apt, systemd unit). Over SSH,
   non-interactive sudo needs its session bus (`DBUS_SESSION_BUS_ADDRESS=unix:path=
   /run/user/<uid>/bus`) and must not be fed the password on stdin — the installer
   handles this, it is not the user's problem, but it is why a naive `ssh … sudo`
   hangs.

The wizard proves 1–4 at the **Connect** step (before Install), so a missing piece
is caught early with its copy-paste fix, not halfway through an install.

**Reuse / new:** the SSH-drives-a-remote-machine pattern already exists in the
remote engine (start a child over SSH, copy files over the home network,
[remote.py]). New: the network scan, the install script/wizard, the peer
registry + mDNS/zeroconf announcement (`_adonisllm._tcp`) so instances find each
other, and the enrollment signing.

**This is the part to get right.** Open design points, each with a proposed
answer rather than a question:
- *Discovery:* mDNS/zeroconf for zero-config "they just see each other," with the
  subnet probe as the fallback when mDNS is blocked.
- *Install transport:* plain `ssh`/`scp` first (already proven on the remote engine);
  paramiko only if we need in-process control of the stream.
- *What gets installed:* a thin `install.sh` the wizard uploads and runs, kept in
  the repo so it's auditable and versioned with the code.

---

## Phase 3b — Tailscale path + the painless help document

Tailscale is the second way to reach other machines; it must be **seamless if
someone chooses it** — but most users are newbies who have not set it up.

**Reuse:** `server/lan.py` already asks every switched-on Tailscale peer whether it
is an AdonisLLM (`GET /health`) and already reports which networks were asked and
what could not be. The Tailscale join drives that same discovery; the install step
is the same SSH install as Phase 3.

**When a prerequisite is missing (newbie) or anything fails**, AdonisLLM does not
dump an error. It writes a **plain-text, copy-paste help document** with the exact
step-by-step the user must follow — "as easy as copy-paste" — and **opens the
system File Manager at that document** so the user can see where the file is and do
what they need with it. The document is **NOT a .md file** (a `.txt` they can open
and copy straight out of). A "Help" section in the console links the same doc.

**Live "You are here >" marker.** For a long run (install, import, transfer) the
document is not static: the installer **edits the file as it goes**, moving a
`You are here >` marker to the line the user is on, so a newbie following the paper
always sees their exact spot. The file IS the progress display.

**What it covers (Tailscale newbie, copy-paste):** install Tailscale, `tailscale
up`, sign in, confirm the machine is on the tailnet, find its tailnet IP, and — the
two gotchas straight from the record — key expiry and app/subnet split-tunnelling,
both of which have silently blocked peers before.

---

## Phase 4 — Encrypted model send / retrieve across the fleet

Rides on Phase 0. "Send a model to" / "Retrieve a model from" another machine as
a first-class button:
- Transport encrypted (SSH/TLS); endpoints authenticated by the Master-signed
  identity — no anonymous pulls.
- A content hash travels with every transfer and is checked on arrival, so a
  tampered or truncated file is rejected.
- The model can be sealed at rest in the stash (Master key), per the vault law.
- Resumable/pausable, reusing the downloader's partial-file machinery.
- An "away" (red-LED) endpoint can't receive.

**Transfers land ONLY in the AdonisLLM directory** — a received model always goes
into the remote's own models/ folder (same as Import), never loose on its disk.

**Download + transfer, and download-to-remote via the main as a transfer node**
(his 2026-12-21 design). Three shapes, one job:
- **Download:** main pulls from Hugging Face into its own models/ (today's path).
- **Download + transfer:** main downloads first, then sends the finished file to a
  chosen remote — the main acts as a direct transfer node, so the remote gets it
  over the fast local hop and the user picks from the main's one search.
- **Download to remote:** same, aimed only at the remote — the main downloads and
  forwards, so a weak/headless remote never has to drive a Hugging Face download
  itself. Either way the bytes land only in the remote's models/.
This reuses the download job + the transfer job back to back, with the main's copy
kept or discarded as the user chooses.

---

## Phase 4b — ProSys: remote and local, kept separate (Seamless Separation)

His 2026-12-21 design. A model must not rely on network transfers of notes mid-run
— that would make its lines depend on a link that can stall. So ProSys is separated
remote vs local: a model uses the ProSys ON ITS OWN SERVER, always local to it, no
cross-network note fetch at run time.

Moving ProSys is an explicit, between-runs action, same spine as model transfer:
- **Create a ProSys on a remote** — make a new project directly on another server.
- **Send a ProSys to a remote** — copy a whole ProSys folder (system.md, refs/*.md,
  params.json) to another server; it lands in that server's projects/, ready to use
  locally there.
- **Retrieve a ProSys from a remote** — the same, the other direction.
A password-protected ProSys must be unlocked to send (it travels sealed, per vault).
Reuse: brain/projects.py already treats a ProSys as a folder of plain files, so a
transfer is a folder copy over the Phase 4 encrypted channel — no new ProSys model.

---

## Phase 5 — The notifications bell (and its open API)

Long jobs — a fleet install, a big Import, a model transfer — take a while, so
AdonisLLM says so up front and then tracks them in a **notification bell at the
top of the console with a number badge** for major executions. (What else earns a
notification we settle later; install / import / transfer are the first ones.)

**The bell is an open API, not just a widget.** Both the user *and the local
model* can post to it and read from it, so a model building something can raise
its own notifications and watch for job completion — useful while developing. That
means the bell is a defined capability, surfaced two ways:

- in the **Starter ProSys**, so a model dropped into a fresh project already knows
  the notify API is there, and
- in the **shared tools**, so any project can call it.

This lines up with the starter-tools / living-webserver / Starter-ProSys direction
already on the table (tools as plain Python files under `projects/<name>/tools/`,
cards built from the function itself, `/v1` staying OpenAI-compatible): the notify
API is one of those shared tools.

---

## Build order

0. Master account + crypto root.
1. Model locations + Import (local).
2. Peer model auto-surface (generalise the remote engine).
3. Fleet install wizard (Debian/Linux) — link-to-Self + remote Scan/Import/Advanced.
4. Encrypted model send/retrieve.
5. Notifications bell + its open API, defined in the Starter ProSys and shared tools.
   - Across 3 / 3b / 4: a plain-text (NOT .md) copy-paste help document, opened in
     the system File Manager, with a live `You are here >` marker the installer edits
     as it moves through steps; a Help section for missing prerequisites and failures.

Each phase is presented in plain English before it is built, and nothing that
could break an existing path (LM Studio, ollama, a running model) ships without
that being called out first.

---

*File references are to the live tree at the time of writing: `registry.scan`
([adonisllm/models/registry.py:387]), `models_dir = ROOT/models`
([adonisllm/config.py:33]), the model scan + engine list that feed the Models
page ([adonisllm/server/app.py]), and the SSH-based remote engine
([adonisllm/engines/remote.py]). No account/crypto, network-scan, install, or
stash/consolidate code exists in the repo yet.*
