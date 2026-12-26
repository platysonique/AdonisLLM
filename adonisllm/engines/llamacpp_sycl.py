"""llama.cpp SYCL engine — manages a `llama-server` child tuned for Intel Arc and
proxies inference to its OpenAI-compatible endpoint.

This is AdonisLLM's default engine on Alchemist/Battlemage. It launches
`llama-server` with the Arc-validated flags (`-sm none -fa auto -ub 512`,
`ZES_ENABLE_SYSMAN=1`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`) and forwards our
full sampling surface through llama.cpp's rich `/completion` + OpenAI shims.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from ..config import ROOT, get_settings
from ..models.hardware import detect as detect_hw
from ..brain import context_policy
from .base import (
    EngineCapabilityError,
    Engine,
    EngineCapabilities,
    EngineError,
    GenerationRequest,
    GenerationResult,
    StreamDelta,
    TokenUsage,
)

_INTERNAL_PORT = 11510  # child llama-server; AdonisLLM front is 11500


def port_owner(port: int) -> int | None:
    """PID listening on 127.0.0.1:<port>, or None if the port is free.

    Read from /proc directly: /proc/net/tcp gives the socket inode for a
    LISTEN row, then /proc/<pid>/fd is scanned for that inode. No subprocess,
    no output parsing.
    """
    inode = None
    try:
        rows = Path("/proc/net/tcp").read_text().splitlines()[1:]
    except OSError:
        return None
    for line in rows:
        f = line.split()
        if len(f) < 10 or f[3] != "0A":       # 0A = TCP_LISTEN
            continue
        _, _, p_hex = f[1].partition(":")
        try:
            if int(p_hex, 16) != port:
                continue
        except ValueError:
            continue
        inode = f[9]
        break
    if inode is None:
        return None
    want = f"socket:[{inode}]"
    for pdir in Path("/proc").iterdir():
        if not pdir.name.isdigit():
            continue
        try:
            for fd in (pdir / "fd").iterdir():
                if os.readlink(fd) == want:
                    return int(pdir.name)
        except OSError:
            continue
    return None


def _child_error(status: int, body: str) -> str:
    """llama-server's error body, reduced to one actionable sentence.

    The child says exactly what is wrong -- most often "request (N tokens)
    exceeds the available context size (M tokens)". raise_for_status() threw
    that away, so an editor showed a bare 400 and the one sentence that names
    the fix never reached the person who could act on it.
    """
    try:
        err = (json.loads(body) or {}).get("error") or {}
        msg = err.get("message") or ""
    except (ValueError, AttributeError):
        msg = ""
    return f"llama-server {status}: {msg or body[:400].strip()}"


_ONEAPI_ENV: dict[str, str] | None = None


def _oneapi_env(setvars: str) -> dict[str, str]:
    """The environment `setvars.sh` produces, captured once per process.

    Under systemd nothing has sourced setvars, so a SYCL child inherited none
    of it: it first died at exec ("libsvml.so: cannot open shared object
    file"), and with only the compiler libs added it started but could not
    reach the GPU. Sourcing costs about a second, so the result is cached.

    Never fatal: if setvars is missing or fails, return {} and let the caller
    run with the inherited environment -- the child will say so in its log
    rather than this raising during a load.
    """
    global _ONEAPI_ENV
    if _ONEAPI_ENV is not None:
        return _ONEAPI_ENV
    _ONEAPI_ENV = {}
    try:
        if Path(setvars).is_file():
            out = subprocess.run(
                ["bash", "-c", f'source "{setvars}" --force >/dev/null 2>&1; env -0'],
                capture_output=True, timeout=60,
            )
            if out.returncode == 0:
                for item in out.stdout.split(b"\0"):
                    if not item:
                        continue
                    k, sep, v = item.decode("utf-8", "replace").partition("=")
                    if sep and k:
                        _ONEAPI_ENV[k] = v
    except (OSError, subprocess.SubprocessError):
        _ONEAPI_ENV = {}
    return _ONEAPI_ENV


def _fast_dir(name: str):
    """A directory for state files that must never touch the SATA disk.

    FOUND 2026-10-18 05:3x: run/kaimera_slots sat on the SSD, so every Kaimera
    handoff wrote a 150-785 MB checkpoint file at the disk's 24-45 MB/s and read
    it back — 40 to 160 s per handoff, and the disk traffic starved her voice to
    3-6x real time. The handoff was designed for tmpfs; this puts it there.
    /dev/shm (48 GB on this box) first, the run dir only as a last resort."""
    import os as _os
    base = Path("/dev/shm")
    if base.is_dir() and _os.access(base, _os.W_OK):
        d = base / "adonisllm" / name
    else:
        d = get_settings().run_dir / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slot_dir(engine_name: str):
    """Per-engine slot-save directory, in memory (see _fast_dir)."""
    return _fast_dir(f"slots/{engine_name}")


class LlamaCppSyclEngine(Engine):
    name = "llamacpp_sycl"
    # This build links Intel's compiler runtime (libsvml/libimf/libirng/
    # libintlc) and oneDNN. The Vulkan subclass is a separate build with no
    # oneAPI link deps and sets this False.
    needs_oneapi_runtime = True
    gpu_active: bool | None = None      # set at load; None until we have looked
    loaded_ctx: int | None = None       # the -c the RUNNING child actually got
    loaded_slots: int = 1               # the -np the RUNNING child actually got
    # MANAGED CONTEXT (operator spec 2026-09-22). Declared on the class so the
    # console reports a real value from the first moment rather than a blank
    # that means "nobody told me" -- an attribute the engine holds and the API
    # never mentions is the declared-not-delivered shape this project keeps
    # finding in itself.
    manage_context: bool = False
    reserve_wanted: object = context_policy.AUTO   # int | "auto"
    reserve_resolved: int = 0           # measured on the RENDERED head
    reserve_note: str | None = None     # a plain sentence when it needed saying
    context_shift: str = context_policy.SHIFT_OFF
    loaded_reasoning: str | None = None            # --reasoning the child got
    loaded_reasoning_effort: str | None = None     # --reasoning-effort, if any
    loaded_reasoning_budget: str | None = None     # --reasoning-budget, if any
    # THE BUILD THIS ENGINE RUNS (his order 2026-11-01: "it should definitely be
    # also the standalone version"): the same October build Kaimera's reader
    # runs — upstream 547208d of 2026-10-17 with the restored ESIMD FFN kernels
    # and October's SYCL work — not the September 1 build in build/ that this
    # path pointed at until today (0.3.0-dev, commit b0c461455, upstream base
    # 2026-08-31). ADONISLLM_KAIMERA_BUILD=s3 picks the step-three build exactly
    # as kaimera.py:285 does, so both engines always run the same binary. The
    # September build stays as the LAST fallback in _find_binary so a box
    # without the October builds still starts. All 33 flags this engine passes
    # were checked against the October build's --help on 2026-11-01.
    _SYCL_BUILD = ("build-v3-sycl-s3" if os.environ.get("ADONISLLM_KAIMERA_BUILD") == "s3"
                   else "build-v3-sycl")
    default_bin = ROOT / "vendor" / "llama.cpp" / _SYCL_BUILD / "bin" / "llama-server"
    september_bin = ROOT / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"
    child_port = _INTERNAL_PORT

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._model: str | None = None
        self._cancel_requested = False
        self._port = self.child_port
        self._base = f"http://127.0.0.1:{self._port}"

    def _find_binary(self) -> str | None:
        s = get_settings()
        for cand in (s.llama_server_bin, str(self.default_bin),
                     str(self.september_bin), shutil.which("llama-server")):
            if cand and Path(cand).exists():
                return str(cand)
        return None

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            chat=True, completion=True, stream=True, embeddings=True,
            rerank=True,
            tools=True, vision_input=True, tokenize=True, logprobs=True,
            grammar=True, json_schema=True, speculative=True,
            # lora stays FALSE until a --lora flag is actually passed and
            # tested. Declaring it was the same lie as `completion: true`.
            continuous_batching=True, lora=False, kv_cache_quant=True,
            flash_attention=True,
        )

    def is_available(self) -> bool:
        return self._find_binary() is not None

    @property
    def loaded_model(self) -> str | None:
        # A dead child is NOT a loaded model — a green light on a dead process
        # is the worst kind of lie. (Hardening H2 finding.)
        if self._proc is None or self._proc.returncode is not None:
            return None
        return self._model

    @property
    def is_loading(self) -> bool:
        return (self._proc is not None and self._proc.returncode is None
                and self._model is None)

    async def cancel_load(self) -> bool:
        if self.is_loading:
            self._cancel_requested = True
            self._proc.terminate()
            return True
        return False

    # --- lifecycle ------------------------------------------------------
    def _arc_env(self) -> dict[str, str]:
        s = get_settings()
        env = os.environ.copy()
        # The oneAPI environment comes FIRST so our explicit knobs below still
        # win. ggml_sycl_init needs far more than the compiler libs on
        # LD_LIBRARY_PATH -- the Unified Runtime adapters and the Level-Zero
        # loader are wired by setvars -- and without them SYCL reports
        # "failed to initialize" and llama.cpp quietly serves from the CPU.
        # That is the dangerous shape: the load SUCCEEDS, the model answers,
        # and only the token rate says the Arc was never used.
        if self.needs_oneapi_runtime:
            env.update(_oneapi_env(s.oneapi_setvars))
        if s.enable_sysman:
            env["ZES_ENABLE_SYSMAN"] = "1"
        env["ONEAPI_DEVICE_SELECTOR"] = s.oneapi_device_selector
        # Known llama.cpp SYCL issue #20368: the persistent JIT cache
        # (SYCL_CACHE_PERSISTENT=1, set globally on some boxes) segfaults
        # model load when an entry corrupts. Upstream: persistent cache is
        # not recommended. Force it off for our children.
        env["SYCL_CACHE_PERSISTENT"] = "0"
        # Level-Zero immediate command lists are ON by default in this oneAPI
        # runtime, and they COST us badly on the A770: decode is dispatch-bound
        # here (the 41W wall), and the immediate path submits work per-command
        # instead of batching it. Turning it OFF is the single biggest win we
        # have measured on this box.
        #   MEASURED (llama-bench, DeepSeek-R1-0528-Qwen3-8B Q4_K_M, -ngl 999
        #   -sm none -fa 1 -ctk/-ctv q8_0, r=3, cold, order-reversed to rule out
        #   thermal/ordering bias):
        #       default (immediate ON):  pp512 1192   tg128 28.3
        #       UR_L0_USE_IMMEDIATE_COMMANDLISTS=0:  pp512 1248   tg128 41.1
        #   => +45% decode, +4.7% prefill. For reference, Vulkan the same day on
        #   the same model: pp512 276, tg128 33.8 — so with this set, SYCL now
        #   beats Vulkan at BOTH phases (see docs/RESEARCH_FINDINGS.md).
        # Research knob 2026-10-18: ADONISLLM_L0_IMMEDIATE=1 puts immediate command
        # lists back ON for the children. Hypothesis under test: the batched lists
        # (the +45% decode win above) hand the card long uninterruptible submissions
        # that her voice's small jobs starve behind — voice ran 3-6x real time under
        # this engine's SYCL reads against 1.3x under llama-bench's default (immediate ON).
        env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1" if os.environ.get("ADONISLLM_L0_IMMEDIATE") == "1" else "0"
        if getattr(self, "_kaimera_sock", None):
            env["KAIMERA_KV_SOCK"] = self._kaimera_sock   # v2 zero-copy handoff
        role = getattr(self, "_kaimera_weight_role", None)   # v3 shared weights
        if role and role[0] == "export":
            env["KAIMERA_WEIGHT_EXPORT"] = role[1]
            # belt to the code gate: never reorder weights in place that another
            # backend will read (GGML_SYCL_ENABLE_OPT=0 disables the optimisation)
            env["GGML_SYCL_ENABLE_OPT"] = "0"
        kv_role = getattr(self, "_kaimera_kv_role", None)    # v3 shared KV
        if kv_role and kv_role[0] == "export":
            env["KAIMERA_KV_EXPORT"] = kv_role[1]
        # Kaimera on TWO SYCL children (his design 2026-10-18): this child is the
        # importer, reading the other SYCL child's weights and KV over dma-buf
        # through Level Zero. The reorder optimisation stays off here too: the
        # bytes are shared and must stay in the canonical layout.
        if role and role[0] == "import":
            env["KAIMERA_WEIGHT_IMPORT"] = role[1]
            # research knob 2026-10-18: ADONISLLM_TALKER_OPT=1 leaves the SYCL
            # optimisation on for the importer (safe for Q1_0: it has no reorder path)
            if os.environ.get("ADONISLLM_TALKER_OPT") != "1":
                env["GGML_SYCL_ENABLE_OPT"] = "0"
        if kv_role and kv_role[0] == "import":
            env["KAIMERA_KV_IMPORT"] = kv_role[1]
        hold = getattr(self, "_kaimera_hold", None)        # her voice's hold gate
        if hold:
            env["KAIMERA_HOLD_FILE"], env["KAIMERA_HOLD_ROLE"] = hold
        return env

    def _launch_flags(self, model_path: str, **opts) -> list[str]:
        s = get_settings()
        hw = detect_hw()
        prof = hw.dispatch_profile()
        # T1r measurement: SYCL ~10% faster at ub>=1024, Vulkan insensitive.
        # b == ub also satisfies llama-server's embeddings constraint (b <= ub).
        ub = str(opts.get("ubatch", max(1024, prof.recommend_min_ubatch)))
        ctx = str(opts.get("ctx", s.default_ctx))
        ngl = str(opts.get("gpu_layers", s.default_gpu_layers))
        flags = [
            "-m", model_path,
            "--host", "127.0.0.1", "--port", str(self._port),
            "-ngl", ngl,
            "-sm", "none",              # single Arc GPU — key flag
            "-mg", "0",
            "-fa", "auto",              # oneDNN XMX flash-attn
            "-b", ub, "-ub", ub,
            "-ctk", opts.get("cache_type_k", "q8_0"),
            "-ctv", opts.get("cache_type_v", "q8_0"),
            "-c", ctx,
            "--embeddings",             # enable /v1/embeddings on the child
            "-np", str(opts.get("parallel", 1)),
            # Slot actions (erase/save/restore) are 501 without this -- the
            # child says so itself: "Start it with `--slot-save-path`". It is
            # what makes "clear context without reloading" possible at all.
            "--slot-save-path", str(_slot_dir(self.name)),
            # KV cache reuse: keep the already-computed conversation prefix across
            # turns and reuse chunks >= N tokens even when the history shifts in the
            # middle (a trimmed/edited earlier message), so a growing chat only pays
            # for the NEW tokens instead of re-prefilling the whole thing each turn.
            "--cache-reuse", str(opts.get("cache_reuse", 256)),
        ]
        if opts.get("kv_unified"):
            flags += ["-kvu"]           # one pool of cells shared by every slot
        if opts.get("reranker"):
            # Reranker: --reranking = embedding mode + RANK pooling (verified
            # in server-context.cpp — post_rerank requires exactly this). No
            # chat template, no pooling override.
            flags += ["--reranking"]
        elif opts.get("embedder"):
            # Dedicated embedder: its GGUF metadata declares the correct pooling
            # (mean/cls) — forcing ours would silently degrade vectors. No chat
            # template either. Explicit `pooling` opt still wins if given.
            if opts.get("pooling"):
                flags += ["--pooling", opts["pooling"]]
        else:
            # Generative models ship pooling=none, which the OAI embeddings
            # endpoint rejects; last-token pooling is the causal-LM standard.
            flags += ["--jinja", "--pooling", opts.get("pooling", "last")]
            # Reasoning models (R1, Qwen3-thinking, ...) emit <think> traces.
            # Without this they leak into message.content as the "answer".
            flags += ["--reasoning-format", opts.get("reasoning_format", "auto")]
            if opts.get("chat_template"):
                flags += ["--chat-template", opts["chat_template"]]
            # Whatever the last load concluded about templates is not true of
            # this one. It is only ever set below, so without this it survives
            # into every later load and reports an override that is not being
            # applied -- which is exactly how a stale "GGUF carries no embedded
            # chat template" was read as a live fact about a model that has one.
            self.template_reason = None
            ctf = opts.get("chat_template_file")
            if not ctf and not opts.get("has_chat_template", True):
                from ..brain.templates import match_validated as _tmatch
                from ..models.registry import control_tokens as _ctl
                ct = _ctl(Path(model_path))
                auto, score, why = _tmatch(
                    opts.get("model_id", ""), opts.get("architecture", ""),
                    opts.get("family", ""), set(ct.get("_control", [])),
                    ct.get("eos_token_id", ""))
                if auto and score >= 0.3:
                    ctf = auto
                    self.template_reason = (
                        f"auto-selected '{auto}' (score {score}): GGUF carries "
                        f"no embedded chat template; {why}")
            if ctf:
                # a bare name resolves against the library; a path is used as-is
                cand = (Path(__file__).resolve().parent.parent / "brain" /
                        "chat_templates" / f"{ctf}.jinja")
                flags += ["--chat-template-file",
                          str(cand) if cand.exists() else ctf]
            # THINKING ON/OFF. llama-server has its own switch for this now:
            #     --reasoning on | off | auto     (auto = the template decides)
            # It sets enable_thinking in the template kwargs itself, for whatever
            # key that template uses. We used to derive those kwargs from our own
            # family table, which only knew "qwen" and "deepseek" -- every other
            # reasoning family asked for thinking off and silently got nothing.
            # That form is also deprecated in this build and logs a warning.
            # An explicit chat_template_kwargs on the load still wins: it is the
            # escape hatch for a template with a switch nobody has named yet.
            rea = str(opts.get("reasoning") or "auto").strip().lower()
            ctk = opts.get("chat_template_kwargs")
            if ctk:
                flags += ["--chat-template-kwargs", ctk]
            elif rea in ("on", "off"):
                flags += ["--reasoning", rea]
            # How HARD it thinks, and for how long. Both are the template's /
            # sampler's own knobs, separate from whether thinking happens at all,
            # so a model can be left on `auto` and still be told to keep it short.
            eff = str(opts.get("reasoning_effort") or "").strip().lower()
            if eff and eff != "default":
                flags += ["--reasoning-effort", eff]
            budget = opts.get("reasoning_budget")
            if budget is not None and str(budget).strip() != "":
                # -1 unrestricted, 0 ends thinking immediately, N>0 = token budget
                flags += ["--reasoning-budget", str(int(budget))]
        if opts.get("continuous_batching", True):
            flags.append("-cb")
        # The child's own prompt store (--cache-ram, on by default) sets a finished
        # conversation aside when the next request comes, by reading the model's
        # state out of the backend. On the hybrid family (GGUF architecture
        # "nemotron_h") that read hits a tensor that was never allocated and the
        # child aborts itself. MEASURED 2026-12-04 12:43 on llamacpp_vulkan with
        # Nemotron3-Nano-4B: first request fine, second request ->
        #   ggml-backend.cpp:359: GGML_ASSERT(tensor->data != NULL && "tensor not allocated")
        #   via server_slot::prompt_save -> llama_context::state_seq_get_data
        # and the model "jumped off". With the store off that read never happens;
        # the slot still keeps its own conversation (--cache-reuse above). Only this
        # family is touched: every other model keeps the store exactly as it was.
        if (str(opts.get("architecture", "")).lower() == "nemotron_h"
                and "--cache-ram" not in flags):
            flags += ["--cache-ram", "0"]
        # vision projector if present alongside the model
        mmproj = next(Path(model_path).parent.glob("mmproj*.gguf"), None)
        if mmproj:
            flags += ["--mmproj", str(mmproj)]
        # MANAGED CONTEXT, layer (a): the child's own rolling window. OFF by
        # default in llama.cpp (common/common.h:571), so a managed model has to
        # ask for it. What it actually DOES is pinned per request by n_keep --
        # the flag only makes rolling possible at all.
        #
        # The child may refuse it and only warn to its own log: multimodal
        # (server-context.cpp:1174-1177) and any context where memory cannot
        # shift (:1185-1189). /props carries no shift key (MEASURED), so the
        # true state is derived after launch -- never assumed. Remember what we
        # asked for and whether we handed it an mmproj; _shift_state() below
        # turns those plus the child's own words into one honest value.
        self._shift_requested = bool(opts.get("manage_context"))
        self._is_vision = mmproj is not None
        if self._shift_requested:
            flags += ["--context-shift"]
        # speculative decoding: separate draft model, or embedded MTP heads
        if opts.get("draft_model"):
            flags += ["-md", opts["draft_model"],
                      "--spec-draft-n-max", str(opts.get("draft_max", 3))]
        if opts.get("spec_type"):          # e.g. "draft-mtp" for MTP models
            flags += ["--spec-type", opts["spec_type"],
                      "--spec-draft-n-max", str(opts.get("draft_max", 2))]
        return flags

    async def load(self, model_ref: str, **opts) -> None:
        binary = self._find_binary()
        if not binary:
            raise EngineError(
                "llama-server binary not found. Build it: scripts/build_llama_sycl.sh"
            )
        # Already serving this model on a live child? Only if it is serving it
        # the SAME WAY. Comparing the model path alone silently discarded every
        # option on a reload -- change the context, the thinking switch or the
        # thread count on a model already up and the call returned 200 with
        # nothing changed. Compare the argv the child would be given instead:
        # identical means a genuine no-op, different means the operator asked
        # for something this child is not doing.
        if (self._proc and self._proc.returncode is None
                and self._model == model_ref):
            try:
                wanted = self._launch_flags(model_ref, **opts)
            except Exception:
                wanted = None           # cannot compare -> relaunch, never lie
            if wanted is not None and wanted == getattr(self, "_launch_argv", None):
                return
        await self.unload()
        self._cancel_requested = False
        # A foreign process on our port would answer /health and make a failed
        # load look successful — a green status over a dead child. Refuse to
        # adopt a listener we did not start.
        squatter = port_owner(self._port)
        if squatter is not None:
            raise EngineError(
                f"port {self._port} is already held by PID {squatter} — refusing "
                f"to start {self.name}, because a health probe against a process "
                "we do not own would report a load that never happened. Stop "
                f"that process first (kill {squatter}).")
        flags = self._launch_flags(model_ref, **opts)
        # Remember exactly what this child was started with, so the next load can
        # tell a real no-op from a request to change something.
        self._launch_argv = list(flags)
        # Read it back out of the flags rather than recomputing: this is the
        # number the child is actually running with, which is the only one
        # worth showing anyone.
        try:
            self.loaded_ctx = int(flags[flags.index("-c") + 1])
        except (ValueError, IndexError):
            self.loaded_ctx = None
        # How many requests this child serves at once -- read back off its own
        # argv like everything else here, so nobody has to guess (a consumer
        # budgets its side jobs on this; Kaimera passes 2 by construction).
        try:
            self.loaded_slots = int(flags[flags.index("-np") + 1])
        except (ValueError, IndexError):
            self.loaded_slots = 1
        # Without -kvu each slot gets its own share of the cells: llama.cpp sets
        # a sequence's context to n_ctx / n_seq_max (llama-context: n_ctx_seq),
        # and that share is the context a CONVERSATION actually has, which is
        # what the managed-context budget must measure against.
        if self.loaded_ctx and self.loaded_slots > 1 and "-kvu" not in flags:
            self.loaded_ctx = self.loaded_ctx // self.loaded_slots
        # Same rule as the context: report what the CHILD actually got, read
        # back out of its own argv. A console that shows the box you last
        # ticked rather than the flag that is running is a console that lies.
        def _after(flag):
            try:
                return flags[flags.index(flag) + 1]
            except (ValueError, IndexError):
                return None
        self.loaded_reasoning = _after("--reasoning") or "auto"
        self.loaded_reasoning_effort = _after("--reasoning-effort")
        self.loaded_reasoning_budget = _after("--reasoning-budget")
        s = get_settings()
        s.run_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = s.run_dir / f"{self.name}.log"
        log_fh = open(self._log_path, "w")   # child log — GPU-use evidence
        try:
            # Identity via named symlink: exec a link called
            # adonisllm-<engine> so ps/top show a real app, never a generic
            # 'llama-server'. (asyncio does not honor an argv0 override.)
            bin_dir = s.run_dir / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            named = bin_dir / f"adonisllm-{self.name}"
            if named.is_symlink() or named.exists():
                named.unlink()
            named.symlink_to(binary)
            self._proc = await asyncio.create_subprocess_exec(
                str(named), *flags, env=self._arc_env(),
                stdout=log_fh, stderr=asyncio.subprocess.STDOUT,
            )
        finally:
            log_fh.close()                    # child holds its own fd copy
        try:
            await self._wait_healthy()
        except EngineError as e:
            self.last_error = str(e)          # remembered; surfaced in /admin/engines
            await self.unload()
            raise
        self.last_error = None
        self.gpu_active = self._detect_gpu_offload()
        # AFTER the child is healthy, never before: its refusal is a line in
        # its own startup log, and a state computed before launch would read an
        # empty log and always answer "on" -- a checkbox that lies, which is
        # the one thing this state exists to prevent.
        self.context_shift = self._shift_state()
        import time as _time; self.last_used = _time.monotonic()
        self._model = model_ref

    # Markers llama.cpp prints when it could not reach the GPU and quietly
    # served from the CPU instead. 2026-09-06: a SYCL child did exactly this
    # -- load reported success, and only the token rate said otherwise. A load
    # that fell back to CPU is not a healthy load; name it.
    _CPU_FALLBACK_MARKERS = (
        "no usable gpu",
        "failed to initialize",
        "compiled without support for gpu offload",
        "gpu-layers option will be ignored",
    )

    def _detect_gpu_offload(self) -> bool | None:
        """True = weights on the GPU, False = fell back to CPU, None = unknown."""
        try:
            txt = self._log_path.read_text(errors="replace").lower()
        except (OSError, AttributeError):
            return None
        if any(m in txt for m in self._CPU_FALLBACK_MARKERS):
            return False
        return True

    async def _wait_healthy(self, timeout: float = 180.0) -> None:
        async with httpx.AsyncClient() as client:
            for _ in range(int(timeout * 2)):
                if self._proc and self._proc.returncode is not None:
                    if self._cancel_requested:
                        raise EngineError("load cancelled by user")
                    raise EngineError("llama-server exited during startup")
                try:
                    r = await client.get(f"{self._base}/health", timeout=2.0)
                    if r.status_code == 200:
                        # health alone is not proof: confirm the child that is
                        # supposed to be serving is still alive at accept time.
                        if self._proc and self._proc.returncode is not None:
                            raise EngineError(
                                "llama-server exited during startup (a foreign "
                                f"process is answering on port {self._port})")
                        return
                except (httpx.HTTPError, OSError):
                    pass
                await asyncio.sleep(0.5)
        raise EngineError("llama-server did not become healthy in time")

    def vram_used_mb(self) -> int:
        if self._proc is None or self._proc.returncode is not None:
            return 0
        from ..models.hardware import process_vram_mb
        return process_vram_mb(self._proc.pid)

    async def clear_context(self, slots: int = 1) -> dict:
        """Forget the conversation WITHOUT restarting the child.

        llama.cpp's own slot control: POST /slots/<id>?action=erase. The weights
        stay mapped and the model stays up -- only the accumulated KV goes, which
        is what "start the conversation over" should cost (operator spec
        2026-09-19: clear context without reloading the model).
        """
        import httpx as _hx
        if not self.loaded_model:
            raise EngineError("nothing is loaded on this engine")
        cleared, failed, why = [], [], "no reason given"
        async with _hx.AsyncClient(timeout=20) as c:
            # How much conversation the slots held, so the console can SAY what
            # the button did (his words 2026-12-19: «i can't tell what happens
            # when i click it»). Read off the child's own /slots, never guessed.
            forgot = None
            try:
                r = await c.get(f"{self._base}/slots")
                if r.status_code < 400:
                    forgot = sum(int(s.get("n_prompt_tokens") or 0) for s in r.json()
                                 if int(s.get("id", 0)) < max(1, slots))
            except Exception:
                forgot = None
            for sid in range(max(1, slots)):
                try:
                    r = await c.post(f"{self._base}/slots/{sid}?action=erase")
                    if r.status_code < 400:
                        cleared.append(sid)
                    else:
                        failed.append(sid)
                        why = _child_error(r.status_code, r.text)
                except Exception as exc:
                    failed.append(sid)
                    why = f"{type(exc).__name__}: {exc}"
        if not cleared:
            # Say WHAT THE CHILD SAID. "refused" on its own sent me hunting.
            raise EngineError(f"could not clear context: {why}")
        return {"engine": self.name, "cleared_slots": cleared,
                "failed_slots": failed, "forgot_tokens": forgot}

    async def unload(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=10)
            except asyncio.TimeoutError:
                self._proc.kill()
        self._proc = None
        self._model = None

    # --- request translation -------------------------------------------
    def _payload(self, req: GenerationRequest, stream: bool) -> dict:
        sp = req.sampling
        body: dict = {
            "model": self._model or req.model,
            "stream": stream,
            # Per-token timings ride along with each streamed chunk. llama.cpp
            # has always offered this; we were fetching the timings object and
            # keeping only prompt_n, throwing the SPEED away. It is what the
            # console's live tok/s is made of.
            "timings_per_token": True,
            "temperature": sp.temperature,
            "top_p": sp.top_p,
            "top_k": sp.top_k,
            "min_p": sp.min_p,
            "typical_p": sp.typical_p,
            "repeat_penalty": sp.repeat_penalty,
            "repeat_last_n": sp.repeat_last_n,
            "presence_penalty": sp.presence_penalty,
            "frequency_penalty": sp.frequency_penalty,
            "dry_multiplier": sp.dry_multiplier,
            "dry_base": sp.dry_base,
            "dry_allowed_length": sp.dry_allowed_length,
            # DECLARED IS NOT DELIVERED (2026-09-13). These seven were accepted by the
            # schema, stored on a project, returned by the API -- and never put in the
            # body, so not one of them ever reached a generation. A role could carry
            # dynatemp/top_n_sigma and sample exactly as if it carried nothing.
            # Each name verified against this build's own server source before sending;
            # `penalize_newline` and `tfs_z` are NOT in it (0 hits) and stay out.
            "dynatemp_range": sp.dynatemp_range,
            "dynatemp_exponent": sp.dynatemp_exponent,
            "top_n_sigma": sp.top_n_sigma,
            "min_keep": sp.min_keep,
            "ignore_eos": sp.ignore_eos,
            "xtc_probability": sp.xtc_probability,
            "xtc_threshold": sp.xtc_threshold,
            "mirostat": sp.mirostat,
            "mirostat_tau": sp.mirostat_tau,
            "mirostat_eta": sp.mirostat_eta,
            "seed": sp.seed,
        }
        # MANAGED CONTEXT, layer (a), applied HERE so every subclass inherits it:
        # Vulkan, CPU and both Kaimera children all extend this class, so this is
        # the one place a context policy can be applied once.
        #
        # n_keep pins the head. It counts RENDERED tokens from position 0 and the
        # child discards from n_keep onward (server-context.cpp:2908-2925), which
        # is why the reserve is measured on the rendered prompt and never on the
        # system text. n_discard is the roll amount: llama.cpp's default is HALF
        # the rolling part (:2917); a quarter keeps more of the task in progress,
        # which is the whole point of rolling instead of stopping.
        if getattr(self, "manage_context", False) and self.reserve_resolved:
            body["n_keep"] = int(self.reserve_resolved)
            if self.loaded_ctx:
                body["n_discard"] = context_policy.n_discard_for(
                    int(self.loaded_ctx), int(self.reserve_resolved))
        # DRY's scan window. Our API has always documented -1 as "the whole context"
        # (the old llama.cpp convention). THIS build's schema is hard-limited to
        # [0, INT32_MAX] with 0 = disabled, so -1 is a 400 that kills the whole
        # request -- it took down a warmup the moment the key started shipping.
        # Translate our meaning into the child's contract: negative = the context it
        # actually got; if that is unknown, say nothing and leave its own default.
        _dry_last = int(sp.dry_penalty_last_n)
        if _dry_last < 0:
            _dry_last = int(self.loaded_ctx) if self.loaded_ctx else None
        if _dry_last is not None:
            body["dry_penalty_last_n"] = max(0, _dry_last)
        if stream:
            # llama-server defaults include_usage to FALSE (server-task.h:52),
            # so a streamed turn carries NO token counts unless we ask. Always
            # ask: the counts feed our own trace log, and whether they reach the
            # CLIENT is decided upstream by that caller's own stream_options.
            # Legal on both routes -- stream_options is registered in
            # make_llama_cmpl_schema (server-schema.cpp:26), the SHARED schema.
            body["stream_options"] = {"include_usage": True}
        if sp.max_tokens is not None:
            body["max_tokens"] = sp.max_tokens
        if sp.stop:
            body["stop"] = sp.stop
        if sp.samplers:
            body["samplers"] = sp.samplers
        if sp.logit_bias:
            body["logit_bias"] = sp.logit_bias
        sid = getattr(self, "_force_slot", None)   # Kaimera shared KV: the slot whose cells were mirrored
        if sid is None:   # each name its own slot (app.py _apply_prefs, his order 2026-12-19)
            sid = (getattr(self, "slot_by_name", None) or {}).get(req.extra.get("asked_name"))
        if sid is not None:
            body["id_slot"] = sid
        if req.tools:
            body["tools"] = req.tools
            if req.tool_choice is not None:
                body["tool_choice"] = req.tool_choice
        if req.grammar:
            body["grammar"] = req.grammar
        if req.json_schema:
            body["json_schema"] = req.json_schema
        elif req.response_format:
            body["response_format"] = req.response_format
        # The guesses of a held reply (tools, a grammar, a schema: the engine's tree turns itself on for
        # these, server-context.cpp:2131-2133): three in a line, taken from the prompt where it repeats
        # (copy-and-match). Measured on his card 2026-12-26 08:51-08:56 (build text1): 121.5 / 109.8 tok/s
        # at 2,048 / 8,192 held against 48.1 / 41.2 plain, the same text as plain in 96 of 96 replies.
        # Sent only when the writing half's build knows the field (kaimera.py sets tree_line at load).
        _line = getattr(self, "tree_line", None)
        if _line and (req.tools or req.grammar or req.json_schema or req.response_format):
            body["tree_shape"] = _line
            body["tree_copy"] = True
        elif _line:
            # Ordinary writing too (his words 2026-12-25: «why does it only turn on for fucking tool calls? shouldn't it
            # jus tbe ON?»). The engine left it off for prose since 12-20, when a guess pass cost 1.6 plain passes; with
            # the shared weight read a two-guess pass costs 1.08. Measured on his running engine 2026-12-26 09:47, three
            # prose prompts of 300 tokens, each arm twice: plain 52.5 tok/s; one guess 58.0; two in a line 65.7; three
            # in a line 60.8; three with copy 59.2; plain's exact text in 6 of 6 on every arm.
            body["tree_recycle"] = True
            body["tree_shape"] = "0:0,1:0"
        # Raw completion vs chat. llama-server's /v1/completions is a straight
        # passthrough (verified in server-context.cpp: post_completions_oai
        # hands the body to handle_completions_impl with NO template applied),
        # so a prompt request must never carry `messages`.
        if req.prompt is not None:
            body["prompt"] = req.prompt
            # legacy-completions logprobs is a COUNT; the server aliases
            # "logprobs" onto n_probs (server-schema.cpp:179-180).
            if req.top_logprobs:
                body["n_probs"] = req.top_logprobs
        else:
            body["messages"] = [self._msg(m) for m in req.messages]
            if req.logprobs:
                # backend rejects this combination outright (server-common.cpp);
                # say so ourselves instead of surfacing a 500 from the child.
                if req.tools and stream:
                    raise EngineCapabilityError(
                        "logprobs cannot be combined with tools while streaming")
                body["logprobs"] = True
                if req.top_logprobs:
                    body["top_logprobs"] = req.top_logprobs
        return body

    def _endpoint(self, req: GenerationRequest) -> str:
        """Upstream route: raw prompts bypass the chat template entirely."""
        return ("/v1/completions" if req.prompt is not None
                else "/v1/chat/completions")

    @staticmethod
    def _msg(m) -> dict:
        d: dict = {"role": m.role, "content": m.content}
        if m.name:
            d["name"] = m.name
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            d["tool_calls"] = m.tool_calls
        return d

    # --- inference ------------------------------------------------------
    async def ensure_reserve(self, req: GenerationRequest) -> int:
        """Resolve the reserve from THIS request's own head, once per load.

        The head is messages[0] plus the tools, rendered by the child's own
        template -- the only thing that knows what the schemas cost. Measuring
        it needs a real request because the tools arrive with the request, not
        with the load: a model loaded for a client sending 66 schemas has a
        12,000-token head, and the same model loaded for a bare chat has a
        300-token one. Re-measured when the head changes, never per request.
        """
        if not self.manage_context:
            return 0
        # An INTERNAL request (the condense note) is not this model's head. Left
        # unguarded it re-measures the reserve against the condense instruction
        # and overwrites the real one -- the pinned head would silently shrink
        # to the size of a housekeeping prompt.
        if (req.extra or {}).get("internal"):
            return self.reserve_resolved
        head = [m for m in (req.messages or [])[:1]]
        if not head:
            return self.reserve_resolved
        fingerprint = (len(str(head[0])), len(str(req.tools or "")))
        if self.reserve_resolved and fingerprint == getattr(self, "_head_fp", None):
            return self.reserve_resolved
        probe = {"messages": [self._msg(m) for m in head]}
        if req.tools:
            probe["tools"] = req.tools
        try:
            measured = await self.measure_head(probe)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            # A failed measurement must not silently become a zero reserve --
            # that is the catastrophic-0 the params work exists to prevent. Keep
            # whatever we had and say why.
            self.reserve_note = f"could not measure the instructions: {exc}"
            return self.reserve_resolved
        self._head_fp = fingerprint
        self.reserve_resolved = context_policy.resolve_reserve(
            self.reserve_wanted, measured)
        self.reserve_note = context_policy.reserve_warning(
            self.reserve_resolved, measured)
        return self.reserve_resolved

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        self.ensure_supports(req)
        await self.ensure_reserve(req)
        import time as _time; self.last_used = _time.monotonic()
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(
                f"{self._base}{self._endpoint(req)}", json=self._payload(req, False)
            )
            if r.status_code >= 400:
                raise EngineError(_child_error(r.status_code, r.text))
            data = r.json()
        choice = data["choices"][0]
        # Legacy completions return choices[].text; chat returns choices[].message.
        msg = choice.get("message", {}) if req.prompt is None else {}
        usage = data.get("usage", {})
        # tokens the child actually had to EVALUATE for the prompt (the rest came
        # from its cache). The Kaimera handoff reads this to see a missed handoff.
        _t = data.get("timings") or {}
        self.last_prompt_n = _t.get("prompt_n")
        # The non-streaming path was dropping the rates the streaming path keeps,
        # so any measurement taken without stream=true reported 0.0 tok/s.
        self.last_prefill_tps = _t.get("prompt_per_second")
        self.last_decode_tps = _t.get("predicted_per_second")
        self.last_timings = _t
        return GenerationResult(
            reasoning=msg.get("reasoning_content") or "",
            text=(choice.get("text") or "") if req.prompt is not None
                 else (msg.get("content") or ""),
            finish_reason=choice.get("finish_reason", "stop"),
            tool_calls=msg.get("tool_calls", []) or [],
            usage=TokenUsage(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            ),
            # the child returns choices[].logprobs when n_probs/logprobs was
            # asked for; dropping it here is what made the declared logprobs
            # capability a lie.
            logprobs=choice.get("logprobs"),
        )

    async def stream(self, req: GenerationRequest) -> AsyncIterator[StreamDelta]:
        self.ensure_supports(req)
        await self.ensure_reserve(req)
        import time as _time; self.last_used = _time.monotonic()
        import json as _json
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{self._base}{self._endpoint(req)}",
                json=self._payload(req, True),
            ) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode("utf-8", "replace")
                    raise EngineError(_child_error(r.status_code, body))
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        obj = _json.loads(chunk)
                    except ValueError:
                        continue
                    # The usage event is its OWN chunk with an empty
                    # choices array (server-task.cpp:506-514). Read it before
                    # the choices lookup and stop: there is no delta here.
                    if obj.get("timings"):
                        _t = obj["timings"] or {}
                        self.last_prompt_n = _t.get("prompt_n")
                        # keep the rates, live, for the console and the bench
                        self.last_prefill_tps = _t.get("prompt_per_second")
                        self.last_decode_tps = _t.get("predicted_per_second")
                        self.last_timings = _t
                    if obj.get("usage"):
                        u = obj["usage"] or {}
                        yield StreamDelta(usage=TokenUsage(
                            prompt_tokens=u.get("prompt_tokens", 0),
                            completion_tokens=u.get("completion_tokens", 0)))
                        continue
                    ch = (obj.get("choices") or [{}])[0]
                    if req.prompt is not None:
                        # legacy completions chunk: choices[].text, no delta
                        if ch.get("text"):
                            yield StreamDelta(text=ch["text"], channel="content",
                                              logprobs=ch.get("logprobs"))
                        if ch.get("finish_reason"):
                            yield StreamDelta(finish_reason=ch["finish_reason"])
                        continue
                    delta = ch.get("delta", {})
                    if delta.get("reasoning_content"):
                        yield StreamDelta(text=delta["reasoning_content"],
                                          channel="reasoning")
                    if delta.get("content"):
                        yield StreamDelta(text=delta["content"], channel="content",
                                          logprobs=ch.get("logprobs"))
                    if delta.get("tool_calls"):
                        yield StreamDelta(tool_call=delta["tool_calls"][0], channel="tool")
                    if ch.get("finish_reason"):
                        yield StreamDelta(finish_reason=ch["finish_reason"])

    async def rerank(self, query: str, documents: list[str],
                     top_n: int | None = None) -> list[dict]:
        """Score (query, doc) relevance via the child's /v1/rerank.
        Returns [{index, relevance_score}] sorted most-relevant first."""
        body: dict = {"model": self._model, "query": query, "documents": documents}
        if top_n is not None:
            body["top_n"] = top_n
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(f"{self._base}/v1/rerank", json=body)
            r.raise_for_status()
            results = r.json().get("results", [])
        return sorted(results, key=lambda x: x.get("relevance_score", 0.0),
                      reverse=True)

    # ---- fold pre-read on ONE server (his design 2026-10-17; this shape 2026-10-18) --
    async def preread(self, req: GenerationRequest) -> dict:
        """Read the folded conversation into the slot the live conversation is
        NOT in, so the next request lands on it and reads only its own tail.

        One child, two slots (-np 2). The live slot is the one that served the
        latest task (GET /slots, highest id_task); the other is the target and
        is named by id_slot, because left to choose, the child would match the
        fold's shared head against the live slot and evict the live tail. After
        the pre-read the child's own rule (server-context.cpp, "selected slot by
        LCP similarity") sends the next request to the slot holding the fold:
        it shares the whole fold, the live slot shares only the head.

        No lock here: a reply in flight keeps streaming while the read batches
        beside it (measured 2026-10-18: the reply slows, it never waits). Reads
        toks[:-1] so the request's own last token is left to it, as Kaimera does.
        """
        import time as _time
        if not self.loaded_model:
            return {"skipped": "no model loaded"}
        if int(self.loaded_slots or 1) < 2:
            return {"skipped": "needs two slots (parallel=2)"}
        if getattr(self, "slot_by_name", None):   # the slots belong to the names: never overwrite one
            return {"skipped": "the slots are kept one per name"}
        t0 = _time.monotonic()
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.get(f"{self._base}/slots")
            r.raise_for_status()
            slots = r.json()
            live = max(slots, key=lambda x: x.get("id_task", -1))
            others = [x for x in slots
                      if x["id"] != live["id"] and not x.get("is_processing")]
            if not others:
                return {"skipped": "no free slot beside the live one"}
            sid = min(others, key=lambda x: x.get("n_prompt_tokens", 0))["id"]
            if req.prompt is not None:
                prompt = req.prompt
            else:
                r = await client.post(f"{self._base}/apply-template",
                                      json=self._payload(req, False))
                r.raise_for_status()
                prompt = r.json()["prompt"]
            r = await client.post(f"{self._base}/tokenize",
                                  json={"content": prompt, "add_special": True})
            r.raise_for_status()
            toks = list(r.json().get("tokens", []))
            if len(toks) < 2:
                return {"skipped": "empty fold"}
            self.preread_running = True       # her side reads this (brain/loop.py working_quietly, side_job.idle)
            try:
                r = await client.post(f"{self._base}/completion", json={
                    "prompt": toks[:-1], "n_predict": 0, "cache_prompt": True, "id_slot": sid})
            finally:
                self.preread_running = False
            if r.status_code >= 400:
                self.last_error = _child_error(r.status_code, r.text)
                return {"failed": self.last_error, "slot": sid}
            t = r.json().get("timings") or {}
        out = {"slot": sid, "live_slot": live["id"], "tokens": len(toks),
               "read": t.get("prompt_n"), "seconds": round(_time.monotonic() - t0, 1)}
        self.last_preread = out
        self.last_decision = (f"fold pre-read: {len(toks)} tokens into slot {sid} "
                              f"({t.get('prompt_n')} read, {out['seconds']} s); "
                              f"live slot {live['id']}")
        return out

    # ---- managed context -------------------------------------------------
    def _shift_state(self) -> str:
        """One of context_policy's four honest values, from what we asked for,
        whether we handed the child an mmproj, and the child's own words."""
        log_text = ""
        try:
            log_text = self._log_path.read_text(errors="replace")
        except (OSError, AttributeError):
            pass
        return context_policy.shift_state(
            getattr(self, "_shift_requested", False),
            getattr(self, "_is_vision", False), log_text)

    # An invisible marker that no template rewrites and no tokenizer treats as
    # text worth keeping. It exists to find where the head ENDS in the rendered
    # prompt, by plain str.find -- never a regex (house law).
    _HEAD_EDGE = "\u2063ADONISLLM-HEAD-EDGE\u2063"

    async def measure_prompt(self, payload: dict) -> int:
        """Tokens the WHOLE prompt costs, rendered exactly as the child gets it.

        Separate from measure_head because a full prompt already ends in a user
        turn and needs no marker -- and because measuring the two the same way
        is how a head measurement quietly became a whole-prompt measurement.
        """
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(f"{self._base}/apply-template", json=payload)
            r.raise_for_status()
            prompt = r.json().get("prompt", "")
            r = await client.post(f"{self._base}/tokenize",
                                  json={"content": prompt, "add_special": True})
            r.raise_for_status()
            return len(r.json().get("tokens", []))

    async def measure_head(self, payload: dict) -> int:
        """Tokens the RESERVED head actually costs once the template renders it.

        Measured on the SAME body the child will receive -- tool schemas
        included -- never on the system text. Kaimera has been doing exactly
        this since 09-19 (kaimera.py:290-316) after rendering without the
        schemas left 5,874 of 24,400 tokens uncounted; the plain engines were
        the ones still guessing. For a real head the difference is not subtle:
        MEASURED here, a 17-token system prompt renders to 35, and Rozi's 66
        tool schemas render to ~9,700 of her ~12,000-token head.
        """
        # A HEAD IS NOT A WHOLE PROMPT. Rendering the system message ALONE is
        # not something every template accepts: MEASURED 2026-09-22, Bonsai's
        # template raises a 500 ("While executing CallExpression...") on a
        # message list with no user turn, while Qwen renders it happily -- so a
        # probe that worked on the small model silently failed on the real one
        # and the reserve stayed at its warmup value while the true head was
        # ~6,900 tokens. The instructions would have been rolled away.
        #
        # So the probe always carries one user turn, and the head is the prompt
        # UP TO that turn's content. The marker is located with str.find.
        msgs = list(payload.get("messages") or [])
        probe: dict = {"messages": msgs + [{"role": "user",
                                            "content": self._HEAD_EDGE}]}
        if payload.get("tools"):
            probe["tools"] = payload["tools"]
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(f"{self._base}/apply-template", json=probe)
            r.raise_for_status()
            prompt = r.json().get("prompt", "")
            cut = prompt.find(self._HEAD_EDGE)
            head = prompt if cut < 0 else prompt[:cut]
            r = await client.post(f"{self._base}/tokenize",
                                  json={"content": head, "add_special": True})
            r.raise_for_status()
            return len(r.json().get("tokens", []))

    async def tokenize(self, text: str) -> list[int]:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(f"{self._base}/tokenize", json={"content": text})
            r.raise_for_status()
            return r.json()["tokens"]

    async def detokenize(self, tokens: list[int]) -> str:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(f"{self._base}/detokenize", json={"tokens": tokens})
            r.raise_for_status()
            return r.json()["content"]

    async def embed(self, texts: list[str], model_ref: str | None = None) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(
                f"{self._base}/v1/embeddings", json={"input": texts, "model": self._model}
            )
            r.raise_for_status()
            return [d["embedding"] for d in r.json()["data"]]
