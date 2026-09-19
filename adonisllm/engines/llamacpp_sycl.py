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


class LlamaCppSyclEngine(Engine):
    name = "llamacpp_sycl"
    # This build links Intel's compiler runtime (libsvml/libimf/libirng/
    # libintlc) and oneDNN. The Vulkan subclass is a separate build with no
    # oneAPI link deps and sets this False.
    needs_oneapi_runtime = True
    gpu_active: bool | None = None      # set at load; None until we have looked
    loaded_ctx: int | None = None       # the -c the RUNNING child actually got
    loaded_reasoning: str | None = None            # --reasoning the child got
    loaded_reasoning_effort: str | None = None     # --reasoning-effort, if any
    loaded_reasoning_budget: str | None = None     # --reasoning-budget, if any
    default_bin = ROOT / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"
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
                     shutil.which("llama-server")):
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
        env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "0"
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
            # KV cache reuse: keep the already-computed conversation prefix across
            # turns and reuse chunks >= N tokens even when the history shifts in the
            # middle (a trimmed/edited earlier message), so a growing chat only pays
            # for the NEW tokens instead of re-prefilling the whole thing each turn.
            "--cache-reuse", str(opts.get("cache_reuse", 256)),
        ]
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
        # vision projector if present alongside the model
        mmproj = next(Path(model_path).parent.glob("mmproj*.gguf"), None)
        if mmproj:
            flags += ["--mmproj", str(mmproj)]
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
            "xtc_probability": sp.xtc_probability,
            "xtc_threshold": sp.xtc_threshold,
            "mirostat": sp.mirostat,
            "mirostat_tau": sp.mirostat_tau,
            "mirostat_eta": sp.mirostat_eta,
            "seed": sp.seed,
        }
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
        sid = getattr(self, "_force_slot", None)   # Kaimera shared KV: the slot whose cells were mirrored
        if sid is not None:
            body["id_slot"] = sid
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
    async def generate(self, req: GenerationRequest) -> GenerationResult:
        self.ensure_supports(req)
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
        import time as _time; self.last_used = _time.monotonic()
        import json as _json
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
        # tokens the child actually had to EVALUATE for the prompt (the rest came
        # from its cache). The Kaimera handoff reads this to see a missed handoff.
        self.last_prompt_n = (data.get("timings") or {}).get("prompt_n")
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
                    if obj.get("timings"):
                        self.last_prompt_n = (obj["timings"] or {}).get("prompt_n")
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
