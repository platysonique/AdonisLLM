"""remote: llama.cpp on the other machine's card, started and used by AdonisLLM.

His order 2026-12-19: «run it at 50k, and make adonisLLM able to find it and use it».
remote (remote-host) has an AMD RX 570 8 GB and his llama.cpp copy built for it
(~/llama.cpp-adonis/build-vulkan). This engine is the plain Vulkan engine with three
differences: the child is started on remote over SSH, it listens on the home network,
and the model file is copied there (over the home network) when it is not there yet.
Everything else -- flags, managed context, slots, requests -- is the same code.

Closing the SSH connection (unload, or AdonisLLM stopping) ends the child: it runs
under a pseudo-terminal, so it gets the hang-up. unload() also asks remote to stop
anything left on this engine's port, so nothing is ever left running there.
"""
from __future__ import annotations

import asyncio
import os
import shlex
import shutil
from pathlib import Path

from .base import EngineError
from .llamacpp_vulkan import LlamaCppVulkanEngine


class RemoteEngine(LlamaCppVulkanEngine):
    name = "remote"
    remote = True                      # holds nothing on this machine's card
    host = "remote-host"
    user = "youruser"
    child_port = 11541
    remote_bin = "llama.cpp-adonis/build-vulkan/bin/llama-server"   # under ~ on remote
    remote_models = "models/adonis"                                 # under ~ on remote
    remote_templates = ".cache/adonisllm-templates"                 # chat template files, copied over
    vulkan_device = "0"                # Vulkan0 on remote = the RX 570 (Vulkan1 = UHD 630)

    def __init__(self) -> None:
        super().__init__()
        self._base = f"http://{self.host}:{self._port}"

    @property
    def remote_slots(self) -> str:      # under ~ on remote, one folder per engine copy
        return f".cache/adonisllm-slots/{self.name}"

    @property
    def _dest(self) -> str:
        return f"{self.user}@{self.host}"

    def _ssh(self, *cmd: str, tty: bool = False) -> list[str]:
        return ["ssh", *(["-tt"] if tty else []), "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15",
                self._dest, *cmd]

    def _find_binary(self) -> str | None:
        return shutil.which("ssh")

    def _arc_env(self) -> dict[str, str]:
        return os.environ.copy()       # the card's settings are given on remote itself

    def _remote_path(self, local: str) -> str:
        return f"{self.remote_models}/{Path(local).name}"

    # The RX 570's driver ends any single GPU job that runs about 20 s (seen 2026-12-19 08:47:
    # remote2, Ternary-Bonsai-4B at 32768: each 1024-token prompt piece took longer as the
    # prompt grew, 19.1 s passed, the next died at 20.4 s with "context is lost ... soft
    # recovery" -> ErrorDeviceLost, and the child was gone). Pieces of 128 tokens keep each job
    # about an eighth as long, even near 50,000 tokens of context.
    ubatch = 128

    def _launch_flags(self, model_path: str, **opts) -> list[str]:
        opts.setdefault("ubatch", self.ubatch)
        flags = super()._launch_flags(model_path, **opts)
        out, skip = [], False
        for i, f in enumerate(flags):
            if skip:
                skip = False
                continue
            nxt = flags[i + 1] if i + 1 < len(flags) else None
            if f == "-m":
                out += ["-m", self._remote_path(model_path)]
            elif f == "--host":
                out += ["--host", "0.0.0.0"]
            elif f == "--slot-save-path":
                out += ["--slot-save-path", self.remote_slots]
            elif f == "--mmproj":
                out += ["--mmproj", self._remote_path(nxt)]
            elif f == "--chat-template-file":
                # load() copies the template file over before the child starts.
                out += ["--chat-template-file", f"{self.remote_templates}/{Path(nxt).name}"]
            else:
                out.append(f)
                continue
            skip = True
        # The ssh argv: everything after the host runs on remote. "-c" and "-np"
        # stay in the list, so load() reads the context and slots back as usual.
        return self._ssh(
            "mkdir", "-p", self.remote_slots, "&&",
            "exec", "env", f"GGML_VK_VISIBLE_DEVICES={self.vulkan_device}",
            shlex.quote(self.remote_bin), *map(shlex.quote, out), tty=True)[1:]   # [1:]: the named link IS ssh

    async def _run(self, *argv: str, timeout: float) -> tuple[int, str]:
        p = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            out, _ = await asyncio.wait_for(p.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            p.kill()
            raise EngineError(f"remote: {' '.join(argv[:3])}… took longer than {timeout:.0f} s")
        return p.returncode, out.decode(errors="replace").strip()

    async def _copy_if_missing(self, local: str) -> None:
        """Copy the model to remote over the home network unless the same-size file is there.

        A model moved to remote (his order 2026-12-19: «move all the models 5gb and under
        to that machine») has no file here any more: then it must already be there."""
        files = [Path(local)]
        mm = next(Path(local).parent.glob("mmproj*.gguf"), None) if Path(local).parent.is_dir() else None
        if mm:
            files.append(mm)
        for f in files:
            rc, out = await self._run(*self._ssh("stat", "-c", "%s",
                                                 self._remote_path(str(f))), timeout=15)
            if not f.exists():
                if rc == 0 and out.strip().isdigit():
                    continue
                raise EngineError(f"remote: {f.name} is neither on remote nor on this machine")
            if rc == 0 and out.strip().isdigit() and int(out) == f.stat().st_size:
                continue
            await self._run(*self._ssh("mkdir", "-p", self.remote_models), timeout=15)
            rc, out = await self._run(
                "rsync", "-a", "--partial", str(f),
                f"{self._dest}:{self.remote_models}/", timeout=3600)
            if rc != 0:
                raise EngineError(f"remote: could not copy {f.name}: {out[-300:]}")

    async def _copy_templates(self, **opts) -> None:
        """Chat template files go over with the model: the library folder, and a template
        file given by path. A model with no template of its own needs one to load."""
        lib = Path(__file__).resolve().parent.parent / "brain" / "chat_templates"
        srcs = [f"{lib}/"] if lib.is_dir() else []
        ctf = opts.get("chat_template_file")
        if ctf and Path(str(ctf)).is_file():
            srcs.append(str(ctf))
        if not srcs:
            return
        await self._run(*self._ssh("mkdir", "-p", self.remote_templates), timeout=15)
        rc, out = await self._run("rsync", "-a", *srcs,
                                  f"{self._dest}:{self.remote_templates}/", timeout=120)
        if rc != 0:
            raise EngineError(f"remote: could not copy the chat templates: {out[-300:]}")

    async def load(self, model_ref: str, **opts) -> None:
        await self._copy_if_missing(model_ref)
        await self._copy_templates(**opts)
        await super().load(model_ref, **opts)

    async def unload(self) -> None:
        await super().unload()
        # Belt to the hang-up: nothing of ours stays on remote's port.
        try:
            await self._run(*self._ssh("pkill", "-f", shlex.quote(f"[l]lama-server.*--port {self._port}")),
                            timeout=15)
        except Exception:
            pass
