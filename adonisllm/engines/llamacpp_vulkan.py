"""llama.cpp Vulkan engine — same managed-child design as the SYCL engine,
pointed at the Vulkan build. No oneAPI dependency; on Alchemist it's the
close-second backend (and the projected default on Battlemage with Mesa ≥26.1
coopmat). Shares the full request-translation surface via inheritance.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..config import ROOT, get_settings
from .llamacpp_sycl import LlamaCppSyclEngine


class LlamaCppVulkanEngine(LlamaCppSyclEngine):
    name = "llamacpp_vulkan"
    needs_oneapi_runtime = False    # separate build; no Intel compiler runtime
    default_bin = ROOT / "vendor" / "llama.cpp" / "build-vulkan" / "bin" / "llama-server"
    child_port = 11511          # distinct child so SYCL + Vulkan can coexist

    _arc_vk_index: int | None = None     # resolved once per process, by NAME

    def _arc_vulkan_index(self) -> int | None:
        """Which Vulkan device is the Arc. On this box Vulkan0 is the UHD 770 iGPU and
        Vulkan1 is the A770, so a bare '-mg 0' put every model on the iGPU (98% busy,
        slow answers). Resolve by name from `llama-server --list-devices`, never by index."""
        if self._arc_vk_index is not None:
            return self._arc_vk_index
        import shutil, subprocess, re
        s = get_settings()
        binary = next((c for c in (s.llama_server_bin, str(self.default_bin), shutil.which("llama-server"))
                       if c and Path(c).exists()), None)
        idx = None
        if binary:
            try:
                out = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, timeout=30)
                for line in (out.stdout + out.stderr).splitlines():
                    m = re.match(r"\s*Vulkan(\d+):\s*(.*)", line)
                    if m and ("Arc" in m.group(2) or "DG2" in m.group(2)):
                        idx = int(m.group(1)); break
            except Exception:
                idx = None
        self._arc_vk_index = idx
        return idx

    def _arc_env(self) -> dict[str, str]:
        # Vulkan path needs no oneAPI device selector; keep sysman for telemetry.
        s = get_settings()
        env = os.environ.copy()
        arc = self._arc_vulkan_index()
        if arc is not None:
            # Only the Arc is visible to ggml-vulkan, so device 0 (-mg 0) IS the Arc.
            env["GGML_VK_VISIBLE_DEVICES"] = str(arc)
        if s.enable_sysman:
            env["ZES_ENABLE_SYSMAN"] = "1"
        if getattr(self, "_kaimera_sock", None):
            env["KAIMERA_KV_SOCK"] = self._kaimera_sock   # v2 zero-copy handoff
        role = getattr(self, "_kaimera_weight_role", None)   # v3 shared weights
        if role and role[0] == "import":
            env["KAIMERA_WEIGHT_IMPORT"] = role[1]
        kv_role = getattr(self, "_kaimera_kv_role", None)    # v3 shared KV
        if kv_role and kv_role[0] == "import":
            env["KAIMERA_KV_IMPORT"] = kv_role[1]
        hold = getattr(self, "_kaimera_hold", None)        # her voice's hold gate
        if hold:
            env["KAIMERA_HOLD_FILE"], env["KAIMERA_HOLD_ROLE"] = hold
        return env
