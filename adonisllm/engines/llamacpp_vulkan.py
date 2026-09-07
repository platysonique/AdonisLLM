"""llama.cpp Vulkan engine — same managed-child design as the SYCL engine,
pointed at the Vulkan build. No oneAPI dependency; on Alchemist it's the
close-second backend (and the projected default on Battlemage with Mesa ≥26.1
coopmat). Shares the full request-translation surface via inheritance.
"""
from __future__ import annotations

import os

from ..config import ROOT, get_settings
from .llamacpp_sycl import LlamaCppSyclEngine


class LlamaCppVulkanEngine(LlamaCppSyclEngine):
    name = "llamacpp_vulkan"
    needs_oneapi_runtime = False    # separate build; no Intel compiler runtime
    default_bin = ROOT / "vendor" / "llama.cpp" / "build-vulkan" / "bin" / "llama-server"
    child_port = 11511          # distinct child so SYCL + Vulkan can coexist

    def _arc_env(self) -> dict[str, str]:
        # Vulkan path needs no oneAPI device selector; keep sysman for telemetry.
        s = get_settings()
        env = os.environ.copy()
        if s.enable_sysman:
            env["ZES_ENABLE_SYSMAN"] = "1"
        if getattr(self, "_kaimera_sock", None):
            env["KAIMERA_KV_SOCK"] = self._kaimera_sock   # v2 zero-copy handoff
        role = getattr(self, "_kaimera_weight_role", None)   # v3 shared weights
        if role and role[0] == "import":
            env["KAIMERA_WEIGHT_IMPORT"] = role[1]
        return env
