"""llama.cpp CPU engine — the processor as a second lane, beside the Arc.

Why this exists: the card is not the only machine in the box. A 1-bit or ternary
27B is ~4-7 GB of weights, which is nothing against 94 GB of system RAM, and
decode is bound by how fast those bytes arrive rather than by arithmetic. Running
one here leaves the Arc free for the voice or for SD.Next instead of queueing
behind them.

WHICH BINARY, AND WHY NOT THE SYCL ONE (measured 2026-09-11, i9-12900K, the same
Qwen3.5-4B Q4_K_M, -dev none, 12 threads, interleaved under one load):

    SYCL build, Intel OMP defaults          0.76 tok/s
    SYCL build, KMP_BLOCKTIME=0             3.87
    SYCL build, + OMP_WAIT_POLICY=passive   4.29      4.58 / 4.18 / 5.48
    Vulkan build (gcc, libgomp)             5.39      5.73 / 7.04 / 5.70

The SYCL build is compiled with icpx and links Intel's libiomp5, which spin-waits
by default; on a box already at load average 24 that alone cost 6x. Two env vars
recover most of it and a ~25% gap remains, so this engine runs the GCC-built
binary. It is NOT a SIMD difference -- the Intel build actually carries more AVX2
(37,908 ymm references against 16,292) and neither build has AVX-512.

Thread count is 12 by default, not 24: the 12900K's 8 E-cores drag the shared
decode step, and the sweep read 6.30 at 8 threads, 6.69 at 12, 6.02 at 20.

This engine is never chosen by `auto`. The router plans across the GPU engines;
the processor is a lane you ask for on purpose.
"""
from __future__ import annotations

import os

from ..config import ROOT, get_settings
from .llamacpp_sycl import LlamaCppSyclEngine


class LlamaCppCpuEngine(LlamaCppSyclEngine):
    name = "llamacpp_cpu"
    needs_oneapi_runtime = False    # gcc build; no Intel compiler runtime at all
    default_bin = ROOT / "vendor" / "llama.cpp" / "build-vulkan" / "bin" / "llama-server"
    child_port = 11512          # its own child, so CPU can sit beside SYCL+Vulkan

    #: measured peak on this box; override per-load with {"threads": N}
    default_threads = 12

    def _arc_env(self) -> dict[str, str]:
        """No device selector, no oneAPI, and OpenMP told not to spin.

        The GCC build links libgomp rather than libiomp5, so the Intel knobs do
        not apply -- but a passive wait still matters here. This child shares the
        box with the Arc engines and with whatever else is running, and a decode
        thread that spins while waiting is a thread taken from them.
        """
        env = os.environ.copy()
        env["OMP_WAIT_POLICY"] = "passive"
        env.pop("ONEAPI_DEVICE_SELECTOR", None)
        return env

    def _launch_flags(self, model_path: str, **opts) -> list[str]:
        """The SYCL flag set with every GPU instruction taken back out.

        Built by subtraction rather than written fresh so that everything the
        parent decides -- context, KV quantisation, chat template, reasoning,
        cache reuse -- stays in one place and cannot drift between engines.
        """
        flags = super()._launch_flags(model_path, **opts)

        # -sm / -mg are single-GPU placement and mean nothing without a GPU.
        # -ngl must become 0: the parent defaults it to 999 (offload everything).
        drop_with_value = {"-sm", "-mg"}
        out: list[str] = []
        skip_next = False
        for i, tok in enumerate(flags):
            if skip_next:
                skip_next = False
                continue
            if tok in drop_with_value:
                skip_next = True
                continue
            if tok == "-ngl":
                out += ["-ngl", "0"]
                skip_next = True
                continue
            out.append(tok)

        # --device none: the binary still enumerates Vulkan devices otherwise and
        # would happily put the model on the iGPU, which is not what was asked
        # for and is slower than the processor for this work.
        out += ["--device", "none"]

        threads = int(opts.get("threads") or self.default_threads)
        out += ["-t", str(threads)]
        return out

    def vram_used_mb(self) -> float | None:
        """Nothing of this model is on the card. Report that, do not guess."""
        return 0.0
