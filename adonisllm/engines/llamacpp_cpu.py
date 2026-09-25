"""llama.cpp CPU engine — the processor as a second lane, beside the Arc.

Why this exists: the card is not the only machine in the box. A 1-bit or ternary
27B is ~4-7 GB of weights, which is nothing against 94 GB of system RAM, and
decode is bound by how fast those bytes arrive rather than by arithmetic. Running
one here leaves the Arc free for the voice or for SD.Next instead of queueing
behind them.

WHICH BINARY: the gcc one, and the reason is robustness, not peak.

MEASURED TWICE, and the second measurement overturned the first. Same model
(Qwen3.5-4B Q4_K_M, 2.51 GiB), same flags, interleaved:

                              box QUIET      box under SeisMEC (load ~24)
    SYCL build (icpx/libiomp5)   16.04 tok/s          0.76 tok/s
    SYCL + OMP_WAIT_POLICY=passive 12.7              4.29
    Vulkan build (gcc/libgomp)   14.14              5.39

The first pass was taken with the operator's 81-service seismic fleet on the
box, and it said the SYCL build was "7x down" and broken. It is not. Intel's
libiomp5 spin-waits by default: when cores are free that is the FASTEST thing
here, and when they are not it collapses. The gcc build gives up ~12% at peak
and loses only a third under load instead of twenty-one twentieths.

This box runs a life-safety fleet that is normally up, so the engine takes the
robust side of that trade. OMP_WAIT_POLICY=passive is set and measured to cost
nothing on libgomp (14.14 against 14.12) -- it is insurance, not a tuning.

It is NOT a SIMD difference either way: the icpx build carries more AVX2 than
the gcc one (37,908 ymm references against 16,292) and neither has AVX-512.

THREADS: 16. Measured quiet, 6/8/10/12/16/24 threads -> 14.71 / 14.84 / 15.35 /
14.94 / 16.04 / 6.91. Twenty-four is every hyperthread and it collapses.

WHAT THIS BUYS. 16.04 tok/s on 2.51 GiB is ~40 GiB/s of effective bandwidth. A
ternary 27B is 7.17 GB -> roughly 5-6 tok/s; a 1-bit 27B is 3.79 GB -> roughly
10-11. Both conservative: ternary unpacking is cheaper than Q4_K_M's superblocks.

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
    # 11514, NOT 11512: Kaimera's prefill child also claims 11512
    # (kaimera.py:69), so the CPU engine could never run beside Kaimera -- the
    # load was refused with "port 11512 is already held". MEASURED 2026-09-22
    # when the operator asked for the condense writer to live on the CPU engine
    # while his brain runs on Kaimera, which is exactly that combination.
    # 11510 SYCL · 11511 Vulkan · 11512/11513 Kaimera's two children · 11514 CPU.
    child_port = 11514          # its own child, so CPU can sit beside SYCL+Vulkan+Kaimera

    #: measured peak on a QUIET box; override per-load with {"threads": N}
    default_threads = 16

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
