"""Hardware detection for AdonisLLM.

Detects Intel Arc GPUs, VRAM, the oneAPI / Level-Zero stack, and builds a
"dispatch profile" — because on Arc (especially Alchemist) token generation is
bound by kernel-dispatch overhead, not raw compute. The router uses this to
choose engines and tuning defaults.

Pure stdlib + optional shell tools (xpu-smi, clinfo, lspci). No heavy deps so
this import stays cheap and always available.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from functools import lru_cache


# Known Intel discrete-GPU families → (arch codename, XMX/matrix engine?).
# Used to pick engine defaults; Alchemist has the worst dispatch behaviour.
_INTEL_GPU_FAMILIES = {
    "DG2": ("Alchemist", True),      # Arc A-series (A770, A750, ...)
    "Arc A": ("Alchemist", True),
    "BMG": ("Battlemage", True),     # Arc B-series
    "Arc B": ("Battlemage", True),
    "Arc Pro B": ("Battlemage", True),
    "Data Center GPU Max": ("Ponte Vecchio", True),
    "Lunar Lake": ("Xe2 (iGPU)", True),
}


def _run(cmd: list[str], timeout: float = 6.0) -> str:
    """Run a command, return stdout ('' on any failure). Never raises."""
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return out.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


@dataclass
class GpuInfo:
    index: int
    name: str
    family: str = "unknown"          # Alchemist / Battlemage / ...
    vram_mb: int | None = None
    has_xmx: bool = False
    pci_id: str = ""
    driver: str = ""                 # i915 / xe
    backends: list[str] = field(default_factory=list)  # sycl/vulkan/opencl/level_zero


@dataclass
class DispatchProfile:
    """What the router needs to know to fight the Arc dispatch wall."""
    dispatch_bound: bool             # True for Alchemist at batch=1
    recommend_min_ubatch: int        # amortize dispatch over larger microbatches
    prefer_graph_capture: bool       # Level-Zero immediate-cmdlist / graph reuse
    notes: str = ""


@dataclass
class HardwareReport:
    gpus: list[GpuInfo]
    oneapi: bool
    level_zero: bool
    cpu: str = ""
    total_ram_mb: int | None = None
    tools: dict[str, bool] = field(default_factory=dict)

    @property
    def primary_arc(self) -> GpuInfo | None:
        for g in self.gpus:
            if g.family in ("Alchemist", "Battlemage"):
                return g
        return self.gpus[0] if self.gpus else None

    def dispatch_profile(self) -> DispatchProfile:
        arc = self.primary_arc
        if arc and arc.family == "Alchemist":
            return DispatchProfile(
                dispatch_bound=True,
                recommend_min_ubatch=512,
                prefer_graph_capture=True,
                notes=(
                    "Alchemist: token-gen is dispatch/latency bound at batch=1. "
                    "Amortize with larger ubatch, prefer Level-Zero graph reuse, "
                    "and favour engines with continuous batching for throughput."
                ),
            )
        if arc and arc.family == "Battlemage":
            return DispatchProfile(
                dispatch_bound=False,
                recommend_min_ubatch=256,
                prefer_graph_capture=True,
                notes="Battlemage: improved scheduling; still benefits from batching.",
            )
        return DispatchProfile(
            dispatch_bound=False,
            recommend_min_ubatch=128,
            prefer_graph_capture=False,
            notes="No Arc GPU detected; CPU / generic fallback.",
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dispatch_profile"] = asdict(self.dispatch_profile())
        d["primary_arc"] = asdict(self.primary_arc) if self.primary_arc else None
        return d


def _classify(name: str) -> tuple[str, bool]:
    for key, (fam, xmx) in _INTEL_GPU_FAMILIES.items():
        if key.lower() in name.lower():
            return fam, xmx
    return "unknown", False


def _detect_from_lspci() -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    text = _run(["lspci", "-nn"])
    idx = 0
    for line in text.splitlines():
        if re.search(r"(VGA|Display|3D).*Intel", line, re.I) and (
            "Arc" in line or "DG2" in line or "BMG" in line or "Data Center GPU" in line
        ):
            m = re.search(r"\[([0-9a-f]{4}:[0-9a-f]{4})\]", line)
            pci = m.group(1) if m else ""
            name = line.split(":", 2)[-1].strip()
            fam, xmx = _classify(name)
            gpus.append(GpuInfo(index=idx, name=name, family=fam, has_xmx=xmx, pci_id=pci))
            idx += 1
    return gpus


def _augment_vram(gpus: list[GpuInfo]) -> None:
    """Fill VRAM from clinfo's per-device 'Global memory size' (bytes).

    clinfo enumerates the CPU as an OpenCL device too (its global memory == system
    RAM, ~96 GB), so we must match the GPU *device block* by name, not take the max.
    """
    if not gpus or not shutil.which("clinfo"):
        return
    text = _run(["clinfo"])
    # (device name, global-mem-bytes) pairs, in enumeration order.
    pairs = re.findall(
        r"Device Name\s+(.+?)\n.*?Global memory size\s+(\d+)", text, re.DOTALL
    )
    gpu_mems = [
        int(mem)
        for name, mem in pairs
        if re.search(r"Arc|Graphics|DG2|BMG", name, re.I)
        and "Core(TM)" not in name  # exclude the CPU device
    ]
    for g, mem in zip(gpus, gpu_mems):
        g.vram_mb = mem // (1024 * 1024)


def _detect_clinfo_backends(gpus: list[GpuInfo]) -> None:
    if not shutil.which("clinfo"):
        return
    text = _run(["clinfo", "-l"])
    if "Arc" in text or "Graphics" in text:
        for g in gpus:
            if "opencl" not in g.backends:
                g.backends.append("opencl")


def _detect_driver(gpus: list[GpuInfo]) -> None:
    lsmod = _run(["lsmod"])
    driver = "xe" if re.search(r"^xe\b", lsmod, re.M) else ("i915" if "i915" in lsmod else "")
    for g in gpus:
        g.driver = driver


def _read_file(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def _glob_exists(*patterns: str) -> bool:
    import glob
    return any(glob.glob(p) for p in patterns)


@lru_cache(maxsize=1)
def detect() -> HardwareReport:
    """Detect the machine's LLM-relevant hardware. Cached for the process."""
    gpus = _detect_from_lspci()
    _augment_vram(gpus)
    _detect_clinfo_backends(gpus)
    _detect_driver(gpus)

    # Backend availability — pure filesystem checks (no shell, no oneAPI banner).
    have_level_zero = _glob_exists(
        "/usr/lib/x86_64-linux-gnu/libze_loader.so*", "/usr/lib*/libze_loader.so*"
    ) or bool(shutil.which("xpu-smi"))
    have_oneapi = _glob_exists("/opt/intel/oneapi/setvars.sh")
    for g in gpus:
        if have_level_zero and "level_zero" not in g.backends:
            g.backends.append("level_zero")
        # SYCL/Vulkan presence is confirmed later by the engine probes; mark candidates.
        if have_oneapi:
            g.backends.append("sycl?")
        g.backends.append("vulkan?")

    # CPU + RAM — read /proc directly.
    cpu = ""
    m = re.search(r"model name\s*:\s*(.+)", _read_file("/proc/cpuinfo"))
    if m:
        cpu = m.group(1).strip()
    ram_mb = None
    m = re.search(r"MemTotal:\s*(\d+)\s*kB", _read_file("/proc/meminfo"))
    if m:
        ram_mb = int(m.group(1)) // 1024

    return HardwareReport(
        gpus=gpus,
        oneapi=have_oneapi,
        level_zero=have_level_zero,
        cpu=cpu,
        total_ram_mb=ram_mb,
        tools={
            "xpu-smi": bool(shutil.which("xpu-smi")),
            "clinfo": bool(shutil.which("clinfo")),
            "lspci": bool(shutil.which("lspci")),
            "ollama": bool(shutil.which("ollama")),
        },
    )


if __name__ == "__main__":
    import json
    print(json.dumps(detect().to_dict(), indent=2))
