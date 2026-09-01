"""Hardware detection for AdonisLLM.

Detects Intel Arc GPUs, VRAM, the oneAPI / Level-Zero stack, and builds a
"dispatch profile" — on Arc (especially Alchemist) token generation is bound by
kernel-dispatch overhead, not raw compute. The router uses this to choose
engines and tuning defaults.

LAW: no regex. All facts come from typed sources — /sys PCI ids, xpu-smi JSON,
/proc fields split on ':'. Unknown stays unknown (fail-closed).
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from pathlib import Path

# PCI device-id → (marketing name, family, has XMX). Typed hardware vocabulary
# from Intel's published id tables, keyed on exact ids — not name patterns.
_INTEL_VENDOR = "0x8086"
_DEVICE_TABLE = {
    # Alchemist (DG2)
    "0x56a0": ("Arc A770", "Alchemist", True),
    "0x56a1": ("Arc A750", "Alchemist", True),
    "0x56a2": ("Arc A580", "Alchemist", True),
    "0x56a5": ("Arc A380", "Alchemist", True),
    "0x56a6": ("Arc A310", "Alchemist", True),
    "0x5690": ("Arc A770M", "Alchemist", True),
    "0x5691": ("Arc A730M", "Alchemist", True),
    "0x5692": ("Arc A550M", "Alchemist", True),
    "0x5693": ("Arc A370M", "Alchemist", True),
    "0x5694": ("Arc A350M", "Alchemist", True),
    # Battlemage (BMG)
    "0xe20b": ("Arc B580", "Battlemage", True),
    "0xe20c": ("Arc B570", "Battlemage", True),
    "0xe210": ("Arc Pro B-series", "Battlemage", True),
    "0xe211": ("Arc Pro B70", "Battlemage", True),
    "0xe212": ("Arc Pro B60", "Battlemage", True),
}


def _run(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout, check=False)
        return out.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def process_vram_mb(pid: int) -> int:
    """Real Arc VRAM (MB) a process holds, from /proc/<pid>/fdinfo.

    xpu-smi reports 0 on this xe/Level-Zero stack and the driver caches
    freed VRAM, so neither shows truth; drm-total-local0 in fdinfo is the
    accurate per-process device-memory figure (max across DRM fds to avoid
    double-counting shared buffers). A dead child reads 0 — which is the point.
    """
    best = 0
    try:
        for fd in Path(f"/proc/{pid}/fdinfo").iterdir():
            try:
                for line in fd.read_text().splitlines():
                    if line.startswith("drm-total-local0:"):
                        kib = int("".join(c for c in line.split(":", 1)[1] if c.isdigit()) or 0)
                        best = max(best, kib)
            except (OSError, ValueError):
                continue
    except OSError:
        return 0
    return best // 1024


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


@dataclass
class GpuInfo:
    index: int
    name: str
    family: str = "unknown"
    vram_mb: int | None = None
    has_xmx: bool = False
    pci_id: str = ""
    driver: str = ""
    backends: list[str] = field(default_factory=list)


@dataclass
class DispatchProfile:
    """What the router needs to know to fight the Arc dispatch wall."""
    dispatch_bound: bool
    recommend_min_ubatch: int
    prefer_graph_capture: bool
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
                dispatch_bound=True, recommend_min_ubatch=1024,  # T1r measured
                prefer_graph_capture=True,
                notes=("Alchemist: token-gen is dispatch/latency bound at batch=1. "
                       "Amortize with larger ubatch, prefer Level-Zero graph reuse, "
                       "favour continuous batching for throughput."),
            )
        if arc and arc.family == "Battlemage":
            return DispatchProfile(
                dispatch_bound=False, recommend_min_ubatch=256,
                prefer_graph_capture=True,
                notes="Battlemage: improved scheduling; still benefits from batching.",
            )
        return DispatchProfile(
            dispatch_bound=False, recommend_min_ubatch=128,
            prefer_graph_capture=False,
            notes="No Arc GPU detected; CPU / generic fallback.",
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dispatch_profile"] = asdict(self.dispatch_profile())
        d["primary_arc"] = asdict(self.primary_arc) if self.primary_arc else None
        return d


def _detect_gpus_sysfs() -> list[GpuInfo]:
    """Enumerate GPUs from /sys/class/drm — typed vendor/device ids, no parsing."""
    gpus: list[GpuInfo] = []
    drm = Path("/sys/class/drm")
    if not drm.exists():
        return gpus
    idx = 0
    for card in sorted(drm.glob("card*")):
        if not card.name[len("card"):].isdigit():   # skip card0-DP-1 etc.
            continue
        dev = card / "device"
        vendor = _read(dev / "vendor")
        if vendor != _INTEL_VENDOR:
            continue
        device_id = _read(dev / "device").lower()
        name, family, xmx = _DEVICE_TABLE.get(
            device_id, (f"Intel GPU {device_id}", "unknown", False)
        )
        driver = ""
        drv_link = dev / "driver"
        if drv_link.is_symlink():
            driver = drv_link.resolve().name
        gpus.append(GpuInfo(
            index=idx, name=name, family=family, has_xmx=xmx,
            pci_id=f"{_INTEL_VENDOR}:{device_id}", driver=driver,
        ))
        idx += 1
    return gpus


def _augment_vram_xpu_smi(gpus: list[GpuInfo]) -> None:
    """VRAM from xpu-smi JSON. The summary listing has no memory field; the
    per-device query (`discovery -d N -j`) reports memory_physical_size as a
    '15473.62 MiB'-style string — parsed with split(), typed unit vocabulary."""
    if not gpus or not shutil.which("xpu-smi"):
        return
    try:
        listing = json.loads(_run(["xpu-smi", "discovery", "-j"]))
    except ValueError:
        return
    devices = listing.get("device_list", []) if isinstance(listing, dict) else []
    unit_mb = {"MiB": 1.0, "GiB": 1024.0, "B": 1.0 / (1024 * 1024)}
    for g, d in zip(gpus, devices):
        dev_id = d.get("device_id")
        if dev_id is None:
            continue
        try:
            detail = json.loads(_run(["xpu-smi", "discovery", "-d", str(dev_id), "-j"]))
        except ValueError:
            continue
        mem = detail.get("memory_physical_size")
        if isinstance(mem, (int, float)) and mem > 0:
            g.vram_mb = int(mem) if mem < 1e6 else int(mem // (1024 * 1024))
        elif isinstance(mem, str):
            parts = mem.split()
            if parts and parts[0].replace(".", "", 1).isdigit():
                scale = unit_mb.get(parts[1], 1.0) if len(parts) > 1 else 1.0
                g.vram_mb = int(float(parts[0]) * scale)


def _augment_vram_drm(gpus: list[GpuInfo]) -> None:
    """Fallback VRAM from the xe driver's lmem sysfs entry, when exposed."""
    drm = Path("/sys/class/drm")
    cards = [c for c in sorted(drm.glob("card*"))
             if c.name[len("card"):].isdigit()
             and _read(c / "device" / "vendor") == _INTEL_VENDOR]
    for g, card in zip(gpus, cards):
        if g.vram_mb:
            continue
        for probe in ("device/tile0/gt0/lmem_total_bytes", "lmem_total_bytes"):
            v = _read(card / probe)
            if v.isdigit():
                g.vram_mb = int(v) // (1024 * 1024)
                break


def _proc_field(path: str, key: str) -> str:
    """First '<key> : value' line from a /proc table — split, no patterns."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith(key):
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        return parts[1].strip()
    except OSError:
        pass
    return ""


@lru_cache(maxsize=1)
def detect() -> HardwareReport:
    """Detect the machine's LLM-relevant hardware. Cached for the process."""
    gpus = _detect_gpus_sysfs()
    _augment_vram_xpu_smi(gpus)
    _augment_vram_drm(gpus)

    have_level_zero = any(
        Path(p).exists() for p in (
            "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
            "/usr/lib/x86_64-linux-gnu/libze_loader.so",
            "/usr/lib64/libze_loader.so.1",
        )
    ) or bool(shutil.which("xpu-smi"))
    have_oneapi = Path("/opt/intel/oneapi/setvars.sh").exists()

    for g in gpus:
        if have_level_zero:
            g.backends.append("level_zero")
        if have_oneapi:
            g.backends.append("sycl?")
        g.backends.append("vulkan?")

    cpu = _proc_field("/proc/cpuinfo", "model name")
    mem_kb = _proc_field("/proc/meminfo", "MemTotal").split()
    ram_mb = int(mem_kb[0]) // 1024 if mem_kb and mem_kb[0].isdigit() else None

    return HardwareReport(
        gpus=gpus, oneapi=have_oneapi, level_zero=have_level_zero,
        cpu=cpu, total_ram_mb=ram_mb,
        tools={
            "xpu-smi": bool(shutil.which("xpu-smi")),
            "clinfo": bool(shutil.which("clinfo")),
            "ollama": bool(shutil.which("ollama")),
        },
    )


if __name__ == "__main__":
    print(json.dumps(detect().to_dict(), indent=2))
