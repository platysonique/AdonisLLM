"""Engine router — the Arc-aware brain that picks an engine per request.

Registry of engine classes + selection by (model family/arch, workload, hardware,
availability), with a fallback chain. For v0 this prefers llama.cpp SYCL (the only
Arc path with Qwen3.6 Gated-DeltaNet + MTP), then Vulkan, then OpenVINO/vLLM.
"""
from __future__ import annotations

from ..config import get_settings
from ..models.registry import ModelInfo
from .base import Engine, Workload
from .llamacpp_sycl import LlamaCppSyclEngine
from .llamacpp_vulkan import LlamaCppVulkanEngine
from .kaimera import KaimeraEngine

# name -> factory. New engines register here as they're implemented.
_ENGINE_FACTORIES: dict[str, type[Engine]] = {
    "llamacpp_sycl": LlamaCppSyclEngine,
    "llamacpp_vulkan": LlamaCppVulkanEngine,
    "kaimera": KaimeraEngine,
}

# Live singletons (one instance per engine kind; each manages its own child).
_INSTANCES: dict[str, Engine] = {}


def get_engine(name: str) -> Engine:
    if name not in _INSTANCES:
        if name not in _ENGINE_FACTORIES:
            raise KeyError(f"unknown engine {name!r}")
        _INSTANCES[name] = _ENGINE_FACTORIES[name]()
    return _INSTANCES[name]


def available_engines() -> list[dict]:
    """Report every registered engine and whether its runtime is present."""
    out = []
    for name in _ENGINE_FACTORIES:
        eng = get_engine(name)
        out.append({
            "name": name,
            "available": eng.is_available(),
            "capabilities": eng.capabilities().__dict__,
            "loaded_model": eng.loaded_model,
            "loading": eng.is_loading,
            "last_error": eng.last_error,
        })
    return out


def select_engine(model: ModelInfo | None, workload: Workload = Workload.LATENCY) -> Engine:
    """Choose the best available engine for this model + workload.

    Order follows config.engine_preference, filtered by availability. When more
    than one is available the workload biases the choice (throughput → prefer
    continuous-batching engines like OpenVINO/vLLM; latency → llama.cpp SYCL).
    """
    s = get_settings()
    pref = list(s.engine_preference)
    if workload == Workload.THROUGHPUT:
        # bubble batching-oriented engines up
        pref.sort(key=lambda n: 0 if n in ("openvino_ir", "vllm_xpu") else 1)

    for name in pref:
        if name not in _ENGINE_FACTORIES:
            continue
        eng = get_engine(name)
        if eng.is_available():
            return eng

    # Nothing available — return the preferred one so callers get a clear
    # "engine not built" error from load(), not a silent None.
    return get_engine(pref[0] if pref and pref[0] in _ENGINE_FACTORIES else "llamacpp_sycl")
