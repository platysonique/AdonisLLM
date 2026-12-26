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
from .llamacpp_cpu import LlamaCppCpuEngine
from .kaimera import KaimeraEngine, kaimera_copy
from .remote import RemoteEngine
from .placement import decide


def _timings(eng) -> dict:
    """The engine's own figures for its last turn. A both-halves engine (kaimera) reads with one half and
    writes with the other, and kept neither on itself, so the speed test showed «reading 0.0s writing 0.0s»
    and called the whole turn unaccounted (2026-12-25). Reading = what both halves read; writing = the
    writing half's."""
    own = getattr(eng, "last_timings", None)
    if own:
        return own
    dec = getattr(getattr(eng, "_decode", None), "last_timings", None) or {}
    pre = getattr(eng, "last_prefill_timings", None) or {}
    if not dec and not pre:
        return {}
    out = dict(dec)
    out["prompt_ms"] = (pre.get("prompt_ms") or 0) + (dec.get("prompt_ms") or 0)
    out["prompt_n"] = (pre.get("prompt_n") or 0) + (dec.get("prompt_n") or 0)
    out["cache_n"] = pre.get("cache_n") if pre.get("cache_n") is not None else dec.get("cache_n")
    out["prompt_per_second"] = (pre.get("prompt_per_second") if (pre.get("prompt_n") or 0) > 1
                                else dec.get("prompt_per_second"))
    return out


def engine_copy(cls: type[Engine], n: int, port_step: int) -> type[Engine]:
    """Engine number n of the same kind (his words 2026-12-19: «i want multiple loads of
    same engines damnit»). Everything an engine names after itself (child log, slot
    folder, process name) follows its name; the child port moves by port_step per copy,
    so copies never collide. Copy 1 is the original, untouched."""
    return type(f"{cls.__name__}{n}", (cls,), {"name": f"{cls.name}{n}",
                                               "child_port": cls.child_port + port_step * (n - 1)})


# name -> factory. New engines register here as they're implemented.
_ENGINE_FACTORIES: dict[str, type[Engine]] = {
    "llamacpp_sycl": LlamaCppSyclEngine,
    "llamacpp_vulkan": LlamaCppVulkanEngine,
    "llamacpp_cpu": LlamaCppCpuEngine,
    "kaimera": KaimeraEngine,
    # more Kaimeras at once (his question 2026-12-19), each with its own ports and files
    "kaimera2": kaimera_copy(2),
    "kaimera3": kaimera_copy(3),
    # more loads of the same engines (his words 2026-12-19); ports +100
    "llamacpp_sycl2": engine_copy(LlamaCppSyclEngine, 2, 100),
    "llamacpp_sycl3": engine_copy(LlamaCppSyclEngine, 3, 100),
    "llamacpp_vulkan2": engine_copy(LlamaCppVulkanEngine, 2, 100),
    "llamacpp_vulkan3": engine_copy(LlamaCppVulkanEngine, 3, 100),
    "llamacpp_cpu2": engine_copy(LlamaCppCpuEngine, 2, 100),
    "llamacpp_cpu3": engine_copy(LlamaCppCpuEngine, 3, 100),
}

# Another machine's card, only when one is configured (ADONIS_REMOTE_HOST). Ports +1 per copy.
if get_settings().remote_host:
    if RemoteEngine.name in _ENGINE_FACTORIES or RemoteEngine.name in ("", "auto"):
        raise ValueError(f"ADONIS_REMOTE_NAME={RemoteEngine.name!r} is already an engine name")
    _ENGINE_FACTORIES |= {e.name: e for e in (
        RemoteEngine, engine_copy(RemoteEngine, 2, 1), engine_copy(RemoteEngine, 3, 1))}


def is_remote(name: str) -> bool:
    """True when this engine runs on another machine's card."""
    return bool(getattr(_ENGINE_FACTORIES.get(name), "remote", False))


# Live singletons (one instance per engine kind; each manages its own child).
_INSTANCES: dict[str, Engine] = {}


def get_engine(name: str) -> Engine:
    if name not in _INSTANCES:
        if name not in _ENGINE_FACTORIES:
            raise KeyError(f"unknown engine {name!r}")
        _INSTANCES[name] = _ENGINE_FACTORIES[name]()
    return _INSTANCES[name]


def live_engines() -> list[Engine]:
    """Engine INSTANCES that have actually been constructed.

    available_engines() reports dicts for the API; this returns the objects
    themselves, which is what shutdown needs to terminate real children.
    """
    return list(_INSTANCES.values())


def engine_sees(eng) -> bool:
    """True when the running model was started with a vision file (mmproj) and so can take pictures.
    Kaimera reads pictures on its prefill child, so that child is asked."""
    if not getattr(eng, "loaded_model", None):
        return False
    if getattr(eng, "_is_vision", False):
        return True
    pre = getattr(eng, "_prefill", None)
    return bool(pre is not None and getattr(pre, "_is_vision", False))


async def engine_takes(eng) -> dict:
    """What the running model takes besides text: {"vision": bool, "audio": bool}. Asked of the model server
    itself (its /props "modalities"), which knows what the loaded model and its vision/audio file can do.
    Kaimera answers picture and audio requests on its prefill child, so that child is asked. When the server
    does not answer, a picture goes by whether a vision file was loaded, and audio is not taken."""
    takes = {"vision": engine_sees(eng), "audio": False}
    if not getattr(eng, "loaded_model", None):
        return {"vision": False, "audio": False}
    child = getattr(eng, "_prefill", None) or eng
    port = getattr(child, "child_port", None) or getattr(child, "_port", None)
    if not port:
        return takes
    try:
        import httpx
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"http://127.0.0.1:{port}/props")
            r.raise_for_status()
            m = (r.json() or {}).get("modalities")
        if isinstance(m, dict):
            takes = {"vision": bool(m.get("vision")), "audio": bool(m.get("audio"))}
    except Exception:
        pass
    return takes


def available_engines() -> list[dict]:
    """Report every registered engine and whether its runtime is present."""
    out = []
    for name in _ENGINE_FACTORIES:
        eng = get_engine(name)
        out.append({
            "name": name,
            "remote": is_remote(name),
            "available": eng.is_available(),
            "capabilities": eng.capabilities().__dict__,
            "loaded_model": eng.loaded_model,
            "vision": engine_sees(eng),
            "loading": eng.is_loading,
            "idle_seconds": (None if eng.last_used is None or not eng.loaded_model
                             else round(__import__("time").monotonic() - eng.last_used)),
            "vram_used_mb": eng.vram_used_mb(),
            "gpu_active": getattr(eng, "gpu_active", None),
            # The per-model preferences this engine was started with. Set by
            # _apply_prefs on load; reported here because the console cannot
            # see an attribute it is never told about -- the engine held these
            # and the API did not say so, which is the whole declared-not-
            # delivered shape all over again.
            "serving_id": (getattr(eng, "serving_id", None)
                           if eng.loaded_model else None),
            # every name it answers to (the Model ID box takes several, comma-separated)
            "serving_ids": (getattr(eng, "serving_ids", None)
                            if eng.loaded_model else None),
            "prosys": getattr(eng, "prosys", None) if eng.loaded_model else None,
            "prosys_by_name": getattr(eng, "prosys_by_name", None) if eng.loaded_model else None,
            # the child's own last timings -- what the speed test is made of
            "last_prefill_tps": _timings(eng).get("prompt_per_second") or getattr(eng, "last_prefill_tps", None),
            "last_decode_tps": _timings(eng).get("predicted_per_second") or getattr(eng, "last_decode_tps", None),
            "last_timings": _timings(eng) or None,
            # what each conversation slot still holds, in tokens (a both-halves engine keeps the record).
            # Writing reads across all of it, so the speed page warns when old conversations are left behind.
            "held_tokens": ([len(h) if h else 0 for h in getattr(eng, "_slot_tokens", None)]
                            if getattr(eng, "_slot_tokens", None) is not None else None),
            "memory_store": (getattr(eng, "memory_store", None)
                             if eng.loaded_model else None),
            # only meaningful while a model is actually up
            "loaded_ctx": (getattr(eng, "loaded_ctx", None)
                           if eng.loaded_model else None),
            # MANAGED CONTEXT. Reported because a consumer budgets its work on
            # these: how much of the window is pinned, whether the child is
            # really rolling (one of four honest values -- never a bare "on"),
            # and how many requests it serves at once. The engine held these and
            # the API not saying so is the same declared-not-delivered bug this
            # listing was already fixed for once.
            "manage_context": (getattr(eng, "manage_context", False)
                               if eng.loaded_model else False),
            "reserve_tokens": (getattr(eng, "reserve_resolved", 0)
                               if eng.loaded_model else None),
            "reserve_note": (getattr(eng, "reserve_note", None)
                             if eng.loaded_model else None),
            "context_shift": (getattr(eng, "context_shift", None)
                              if eng.loaded_model else None),
            "slots": (getattr(eng, "loaded_slots", 1)
                      if eng.loaded_model else None),
            "loaded_reasoning": (getattr(eng, "loaded_reasoning", None)
                                 if eng.loaded_model else None),
            "loaded_reasoning_effort": (getattr(eng, "loaded_reasoning_effort", None)
                                        if eng.loaded_model else None),
            "loaded_reasoning_budget": (getattr(eng, "loaded_reasoning_budget", None)
                                        if eng.loaded_model else None),
            "last_error": eng.last_error,
            "last_decision": getattr(eng, "last_decision", None),
            "preread_running": bool(getattr(eng, "preread_running", False)),   # her side's idle check reads this
        })
    return out


def plan(model: ModelInfo | None, workload: Workload = Workload.LATENCY) -> tuple[str, str]:
    """Measurement-driven placement: (engine_name, reason). Falls back to the
    static preference chain when the chosen engine isn't available."""
    loaded = {n: e.loaded_model for n in _ENGINE_FACTORIES
              if (e := get_engine(n)).loaded_model}
    kaimera_ok = get_engine("kaimera").is_available()
    name, reason = decide(
        arch=(model.architecture if model else ""),
        is_embedder=bool(model and model.is_embedder),
        workload=workload.value if hasattr(workload, "value") else str(workload),
        loaded_map=loaded, kaimera_available=kaimera_ok,
        quant=(model.quant if model else ""),
        is_reranker=bool(model and model.is_reranker))
    if get_engine(name).is_available():
        return name, reason
    s = get_settings()
    for fallback in s.engine_preference:
        if fallback in _ENGINE_FACTORIES and get_engine(fallback).is_available():
            return fallback, f"{name} unavailable — preference-chain fallback ({reason})"
    return name, reason


def select_engine(model: ModelInfo | None, workload: Workload = Workload.LATENCY) -> Engine:
    """Choose the best available engine for this model + workload.

    Order follows config.engine_preference, filtered by availability. When more
    than one is available the workload biases the choice (throughput → prefer
    continuous-batching engines like OpenVINO/vLLM; latency → llama.cpp SYCL).
    """
    name, _reason = plan(model, workload)
    return get_engine(name)
