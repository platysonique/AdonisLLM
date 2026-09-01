"""Capability audit — does the engine DELIVER what it DECLARES?

`EngineCapabilities` was originally authored as a design document: every flag
was set to what llama.cpp *can* do, before anything was wired. Nothing ever
compared the declaration against reality, so the server advertised
`completion`, `tokenize` and `lora` for months while returning 404 or raising
EngineCapabilityError.

This module makes that comparison mechanical. Each capability names its own
evidence — an overridden method, a launch flag, or a payload field — and the
audit reports any flag that cannot produce it. A declared capability with no
delivery path is a defect, not a roadmap entry.
"""
from __future__ import annotations

from pathlib import Path

from .base import Engine, GenerationRequest, SamplingParams

# capability -> method that must be overridden from the base class
_BY_METHOD = {
    "embeddings": "embed",
    "tokenize": "tokenize",
}

# capability -> (load opts that should trigger it, flag the child must receive)
# `siblings` are files created next to the probe model, for capabilities the
# engine discovers from the model's own directory rather than from an opt.
_BY_FLAG = {
    "vision_input": ({}, "--mmproj", ["mmproj-probe.gguf"]),
    "speculative": ({"draft_model": "/tmp/d.gguf"}, "-md", []),
    "lora": ({"lora": "/tmp/l.gguf"}, "--lora", []),
    "kv_cache_quant": ({}, "-ctk", []),
    "flash_attention": ({}, "-fa", []),
    "continuous_batching": ({}, "-cb", []),
}

# capability -> request field that must survive into the upstream payload
_BY_PAYLOAD = {
    "tools": ("tools", [{"type": "function",
                         "function": {"name": "f", "parameters": {}}}]),
    "grammar": ("grammar", "root ::= \"a\""),
    "json_schema": ("json_schema", {"type": "object"}),
    "logprobs": ("logprobs", True),
}


def audit_engine(eng: Engine) -> list[dict]:
    """Every declared capability that cannot show evidence of delivery."""
    caps = eng.capabilities()
    gaps: list[dict] = []

    for cap, meth in _BY_METHOD.items():
        if not getattr(caps, cap):
            continue
        if getattr(type(eng), meth, None) is getattr(Engine, meth, None):
            gaps.append({"capability": cap, "declared": True,
                         "evidence": f"{meth}() not overridden — base raises",
                         "verdict": "NOT DELIVERED"})

    builder = getattr(eng, "_launch_flags", None)
    if builder is not None:
        import tempfile
        for cap, (opts, flag, siblings) in _BY_FLAG.items():
            if not getattr(caps, cap):
                continue
            try:
                with tempfile.TemporaryDirectory() as d:
                    probe = Path(d) / "model.gguf"
                    probe.touch()
                    for sib in siblings:
                        (Path(d) / sib).touch()
                    flags = builder(str(probe), **opts)
            except Exception as ex:                      # noqa: BLE001
                gaps.append({"capability": cap, "declared": True,
                             "evidence": f"launch flags unbuildable: {ex}",
                             "verdict": "UNVERIFIABLE"})
                continue
            if flag not in flags:
                gaps.append({"capability": cap, "declared": True,
                             "evidence": f"{flag} never passed to the child",
                             "verdict": "NOT DELIVERED"})

    payload = getattr(eng, "_payload", None)
    if payload is not None:
        for cap, (field, value) in _BY_PAYLOAD.items():
            if not getattr(caps, cap):
                continue
            req = GenerationRequest(model="m", messages=[],
                                    sampling=SamplingParams())
            setattr(req, field, value)
            try:
                body = payload(req, False)
            except Exception as ex:                      # noqa: BLE001
                gaps.append({"capability": cap, "declared": True,
                             "evidence": f"payload unbuildable: {ex}",
                             "verdict": "UNVERIFIABLE"})
                continue
            if field not in body and cap not in body:
                gaps.append({"capability": cap, "declared": True,
                             "evidence": f"{field!r} dropped before the child",
                             "verdict": "NOT DELIVERED"})
    return gaps


def audit_all(engines: list[Engine]) -> dict:
    report = {e.name: audit_engine(e) for e in engines}
    return {"engines": report,
            "clean": all(not g for g in report.values()),
            "total_gaps": sum(len(g) for g in report.values())}
