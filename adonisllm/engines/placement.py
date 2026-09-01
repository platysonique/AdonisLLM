"""Placement brain — measurement-driven engine selection with reasons.

Every rule here traces to a measured finding in docs/INTEL_REPORT.md; the
returned reason cites it. Pure logic (no engine imports) so both the router
and the model-card layer can use it.
"""
from __future__ import annotations

# D3/D4: these architectures crash the Vulkan backend mid-generation on this
# stack; SYCL serves them. Typed GGUF architecture ids.
SYCL_ONLY_ARCHS = {"gpt-oss", "granitehybrid"}


def decide(arch: str, is_embedder: bool, workload: str,
           loaded_map: dict[str, str], kaimera_available: bool,
           quant: str = "", is_reranker: bool = False) -> tuple[str, str]:
    """(engine_name, reason). loaded_map: engine -> model path currently held."""
    # 0) rerankers: every request scores N documents in one shot — batch-class
    #    work with NO decode phase, so Kaimera's two children buy nothing and
    #    double the footprint. One SYCL child, the measured batch lane.
    if is_reranker:
        return ("llamacpp_sycl",
                "reranker: N-document scoring is batch-class encoder work — "
                "SYCL/XMX batch lane (+48% at batch-32, §3); no decode phase, "
                "so a single child, never Kaimera")
    # 1) capability rules outrank everything (a crash is slower than any lane)
    if arch in SYCL_ONLY_ARCHS:
        return ("llamacpp_sycl",
                f"capability rule: '{arch}' crashes the Vulkan backend "
                "(INTEL_REPORT D3/D4) — SYCL is its only lane")

    # 1b) I-quants (importance-matrix): measured on the GDN-27B IQ3_M —
    #     SYCL beat Vulkan on BOTH decode (+19%) and long-prompt e2e, the only
    #     dual-runner where Vulkan lost decode. IQ dequant favors XMX.
    if quant.startswith("IQ") and "llamacpp_sycl" not in loaded_map:
        return ("llamacpp_sycl",
                "I-quant rule: SYCL wins both phases on IQ quants "
                "(27B IQ3_M homecoming run: 7.0 vs 5.9 t/s decode)")

    # 2) embedders: Kaimera gives both measured lanes automatically
    if is_embedder:
        if kaimera_available and "kaimera" not in loaded_map:
            return ("kaimera",
                    "embedder: Kaimera routes batches→SYCL (+48%) and "
                    "singles→Vulkan (best single-shot) automatically (§3)")
        return ("llamacpp_sycl",
                "embedder bulk lane: SYCL/XMX +48% at batch-32 (§3)")

    # 3) workload lane law #6
    if workload == "throughput":
        if "llamacpp_sycl" in loaded_map:
            return ("llamacpp_vulkan",
                    "throughput wanted but SYCL is occupied — never double-park "
                    "on SYCL (law #2: all-SYCL co-serving collapses)")
        return ("llamacpp_sycl",
                "throughput lane: SYCL scales with parallel slots "
                "(84.7 t/s aggregate at np=4, law #6)")

    # 4) latency default: Vulkan wins/ties solo decode on every dual-runner
    #    (census §3: up to +59% small models) — unless it's already occupied
    #    and SYCL is free (mixed-backend beats waiting, 2.3× law #4).
    if "llamacpp_vulkan" in loaded_map and "llamacpp_sycl" not in loaded_map:
        return ("llamacpp_sycl",
                "Vulkan occupied, SYCL free — mixed-backend co-serving beats "
                "same-backend 2.3× (§4.1)")
    return ("llamacpp_vulkan",
            "latency lane: Vulkan wins/ties solo decode across the census "
            "(up to +59% on small models, §3)")
