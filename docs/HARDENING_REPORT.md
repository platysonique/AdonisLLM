# AdonisLLM — Hardening Campaign (waves 1+2, 2026-08-31)

Raw logs: `logs/harden_results.txt`, `logs/harden2_results.txt`.

## Bugs found and fixed (verified live)
| Bug | Found by | Fix |
|---|---|---|
| Dead engine child still reported as loaded (err=None) — green light on a dead process | H2 kill-mid-generation | `loaded_model` → None unless child alive; Kaimera requires both children |
| `/v1/embeddings` dead end-to-end | E1 | two root causes: child lacked `--embeddings`; then llama-server's `b ≤ ub` embeddings constraint; then generative `pooling=none` rejected by the OAI endpoint → `--pooling last` default (per-load override). Now E2E: 2 vectors, dim 2560 ✅ |
| Wave-1 H1 cycling numbers invalid (6s/30 cycles) | self-audit vs 2.8s real load | harness redone: H1r times each load AND proves it with a generation |

## Certifications (all PASS)
- **Lifecycle** (H1r): 8 full load/unload cycles, real loads 2.57–3.13s, every
  cycle generation-verified, **zero children left** on engine ports after.
- **Crash recovery** (H2): in-flight request fails honestly, reload + generate
  clean afterward.
- **Constrained decoding** (G1/J1): GBNF grammar → exactly `yes`; JSON-schema →
  valid conforming JSON. **Both engines.**
- **Soak** (S1): 15 minutes, **384 consecutive generations, zero failures**,
  throughput stable 37.4–38.3 t/s (no thermal or leak drift; slight warm-up gain).

## Measured tuning (applied to engine defaults)
- **ubatch** (T1r, temp-0 identical outputs): SYCL improves ~10% up to ub=1024
  then plateaus; Vulkan insensitive. → default `-b 1024 -ub 1024` (also
  satisfies the embeddings constraint).
- **KV-cache quant** (T2r, vulkan/4B/short-ctx): f16 fastest; q8_0 +3%; q4_0
  +17% slower. q8_0 stays default (halves KV memory; cost small). NOTE: q8_0
  KV changed greedy output vs f16 (D6 family — KV quantization also perturbs
  numerics enough to flip token ties).
- **Concurrency** (wave-1 H3): SYCL np=4 → 84.7 t/s aggregate (3.2×), beats
  Vulkan under parallel load → routing law #6: SYCL=throughput lane,
  Vulkan=latency lane.
- **Flash attention** (wave-1 T3): mandatory on Vulkan (2.3×); neutral on SYCL
  at 4B.

## Known limitation (stated, not hidden)
- Live VRAM *usage* telemetry is unavailable via xpu-smi on this driver stack
  (discovery reports capacity only; stats JSON exposes no used-memory field).
  The VRAM guard therefore runs on calibrated static arithmetic (weights +
  0.9–1.0GB/child, measured via loadfail boundaries). Level-Zero sysman
  direct query is the future path.
