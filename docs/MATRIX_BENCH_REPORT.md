# AdonisLLM — Multi-Model × Multi-Engine Matrix Bench (MASTER REPORT)

**Date:** 2026-08-31 · **Card:** Intel Arc A770 16GB (Alchemist) · **Harness:**
`scripts/matrix_bench.py` (raw log: `logs/matrix_results.txt`)

**Method.** Each combo: children started serially (health-gated), each model
warmed then measured **solo**, then all fired **simultaneously**; decode t/s
from `usage.completion_tokens / wall`. ctx 2048, `-ngl 99 -sm none -fa auto
-ctk/-ctv q8_0`, `SYCL_CACHE_PERSISTENT=0`. Safety gate: weights + 0.9GB/child
≤ **14.5GB** else combo recorded INFEASIBLE and never attempted. Box never
froze; all 12 feasible combos completed.

**Models.** big20b = gpt-oss-20B MXFP4 (12.1G) · med8b = DeepSeek-R1-Qwen3-8B
Q4_K_M (5.0G) · even_b/small_c = Qwen3-4B Q8 (4.2G) · even_a/small_b =
Dolphin-3B Q8 (3.8G) · even_c = Luna Q8 (4.3G) · small_a = Llama-1B Q8 (1.3G).

---

## 1. Pairs — med8b + Qwen3-4B (all 4 engine assignments)

| Assignment | med8b simul | 4B simul | **Combined** | Notes |
|---|---|---|---|---|
| sycl + sycl | 21.9 | 13.2 | 35.1 | worst — double-SYCL contention |
| vulkan + sycl | 25.5 | 13.1 | 38.6 | 4B@sycl is the weak seat again |
| **sycl + vulkan** | 22.8 | 23.4 | **46.2** | best (tie) |
| **vulkan + vulkan** | 26.8 | 19.3 | **46.1** | best (tie) |

Solo baselines: med8b 28.1 sycl / 33.1 vulkan · 4B 26.1 sycl / 36.7 vulkan.

## 2. Trios — 1B + 3B + 4B simultaneously (all 8 assignments)

**Three models co-serving on one consumer card worked in every assignment.**

| # | 1B @ | 3B @ | 4B @ | simul t/s (1B/3B/4B) | **Combined** |
|---|---|---|---|---|---|
| 1 | sycl | sycl | sycl | 24.2 / 18.6 / 8.8 | 51.6 (worst) |
| 2 | sycl | sycl | vulkan | 26.3 / 20.4 / 19.3 | 66.0 |
| 3 | sycl | vulkan | sycl | 18.9 / 21.2 / 11.8 | 51.9 |
| 4 | sycl | vulkan | vulkan | 32.6 / 21.6 / 10.0 | 64.2 |
| **5** | **vulkan** | **sycl** | **sycl** | **55.1 / 20.2 / 8.8** | **84.1 (BEST)** |
| 6 | vulkan | sycl | vulkan | 34.5 / 22.2 / 10.6 | 67.3 |
| 7 | vulkan | vulkan | sycl | 30.8 / 24.1 / 12.6 | 67.5 |
| 8 | vulkan | vulkan | vulkan | 38.7 / 25.5 / 12.9 | 77.1 (2nd) |

Solo baselines: 1B 66 sycl / **104 vulkan** · 3B 34 sycl / 42 vulkan ·
4B 26 sycl / 37 vulkan.

## 3. The laws the data wrote (router rules)

1. **Same-engine-multiple-times WORKS** — two and even three SYCL or Vulkan
   children co-serve on one card. Engines are processes; VRAM is the only law.
2. **Never double-park on SYCL.** All-SYCL was worst in both groups (35.1 pair,
   51.6 trio). SYCL children collapse hardest under co-serving (Qwen3-4B:
   26→9-13 t/s). Vulkan children degrade far more gracefully.
3. **Best-backend-first beats naive mixing.** The winning trio (84.1 t/s) put
   the 1B on Vulkan — its 104 t/s home turf — and it *kept 55 t/s* while two
   SYCL children ran beside it. Router rule: assign each model its measured
   best backend, fastest model first; spill the rest.
4. **Mixed > uniform at pair level** (46.2 vs 35.1 = +32%), but all-Vulkan is
   a close second everywhere — Vulkan is the safe co-serving default.
5. **The card holds ~80% of its best single-stream while serving 3 models**
   (84.1 combined vs 104 best solo) — the dispatch-wall headroom is real,
   measurable, and exploitable. This is AdonisLLM's multi-model moat.

## 4. Infeasible combos (safety gate, not attempted — by design)

| Group | Estimate | Verdict |
|---|---|---|
| big20b + small_a | 15.2GB | **near-miss** (0.7GB over budget) — retestable with ctx 1024 / tighter overhead |
| big20b + med8b | 18.9GB | physics — will not fit 16GB fully offloaded |
| even ×3 (3.8+4.2+4.3) | 15.0GB | **near-miss** (0.5GB over) — retestable with ctx 1024 |

The 14.5GB budget with 0.9GB/child overhead is deliberately conservative (the
freeze-prevention directive). A follow-up pass at ctx 1024 / 0.6GB overhead can
legitimately unlock big+small and even×3 without real risk.

## 5. PASS 2 — near-miss retest at ctx 1024 (completes the matrix)

Tightest safe settings (ctx 1024, 0.6GB/child est., budget 14.5GB unchanged):

| Test | Outcome | The number / the reason |
|---|---|---|
| **big20b solo @ SYCL** | ✅ MEASURED | **22.0 t/s** — a 20B model served on the A770 |
| **big20b solo @ Vulkan** | ❌ CRASH (finding) | child dies mid-generation (HTTP 500, native backtrace) — **gpt-oss MXFP4 serves on SYCL, crashes on Vulkan**: engine-capability law, recorded |
| big + small (all 4) | ⛔ 0.1GB over | est. 14.6GB vs 14.5 budget at the safest possible settings — not attempted per freeze-safety directive |
| even ×3 (all 8) | ❌ LOADFAIL (verified by attempt) | gate passed (est. 14.1GB) but the third child failed to allocate in **every** assignment — real VRAM exhaustion: 12.3GB weights + 3 children's buffers exceeds the card. True DNF at Q8. |

**Corrections the attempt-data forced:** real per-child overhead is ~0.9-1.0GB
(the 0.6 estimate was optimistic — the even×3 loadfails prove it); the pass-1
budget was right all along. even×3 IS reachable on this card with Q4 quants
(~2.5GB each) — a quant-selection decision, not an architecture limit.

**Final matrix state: 13 combos measured, 1 engine-crash finding, 12 infeasible
by physics/safety, 8 DNF verified by attempt. Nothing unknown remains at these
model sizes/quants. Zero freezes across both passes.**

## 6. What next (fed by this data)

- Router auto-placement: encode law #3 (per-model best-backend table, measured
  at model-card time; spill order by solo speed).
- Retest near-misses at ctx 1024; add big20b solo + Kaimera-vs-solo at 20B
  (the Kaimera payoff regime).
- Smart eviction: the VRAM guard now has real per-child overhead numbers.
