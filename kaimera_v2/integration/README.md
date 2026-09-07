# Kaimera v2 — the integrated source (authoritative record)

The Kaimera v2 invention (cross-API zero-copy KV handoff) lives as **real,
integrated source code** in the llama.cpp tree at `vendor/llama.cpp`,
committed there as:

- upstream base: `458681e1d` (metal fa-vec tunings)
- integration commits: `b0c461455` + `6af85ce70` ("Kaimera v2 FINAL")

`kaimera_v2_vs_upstream.diff` in this directory is the machine-generated
full delta (base → final), regenerable at any time:

```bash
git -C vendor/llama.cpp diff 458681e1d HEAD > kaimera_v2/integration/kaimera_v2_vs_upstream.diff
```

**To rebuild the invention onto a fresh upstream checkout** (e.g. after a
vendor update): check out the new base, `git apply
kaimera_v2/integration/kaimera_v2_vs_upstream.diff`, resolve drift by hand
where upstream moved, rebuild both backends, and re-run the v2 gates
(5-request byte-identity, f_sim=1.000, decode prompt-eval=1 token) before
trusting it. The gates, not the apply, decide whether the port is done.

Files touched (all proprietary Kaimera work, © Adonis Carcamo):
ggml-sycl.cpp + kaimera_arena.h (exportable arena, Level-Zero interop,
persistent exporter thread) · ggml-vulkan.cpp + kaimera_arena.h (dma-buf
import) · llama-context.cpp, llama-kv-cache.cpp (core io interception) ·
llama-mmap.{cpp,h} (write-ordering flush).

`archive/` holds superseded mid-development snapshots, kept for provenance
only — the diff above and the vendor commits are the truth.

> **Later rung:** Kaimera **v3 (shared weights)** builds on this v2 FINAL — see `kaimera_v3/README.md` (written, unverified as of 2026-09-07).
