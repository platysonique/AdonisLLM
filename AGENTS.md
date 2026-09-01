# AdonisLLM — project conventions (for AI collaborators)

Proprietary © Adonis Carcamo. Private, local-only repo (no remote by design).

## Non-negotiable laws
- **No regex anywhere in product code.** Identify models by their GGUF typed
  fields, hardware by /sys PCI ids — never filename/name patterns.
- **Explicit load only.** Nothing loads a model implicitly; API clients opt in
  with `x_adonis_autoload`. Hot-swap requires the explicit flag.
- **Fail closed, report honestly.** A dead child is not "loaded"; errors carry
  their reason (`last_error`); the VRAM guard refuses with arithmetic.
- **Measure in the app.** Claims ship with logs (`logs/*_results.txt`); defaults
  trace to a measurement in `docs/INTEL_REPORT.md`.
- **Invention bookkeeping**: anything novel lands in
  `docs/INVENTION_INVENTORY.md` in the SAME commit that builds it. The register
  is append-only below its verification line; independently verified
  2026-08-31 (master list at ~/Projects/MASTER_INVENTION_LIST_*).
- **Every capability = one delivery**: API + UI + docs (incl. the in-app HELP
  education layer: nerd truth → plain segue → example) + verification together.

## Canonical documentation
`docs/OFFICIAL_ADONISLLM_DOCUMENTATION.md` is the official reference. A change
to server behavior updates it in the SAME commit, or the change does not land.

## Layout
`adonisllm/` server (FastAPI :11500), engines (llamacpp_sycl/vulkan, kaimera,
placement.py = the 7 routing laws), models (registry/downloader/aliases/
hardware), ui/static/index.html (whole UI). Processes are named:
adonisllm-server + adonisllm-<engine> (symlink exec — keep it).
`scripts/` builds + benchmark harnesses. `docs/` — `INTEL_REPORT.md` is the
official findings document (integrate, don't add parallel reports).

## Environment traps (this box)
- Shell auto-sources oneAPI setvars → banner noise on every bash; **CPATH must
  be unset for icpx builds** (breaks <cfenv>).
- `SYCL_CACHE_PERSISTENT=1` is set globally → engines force =0 for children
  (llama.cpp #20368).
- Ports in use elsewhere: 1234, 11434, 8766-9024, 5432, 3847. Ours: 11500
  (+ engine children 11510-11513, bench harnesses 11600+).
