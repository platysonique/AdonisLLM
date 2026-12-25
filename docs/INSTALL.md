# AdonisLLM — Installation Guide (Linux / Intel Arc)

Target platform: Ubuntu 24.04-family Linux with an Intel Arc GPU
(Alchemist A-series verified; Battlemage expected). Python ≥ 3.11.

---

## 1. GPU prerequisites

### 1.1 Intel compute stack (required)
```bash
sudo apt install intel-opencl-icd libze-intel-gpu1 libze1 clinfo
# verify the Arc enumerates:
clinfo -l          # expect: Intel(R) OpenCL Graphics -> Arc GPU
```

### 1.2 oneAPI Base Toolkit (for the SYCL engine)
Install from Intel's apt repo (compiler + MKL + TBB are used at build time):
```bash
sudo apt install intel-oneapi-base-toolkit
```
Note: llama.cpp upstream validates against oneAPI **2025.3.x**; 2026.x works
on this project after the fixes documented in `docs/RESEARCH_FINDINGS.md`
(CPATH conflict, JIT-cache issue — both handled automatically by our build
script and engine).

### 1.3 Vulkan stack (for the Vulkan engine)
```bash
sudo apt install libvulkan-dev glslc spirv-headers mesa-vulkan-drivers vulkan-tools
vulkaninfo --summary   # expect the Arc as a Vulkan physical device
```

## 2. Get AdonisLLM

```bash
cd ~/Projects
git clone https://github.com/platysonique/AdonisLLM.git
cd AdonisLLM
```

AdonisLLM is free for noncommercial use (see [LICENSE](../LICENSE)) — you may
use, study, modify, and share it for personal, research, educational, and other
noncommercial purposes. Commercial use requires a commercial license from the
author.

## 3. Python environment

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e .
# optional extras:
#   uv pip install -e ".[openvino]"   # native OpenVINO IR engine (future lane)
#   uv pip install -e ".[xpu]"        # PyTorch XPU / IPEX (training lane)
```

## 4. Build the inference backends

Both engines come from the same llama.cpp source tree (this identical-build
property is what makes the Kaimera cross-backend KV handoff byte-compatible).

```bash
scripts/build_llama_vulkan.sh    # g++ + Vulkan — no oneAPI needed (~5 min)
scripts/build_llama_sycl.sh      # icpx + SYCL/XMX (~10 min)
scripts/build_kaimera_v3.sh      # Kaimera v3 children (shared weights + shared KV)
```

`build_kaimera_v3.sh` applies the Kaimera port (`kaimera_v3/kaimera-on-547208dca.mbox`)
onto upstream llama.cpp `547208dca` and builds `build-v3-sycl` + `build-v3-vulkan` —
the two children the `kaimera` engine runs. v3 is the default Kaimera (one weight
copy + one KV cache on the card); without this build the `vulkan` and `sycl` engines
still work, but `kaimera` will not come up.

The SYCL script automatically works around two environment landmines we
diagnosed on real hardware (see RESEARCH_FINDINGS):
- strips `CPATH` set by `setvars.sh` (breaks icpx `<cfenv>` include chain);
- the engine forces `SYCL_CACHE_PERSISTENT=0` for its children
  (upstream llama.cpp issue #20368 — corrupt persistent JIT cache segfaults
  model load).

## 5. Run

```bash
adonisllm serve            # -> http://127.0.0.1:11500
```

- Web console: `http://127.0.0.1:11500/ui`
- OpenAI-compatible API base: `http://127.0.0.1:11500/v1`
  (any OpenAI SDK works: set `base_url`, any non-empty API key)
- Swagger: `http://127.0.0.1:11500/docs`

CLI checks:
```bash
adonisllm hardware   # Arc detection + dispatch profile
adonisllm engines    # engine availability
adonisllm models     # discovered local models
```

## 6. First model

In the console: search HuggingFace → pick a repo → pick a quant file → Get.
Files land in `models/` inside the project. Optional HF token (gated/private
repos) is stored in the local `.env` (git-ignored), never echoed back.

Load explicitly (nothing loads automatically): select the model → choose an
engine (`auto`, `sycl`, `vulkan`, or `kaimera`) → Load. The VRAM budget guard
refuses loads that cannot fit, with the arithmetic shown.

### Nicknames (roles)

Give any model a purpose-name from its card (`Set nickname`) or the API:
`POST /admin/aliases {"alias":"coder","model_id":"<id>"}`. Every endpoint then
accepts `"coder"` as the model. Click a pill to rename; PATCH with
`{"model_id":..., "hot_swap":true}` re-targets the role and swaps the loaded
occupant live.

## 7. Configuration

Environment (prefix `ADONIS_`, e.g. in `.env`):

| Var | Default | Meaning |
|---|---|---|
| `ADONIS_PORT` | 11500 | server port |
| `ADONIS_MODELS_DIR` | `<repo>/models` | model repository |
| `ADONIS_DEFAULT_CTX` | 8192 | default context |
| `ADONIS_ONEAPI_DEVICE_SELECTOR` | `level_zero:gpu` | SYCL device pin |
| `ADONIS_HF_TOKEN` | — | HuggingFace token |
| `ADONIS_ENGINE_PREFERENCE` | sycl,vulkan,… | auto-load order |

**Using another computer's GPU (optional).** AdonisLLM can start llama.cpp on a second
machine over SSH and use its card. Off by default. You need key-based SSH to that
machine, `rsync` on both, and a Vulkan build of llama.cpp there. Put your own values in
`.env` (git-ignored, never committed) and restart:

| Var | Default | Meaning |
|---|---|---|
| `ADONIS_REMOTE_HOST` | — (off) | the other machine's address or hostname |
| `ADONIS_REMOTE_USER` | — | SSH user there |
| `ADONIS_REMOTE_NAME` | `remote` | its name in the console and API |
| `ADONIS_REMOTE_BIN` | `llama.cpp/build/bin/llama-server` | llama-server, under `~` there |
| `ADONIS_REMOTE_MODELS` | `models/adonis` | model folder, under `~` there |
| `ADONIS_REMOTE_VULKAN_DEVICE` | `0` | which Vulkan device there |
| `ADONIS_REMOTE_UBATCH` | `512` | use `128` if an older card drops out on long prompts |

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| SYCL engine "not built" | run `scripts/build_llama_sycl.sh`; check oneAPI installed |
| SYCL child "exited during startup" | corrupt persistent JIT cache — engine already forces it off; if a *system-wide* `SYCL_CACHE_PERSISTENT=1` exists, consider clearing `~/.cache/libsycl_cache` |
| Vulkan child on CPU / 0 GPUs | `mesa-vulkan-drivers` missing, or check `vulkaninfo` |
| icpx build fails on `<cfenv>` | `CPATH` from a sourced `setvars.sh` — our script unsets it |
| "insufficient VRAM" on load | the guard's arithmetic is shown; unload something or pick a smaller quant |
| embeddings 400 "pooling" | generative models need pooling: default is `--pooling last`; dedicated embedders can pass `pooling` in the load request |

## 9. Run as a real service (systemd)

```bash
mkdir -p ~/.config/systemd/user
cp packaging/adonisllm.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now adonisllm
```

The server shows in ps/top as `adonisllm-server`; engine children as
`adonisllm-engine:<name>` — identifiable, never generic.
