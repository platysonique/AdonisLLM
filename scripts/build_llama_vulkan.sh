#!/bin/bash
# Build llama.cpp with the Vulkan backend (g++, no oneAPI needed) for AdonisLLM.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="$ROOT/vendor/llama.cpp"
[ -d "$VENDOR/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$VENDOR"
cmake -B "$VENDOR/build-vulkan" -S "$VENDOR" \
  -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build "$VENDOR/build-vulkan" -j"$(nproc)" --target llama-server llama-cli
echo "[adonis] DONE -> $VENDOR/build-vulkan/bin/llama-server"
