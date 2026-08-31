#!/bin/bash
# Kaimera gate: size the prefill/decode win per backend (pp512/tg128).
set -u
M="/home/youruser/.cache/lm-studio/models/Manojb/Qwen3-4B-toolcalling-gguf-codex/Qwen3-4B-Function-Calling-Pro.gguf"
echo "=== SYCL ==="
SYCL_CACHE_PERSISTENT=0 ZES_ENABLE_SYSMAN=1 ONEAPI_DEVICE_SELECTOR=level_zero:0   ./vendor/llama.cpp/build/bin/llama-bench -m "$M" -ngl 99 -p 512 -n 128 -r 3 2>&1 | tail -8
echo "=== VULKAN ==="
ZES_ENABLE_SYSMAN=1 ./vendor/llama.cpp/build-vulkan/bin/llama-bench -m "$M" -ngl 99 -p 512 -n 128 -r 3 2>&1 | tail -8
