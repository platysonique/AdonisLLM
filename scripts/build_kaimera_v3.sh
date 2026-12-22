#!/bin/bash
# Build the Kaimera v3 children (shared weights + shared KV) for AdonisLLM.
#
# Kaimera is the cross-backend engine: a SYCL prefill child and a Vulkan decode
# child that share ONE weight copy and ONE KV cache over dma-buf, so a model
# fits at full context on a 16 GB Arc. v3 is the default Kaimera engine
# (config.kaimera_shared_weights = True), so these two builds are required for
# the `kaimera` engine to come up.
#
# Produces the exact directory names adonisllm/engines/kaimera.py expects:
#   vendor/llama.cpp/build-v3-sycl    (prefill child)
#   vendor/llama.cpp/build-v3-vulkan  (decode child)
#
# The Kaimera port is applied from kaimera_v3/kaimera-on-547208dca.mbox onto
# upstream llama.cpp 547208dca. Safe to re-run; the port is applied once.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="$ROOT/vendor/llama.cpp"
BASE="547208dca"                                   # upstream base the port targets
BRANCH="kaimera-on-547208d"
MBOX="$ROOT/kaimera_v3/kaimera-on-547208dca.mbox"

[ -f "$MBOX" ] || { echo "[adonis] ERROR: Kaimera port not found: $MBOX"; exit 1; }

# --- get the vendored llama.cpp and apply the Kaimera port ----------------
mkdir -p "$ROOT/vendor"
[ -d "$VENDOR/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$VENDOR"
if git -C "$VENDOR" rev-parse --verify -q "$BRANCH" >/dev/null; then
  echo "[adonis] Kaimera port already applied ($BRANCH); reusing"
  git -C "$VENDOR" checkout -q "$BRANCH"
else
  echo "[adonis] applying Kaimera port onto upstream $BASE"
  git -C "$VENDOR" fetch --depth 1 origin "$BASE"
  git -C "$VENDOR" checkout -B "$BRANCH" FETCH_HEAD
  git -C "$VENDOR" am "$MBOX"
fi

# --- Vulkan decode child --------------------------------------------------
# Clean env (env -i): a sourced oneAPI setvars leaks icx into the shader
# generator and the Vulkan build fails. BUILD_SHARED_LIBS=ON: the dma-buf
# import path lives in libggml-vulkan.so.
GLSLC="$(command -v glslc || true)"
[ -n "$GLSLC" ] || { echo "[adonis] ERROR: glslc not found — install vulkan-tools / glslang"; exit 1; }
echo "[adonis] building build-v3-vulkan (g++, glslc=$GLSLC)"
env -i HOME="$HOME" PATH="$PATH" bash -c "
  cmake -S '$VENDOR' -B '$VENDOR/build-v3-vulkan' \
    -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
    -DBUILD_SHARED_LIBS=ON -DGGML_RPC=OFF \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DVulkan_GLSLC_EXECUTABLE='$GLSLC' &&
  cmake --build '$VENDOR/build-v3-vulkan' --config Release -j\"\$(nproc)\" --target llama-server llama-cli
"

# --- SYCL prefill child ---------------------------------------------------
# oneAPI compiler + MKL + TBB, same discovery as build_llama_sycl.sh.
# BUILD_SHARED_LIBS=ON: the dma-buf weight export lives in libggml-sycl.so.
ONEAPI_ROOT="/opt/intel/oneapi"
[ -f "$ONEAPI_ROOT/setvars.sh" ] || { echo "[adonis] ERROR: oneAPI not found at $ONEAPI_ROOT"; exit 1; }
set +u; source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; set -u
# ROOT FIX: setvars exports CPATH which breaks icpx include_next for <cfenv>.
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
CC="$(command -v icx || true)"; CXX="$(command -v icpx || true)"
if [ -z "$CC" ]; then
  for d in "$ONEAPI_ROOT"/compiler/latest/bin "$ONEAPI_ROOT"/compiler/*/bin; do
    [ -x "$d/icx" ] && [ -x "$d/icpx" ] && { CC="$d/icx"; CXX="$d/icpx"; break; }
  done
fi
[ -n "$CC" ] && [ -n "$CXX" ] || { echo "[adonis] ERROR: icx/icpx not found"; exit 1; }
MKL_CMAKE=""; for m in "$ONEAPI_ROOT"/mkl/* "$ONEAPI_ROOT"/mkl; do
  [ -f "$m/lib/cmake/mkl/MKLConfig.cmake" ] && { MKL_CMAKE="-DMKL_DIR=$m/lib/cmake/mkl"; break; }
done
TBB_CMAKE=""; for t in "$ONEAPI_ROOT"/tbb/* "$ONEAPI_ROOT"/tbb; do
  [ -f "$t/lib/cmake/tbb/TBBConfig.cmake" ] && { TBB_CMAKE="-DTBB_DIR=$t/lib/cmake/tbb"; break; }
done
echo "[adonis] building build-v3-sycl (icx/icpx=$CC)"
cmake -S "$VENDOR" -B "$VENDOR/build-v3-sycl" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON -DGGML_NATIVE=ON \
  -DBUILD_SHARED_LIBS=ON -DGGML_RPC=OFF \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  $MKL_CMAKE $TBB_CMAKE
cmake --build "$VENDOR/build-v3-sycl" --config Release -j"$(nproc)" --target llama-server llama-cli

echo "[adonis] DONE -> build-v3-sycl + build-v3-vulkan (Kaimera v3 ready)"
