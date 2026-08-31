#!/bin/bash
# Build raw llama.cpp with the Intel Arc SYCL backend for AdonisLLM.
#
# Produces llama-server + llama-cli into vendor/llama.cpp/build/bin, built with
# the recipe our Arc research validated:
#   -DGGML_SYCL=ON -DGGML_SYCL_F16=ON  (FP16 XMX path)  + icx/icpx + MKL + TBB
#
# Usage:  scripts/build_llama_sycl.sh [git-ref]
# Safe to re-run; updates the checkout and rebuilds incrementally.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="$ROOT/vendor/llama.cpp"
REF="${1:-master}"                 # tip-of-tree needed for Qwen3.6 Gated DeltaNet ops
ONEAPI_ROOT="/opt/intel/oneapi"

echo "[adonis] llama.cpp SYCL build starting (ref=$REF)"

# --- oneAPI environment -------------------------------------------------
if [ -f "$ONEAPI_ROOT/setvars.sh" ]; then
  set +u; source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null 2>&1; set -u
else
  echo "[adonis] ERROR: oneAPI not found at $ONEAPI_ROOT"; exit 1
fi
# ROOT FIX (proven 2026-08-31): setvars exports CPATH (umf/dev-utilities/ccl)
# which breaks icpx include_next for <cfenv> -> fenv_t errors. MKL/TBB are
# wired via CMake config dirs, so CPATH is unnecessary for this build.
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH

# --- compilers ----------------------------------------------------------
CC="$(command -v icx || true)"; CXX="$(command -v icpx || true)"
if [ -z "$CC" ]; then
  for d in /opt/intel/oneapi/compiler/latest/bin /opt/intel/oneapi/compiler/*/bin; do
    [ -x "$d/icx" ] && [ -x "$d/icpx" ] && { CC="$d/icx"; CXX="$d/icpx"; break; }
  done
fi
[ -n "$CC" ] && [ -n "$CXX" ] || { echo "[adonis] ERROR: icx/icpx not found"; exit 1; }
echo "[adonis] compiler: $CC / $CXX"

# --- MKL + TBB cmake dirs ----------------------------------------------
MKL_CMAKE=""; TBB_CMAKE=""
for m in "$ONEAPI_ROOT/mkl/latest" "$ONEAPI_ROOT/mkl"/202*; do
  [ -f "$m/lib/cmake/mkl/MKLConfig.cmake" ] && { MKL_CMAKE="-DMKL_DIR=$m/lib/cmake/mkl"; break; }
done
for t in "$ONEAPI_ROOT/tbb/latest" "$ONEAPI_ROOT/tbb"/202*; do
  [ -f "$t/lib/cmake/tbb/TBBConfig.cmake" ] && { TBB_CMAKE="-DTBB_DIR=$t/lib/cmake/tbb"; break; }
done

# --- checkout -----------------------------------------------------------
mkdir -p "$ROOT/vendor"
if [ ! -d "$VENDOR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$VENDOR"
fi
git -C "$VENDOR" fetch --depth 1 origin "$REF"
git -C "$VENDOR" checkout FETCH_HEAD

# --- configure + build --------------------------------------------------
cmake -B "$VENDOR/build" -S "$VENDOR" \
  -DGGML_SYCL=ON -DGGML_SYCL_F16=ON \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_BUILD_TYPE=Release \
  $MKL_CMAKE $TBB_CMAKE
cmake --build "$VENDOR/build" --config Release -j"$(nproc)" --target llama-server llama-cli

echo "[adonis] DONE -> $VENDOR/build/bin/llama-server"
"$VENDOR/build/bin/llama-server" --version 2>&1 | head -3 || true
