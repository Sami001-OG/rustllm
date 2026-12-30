#!/usr/bin/env bash
# Build tools/llama_run.cpp against a pinned llama.cpp source/build tree.
#
# Usage:
#   tools/build_llama_run.sh [OUT] [LLAMA_SRC] [LLAMA_BUILD]
#
# LLAMA_SRC must contain include/llama.h and ggml/include/ggml.h.
# Build llama.cpp shared libraries first, for example:
#   cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release \
#     -DBUILD_SHARED_LIBS=ON ... && cmake --build "$LLAMA_BUILD" --target llama
#
# Environment:
#   CXX               C++ compiler (default: c++)
#   LLAMA_RUN_COMMIT  commit label; otherwise read from LLAMA_SRC git HEAD,
#                     otherwise "unknown"
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/target/release/llama-run}"
LLAMA_SRC="${2:-${LLAMA_SRC:-}}"
LLAMA_BUILD="${3:-${LLAMA_BUILD:-}}"

if [[ -z "$LLAMA_SRC" ]]; then
  echo "usage: tools/build_llama_run.sh [OUT] LLAMA_SRC [LLAMA_BUILD]" >&2
  exit 2
fi
if [[ -z "$LLAMA_BUILD" ]]; then
  LLAMA_BUILD="$LLAMA_SRC/build"
fi
if [[ ! -f "$LLAMA_SRC/include/llama.h" ]]; then
  echo "error: $LLAMA_SRC/include/llama.h not found" >&2
  exit 1
fi
if [[ ! -f "$LLAMA_SRC/ggml/include/ggml.h" ]]; then
  echo "error: $LLAMA_SRC/ggml/include/ggml.h not found" >&2
  exit 1
fi

LIB_DIR=""
for cand in "$LLAMA_BUILD/bin" "$LLAMA_BUILD/lib"; do
  if [[ -f "$cand/libllama.so" || -f "$cand/libllama.dylib" ]]; then
    LIB_DIR="$cand"
    break
  fi
done
if [[ -z "$LIB_DIR" ]]; then
  found="$(find "$LLAMA_BUILD" -type f \
    \( -name 'libllama.so' -o -name 'libllama.dylib' \) -print -quit 2>/dev/null || true)"
  if [[ -n "$found" ]]; then
    LIB_DIR="$(dirname "$found")"
  fi
fi
if [[ -z "$LIB_DIR" ]]; then
  echo "error: libllama shared library not found under $LLAMA_BUILD." >&2
  echo "       Configure llama.cpp with -DBUILD_SHARED_LIBS=ON and build the 'llama' target." >&2
  exit 1
fi

COMMIT="${LLAMA_RUN_COMMIT:-}"
if [[ -z "$COMMIT" ]] && git -C "$LLAMA_SRC" rev-parse --verify HEAD >/dev/null 2>&1; then
  COMMIT="$(git -C "$LLAMA_SRC" rev-parse HEAD)"
fi
COMMIT="${COMMIT:-unknown}"

CXX="${CXX:-c++}"
LIBS=(-lllama)
for lib in ggml ggml-base ggml-cpu; do
  if [[ -f "$LIB_DIR/lib$lib.so" || -f "$LIB_DIR/lib$lib.dylib" ]]; then
    LIBS+=("-l$lib")
  fi
done

EXTRA_LINK=()
if [[ "$(uname -s)" == "Linux" ]]; then
  # Keep the CPU backend and ggml libraries in DT_NEEDED even when the helper
  # only references symbols through libllama.
  EXTRA_LINK+=("-Wl,--no-as-needed")
fi

mkdir -p "$(dirname "$OUT")"
"$CXX" -O2 -std=c++17 -Wall -Wextra -Wpedantic \
  -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  -DLLAMA_RUN_COMMIT="\"$COMMIT\"" \
  "$ROOT/tools/llama_run.cpp" \
  -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" \
  "${EXTRA_LINK[@]}" "${LIBS[@]}" -pthread -lm -ldl \
  -o "$OUT"

echo "built $OUT against llama.cpp $COMMIT ($LIB_DIR)" >&2
