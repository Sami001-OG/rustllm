#!/usr/bin/env bash
# Build the llama.cpp logit-reference helper (tools/llama_logits.cpp) against
# the locally installed llama.cpp shared library + header.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${PREFIX:-}" && -f "$PREFIX/include/llama.h" ]]; then
  PREFIX_DIR="$PREFIX"
elif [[ -f /data/data/com.termux/files/usr/include/llama.h ]]; then
  PREFIX_DIR=/data/data/com.termux/files/usr
elif [[ -f /usr/local/include/llama.h ]]; then
  PREFIX_DIR=/usr/local
elif [[ -f /usr/include/llama.h ]]; then
  PREFIX_DIR=/usr
else
  echo "error: llama.h not found. Install llama.cpp development headers first" >&2
  echo "  Termux: pkg install llama-cpp" >&2
  echo "  macOS:  brew install llama.cpp" >&2
  exit 1
fi

CXX="${CXX:-$(command -v clang++ || command -v g++)}"
mkdir -p target/release
"$CXX" -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$PREFIX_DIR/include" tools/llama_logits.cpp \
  -L"$PREFIX_DIR/lib" -lllama -Wl,-rpath,"$PREFIX_DIR/lib" \
  -o target/release/llama_logits
echo "built target/release/llama_logits against $PREFIX_DIR"
