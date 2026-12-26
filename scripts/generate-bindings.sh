#!/usr/bin/env bash
# Build the optional UniFFI cdylib/staticlib and generate Kotlin + Swift bindings.
# Requires the uniffi feature dependencies (cargo fetches them automatically).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> building rustllm-cli with UniFFI feature"
cargo build --release -p rustllm-cli --features uniffi

mkdir -p bindings/kotlin bindings/swift
# UniFFI library mode reads metadata from the staticlib (preferred; works on
# Android/Termux and macOS).  The cdylib is kept alongside for dynamic loading.
LIB="target/release/librustllm_mobile.a"
if [[ ! -f "$LIB" ]]; then
  echo "error: could not find target/release/librustllm_mobile.a; build with --features uniffi first" >&2
  exit 1
fi
GEN="target/release/uniffi-bindgen"
"$GEN" generate --library "$LIB" --language kotlin --out-dir bindings/kotlin --no-format
"$GEN" generate --library "$LIB" --language swift --out-dir bindings/swift --no-format
echo "Bindings written to bindings/kotlin and bindings/swift"
