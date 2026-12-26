#!/usr/bin/env bash
# Cross-compile rustllm for Android (aarch64-linux-android) with the Android NDK.
#
# Usage:
#   ANDROID_NDK_HOME=/path/to/android-ndk-r27 scripts/build-android.sh [--uniffi] [--api 24]
#
# Notes:
# * On Termux/Android with an aarch64 host (like the development device), plain
#   `cargo build --release` already targets aarch64-linux-android; this script is
#   for desktop -> Android cross compilation using the NDK.
# * The CLI binary is self-contained (~0.6 MB stripped, lto=fat).  With --uniffi
#   the script additionally builds librustllm_mobile.so (cdylib) and the
#   uniffi-bindgen helper for Kotlin binding generation.
set -euo pipefail
cd "$(dirname "$0")/.."

API=24
FEATURES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --uniffi) FEATURES+=(--features uniffi); shift ;;
    --api) API="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "$NDK" || ! -d "$NDK" ]]; then
  echo "error: set ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to an installed Android NDK" >&2
  exit 1
fi

HOST_TAG=""
for candidate in linux-x86_64 darwin-x86_64 darwin-arm64 linux-aarch64; do
  if [[ -d "$NDK/toolchains/llvm/prebuilt/$candidate" ]]; then HOST_TAG="$candidate"; break; fi
done
if [[ -z "$HOST_TAG" ]]; then
  echo "error: could not find NDK LLVM prebuilt toolchain under $NDK/toolchains/llvm/prebuilt" >&2
  exit 1
fi
TOOLCHAIN="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin"
TARGET=aarch64-linux-android

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$TOOLCHAIN/${TARGET}${API}-clang"
export CC_aarch64_linux_android="$TOOLCHAIN/${TARGET}${API}-clang"
export CXX_aarch64_linux_android="$TOOLCHAIN/${TARGET}${API}-clang++"
export AR_aarch64_linux_android="$TOOLCHAIN/llvm-ar"
export RANLIB_aarch64_linux_android="$TOOLCHAIN/llvm-ranlib"

echo "==> rustup target (if available)"
if command -v rustup >/dev/null 2>&1; then
  rustup target add "$TARGET"
else
  echo "    rustup not found; ensure the $TARGET std library is installed in your toolchain"
fi

echo "==> building rustllm for $TARGET (API $API)"
cargo build --release --target "$TARGET" -p rustllm-cli "${FEATURES[@]}"
BIN="target/$TARGET/release/rustllm"
echo "CLI: $BIN ($(du -h "$BIN" | cut -f1))"

if [[ ${#FEATURES[@]} -gt 0 ]]; then
  LIB="target/$TARGET/release/librustllm_mobile.so"
  echo "UniFFI library: $LIB ($(du -h "$LIB" | cut -f1))"
  echo "Generate Kotlin bindings (on any host):"
  echo "  target/$TARGET/release/uniffi-bindgen generate --library target/$TARGET/release/librustllm_mobile.a --language kotlin --out-dir bindings/kotlin --no-format"
fi
