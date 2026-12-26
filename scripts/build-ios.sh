#!/usr/bin/env bash
# Build rustllm for iOS (aarch64-apple-ios) and optionally emit Swift bindings.
#
# Usage (requires macOS + Xcode command line tools):
#   scripts/build-ios.sh [--uniffi]
#
# The crate builds as a staticlib/cdylib (`librustllm_mobile.a` /
# `librustllm_mobile.dylib`) for embedding in an Xcode project or Swift package.
set -euo pipefail
cd "$(dirname "$0")/.."

FEATURES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --uniffi) FEATURES+=(--features uniffi); shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: iOS builds require macOS with Xcode (this host is $(uname -s))" >&2
  echo "The Cargo target and code are portable; run this script on a Mac or CI macOS runner." >&2
  exit 1
fi

TARGET=aarch64-apple-ios
if command -v rustup >/dev/null 2>&1; then
  rustup target add "$TARGET"
fi
SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
CC_BIN="$(xcrun --sdk iphoneos --find clang)"
export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-15.0}"
export CC_aarch64_apple_ios="$CC_BIN"
export CXX_aarch64_apple_ios="$(xcrun --sdk iphoneos --find clang++)"
export AR_aarch64_apple_ios="$(xcrun --sdk iphoneos --find ar)"
export CARGO_TARGET_AARCH64_APPLE_IOS_LINKER="$CC_BIN"
export CFLAGS_aarch64_apple_ios="-isysroot $SDK -arch arm64 -miphoneos-version-min=$IPHONEOS_DEPLOYMENT_TARGET"

echo "==> building rustllm for $TARGET"
cargo build --release --target "$TARGET" -p rustllm-cli "${FEATURES[@]}"
echo "Static library: target/$TARGET/release/librustllm_mobile.a"
echo "Dynamic library: target/$TARGET/release/librustllm_mobile.dylib"

if [[ ${#FEATURES[@]} -gt 0 && -f target/release/uniffi-bindgen ]]; then
  BIND_SRC="target/$TARGET/release/librustllm_mobile.a"
  mkdir -p bindings/swift
  target/release/uniffi-bindgen generate --library "$BIND_SRC" --language swift --out-dir bindings/swift
  echo "Swift bindings written to bindings/swift/"
fi
