#!/usr/bin/env bash
# Cross-compile for Android. Needs ANDROID_NDK_HOME.
#   scripts/build_android.sh [aarch64|x86_64] [cargo build arguments, default: -p lithium-jni -p lithium-cli]
# The JNI library is copied to where the Kotlin SDK expects it.
set -euo pipefail
cd "$(dirname "$0")/.."
arch=${1:-aarch64}
[ $# -gt 0 ] && shift
target=$arch-linux-android
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to the NDK directory}"
case "$(uname -s)" in
  Linux) host=linux-x86_64 ;;
  Darwin) host=darwin-x86_64 ;;
  *) host=windows-x86_64 ;;
esac
bin=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin
var=$(echo "$target" | tr a-z- A-Z_)
low=$(echo "$target" | tr - _)
export "CARGO_TARGET_${var}_LINKER=$bin/${target}28-clang"
# Android 15 devices can use 16 KiB pages.
export "CARGO_TARGET_${var}_RUSTFLAGS=-C link-arg=-Wl,-z,max-page-size=16384"
export "CC_$low=$bin/${target}28-clang" "CXX_$low=$bin/${target}28-clang++" "AR_$low=$bin/llvm-ar"
rustup target add "$target"
[ $# -gt 0 ] || set -- -p lithium-jni -p lithium-cli
cargo build --release --locked --target "$target" "$@"
lib=target/$target/release/liblithium_jni.so
if [ -f "$lib" ]; then
  case $arch in aarch64) abi=arm64-v8a ;; *) abi=$arch ;; esac
  mkdir -p "sdk/android/lithium/src/main/jniLibs/$abi"
  "$bin/llvm-strip" -o "sdk/android/lithium/src/main/jniLibs/$abi/liblithium_jni.so" "$lib"
fi
