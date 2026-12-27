#!/usr/bin/env bash
# Build target/Lithium.xcframework for macOS, iOS and the iOS simulator (Apple silicon only).
set -euo pipefail
cd "$(dirname "$0")/.."
export IPHONEOS_DEPLOYMENT_TARGET=16.0 MACOSX_DEPLOYMENT_TARGET=13.0
args=()
for t in aarch64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim; do
  rustup target add "$t"
  cargo build --release --locked --target "$t" -p lithium-ffi
  args+=(-library "target/$t/release/liblithium.a" -headers sdk/swift/Sources/CLithium/include)
done
rm -rf target/Lithium.xcframework
xcodebuild -create-xcframework "${args[@]}" -output target/Lithium.xcframework
