# Notes for coding agents

Read `docs/architecture.md` first, then `CONTRIBUTING.md`; its rules apply to you.

- Build and test: `cargo test --workspace --release`. Debug builds of Rust code are fine, but always compile
  with `--release` when you measure.
- Tests with real models need `LITHIUM_TEST_MODELS` and are **skipped silently** without it. Say which
  ones you ran.
- After changing `crates/lithium-ffi/include/lithium.h`, copy it to
  `sdk/swift/Sources/CLithium/include/`; CI compares them. After changing `Native` in the Kotlin SDK, change
  `crates/lithium-jni` and `sdk/android/smoke` too.
- Never edit `third_party/llama.cpp`. To update it, move the submodule to a release tag, fix `shim.cpp`, and
  change the tag in `crates/lithium-llama/src/lib.rs`, `THIRD_PARTY_NOTICES.md` and the docs.
- Streaming must stay bit-identical. If `streamed_experts` fails, the change is wrong, not the test.
- Do not write down numbers that you did not measure. A cross-compiled build is not a tested platform.
- Add what you learned to `docs/engineering-log.md`, including what failed.
