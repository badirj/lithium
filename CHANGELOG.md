# Changelog

Format: [Keep a Changelog](https://keepachangelog.com). Versions follow [SemVer](https://semver.org);
before 1.0, minor versions may break APIs.

## [0.1.0] - 2026-12-28

First release. Experimental.

### Added

- Engine with one memory ledger for all models, idle eviction, memory-pressure and heat reactions.
- Planner with six profiles that explains each decision and refuses what does not fit.
- llama.cpp b13735 as the first backend, unmodified.
- Lossless expert streaming for mixture-of-experts models on CPUs, with five cache policies and a
  simulator.
- Model manager: catalog, search, header-only inspection of remote models, resumable downloads,
  checksums, import.
- Command line tool, OpenAI-compatible local server with a demo page, benchmark runner and thread tuner.
- C ABI; experimental SDKs for Kotlin, Swift and Dart.
- Research survey, benchmarks with raw data, architecture decisions.

### Known limits

- Not tested on a physical phone or iPhone. iOS code has never run.
- Streaming: CPU only, one session per model, single-file GGUF. Loading reads the whole file once.
- Only two models are tested: Qwen3 0.6B and Granite 3.1 1B A400M.
- x86-64 binaries need AVX2 (for Android emulators SSE 4.2); ARM64 binaries need dot-product and
  half-precision instructions.
- Energy is not measured.
