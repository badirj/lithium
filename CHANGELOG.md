# Changelog

Format: [Keep a Changelog](https://keepachangelog.com). Versions follow [SemVer](https://semver.org);
before 1.0, minor versions may break APIs.

## [Unreleased]

### Added

- Expert cache policy `forecast`, the new default: evicts what will probably be needed last, and learns while the model runs
  whether prompts say something about answers. 6 to 14 % fewer misses than `lfru` on test traces of six models.
- `lithium moe chats`: speed, cache use and text of recorded chats, to compare settings on realistic loads.
- `lithium moe trace --chats`, and traces with token counts, tokens, chat boundaries and the number of experts of the model.
- `--speculate N` (`speculate` in load requests): drafts from the text itself, checked by the model. Off by default.
- `lithium eval`: bits per byte on a text and accuracy on multiple-choice questions.
- Energy per token in `lithium bench`, from RAPL or the battery on Linux and Android. Not tested on a device.
- Sizes and names of ternary and other new GGUF types; memory estimates for hybrid models with linear attention.
- `lab/`: a cache simulator to change and a significance test, in plain Python.
- Routing traces contain the router's scores. Older traces can still be read.
- Research on ternary weights, models without matrix multiplication, and energy.

### Changed

- `moe simulate` measures cache sizes as a share of all experts of the model, not of those that the trace used. In its JSON,
  `experts` and `experts_seen` replace `distinct_experts`.
- `SessionConfig::max_outputs` replaces `all_logits` in the backend API.

### Fixed

- Models with `IQ3_XXS` tensors, which includes many 2 and 3-bit files, were refused as corrupt. A test now compares all
  tensor sizes with ggml.
- The KV cache of hybrid models was estimated as if every layer had one.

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
