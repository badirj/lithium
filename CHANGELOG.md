# Changelog

Format: [Keep a Changelog](https://keepachangelog.com). Versions follow [SemVer](https://semver.org);
before 1.0, minor versions may break APIs.

## [Unreleased]

### Added

- `lithium serve --chats-cache 2G` keeps the states of chats on the disk, so that chats that take turns are not read again. On a Raspberry Pi 5 the first letter came after 1.0 to 1.2 instead of 4.1 to 5.4 s with Granite 1B, and after 25 instead of
  36 s with OLMoE streamed. Off by default, because the files contain the chats in readable form.
- A table of [all projects that we examined](docs/research/reviewed-projects.md), with how far we looked and how Lithium compares.

### Changed

- Streamed models with an output matrix of their own leave the table of token embeddings in the file, and the expert cache gets its memory. OLMoE became 4 to 5 % faster on a Raspberry Pi 5 under the same limit,
  with the same output. Not on Windows.
- `--speculate`: when the answer copies a long passage, the guess now has full length at once and follows that passage. Rewriting a file with one change became 1.3 to 1.6 times faster on an Apple M3 with `--speculate 32`.
- A mixture-of-experts model that is at most 5 % larger than the memory is mapped instead of streamed, with the profiles `auto` and `maximum-capacity`. On a Raspberry Pi 5, Granite 3.1 1B became 1.5 times faster
  at 800 MiB and 1.9 times at 825. Mapped pages can pass the limit for a short time; `low-memory` keeps to it.

### Fixed

- `maximum-capacity` accepted a mapped model that is larger than the memory, but then refused every session ("memory budget exceeded"), because the weights had reserved all of it.
- macOS: a streamed model could end the program with `SIGBUS`, or be refused under a memory limit that is enough for it. llama.cpp gave large prompt
  steps to Metal although no layer was on the GPU. With 0 GPU layers, and for streamed experts, Lithium now uses the CPU alone.
- macOS: with a limit for the process, the expert cache now gives memory up when the process comes close to it, as on Linux. The peak can still pass the limit by a few percent.

## [0.3.1] - 2027-01-01

Better answers about contracts. With Qwen3.6 35B, 82 of 102 questions that eight real contracts answer were answered correctly and 2 wrongly. We graded that ourselves, and four of the contracts guided the changes, so read the passage next to an answer.

Known limits: when a model says in its own words that there is no answer, Lithium takes that for the answer and does not look in the next section. Small models do this often, and in Turkish Qwen3.5 0.8B also invented answers: use a large model for contracts. Still not tested on a phone.

### Added

- Questions about [eight real contracts](docs/benchmarks/README.md#questions-about-real-contracts) in English and Turkish, with every answer and grade: `scripts/contract_answers.py` and the experiment `contracts`.

### Changed

- Questions about documents find the right section more often: eight sections are tried instead of three, and the search also looks at short windows of each section. In 80 English contracts, a right
  section is among those tried for 88 % instead of 68 % of the questions. "Nothing found" takes longer.
- Prepared sections may take 8 GB on the disk instead of 2 (`--documents-cache`), because 2 GB hold only 29 sections of Qwen3.6 35B.

### Fixed

- When a model explained first why there is no answer and wrote the agreed mark at the end, the explanation counted as the answer. Now the next section is tried. For clients of the HTTP interface:
  `text` that is followed by another `source` was no answer.

## [0.3.0] - 2026-12-31

Lithium answers questions about your documents, on your own computer, also with models that are larger than memory. Still experimental, and not tested on a phone.

### Added

- `lithium serve MODEL --documents`: a page and HTTP endpoints that [answer questions about PDF, Word and text files](README.md#ask-your-documents), with the
  source of each answer. Sections are read ahead and kept on disk, so that answers start at once, also after a restart.
- `Session::cached` and `LoadedModel::state_key` in Rust; `scripts/compare_documents.py` and the experiment `documents`.
- An experimental engine for [microcontrollers](docs/research/microcontrollers.md), `lithium-micro`: a model with 23.7 M parameters runs in 320 KiB on an emulated RISC-V chip, with its
  experts in flash. It is separate from the rest, and no real chip has been tried.
- The README starts with the prebuilt programs, a prompt for coding agents, benchmarks and a drawing of how the parts fit together.

### Changed

- Saved conversations have a checksum over chunks, which several threads check. Version 0.2 cannot read the new files; the old ones can still be read.

### Fixed

- Under a memory limit, Linux could end the program during long prompts of large models: Qwen3.6 35B with 5000 MiB. The expert cache now compares the memory of the whole process with
  the limit before it reads, and gives memory up in time. On Windows and macOS the limit is still kept by calculation only.
- `tiny_http` 0.12.2, because of a security advisory.

### Known limits

- An answer about a document comes from one section, about a page. Scanned pages without text are refused. Small models make mistakes also when the passage is right.
- Answers about documents were checked only with short encyclopedic texts in English, not with contracts.
- `lithium-micro` is source code only and in none of the files below.
- The limits of 0.2.1 still apply.

## [0.2.1] - 2026-12-28

Fixes how `auto` chooses when memory is short. Still experimental, and not tested on a phone.

### Added

- A [comparison with other engines](docs/benchmarks/README.md#against-other-engines) under the same memory limits, including where Lithium loses:
  `scripts/compare_engines.py`, `scripts/setup_engines.sh` and the experiments `engines` and `magnitude`.

### Changed

- On AMD processors, models that barely fit now keep a 16-bit KV cache if there is room for it, which generated 36 to 51 % faster with Qwen3 0.6B. Other
  processors, streamed experts and `--profile low-memory` keep 8 bits. A conversation saved with 8 bits then needs `--kv q8` to continue.

### Fixed

- The `auto` profile refused models that a memory-saving profile can run, for example Qwen3 0.6B with 750 to 890 MiB, although it loaded with less. It now
  falls back to that profile. A profile that you ask for is still refused if it does not fit.

### Known limits

- After falling back, `auto` leaves memory unused: Qwen3 0.6B plans 521 MiB, also with a limit of 890 MiB.
- The limits of 0.2.0 still apply.

## [0.2.0] - 2026-12-28

Models that stream their experts start sooner and keep a fixed memory limit. Still experimental, and not tested on a phone.

### Added

- Save a conversation to a file and continue it after a restart, with the same answers: `Session::save` and `restore` in Rust, C, Kotlin, Swift and
  Dart, and `lithium run --session FILE`.
- `--micro-batch N` sets how many prompt tokens are evaluated in one step.
- `scripts/compare_versions.py` compares two builds with the same memory limit; `lab/entropy.py` shows how far experts could be compressed.
- A [survey](docs/research/literature-by-region.md) of more than 60 works by country, with what we built from them and what we refuted.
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

- Streamed models load without reading their experts: 0.7 instead of 5 seconds for Granite 1B on a SATA SSD.
- Memory that a session has reserved but does not use yet is lent to the expert cache. `--expert-cache` is now the smallest size, not the largest.
- Prompts of streamed models are read in steps of up to 2048 tokens instead of 256 to 512, if memory allows. Granite 1B in 600 MiB
  answered a prompt of 1900 tokens after 9.1 seconds; the build before these changes needed 20.1 ([measurements](docs/benchmarks/README.md#the-same-memory-used-better)).
- While some experts are read, ggml already computes with those that are there.
- `SessionConfig` has a new field `reserved`, and the `Session` trait the methods `save` and `restore`.
- `moe simulate` measures cache sizes as a share of all experts of the model, not of those that the trace used. In its JSON,
  `experts` and `experts_seen` replace `distinct_experts`.
- `SessionConfig::max_outputs` replaces `all_logits` in the backend API.

### Fixed

- Asking for the backend's capabilities from two threads at once could corrupt the heap and crash the program.
- The GGUF reader threw its buffer away after every string, so a short answer from a model of 0.8 GB asked the system for 14.6 GB in
  198,000 calls. Now it is 0.9 GB in 2,200.
- Models with `IQ3_XXS` tensors, which includes many 2 and 3-bit files, were refused as corrupt. A test now compares all
  tensor sizes with ggml.
- The KV cache of hybrid models was estimated as if every layer had one.

### Known limits

- Not tested on a physical phone or iPhone. iOS code has never run.
- Streaming: CPU only, one session per model, single-file GGUF.
- 36 MiB of the limit stay unused, so that it also holds for larger models. When the text nearly fills a context of 2048, Granite 1B in
  600 MiB therefore generates 7 % slower than the build before these changes.
- Automated tests cover two models: Qwen3 0.6B and Granite 3.1 1B A400M. OLMoE 1B 7B was measured by hand-started experiments.
- A saved conversation can be read by anyone who has the file, and only fits the same model and version of the backend.
- x86-64 binaries need AVX2 (for Android emulators SSE 4.2); ARM64 binaries need dot-product and half-precision instructions.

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
