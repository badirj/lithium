# Lithium

**More intelligence. Less hardware.** An open-source engine that runs language models on phones,
laptops and small computers inside a fixed memory budget.

[![CI](https://github.com/badirj/lithium/actions/workflows/ci.yml/badge.svg)](https://github.com/badirj/lithium/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Lithium does not reimplement matrix multiplication. The kernels come from
[llama.cpp](https://github.com/ggml-org/llama.cpp), unmodified. Lithium is the runtime around them:
it measures the device, plans a configuration and explains it, keeps every model inside one memory
ledger, and streams the experts of mixture-of-experts (MoE) models from storage when they do not
fit in RAM.

> **Status: 0.1, experimental.** It works on desktop CPUs and is tested on every commit on Linux,
> macOS and Windows. Android and iOS builds are produced in CI. **No physical phone has been tested
> yet**, so there are no phone performance claims here. See [what works](#what-works).

## Try it

You need Rust, CMake and a C++17 compiler.

```sh
git clone --recurse-submodules --shallow-submodules https://github.com/badirj/lithium
cd lithium
cargo build --release -p lithium-cli --features native

./target/release/lithium models download qwen3-0.6b      # 378 MiB, Apache-2.0
./target/release/lithium run qwen3-0.6b --stats
```

`--features native` compiles for the CPU of this machine. Prebuilt binaries are on the
[releases page](https://github.com/badirj/lithium/releases).

| Command | What it does |
|---|---|
| `lithium device inspect` / `benchmark` | Shows the hardware; measures memory bandwidth and storage |
| `lithium models search`, `catalog`, `inspect`, `download`, `import`, `list`, `verify`, `remove` | Manages GGUF models. `inspect` reads only the header of a remote file, so you know whether a model fits before you download it |
| `lithium run MODEL [--profile low-memory]` | Chat, or one answer with `-p` |
| `lithium optimize MODEL` | Measures thread counts and remembers the best |
| `lithium bench MODEL`, `lithium bench compare A B` | Reproducible benchmarks as JSON and Markdown |
| `lithium serve MODEL` | OpenAI-compatible server on localhost, with streaming, and a demo page with chat and live memory use |
| `lithium moe trace`, `simulate` | Records expert routing and compares cache policies |

All commands take `--json`, `--memory 900M` (a limit for everything models use) and `--log debug`.

## Run a model that does not fit

```console
$ lithium --memory 550M run granite-1b-moe -p "Name three primary colours." --stats
```

This 784 MiB model then keeps its dense part in RAM and streams experts through a cache. The output
is **bit-identical** to running it entirely in RAM: Lithium reads the experts the model asked for and
never substitutes others.

On a desktop with a slow SATA SSD (160 MB/s), with the same cache size, the policy matters a lot:

| Expert cache (of 698 MiB) | Policy | Hit rate | Read per token | Decode |
|---:|---|---:|---:|---:|
| 350 MiB | LRU | 53.9 % | 90 MiB | 2.3 tok/s |
| 350 MiB | **LFRU** (default) | 70.2 % | 59 MiB | **3.1 tok/s** |
| 525 MiB | LRU | 82.1 % | 35 MiB | 6.6 tok/s |
| 525 MiB | **LFRU** (default) | 90.5 % | 19 MiB | **10.9 tok/s** |
| everything in RAM | | | 0 | 51 tok/s |

Streaming is a way to run a model at all, not a way to run it fast. If it fits, keep it in RAM.

## Compared with llama.cpp

Same kernels, same speed. The difference is memory. Intel i5-10400F, Windows 10, 6 threads, 128
prompt + 64 generated tokens, median of 10, processes interleaved:

| Granite 3.1 1B A400M, Q4_K_M | Decode tok/s | Peak RSS | Peak private memory |
|---|---:|---:|---:|
| llama.cpp b13735, default | 51.7 | 1413 MiB | 716 MiB |
| llama.cpp, best memory flags (`--repack 0`) | 51.3 | 825 MiB | 138 MiB |
| Lithium, performance profile | 51.8 | 833 MiB | 877 MiB |
| Lithium, low-memory profile | 51.2 | 827 MiB | **90 MiB** |

Private memory is what the system cannot take back; the rest is the file mapping. Most of the gain
over the default comes from choosing flags that llama.cpp also has. Lithium picks them for you.
[All results, methods and failed experiments](docs/benchmarks/README.md).

## What works

*Working*: covered by automated tests with a real model. *Experimental*: built or tried, with gaps.

| | Status | Evidence |
|---|---|---|
| Linux x86-64 and ARM64, macOS ARM64 (CPU) | Working | CI generates text with real models |
| Windows x86-64 (CPU) | Working | Developed here; CI generates text with real models |
| Android ARM64 | Experimental | Cross-compiled in CI. x86-64 build runs a model in an emulator. No phone tested |
| iOS ARM64 | Experimental | Library builds in CI. Never run |
| Metal, Vulkan | Experimental | Provided by llama.cpp; not benchmarked here |
| NPU | Planned | |

| Models (GGUF) | Status |
|---|---|
| Qwen3 (dense) | Working: Qwen3-0.6B Q4_K_M |
| Granite MoE | Working, with expert streaming: Granite 3.1 1B A400M Q4_K_M |
| Other architectures that llama.cpp supports | Experimental: they should load, we have not tested them |
| Embedding models | Experimental: API exists, no model tested |
| Speech, vision, reranking | [Planned](ROADMAP.md), with a [survey of candidates](docs/research/speech-and-vision.md) |

| Interface | Status |
|---|---|
| Rust, [C ABI](docs/sdk/c.md) | Working |
| [Kotlin](docs/sdk/android.md) | Experimental: JNI layer tested with a model on a desktop JVM |
| [Dart / Flutter](docs/sdk/flutter.md), [Swift](docs/sdk/swift.md) | Experimental: tested with a model on Linux and macOS |

## Use it from Rust

```rust,ignore
use lithium_core::{Engine, EngineConfig, GenerateOptions, Request};

let engine = Engine::new(EngineConfig::default())?;
let model = engine.load("qwen3-0.6b", &Request::default())?;
for reason in &model.plan().reasons {
    println!("{reason}");
}
let mut chat = model.session()?;
chat.chat("Why is the sky blue?", &GenerateOptions::default(), &mut |text| {
    print!("{text}");
    true // false stops
})?;
```

## Learn more

[Architecture](docs/architecture.md) · [Decisions](docs/adr) · [Benchmarks](docs/benchmarks/README.md) ·
[Research](docs/research/README.md) · [Engineering log](docs/engineering-log.md) ·
[Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

## Licence

Apache-2.0. Third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Models have
their own licences; `lithium models inspect` shows them.
