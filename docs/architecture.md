# Architecture

```
 CLI   server   Kotlin   Swift   Dart        applications and SDKs
   \      \        |       |      /
    \      \      JNI     C ABI  /           lithium-jni, lithium-ffi
     \______\______|_______|____/
              lithium-core                   engine, sessions, model lifecycle
   ______________|________________________
  |          |          |        |        |
 planner  registry   hardware  memory   backend (traits)
                                  |        |
                               storage   llama (C++ shim, llama.cpp)
                                  |        |
                                  moe _____|  expert arena, cache, policies, simulator
```

| Crate | Job | Depends on native code |
|---|---|---|
| `lithium-memory` | Budget ledger, process and system memory, pressure level | no |
| `lithium-storage` | GGUF reader, direct I/O, parallel reads, storage probe | no |
| `lithium-moe` | Expert store: address space, cache policies, simulator | no |
| `lithium-hardware` | CPU, clusters, bandwidth, battery, heat | no |
| `lithium-planner` | Facts in, configuration and reasons out. Pure functions | no |
| `lithium-registry` | Catalog, search, download with resume, checksums | no |
| `lithium-backend` | The `Backend`, `Model` and `Session` traits | no |
| `lithium-llama` | The first backend. All llama.cpp contact is here | yes |
| `lithium-core` | Puts it together | |
| `lithium-bench`, `lithium-server`, `lithium-cli`, `lithium-ffi`, `lithium-jni` | Uses of the core | |

## Loading a model

1. `lithium-storage` reads the GGUF header: sizes, layers, experts, licence.
2. `lithium-core` collects the *situation*: free budget, CPU clusters, measured bandwidth, power, heat.
3. `lithium-planner` returns a `Plan` with threads, context, KV type, load mode and expert cache, one
   sentence per decision, and a memory estimate. If nothing fits, it says what would be needed.
4. The ledger reserves the estimate. If an idle model is in the way, it is unloaded first (lowest
   priority, least recently used).
5. The backend loads. Once a session exists, the estimate is replaced by the real buffer sizes.

Every byte a model needs is reserved before it is allocated. All models share one ledger.

## Streaming experts

MoE models use a few of many experts per token. Lithium keeps the dense weights in RAM and gives the
experts an address, but not memory:

- `ExpertArena` reserves address space for all experts and places each one at the same offset modulo
  16 KiB as in the file. A page can therefore be filled by a direct read, without a copy.
- The C++ shim registers a ggml buffer type whose tensors point into the arena.
- ggml calls back when a layer has chosen its experts (`ffn_moe_topk`). `ExpertStore::ensure` evicts,
  commits pages, reads what is missing in parallel, and returns. ggml then runs its normal kernels.

No kernel changes, no copy of the weights, no sidecar file, and the output is bit-identical
([test](../crates/lithium-llama/tests/inference.rs)). When all experts are resident, we could not
measure a slowdown compared with plain loading.

Limits: one session per streaming model; CPU only; single-file GGUF; loading reads the file once
from start to end, because llama.cpp hands over every tensor even though the shim drops expert data.

## Reacting to the device

- **Memory pressure**: `Engine::relieve_pressure` shrinks expert caches and unloads idle models. The
  Kotlin and Swift SDKs connect it to the system's notifications.
- **Heat**: every 32 tokens the session looks at the thermal state (Android `AThermal`, Apple
  `thermalState`) and lowers its thread count. Not tested on a hot phone yet.
- **Idle**: worker threads sleep between graphs instead of spinning.

## Safety

`unsafe` is confined to OS calls, the arena and the FFI crates, and every block states why it is
sound. Panics and C++ exceptions do not cross language borders. GGUF files are untrusted input: the
reader is tested with truncations and random mutations. llama.cpp parses the file again with its own
code, so a model file still deserves the trust you give a program.
