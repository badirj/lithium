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
| `lithium-documents` | Text of PDF, Word and text files, sections, search, files on disk | no |
| `lithium-backend` | The `Backend`, `Model` and `Session` traits | no |
| `lithium-llama` | The first backend. All llama.cpp contact is here | yes |
| `lithium-core` | Puts it together | |
| `lithium-micro` | An experiment beside all this: [expert models on microcontrollers](research/microcontrollers.md). `no_std`, no dependencies on the others | no |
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
- The table of token embeddings is mapped from the file if the model has an output matrix of its own, because an evaluation reads only the rows of its tokens. The cache gets that memory (not on Windows).
- While loading, the shim hides the names of expert tensors from llama.cpp, so it does not read them.
- ggml calls back when a layer has chosen its experts (`ffn_moe_topk`). `ExpertStore::request` evicts, commits pages and
  starts parallel reads. Before ggml computes with a tensor, a second callback waits for the missing parts of that tensor
  only; the others keep loading. ggml runs its normal kernels.
- With a limit for the process, the cache compares the real memory use with it before it reads the experts of a layer, and shrinks if the estimate was too low (Linux, Android and macOS).
- Memory that the session has reserved but does not use yet is [lent to the expert cache](adr/0008-lend-session-memory-to-experts.md)
  and taken back before each batch.
- Every step of a prompt touches nearly all experts, so prompts use the largest step that fits (up to 2048 tokens).

No kernel changes, no copy of the weights, no sidecar file, and the output is bit-identical
([test](../crates/lithium-llama/tests/inference.rs)). When all experts are resident, we could not
measure a slowdown compared with plain loading.

Limits: one session per streaming model; CPU only; single-file GGUF.

## Saved conversations

`Session::save` writes the messages and the KV cache to a file, `Session::restore` continues from it, bit for bit as if the
session had never ended. The file has a checksum and names its model, KV type and backend version; anything else is
refused. See [ADR 9](adr/0009-save-conversations-as-backend-state.md).

The server has one KV cache. With `--chats-cache`, a request that would overwrite the state of another chat saves it first, and a prompt that begins like a saved state continues
from there. See [ADR 11](adr/0011-park-chats-on-the-disk.md).

## Questions about documents

`lithium serve --documents` adds a page at `/` and these endpoints to the server:

| Request | Does |
|---|---|
| `POST /v1/lithium/documents`, `Content-Type: application/octet-stream`, `X-File-Name: lease.pdf` (percent-encoded) | Adds the file in the body |
| `GET /v1/lithium/documents` | Lists documents, how many sections are prepared, and the disk space |
| `DELETE /v1/lithium/documents/ID` | Deletes the text and everything prepared from it |
| `POST /v1/lithium/documents/ask`, `{"question": "...", "documents": ["ID"]}` | Streams events: `source` before each try, `text`, then `done` or `error`. Text before another `source`, or before `done` with `"found": false`, was no answer after all |

`lithium-documents` extracts the text, splits it into sections and finds the best ones. The server reads every section once while nobody waits and keeps the
state of the model behind it as a saved conversation. A question restores that state and adds only its own tokens. See
[ADR 10](adr/0010-one-exact-state-per-section.md).

## Reacting to the device

- **Memory pressure**: `Engine::relieve_pressure` shrinks expert caches and unloads idle models. The
  Kotlin and Swift SDKs connect it to the system's notifications.
- **Heat**: every 32 tokens the session looks at the thermal state (Android `AThermal`, Apple
  `thermalState`) and lowers its thread count. Not tested on a hot phone yet.
- **Idle**: worker threads sleep between graphs instead of spinning.

## Safety

`unsafe` is confined to OS calls, the arena and the FFI crates, and every block states why it is
sound. The `sanitizers` experiment runs the tests with real models under ThreadSanitizer and
AddressSanitizer on Linux; it is started by hand. Panics and C++ exceptions do not cross language
borders. GGUF files are untrusted input: the reader is tested with truncations and random mutations.
llama.cpp parses the file again with its own code, so a model file still deserves the trust you give
a program.
