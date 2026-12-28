# C ABI

Header: [`lithium.h`](../../crates/lithium-ffi/include/lithium.h). Build the library with
`cargo build --release -p lithium-ffi`; it is `target/release/liblithium.{so,dylib,a}` or `lithium.dll`.

```c
#include <stdio.h>
#include "lithium.h"

static bool on_text(const char * text, void * user) {
    fputs(text, stdout);
    return true;
}

int main(void) {
    lithium_engine * engine = lithium_engine_new("{\"memory_limit\": 1500000000}");
    lithium_model * model = lithium_model_load(engine, "qwen3-0.6b", "{\"profile\": \"auto\"}");
    if (!model) {
        fprintf(stderr, "%s\n", lithium_last_error());
        return 1;
    }
    lithium_session * chat = lithium_session_new(model);
    char * result = lithium_session_generate(chat, "{\"message\": \"Hello!\"}", on_text, NULL);
    lithium_string_free(result);
    lithium_session_free(chat);
    lithium_model_free(model);
    lithium_engine_free(engine);
}
```

## `lithium_engine_call` methods

| Method | Parameters | Result |
|---|---|---|
| `device.inspect` | | hardware, memory, power, compute devices, budget |
| `device.benchmark` | | measured memory bandwidth; takes a few seconds and is stored |
| `engine.status` | | budget by kind, process memory, pressure, loaded models |
| `engine.relieve_pressure` | `level`: `warning` or `critical` | null |
| `models.catalog` | | models known to work |
| `models.search` | `query`, `limit` | Hugging Face repositories |
| `models.list` | | installed models |
| `models.inspect` | `model`, `request` | facts, compatibility, plan or problem |
| `models.import` | `path`, `name` | the installed model |
| `models.remove`, `models.verify` | `model` | null |
| `models.unload` | `model` | whether it was loaded |

## Continue after a restart

`lithium_session_save(session, path)` writes the conversation with its KV cache, `lithium_session_restore(session, path)` continues it without
reading it again, with the same answers as if the process had never ended. Both return 0 or -1.
The file contains the conversation in readable form, so keep it in private storage. It fits only the same model file, KV type and
version of Lithium; otherwise restoring fails and leaves an empty session.

## Load request

`profile` (`auto`, `performance`, `balanced`, `battery-saver`, `low-memory`, `maximum-capacity`),
`context`, `threads`, `threads_batch`, `poll`, `gpu_layers`, `kv_type` (`f16`, `q8`), `micro_batch`,
`expert_cache` (bytes), `expert_policy`, `embeddings`, `speculate` (longest guess to check at once). All are
optional.

## Generation input

One of `message`, `messages` (`[{"role": ..., "content": ...}]`) and `prompt`, and `options`:
`max_tokens`, `stop`, `ignore_end`, and `sampling` with `temperature`, `top_k`, `top_p`, `min_p`,
`repeat_penalty`, `repeat_last_n`, `seed`, `grammar` (GBNF).
