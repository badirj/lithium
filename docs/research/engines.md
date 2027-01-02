# Inference engines: what exists, what is in the code, what Lithium should build

Researched 2026-12-27 from source, docs, issues and PRs. **Nothing was built or run for this survey, so no performance number here is independently confirmed.** Our own measurements of five engines came later: [results](../benchmarks/README.md#against-other-engines).

Labels:

- **[S]** verified in source: read in the code or the header at the pinned commit.
- **[D]** stated in the project's own docs, not traced through the code.
- **[C]** claimed by the project or a PR author: benchmarks and quality numbers.
- **[I]** inference by the author of this note.

Code links are pinned to these commits:

| Repo | Commit | Release at that date | License |
|---|---|---|---|
| ggml-org/llama.cpp | [fd36a77](https://github.com/ggml-org/llama.cpp/tree/fd36a77cf9f29abaabf0ab43dbd0667110077e15) (= prerelease b13735) | [v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) | MIT |
| magnitudedev/magnitude | [b0b7ff8](https://github.com/magnitudedev/magnitude/tree/b0b7ff83d09c62fe817b439077c008d1aea18493) | [cli 0.3.55](https://github.com/magnitudedev/magnitude/releases) | Apache-2.0 |
| Edge0-AI/Edge0 | [42bc83f](https://github.com/Edge0-AI/Edge0/tree/42bc83fc72d2d858e7b63bf41aabd157147bb260) | [v0.3.2](https://github.com/Edge0-AI/Edge0/releases/tag/v0.3.2) | Apache-2.0 |

The other nine repos are pinned in their own paragraphs.

## Summary

1. **Expert caching is no longer a differentiator by itself.** llama.cpp merged a device-side expert cache in October 2026 and has since added direct I/O, including on iOS and macOS. It needs a GPU-type backend and keeps no bounded tier in host RAM.
2. **Magnitude is a real, from-scratch Rust engine, but not a mobile one.** Its compatibility document puts phones out of scope.
3. **Edge0 does run on phones, for one model.** Its default mode executes *predicted* experts, so the output differs from the original routing.
4. **What is still open:** absolute memory budgets, an expert cache for CPU-only Android, OS memory-pressure and thermal reaction, runtime cache resizing, and one budget over weights, experts, KV and scratch.

---

## 1. llama.cpp

### 1.1 Release

- Latest stable: **v1.2.0**, published 2026-12-16, commit [`7b923e6`](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf). Nightly prereleases are tagged `bNNNNN`; the newest seen is b13735.
- Releases are semver; a breaking change to `include/llama.h` bumps MAJOR ([docs/release.md](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/release.md)) [D].
- **The struct layout differs between v1.2.0 and the pin.** `llama_context_params` gained `type_act` and `kv_offload_dir` after v1.2.0 ([v1.2.0 header](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/include/llama.h), [pinned header](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/include/llama.h#L378-L445)) [S]. Generate bindings from the exact commit being linked. `llama_model_params` is the same in both.

### 1.2 Loading weights

The old booleans `use_mmap`, `use_mlock` and `use_direct_io` are gone from the struct. Two enums replace them ([llama.h L209-225](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/include/llama.h#L209-L225)) [S]:

| `llama_load_mode` | Value | CLI `-lm` |
|---|---|---|
| `AUTO` | -1 | `auto` (default) |
| `NONE` | 0 | `none` |
| `MMAP` | 1 | `mmap` |
| `MLOCK` | 2 | `mlock` |
| `MMAP_MLOCK` | 3 | `mmap+mlock` |
| `DIRECT_IO` | 4 | `dio` |

`llama_lazy_mode` is `OFF=0`, `AUTO=1`, `ON=2` (CLI `-lzm`). It reads rows of architecture-marked tensors on demand and requires mmap; `AUTO` only applies above 4 GiB. CLI definitions: [arg.cpp L2793](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/arg.cpp#L2793), [L2813](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/arg.cpp#L2813) [S].

Behaviour [S]:

- `AUTO` resolves to mmap unless a device lacks mmap support ([llama-model.cpp L1896](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-model.cpp#L1896-L1905)). The OpenCL backend reports `mmap_support = false` ([ggml-opencl.cpp L2746](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-opencl/ggml-opencl.cpp#L2746-L2753)), so Adreno/OpenCL builds do not get mmap from `AUTO`.
- Whole-file prefetch is skipped when experts are host-resident or the model exceeds RAM ([L2047-2068](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-model.cpp#L2047-L2068)). The host-expert condition came with [#35518](https://github.com/ggml-org/llama.cpp/pull/35518), merged after v1.2.0.
- The platform code is in [llama-mmap.cpp](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-mmap.cpp#L421): `O_DIRECT`, Windows unbuffered reads, `MAP_POPULATE`, `madvise`.

**`llama_model_params`**, in order ([L332-369](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/include/llama.h#L332-L369); defaults [llama-model.cpp L3310](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-model.cpp#L3310-L3332)) [S]:

```text
devices, tensor_buft_overrides, n_gpu_layers (-1), split_mode (LAYER), load_mode (AUTO),
lazy_mode (AUTO), main_gpu, tensor_split, progress_callback, progress_callback_user_data,
kv_overrides,
bool: vocab_only, check_tensors, use_extra_bufts (true), no_host, no_alloc, load_mtp
```

**`llama_context_params`**, in order ([L378-445](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/include/llama.h#L378-L445); defaults [llama-context.cpp L5086](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-context.cpp#L5086-L5127)) [S]:

```text
n_ctx (512), n_batch (2048), n_ubatch (512), n_seq_max (1), n_rs_seq, n_outputs_max,
n_outputs_max_per_seq (1), n_threads, n_threads_batch,
ctx_type, rope_scaling_type, pooling_type, attention_type, flash_attn_type (AUTO),
rope_freq_base, rope_freq_scale, yarn_ext_factor, yarn_attn_factor, yarn_beta_fast,
yarn_beta_slow, yarn_orig_ctx,
cb_eval, cb_eval_user_data,
type_k (F16), type_v (F16), type_act (F32)          <- type_act: not in v1.2.0
moe_cache_size (0), moe_cache_cpu_share (0.0),
kv_offload_dir (NULL)                               <- not in v1.2.0
abort_callback, abort_callback_data,
bool: embeddings, offload_kqv (true), no_perf (true), op_offload (true), swa_full (true), kv_unified,
samplers, n_samplers, ctx_other
```

### 1.3 MoE handling

**Placement is only a tensor override.** `-cmoe` appends one override and `-ncmoe N` appends one per layer for the first N layers. The regex is `\.ffn_(up|down|gate|gate_up)_(ch|)exps` ([arg.cpp L2857-2878](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/arg.cpp#L2857-L2878), [common.h L1348](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/common.h#L1348)) [S]. Through the C API this is a NULL-terminated `tensor_buft_overrides` array pointing at `ggml_backend_cpu_buffer_type()`.

**Trap:** an override to the CPU buffer type still considers the CPU "extra" (repacked) buffer types ([llama-model-loader.cpp L1395](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-model-loader.cpp#L1395-L1420)), and the expert cache rejects repacked weights ([llama-moe-cache.cpp L383](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L383-L407)) [S]. Set `use_extra_bufts = false` when using the cache. The author of [#34663](https://github.com/ggml-org/llama.cpp/pull/34663) calls `--no-repack` essential on Apple Silicon [C]. A cache with nothing to cache is disabled silently ([#32803](https://github.com/ggml-org/llama.cpp/issues/32803), open).

**The built-in expert cache** ([docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/moe-cache.md), [src/llama-moe-cache.cpp](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp), in v1.2.0) [S]:

- API: `moe_cache_size` and `moe_cache_cpu_share`. CLI: `--moe-cache-mib`, `--moe-cache-cpu-share`, and `--moe-cache-fit` (after v1.2.0) ([arg.cpp L2880](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/arg.cpp#L2880-L2907)).
- It keeps used host experts in **device** memory, for ubatches of at most 32 tokens ([L1101](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L1101)).
- Policy is ClassLRU: 8 frequency classes over a decayed use count with a 128-token half-life ([L49](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L49-L56)).
- **It throws without a GPU or IGPU device** ([L1225](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L1225-L1233)). A CPU-only Android build gets nothing from it. Metal, OpenCL and Hexagon do register as GPU type ([Metal](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-metal/ggml-metal.cpp#L763), [OpenCL](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-opencl/ggml-opencl.cpp#L2736), [Hexagon](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L3272)), but this note found no evidence of the cache working on OpenCL or Hexagon.
- Disk path: if unpinned mmap'd experts exceed 1.2x available memory, misses use direct I/O with 8 threads ([L1606](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L1606-L1621), [L541](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L541)). Linux uses `O_DIRECT`, Windows unbuffered overlapped reads, Apple `F_NOCACHE` ([L603](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-moe-cache.cpp#L603-L640)).
- Environment switches: `LLAMA_MOE_CACHE_DIRECT_IO`, `_IN_GRAPH`, `_WARMUP`, `_TRACE`.

**Application hook** ([#34635](https://github.com/ggml-org/llama.cpp/pull/34635), merged, in v1.2.0): experts may live in an application-supplied CPU buffer type that is *not* host memory. The cache then fetches them through `ggml_backend_tensor_get`, so the application can serve them from a file. Constraints ([docs](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/moe-cache.md)) [D]: `n_ubatch` and `n_seq_max` at most 32; at least `min(n_ubatch*n_expert_used, n_expert)` slots per layer group; no CPU share; otherwise context creation fails.

#### PR status on 2026-12-27

Merged:

| PR | Merged | What | Author's numbers [C] |
|---|---|---|---|
| [#29887](https://github.com/ggml-org/llama.cpp/pull/29887) | 10-07 | Original GPU cache | RTX 4090: 25.0 to 40.7 t/s |
| [#31233](https://github.com/ggml-org/llama.cpp/pull/31233) | 11-06 | ClassLRU replaces SLRU | +6-7% decode |
| [#30966](https://github.com/ggml-org/llama.cpp/pull/30966) | 11-07 | CPU computes a share of misses | |
| [#33698](https://github.com/ggml-org/llama.cpp/pull/33698) | 12-06 | Pipelined direct I/O | |
| [#33612](https://github.com/ggml-org/llama.cpp/pull/33612) | 12-07 | Pin host experts under `-lm auto` | |
| [#34038](https://github.com/ggml-org/llama.cpp/pull/34038) | 12-08 | **Direct I/O on iOS** | iPhone 17e, 1.5 GB cache, Qwen3-30B-A3B Q4_K_M: 1.03 to 2.60 t/s |
| [#33963](https://github.com/ggml-org/llama.cpp/pull/33963) | 12-09 | In-graph lookup, up to 8 tokens (CUDA) | |
| [#34226](https://github.com/ggml-org/llama.cpp/pull/34226) | 12-10 | **Direct I/O on macOS** | M2 Pro 16 GB, Qwen3.6-35B-A3B Q4_K_M: 1.90 to 9.63 t/s |
| [#34635](https://github.com/ggml-org/llama.cpp/pull/34635) | 12-14 | Experts in non-host CPU buffers | |
| [#33473](https://github.com/ggml-org/llama.cpp/pull/33473) | 12-15 | Prefill scratch reused as decode cache | |
| [#34318](https://github.com/ggml-org/llama.cpp/pull/34318) | 12-17 | `--moe-cache-fit` (after v1.2.0) | |
| [#35301](https://github.com/ggml-org/llama.cpp/pull/35301) | 12-21 | Warmup (after v1.2.0) | |

Open (none should be a dependency):

| PR | State | What |
|---|---|---|
| [#33269](https://github.com/ggml-org/llama.cpp/pull/33269) | draft, last updated 11-28 | **Bounded expert cache in RAM for CPU and Hexagon**; the closest to Lithium's idea |
| [#25294](https://github.com/ggml-org/llama.cpp/pull/25294) | open | Stream routed experts from disk with per-layer slots |
| [#33248](https://github.com/ggml-org/llama.cpp/pull/33248) | open, updated 12-27 | Disk-backed host RAM tier for the device cache |
| [#35485](https://github.com/ggml-org/llama.cpp/pull/35485), [#35306](https://github.com/ggml-org/llama.cpp/pull/35306) | drafts | Two other host RAM tier designs |
| [#35007](https://github.com/ggml-org/llama.cpp/pull/35007) | open | Read-ahead for large batches; prefill +22-23% on a 16 GB M4 [C] |
| [#32066](https://github.com/ggml-org/llama.cpp/pull/32066) | draft | Upload layer l+1 while l computes; the author reports a net loss on one mixed workload [C] |
| [#34984](https://github.com/ggml-org/llama.cpp/pull/34984) | open | In-graph cache ops for Vulkan |
| [#30594](https://github.com/ggml-org/llama.cpp/pull/30594) | open | Profile-prefilled hybrid cache |
| [#34660](https://github.com/ggml-org/llama.cpp/pull/34660) | draft, 34k lines | **Hexagon plugin for Qwen4-35B-A3B only**, streaming experts from UFS |
| [#34663](https://github.com/ggml-org/llama.cpp/pull/34663) | draft | Metal counterpart of #34660 |

- [#28414](https://github.com/ggml-org/llama.cpp/pull/28414) (lookahead prefetch) and [#33235](https://github.com/ggml-org/llama.cpp/pull/33235) (persistent expert pool) were closed unmerged.
- **Predictive prefetch is not merged.** [#34233](https://github.com/ggml-org/llama.cpp/issues/34233) (open) runs layer l+1's router on layer l's input. It reports 62.5% of prefetched experts used at lookahead 6, a gain from 8.65 to 9.20 or 10.07 t/s, and a net loss at lookahead 10 [C].
- **#34660 is the phone number to beat.** It reports a 32.3 GiB model on commercial 12 GB phones with a 3 GiB expert cache at 6.3-8.8 t/s decode, and up to 23.1 t/s on a 16 GB, UFS 5.0 device with a larger cache and MTP [C].

### 1.4 GGUF expert layout

- Experts of a layer are merged into one 3-D tensor per projection: `blk.N.ffn_gate_exps.weight`, `ffn_up_exps`, `ffn_down_exps`. Some architectures fuse `ffn_gate_up_exps`. Old files may use one tensor per expert, `blk.N.ffn_gate.E` ([llama-arch.cpp L577](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-arch.cpp#L577-L583)) [S].
- Shapes in ggml order: gate and up `{n_embd, n_ff_exp, n_expert}`, down `{n_ff_exp, n_embd, n_expert}` ([qwen3moe.cpp L52](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/qwen3moe.cpp#L52-L54)) [S].
- The expert index is the outermost dimension, so **each expert is one contiguous range per projection**. The CPU kernel addresses it as `data + expert * nb[2]` ([ggml-cpu.c L1875](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-cpu/ggml-cpu.c#L1875)) [S].

```text
row    = ggml_row_size(type, ne[0])        // ne[0] / block_size * type_size
stride = row * ne[1]                       // = nb[2]
start  = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, id) + e * stride
range  = [start, start + stride)
check:   stride * ne[2] == gguf_get_tensor_size(ctx, id)
```

Functions: [gguf.h L97](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/include/gguf.h#L97), [ggml_row_size](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml.c#L1370).

- **Alignment:** tensors are aligned to `general.alignment`, 32 bytes by default ([gguf.h L47](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/include/gguf.h#L47)) [S], and experts inside a tensor only to `stride`. Direct I/O therefore needs the range rounded out to the block size plus an offset into a bounce buffer [I].
- One expert is three disjoint ranges (two when gate and up are fused). In split GGUFs each offset is relative to its own shard [I].

### 1.5 Observing routing with `cb_eval`

Signature: `bool cb(struct ggml_tensor * t, bool ask, void * user_data)` ([ggml-backend.h L330](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/include/ggml-backend.h#L330-L338)) [S].

1. With `ask = true`, return true only for the nodes of interest.
2. The scheduler computes up to that node, synchronizes, and calls again with `ask = false`. Returning false then cancels the graph ([ggml-backend.cpp L2420](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-backend.cpp#L2420-L2455)).
3. The node to match is named `ffn_moe_topk-<layer>` ([llama-graph.cpp L2631](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-graph.cpp#L2631-L2634)). `ffn_moe_logits-N` and `ffn_moe_probs-N` also exist.

The tensor is I32 `[n_expert_used, n_tokens]`, but it is a **view of a full argsort and is not contiguous**: `nb[1]` is `n_expert * 4`, not `n_expert_used * 4` ([ggml.c L5502](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml.c#L5502-L5516)) [S]. Read it row by row:

```c
for (int64_t i = 0; i < t->ne[1]; i++)
    ggml_backend_tensor_get(t, ids + i * t->ne[0], i * t->nb[1], t->ne[0] * sizeof(int32_t));
```

In-tree precedent: the imatrix tool observes `MUL_MAT_ID` through the same callback and copies the non-contiguous ids from `src[2]` ([imatrix.cpp](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/imatrix/imatrix.cpp)) [S].

Costs and limits:

- One graph split and one synchronization per observed layer; BF16 activations are turned off whenever a callback is set ([llama-context.cpp L870](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-context.cpp#L870)) [S].
- The callback runs after routing and before that layer's expert matmuls, so it can drive *demand* loads for that layer but gives no lead time for the next one [I, untested].
- For offline traces, `LLAMA_MOE_CACHE_TRACE` avoids the callback but needs the device cache.

### 1.6 KV quantization and flash attention

- `-ctk` / `-ctv` accept `f32 f16 bf16 f8_e4m3 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1`; the default is F16 ([arg.cpp L281](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/arg.cpp#L281-L292)) [S].
- `flash_attn_type` is `AUTO` by default. **A quantized V cache requires flash attention**: `AUTO` is promoted to enabled, `DISABLED` fails context creation ([llama-context.cpp L5215](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-context.cpp#L5215-L5224)) [S].
- The quantization block size must divide the per-head dimension ([L5226](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-context.cpp#L5226-L5242)), and some architectures need `type_k == type_v` ([L5170](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-context.cpp#L5170)) [S].
- `kv_offload_dir` maps the KV of sparse-attention layers to a file, on Linux and macOS only ([#34174](https://github.com/ggml-org/llama.cpp/pull/34174), after v1.2.0).

### 1.7 Gaps for mobile and for memory budgets

| Gap | Evidence |
|---|---|
| Auto-fit assumes unlimited system memory | [fit.h L29](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/fit.h#L29) [S] |
| On POSIX the CPU device reports **free = total** RAM | [ggml-cpu.cpp L373](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-cpu/ggml-cpu.cpp#L373-L378) [S] |
| OpenCL "free" is total minus 1 GiB | [ggml-opencl.cpp L2723](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-opencl/ggml-opencl.cpp#L2723-L2733) [S] |
| No absolute memory budget | [#24626](https://github.com/ggml-org/llama.cpp/issues/24626), closed |
| Expert cache cannot be resized or released at runtime | [#34172](https://github.com/ggml-org/llama.cpp/issues/34172), open |
| `--fit` does not tune the expert cache | [#34285](https://github.com/ggml-org/llama.cpp/issues/34285), open |
| Hit rate collapsed to 0.6% with a cache of about one token's experts | [#31421](https://github.com/ggml-org/llama.cpp/issues/31421), open; reported on the older policy |
| Expert cache can exceed Vulkan allocation limits | [#33817](https://github.com/ggml-org/llama.cpp/issues/33817), open |
| Adreno Vulkan: slow, failing or wrong | [#33929](https://github.com/ggml-org/llama.cpp/issues/33929), [#34833](https://github.com/ggml-org/llama.cpp/issues/34833), [#28635](https://github.com/ggml-org/llama.cpp/issues/28635), [#35219](https://github.com/ggml-org/llama.cpp/issues/35219) |
| Adreno 750 OpenCL wrong `MUL_MAT` result | [#35543](https://github.com/ggml-org/llama.cpp/issues/35543), open |
| v1.2.0 fails to compile on some Apple toolchains | [#34931](https://github.com/ggml-org/llama.cpp/issues/34931), open |

A grep of `src`, `common`, the public headers and the two example apps for `os_proc_available_memory`, `onTrimMemory` and `didReceiveMemoryWarning` found nothing [S]. Issue searches surfaced no thermal or battery handling, which is weak evidence of absence. An internal helper does read available memory including cgroup limits ([llama-ext.h L150](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-ext.h#L150-L151)), but it is not in the public header.

---

## 2. Magnitude

**What it is.** A from-scratch Rust inference engine with a desktop app, CLI and agent integrations around it. It does not wrap llama.cpp: `inference/ggml` holds only GGUF type definitions and lookup tables ([lib.rs](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/ggml/src/lib.rs)) [S].

**What it is not: mobile.** The compatibility document says that "phone/mobile GPUs are out of scope" ([compatibility.md L10](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/docs/compatibility.md#L10)). It targets macOS on Apple Silicon and desktop Linux and Windows, with CPU, Metal, CUDA and Vulkan backends. Android is an open feature request ([#908](https://github.com/magnitudedev/magnitude/issues/908)).

### Architecture [S]

| Layer | Path | Role |
|---|---|---|
| Engine | [inference/engine](https://github.com/magnitudedev/magnitude/tree/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine) | Model families, scheduler, executor, serving |
| Seismic | [inference/seismic](https://github.com/magnitudedev/magnitude/tree/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/seismic) | Its own kernel language, compiler and device runtime |
| Service | [inference/service](https://github.com/magnitudedev/magnitude/tree/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/service) | HTTP service and model management |

### Expert streaming [S]

- **Three tiers:** a device "bank", a host RAM tier ([host_records.rs](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine/executor/src/experts/host_records.rs)) and the model file. Every file miss lands in the host tier first, and the two memory tiers hold disjoint sets.
- **Replacement is not LRU.** One ranking by *expected uses within the tier's turnover time*, calibrated per layer, decides both residency and victims ([reuse.rs](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine/executor/src/experts/reuse.rs)).
- **Prefetch** takes hints from lookahead routing. A read is admitted only if it is worth more than what it evicts, and can be repriced or cancelled ([prefetch.rs](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine/executor/src/experts/watcher/prefetch.rs)).
- **Memory:** reserve policies per memory kind (host, wired and unwired unified, discrete) with OS pressure levels ([headroom.rs](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine/executor/src/memory/headroom.rs)), a planner that chooses between whole and streamed plans ([budget.rs](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine/executor/src/planning/budget.rs)), and an explicit reclaim order: spare, graph slots, tables, bank, prefix cache, drafter, vision ([cache.rs L62](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/engine/executor/src/experts/bank/cache.rs#L62-L63)).
- **I/O:** a separate crate with no device dependency, covering `O_DIRECT`/io_uring, `F_NOCACHE` and Windows unbuffered reads, with a measured speed curve per volume ([seismic-io](https://github.com/magnitudedev/magnitude/blob/b0b7ff83d09c62fe817b439077c008d1aea18493/inference/seismic/io/src/lib.rs)).

**On a CPU it streams nothing.** The bank needs a GPU; without one a model has to fit as a whole ([streaming_costs.rs L2600](https://github.com/magnitudedev/magnitude/blob/53a47b6bc15e792987bf7a11262d2a12187ce223/inference/engine/executor/src/assessment/streaming_costs.rs#L2600)) [S]. Confirmed by running 0.3.56: it refused Qwen3.6 35B.

### Published benchmarks [C]

[magnitude.dev/benchmarks](https://magnitude.dev/benchmarks) (v0.3.40, dated 2026-12-18): 4k-token coding prompt, one stream, prompt cache off, **speculative decoding on**, median. Only Magnitude is measured, and no output length is given.

| Model | Machine | tok/s |
|---|---|---|
| Qwen3.8 Flash Next Q2_0, 66 GB | Mac mini M5 Pro 48 GB / RTX 3090 | 56 / 79 |
| DeepSeek V4.1 Flash IQ2_XXS, 249 GB | DGX Spark / RTX 5090 / Mac mini M2 Pro 32 GB | 46 / 31 / 4 |
| Qwen 4 35B A3B NVFP4 | M4 Pro / M2 Pro | 96 / 49 |

Users reported far lower speeds on Windows in 0.3.25-0.3.29, for example 14-20 t/s against an advertised 60+ ([#460](https://github.com/magnitudedev/magnitude/issues/460), closed after fixes).

---

## 3. Edge0

**What it is.** One CLI over two unrelated engines [S]:

| | Native engine ([edge0-infer](https://github.com/Edge0-AI/Edge0/tree/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer)) | [edge0-strata](https://github.com/Edge0-AI/Edge0/tree/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-strata) |
|---|---|---|
| Base | Unmodified vendored ggml plus an adapted llama.cpp tokenizer | Fork of MIT-licensed Strata ([NOTICE](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/NOTICE#L32-L42)) |
| Models | **One**: `edge0_35b`, derived from Qwen3.6-35B-A3B ([models/](https://github.com/Edge0-AI/Edge0/tree/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/src/models)) | Edge0 145B and 120B, plus upstream Strata's |
| Platforms | macOS, iOS, Android (CPU), Linux, Windows | Desktop GPUs and Macs; no mobile |

It is not a general GGUF runtime: the native engine loads its own converted asset directory.

### Expert cache in the native engine [S]

- Fixed slots per layer with plain LRU, 116 lines ([expert_slots.cpp](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/src/weights/expert_slots.cpp)).
- **The default slot count equals `top_k`, i.e. 4 per layer** ([assets.cpp L89](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/src/models/edge0_35b/assets.cpp#L89)). That is one token's experts, so the application caches almost nothing.
- Reads are ordinary buffered reads. Direct reads are Apple-only; the Android path declines `O_DIRECT` because GGUF experts are only 32-byte aligned ([file.cpp L21](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/src/platform/file.cpp#L21-L30)). **The OS page cache is the real cache** [I].

### The default mode changes the model [S]

With `routing=predicted`, a trained pre-router predicts later layers' experts and **those predictions are what is executed** ([forward.cpp L477](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/src/models/edge0_35b/forward.cpp#L477)). It needs trained per-layer heads and a LoRA, so it does not transfer to an arbitrary GGUF. `routing=actual` keeps the original routing and is slower: 15.9-16.1 against 24.8-24.9 t/s on an M5 [C]. Options: [configuration.md L62](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/docs/configuration.md#L62).

### Published benchmarks [C]

[benchmarking.md](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/docs/benchmarking.md): 3 processes, 10 warm-up plus 100 greedy steps, `predicted` routing.

| Device | Decode t/s | Reported memory |
|---|---|---|
| Apple M5, 16 GiB, Metal | 24.8-24.9 | 3.43 GiB `phys_footprint` |
| iPhone 17 Pro Max, 12 GB, Metal, 16k context | 13.2 | 3.05 GiB `phys_footprint` |
| OnePlus PKR110 (Snapdragon 8 Elite), 16 GB, CPU | 11.4-11.8 | 2.82 GiB RSS |
| Core i5-12400, CPU | 7.3-8.2 | 2.86 GiB working set |
| RTX 4070 SUPER, Vulkan, 32 expert slots | 23.6-24.0 | 5.35 GiB GPU |

- **Read the "3 GiB" with care.** Pages cached by buffered reads count in neither RSS nor `phys_footprint`, so a phone with free RAM can hold much of the model file outside the reported number [I].
- First token on the OnePlus took 18.4-18.8 s for 627 prompt tokens.
- Average over five quality benchmarks is 79.2 against 83.2 for the fp16 base model ([legacy-models.md](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/docs/legacy-models.md#L92-L107)).
- The paper ([arXiv 2609.18063](https://arxiv.org/abs/2609.18063), abstract only read) describes the same predicted-routing design.

### Good engineering [S]

[budget.h](https://github.com/Edge0-AI/Edge0/blob/42bc83fc72d2d858e7b63bf41aabd157147bb260/edge0-infer/src/exec/budget.h) is a reservation ledger with seven purposes: resident weights, experts, session state, workspace, transfer, staging, metadata. The benchmark protocol runs separate processes with cool-down and refuses to run on battery [D].

---

## 4. Other engines

"No expert streaming found" below means file trees, READMEs and selected docs were checked, not a full code search.

**PowerInfer** ([8bd56d6](https://github.com/Tiiny-AI/PowerInfer/tree/8bd56d69906c9d2dba4d3bf6899763401e01a9a4), MIT, C++, now at Tiiny-AI/PowerInfer). A llama.cpp fork for CPU, CUDA and ROCm built on ReLU neuron sparsity, which needs special models. The relevant part is the `smallthinker/` subtree: a per-matrix LRU [expert cache](https://github.com/Tiiny-AI/PowerInfer/blob/8bd56d69906c9d2dba4d3bf6899763401e01a9a4/smallthinker/powerinfer/moe_sparse_pipeline/expert_cache.cpp) over io_uring and `O_DIRECT`, fed from a pre-built [aligned expert bundle](https://github.com/Tiiny-AI/PowerInfer/blob/8bd56d69906c9d2dba4d3bf6899763401e01a9a4/smallthinker/powerinfer/moe_sparse_pipeline/expert_bundle.cpp) [S]. Android builds through the NDK ([README](https://github.com/Tiiny-AI/PowerInfer/blob/8bd56d69906c9d2dba4d3bf6899763401e01a9a4/smallthinker/README.md#L84)). Claimed: a 21B MoE under 8 GB on a Snapdragon at 15.5 t/s [C]. *Borrow: the page-aligned expert sidecar file.*

**candle** ([e3e84bd](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8), Apache-2.0 or MIT, Rust). A tensor framework with CPU, CUDA, Metal and WASM backends, quantized GGUF examples and [MoE kernels](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-nn/src/moe.rs). No Vulkan and no mobile support stated in the README. No expert streaming found. *Borrow: [gguf_file.rs](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/quantized/gguf_file.rs) as a reference for a pure-Rust GGUF reader.*

**burn** ([cc9920e](https://github.com/tracel-ai/burn/tree/cc9920e075f8d07edc92457609e0039ca4fa319f), v0.22.1, Apache-2.0 or MIT, Rust). A training and inference tensor framework with CUDA, ROCm, Metal, Vulkan, WebGPU and CPU backends. Not an LLM engine; no expert streaming found; mobile status not checked. *Borrow: composable backend decorators.*

**Cactus** ([6712734](https://github.com/cactus-compute/cactus/tree/6712734e596a82a10ce8ad83624bbae5b4966308), Apache-2.0, Python). **The main repo no longer contains the native engine source.** It is a Python package that downloads prebuilt binaries and small task-specific models ([README](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/README.md)); the earlier general inference SDK is now the separate PyPI package `cactus-engine`. Telemetry is on by default. No expert streaming found. *Borrow: the small tool-calling API.*

**LiteRT-LM** ([fc17a81](https://github.com/google-ai-edge/LiteRT-LM/tree/fc17a81321127fa4c75e377980af1991c6f475a2), v0.21.0, Apache-2.0, C++). Google's production engine: CPU, GPU and NPU on Android, iOS, web and desktop, with a stable Kotlin SDK and a preview Swift one ([README](https://github.com/google-ai-edge/LiteRT-LM/blob/fc17a81321127fa4c75e377980af1991c6f475a2/README.md)). Models use its own `.litertlm` container and include MoE models. [streamed_weights_uploader.h](https://github.com/google-ai-edge/LiteRT-LM/blob/fc17a81321127fa4c75e377980af1991c6f475a2/runtime/util/streamed_weights_uploader.h) streams weights at load time for the web, not experts at run time. *Borrow: the SDK shape.*

**MNN** ([2343666](https://github.com/alibaba/MNN/tree/2343666eb449f851be5a3adac5d32b0dd00498ac), 3.6.2, Apache-2.0, C++). The most mature open mobile stack here: [Android](https://github.com/alibaba/MNN/blob/2343666eb449f851be5a3adac5d32b0dd00498ac/apps/Android/MnnLlmChat/README.md) and [iOS](https://github.com/alibaba/MNN/blob/2343666eb449f851be5a3adac5d32b0dd00498ac/apps/iOS/MNNLLMChat/README.md) LLM apps, with CPU, Metal, OpenCL, Vulkan, CoreML and QNN backends. It supports mmap'd weights, an mmap'd KV cache and MoE export. No expert streaming found. *Borrow: [embeddings kept on disk](https://github.com/alibaba/MNN/blob/2343666eb449f851be5a3adac5d32b0dd00498ac/transformers/llm/engine/src/diskembedding.hpp).*

**MLC-LLM** ([f84d991](https://github.com/mlc-ai/mlc-llm/tree/f84d991c7da97a210af740e670f451b01662f5e1), Apache-2.0, Python and C++ on TVM). Metal, OpenCL for Adreno and Mali, Vulkan, CUDA, ROCm and WebGPU, with iOS and Android apps ([README](https://github.com/mlc-ai/mlc-llm/blob/f84d991c7da97a210af740e670f451b01662f5e1/README.md)). Each model must be compiled. MoE models are supported; no expert streaming found. *Borrow: kernels compiled ahead of time for each mobile GPU.*

**ExecuTorch** ([5c1e0df](https://github.com/pytorch/executorch/tree/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd), v1.6.0, BSD, Python and C++). Ahead-of-time `.pte` programs per backend: XNNPACK, Core ML, Vulkan, Qualcomm, Arm and others, with Android and iOS packages ([README](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/README.md)). No expert streaming found. *Borrow: the pluggable data loader, whose [mmap version](https://github.com/pytorch/executorch/blob/5c1e0df609ffae5c6373f5fbbebb28de1ddb6efd/extension/data_loader/mmap_data_loader.h) can tolerate mlock failures.*

**ONNX Runtime** ([eb6af0d](https://github.com/microsoft/onnxruntime/tree/eb6af0d87a696dd96d7b93b01f301a8be3f2e26e), v1.32.0, MIT, C++). A general runtime. Its [MoE offload docs](https://github.com/microsoft/onnxruntime/blob/eb6af0d87a696dd96d7b93b01f301a8be3f2e26e/docs/moe-cpu-offload/README.md) describe a session memory ledger, CPU and CUDA expert co-execution and a file-backed expert store with a byte limit; they mark the work as in progress, and offload is CUDA-only [D]. Android builds are in CI; mobile offload was not checked. Its trace of Qwen3.5-35B-A3B (59,880 records, 10 prompts) is useful: the busiest 64 of 256 experts per layer take about 69% of selections, 128 take 90%, 192 take 98% [C]. *Borrow: budgets redistributed per layer from measured concentration.*

---

## 5. Implications for Lithium

### Corrections to the project's premises

- Magnitude is not a mobile engine. Cite it for memory planning and streaming design only.
- "llama.cpp plus an expert cache" is not new. On Metal, CUDA and Vulkan it is an upstream parameter. Baselines must include upstream with `moe_cache_size` set and `use_extra_bufts = false`, or the comparison is unfair.
- The mobile comparators are Edge0's native engine and draft PR #34660. Both support a single model, so a *general* GGUF solution on phones is still open.

### Gaps worth filling

| Gap | Why it is open |
|---|---|
| Absolute process budget (`--memory 3GiB`) | Upstream fits to device memory and treats system RAM as unlimited |
| Honest available-memory probe on Android and iOS | Upstream reports free = total on POSIX |
| Bounded expert cache for CPU-only Android | The upstream cache needs a GPU device; #33269 is a stale draft |
| One ledger over weights, experts, KV and scratch | Upstream sizes them separately |
| Reaction to memory pressure and heat | None found upstream; the cache size is fixed for the life of the context |
| Correct accounting of page cache | RSS and `phys_footprint` both hide it |

### Integration options for experts

| Option | Works on | Effort | Main risk |
|---|---|---|---|
| **A.** Set `moe_cache_size` plus overrides | Metal, CUDA, Vulkan | Low | None structural; no CPU-only support |
| **B.** Application buffer type (#34635) serving experts from a Lithium-managed RAM tier | Same as A | Medium | Ubatch capped at 32, so slow prefill |
| **C.** `cb_eval` on `ffn_moe_topk` to load or advise ranges of mapped experts | CPU, including Android | Medium | A sync per layer; untested |
| **D.** Aligned expert sidecar with direct I/O | Any | High | Extra disk space, plus a conversion step |

Suggested order [I]:

1. Ship A with a planner that chooses the sizes. It is the cheapest real gain.
2. Use `cb_eval` for routing traces on the target models, to measure how concentrated expert use is before designing a policy.
3. Prototype C on CPU-only Android. Start with `madvise` on computed ranges, because it leaves the kernels unchanged. Keep it only if it beats plain mmap under a fixed memory limit.
4. Consider B or D only if traces and disk measurements justify them.

### Borrow

- Magnitude: the reclaim order, reserves per memory kind, and admission only when a read is worth more than its victim. Apache-2.0, but tied to its own runtime, so take the design rather than the code.
- Edge0: the reservation ledger by purpose, refusing a load before reading weights, and the benchmark protocol.
- llama.cpp: ClassLRU, and the 1.2x rule for switching to direct I/O.
- SmallThinker: the aligned bundle. ONNX Runtime: budgets per layer from traces. MNN: embeddings on disk.

### Do not rebuild

- Kernels, GGUF loading, tokenizers, KV quantization, flash attention.
- The device-side expert cache and its direct I/O reader.
- Predicted routing as in Edge0: it needs trained heads and changes the output.

### Practical rules

- Pin one llama.cpp commit and generate bindings from it; check struct sizes at build time.
- Do not size a cache near one token's experts per layer (`n_expert_used` slots); #31421 shows how badly that can go.
- Quantized V cache: leave flash attention on `AUTO` or enabled.
- Report page cache alongside RSS or `phys_footprint`, and state the device's total RAM, cache state and routing mode with every number.

### Not verified

- Every benchmark above. We later ran five of the engines ourselves: [results](../benchmarks/README.md#against-other-engines).
- The expert cache on OpenCL, Hexagon or Android Vulkan.
- Whether loading from inside `cb_eval` is fast enough to be useful.
- The body of the Edge0 paper; the Magnitude benchmark page was read through a summarizing fetch.
- Absence of expert streaming in candle, burn, Cactus, LiteRT-LM, MNN, MLC-LLM and ExecuTorch, beyond the partial checks described in section 4.

---

## Update 2027-01-01

Read through a summarizing fetch, nothing run. All numbers of others are their claims.

- [llama.cpp #25294](https://github.com/ggml-org/llama.cpp/pull/25294), streaming routed experts from disk with `O_DIRECT`, is still open. Its author calls the output byte-identical; a commenter reports otherwise for their fork.
- [Magnitude](https://github.com/magnitudedev/magnitude) now says in its README that it runs on "just a CPU". Section 2 found that 0.3.56 streamed nothing on a CPU. **Check this again before claiming that nobody else streams on CPUs.**
- [Atomic Engine](https://github.com/AtomicBot-ai/atomic-engine) streams across GPU, RAM and SSD and also has a mode that skips expert work and can change answers.
- Of six newer papers on offloading, none measured a CPU that streams from an SSD. Exact ideas worth a test: reading ahead with the next layer's router, and choosing the depth from measured read times ([Ferry](https://arxiv.org/abs/2612.14885)). Our earlier test of overlap gave 4 % here, so expect little on a busy disk.

## Update 2027-01-02

Read; of these only colibrì was run.

- **[colibrì](https://github.com/JustVugg/colibri) (v2.5.0, Apache-2.0, C) is the closest rival, and our survey had missed it.** Every engine of it runs on the CPU and reads missing experts from the disk. It reads GGUF files in place for a list of
  architectures, Qwen3.6 35B and OLMoE among them, sizes its cache from the free memory or the limit of the control group, and takes `--ram` as a ceiling for the whole process
  ([gguf.md](https://github.com/JustVugg/colibri/blob/v2.5.0/docs/gguf.md), [olmoe.c](https://github.com/JustVugg/colibri/blob/v2.5.0/c/olmoe.c)) [S]. It also supports far larger models, split files, GPUs, pictures and speech. Lithium was [1.4 to 2.0 times as fast](../benchmarks/README.md#colibrì-on-a-raspberry-pi-5) with OLMoE on a Raspberry Pi 5 (our measurement); nothing else is compared.
- [Strata](https://github.com/Niko1221/Strata) (v0.2.49, MIT) places experts on the GPU, in RAM and on the SSD. Its list of hardware names GPUs and Apple Silicon only; we did not check whether a CPU alone works.
- Magnitude: a test on its main branch of today still says "the CPU streams nothing"
  ([98ecb66](https://github.com/magnitudedev/magnitude/blob/98ecb667a9b6f1d0d9a3a595ab32b110dd27a3e1/inference/engine/executor/src/assessment/streaming_costs.rs#L2600)) [S].
- llama.cpp's cache for CPUs ([#33269](https://github.com/ggml-org/llama.cpp/pull/33269)) is still an open pull request, last changed on 2026-11-28.
- [Ember Engine](https://github.com/Kryzern/ember-engine) ([9025d7d](https://github.com/Kryzern/ember-engine/tree/9025d7d055349e29c77a85eb89fc5d3856ab97e6), MIT) is no rival: it runs three prepared models on one NVIDIA card with 16 GB. We found no code in it that streams experts from
  the disk or computes on a CPU [S]. Its copy mode, for answers that repeat a long passage, gave us the idea for [long copies](../benchmarks/README.md#copying-long-passages).

## chonk.cpp

[chonk.cpp](https://github.com/V3sr/chonk.cpp/tree/7310c976acd085fb0dec8b1bb2491581accd4e85) (v2.6.0, MIT, 405 stars), read on 2027-01-02, not run: it needs a graphics card, NVIDIA or with Vulkan. A large patch on llama.cpp plus a launcher. Speeds are the project's own [C].

- **The same idea, one level higher.** Experts are cached in the memory of one graphics card and come from RAM, or from an NVMe drive if the model is larger than RAM. It is made for models of 95 to 754 billion parameters. Its example for the drive: 560 B in 2 bits at 6.1 to 6.4 tokens/s with an RTX 3090 in a PC with 64 GB.
- **Not for our devices.** Its launcher stops without a graphics card, and we found no mode that computes on the CPU alone [S]. Lithium has no expert cache on a graphics card, so there it is clearly ahead of us.
- **It can change answers**: `--chonk-fast` approximates the routing. Off by default [D].
- **Eviction** ([moe_cache_core](https://github.com/V3sr/chonk.cpp/blob/7310c976acd085fb0dec8b1bb2491581accd4e85/csrc/chonk_moe_cache_core.hpp)) [S]: ClassLRU, taken from llama.cpp (section 1): the largest age divided by 2^class goes first. On our traces our rule [hit 1.0 to 4.0 points more often](../benchmarks/README.md#against-the-rule-of-llamacpp-and-chonkcpp).
- **Worth a test:** reading with `io_uring` into registered buffers on Linux. Its table has a faster run with it, but several other things changed in the same run, so it proves nothing yet. Also good: its page on how to compare runs, and raw "receipts" for most of its numbers.

## llama.blood

[llama.blood](https://github.com/Heman10x-NGU/llama.blood/tree/7accbc030a445b399b7f8cfc548fdd378aa971d1) (MIT, first commit 2026-12-25), read on 2027-01-02, not run. An engine written in the new language Blood with its own Metal and CUDA kernels. Speeds below are the project's own.

- **Another goal.** Up to 16 agents share one long prompt: one pass over the shared KV cache serves up to 8 of them. Over HTTP it reports up to 3.9 times the tokens of `llama-server` for 16 agents, and 0.7 to 0.95 times for one user. In the engine alone it is 0.65 to 1.3 times
  as fast with 16 agents on an H100.
- **No overlap with us.** We found no CPU backend and no streaming of experts from a disk. GGUF files with experts are refused; its one mixture-of-experts model runs from GPU memory.
- **An [independent test](https://github.com/CloudNsite/llama-blood-benchmark)** on one Mac agrees in direction: longer replies faster with a shared prompt, first words later, and llama.cpp faster for one user.
- **Worth a test: prompts on the disk by content.** The KV cache of a shared prompt is stored in blocks of 256 tokens, each named by a hash of the model and all tokens up to its end, so that equal beginnings share files and a restart reads nothing again
  ([kvstore.blood](https://github.com/Heman10x-NGU/llama.blood/blob/7accbc030a445b399b7f8cfc548fdd378aa971d1/server/kvstore.blood)). It reports 0.42 instead of 9.06 s to the first token. We save whole conversations and sections of documents, but our server has one KV cache, so two chats that take turns read their prompts again. **Done on the same day**, per chat instead of per block: [results](../benchmarks/README.md#chats-that-take-turns).
