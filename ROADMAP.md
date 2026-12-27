# Roadmap

No dates. Order is priority. Anything not listed as working in the [README](README.md#what-works) does not
work yet.

## Next

1. **Real phones.** Benchmarks with heat and sustained speed on at least two Android devices and one iPhone.
2. **Larger MoE models**: OLMoE and Qwen3 30B A3B with streaming.
3. **Faster loading** of streamed models: do not read expert data at all.
4. **Read ahead**: start reading a layer's experts while the previous layer computes, where storage has
   spare bandwidth. Measure bytes as well as speed.
5. **Choose between streaming and `mmap` when a model almost fits.** At 800 MiB `mmap` was up to 15 % faster on
   ARM, but the planner still streams.

## Later

- Speech to text with whisper.cpp on the shared ggml; text to speech and vision through llama.cpp's
  `libmtmd`. See the [survey](docs/research/speech-and-vision.md).
- Pipelines: speech in, text, speech out, inside one budget.
- Flutter plugin with bundled libraries, and a demo application with live metrics.
- Metal and Vulkan benchmarks, and llama.cpp's own expert cache on GPUs.
- Energy per token where the device reports it.
- NPUs, once one of their toolchains can be used without vendor-specific model files.

## Open research questions

- How much of the gap to the optimal cache can real lookahead (speculative tokens) close, counted in
  bytes per accepted token?
- Which share of memory should go to the KV cache and which to experts?
- Do frequency-based policies also win for models with 64 or more experts per layer?
