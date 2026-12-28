# Roadmap

No dates. Order is priority. Anything not listed as working in the [README](README.md#what-works) does not
work yet.

## Next

1. **Real phones.** Benchmarks with heat and sustained speed on at least two Android devices and one iPhone.
2. **Larger MoE models**: Qwen3 30B A3B with streaming. OLMoE runs in 1.5 GB since the second round of experiments.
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
- Test energy per token on a phone and on a Linux laptop. The reader exists, no device has confirmed it.
- Rewind hybrid models with saved states, so that they can draft and reuse prefixes.
- A prompt kernel for ternary weights, in llama.cpp.
- NPUs, once one of their toolchains can be used without vendor-specific model files.

## Open research questions

- Can precision that depends only on the input, not on the state of the cache, save reads and stay reproducible?
- Is a ternary model better than a 4-bit model of the same size, per byte and per joule?
- Which share of memory should go to the KV cache and which to experts?
- Why do the experts of a prompt say much about those of the answer for some models and languages, and less for others? The
  cache measures it while running, we do not know the reason.
- How many reads at once are best on each kind of storage, and can that be learned while running? We use four.
- Do use rates that are saved between runs help the first chat?
