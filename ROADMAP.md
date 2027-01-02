# Roadmap

No dates. Order is priority. Anything not listed as working in the [README](README.md#what-works) does not
work yet.

## Next

The first users we build for are makers of software for offices that may not send documents to a cloud and have ordinary computers without a GPU.

1. **Real phones.** Benchmarks with heat and sustained speed on at least two Android devices and one iPhone.
2. **Larger MoE models.** Download and stream models that come in several files, as most above 50 GB do. The largest measured so far is Qwen3.6 35B
   (12.6 GB) in 5 GB.
3. **Ask the storage.** How many readers and which block size are best differs between phones, and papers contradict each other.
   Measure at the first start. Also tell the user when a model file reads much slower than the disk can.
4. **Trust no byte**: a checksum per expert, and fuzzing of the whole path from file to first token.
5. **Documents**: text recognition for scanned pages, answers from several sections, and a check of answers on real contracts in several languages.
6. **Streaming or `mmap` when a model almost fits**: the planner now maps a model when at most 5 % are missing. That number comes from
   [one model on a Raspberry Pi 5](docs/benchmarks/README.md#when-the-model-almost-fits). Measure it with other models and disks.
7. **[colibrì](docs/benchmarks/README.md#colibrì-on-a-raspberry-pi-5)**: one model on one slow board is measured. Compare Qwen3.6 35B on a machine with a fast disk.
8. **Drafts**: measure [long copies](docs/benchmarks/README.md#copying-long-passages) on x86-64, and find out why OLMoE with streamed experts gains little.

9. **Ideas from [colibrì](docs/research/engines.md) not tried yet**: read from copies of the model on two drives, and draft what a grammar forces (JSON). The first adds disk speed, the second only helps fixed formats.

10. **Keep prompts by content**: our server has one KV cache, so chats that take turns read their prompts again. Store their states on the disk, named by a hash of the text, as [llama.blood](docs/research/engines.md#llamablood) does.

## Later

- Speech to text with whisper.cpp on the shared ggml; text to speech and vision through llama.cpp's
  `libmtmd`. See the [survey](docs/research/speech-and-vision.md).
- Pipelines: speech in, text, speech out, inside one budget.
- Flutter plugin with bundled libraries, and a demo application with live metrics.
- Metal and Vulkan benchmarks, and llama.cpp's own expert cache on GPUs.
- Test energy per token on a phone and on a Linux laptop. The reader exists, no device has confirmed it.
- A [microcontroller](docs/research/microcontrollers.md) with real flash: measure the speed on an ESP32-P4, and find or train a small model that is useful there.
- Rewind hybrid models with saved states, so that they can draft and reuse prefixes.
- A prompt kernel for ternary weights, in llama.cpp.
- NPUs, once one of their toolchains can be used without vendor-specific model files.

## Open research questions

- Can precision that depends only on the input, not on the state of the cache, save reads and stay reproducible?
- Is a ternary model better than a 4-bit model of the same size, per byte and per joule?
- Why do the experts of a prompt say much about those of the answer for some models and languages, and less for others? The
  cache measures it while running, we do not know the reason.
- Does reading the next layer's experts ahead pay on fast phone storage? On a busy disk it does not, whoever measured it.
- Do weights that were trained in 4 bits compress better than the 3 to 5 % that we found for Q4_K?
- Do use rates that are saved between runs help the first chat?
