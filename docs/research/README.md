# Research

Surveys from December 2026, with links to the sources:

- [What the world knows about our problem](literature-by-region.md): more than 60 works by country, what we built from them and what we refuted.
- **[Projects we examined](reviewed-projects.md): every one in a table, with how far we looked and how Lithium compares.**
- [Inference engines](engines.md): llama.cpp internals, Magnitude, Edge0 and others.
- [Papers](papers.md): PowerInfer-2, EdgeMoE, BigMoMo, LLM in a Flash and later work; bounds and hypotheses.
- [An adaptive expert cache](adaptive-cache.md): our own study of six models, with 25 related papers, protocol and failures.
- [Ternary weights and models without matrix multiplication](ternary-and-matmul-free.md): BitNet, MatMul-free LM, what runs today.
- [Questions about documents](document-questions.md): why reading is the slow part, prepared states, and search in three languages.
- [Microcontrollers](microcontrollers.md): experts in flash, and a 23.7 M parameter model in 320 KiB on an emulated chip.
- [Energy](energy.md): where it goes, what others measured, how to measure it.
- [Speech and vision](speech-and-vision.md): engines, models, licence traps.

Numbers in the surveys are the authors' claims. What we measured is in [benchmarks](../benchmarks/README.md).

## Answers that shaped Lithium

**What limits generation speed?** Memory bandwidth: every token reads all active weights. Our test
machine reads 13.1 GB/s and generates 36.5 tokens/s with a 0.4 GB model. Prompt processing is limited
by compute instead.

**What limits a model larger than RAM?** Storage. A dense model reads everything for every token, so
paging it is hopeless. A MoE model reads a few experts; with a 90 % hit rate the rest is often bearable.

**Which cache policy?** One that estimates when an expert is needed again, from several half-lives and the layer order. See
[the study](adaptive-cache.md) and [ADR 7](../adr/0007-evict-by-expected-wait.md).

**Does predicting experts help?** It hides waiting time but reads no fewer bytes. When storage is busy
all the time, as in our tests, there is nothing to hide behind. Overlapping reads with work that is already certain is free and won 4 %. Guessing the next layer's misses from
use rates finds 44 to 66 % of them, and wrong guesses cost bandwidth. Not implemented.

**Can the router's own scores improve the cache?** No. The router scores every expert, also those it does not
choose, but the scores add nothing to recent use. We expect the rest of the gap to the optimum to need real
knowledge of the next tokens.

**Does guessing tokens help?** Yes, if the text repeats itself and the model is in RAM: up to 3 times. With streamed
experts rarely: up to 1.4 times with Granite, up to 18 % *slower* with OLMoE, because more tokens need more experts.

**Are ternary weights worth it?** Sometimes. At equal file size a ternary 2B model answered more questions than a 4-bit
0.8B model, but predicted new text worse. It generates as fast only where memory is slow, and reads prompts six to seven
times slower with today's kernels. [Details](../benchmarks/README.md#ternary-against-4-bits-at-equal-memory).

**Is an expert cache new?** No. llama.cpp has one from RAM to GPU, and Edge0 runs one model on phones.
[colibrì](engines.md#update-2027-01-02) does most of what we once called our own combination: a CPU-only cache from storage,
GGUF files computed as they are, and a limit for the whole process. On a Raspberry Pi 5 Lithium was [1.4 to 2.0 times as fast](../benchmarks/README.md#colibrì-on-a-raspberry-pi-5) with one model.

## Hypotheses tested so far

| | Hypothesis | Result |
|---|---|---|
| H4 | Frequency beats recency only when the cache holds at most 1.5 times the experts used per token | **Refuted.** LFU leads up to at least 2.4 times on all three texts, and LFRU beats LRU at every size. The same with OLMoE (64 experts per layer) up to 65 % capacity |
| H9 | With streamed experts, guessing two tokens helps only if fewer bytes are read per token, and four are worse than two | **First half confirmed** with two models on three machines: speed rose only where bytes per token fell. Second half refuted: with Granite, four were better than two in two tasks and about equal in the others |
| H6 | An explicit cache beats `mmap` under the same enforced memory limit | **Confirmed on Linux, x86-64 and ARM64,** for tight limits: 3.2 times faster at 45 % of the model size, 1.4 times at 83 %, equal or slightly slower above. [Details](../benchmarks/README.md#expert-streaming-against-the-page-cache) |
