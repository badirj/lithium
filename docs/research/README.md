# Research

Surveys from December 2026, with links to the sources:

- [Inference engines](engines.md): llama.cpp internals, Magnitude, Edge0 and others.
- [Papers](papers.md): PowerInfer-2, EdgeMoE, BigMoMo, LLM in a Flash and later work; bounds and hypotheses.
- [Speech and vision](speech-and-vision.md): engines, models, licence traps.

Numbers in the surveys are the authors' claims. What we measured is in [benchmarks](../benchmarks/README.md).

## Answers that shaped Lithium

**What limits generation speed?** Memory bandwidth: every token reads all active weights. Our test
machine reads 13.1 GB/s and generates 36.5 tokens/s with a 0.4 GB model. Prompt processing is limited
by compute instead.

**What limits a model larger than RAM?** Storage. A dense model reads everything for every token, so
paging it is hopeless. A MoE model reads a few experts; with a 90 % hit rate the rest is often bearable.

**Which cache policy?** One that does not forget frequency. See
[ADR 4](../adr/0004-lfru-eviction.md).

**Does predicting experts help?** It hides waiting time but reads no fewer bytes. When storage is busy
all the time, as in our tests, there is nothing to hide behind. Guessing the next layer's misses from
use rates finds 44 to 66 % of them, and wrong guesses cost bandwidth. Not implemented.

**Is an expert cache new?** No. llama.cpp has one from RAM to GPU, and Edge0 runs one model on phones.
What we did not find elsewhere is the combination of a CPU-only cache from storage, for general GGUF
files, with unchanged output, under an absolute budget shared with everything else, that can shrink
while running.

## Hypotheses tested so far

| | Hypothesis | Result |
|---|---|---|
| H4 | Frequency beats recency only when the cache holds at most 1.5 times the experts used per token | **Refuted.** LFU leads up to at least 2.4 times on all three texts, and LFRU beats LRU at every size |
| H6 | An explicit cache beats `mmap` under the same enforced memory limit | **Confirmed on Linux, x86-64 and ARM64,** for tight limits: 3.2 times faster at 45 % of the model size, 1.4 times at 83 %, equal or slightly slower above. [Details](../benchmarks/README.md#expert-streaming-against-the-page-cache) |
