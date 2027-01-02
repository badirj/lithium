# Ternary weights and models without matrix multiplication

Compiled 2026-12-28. Numbers are the authors' claims unless a line says that we measured them.
**[s]** marks a number that we took from a machine-made summary of the paper and did not see in the text ourselves.

## Short answer

- **Ternary weights are usable today.** Models with Apache-2.0 weights exist and run in Lithium without new
  kernels. What they do on our machines is in [benchmarks](../benchmarks/README.md#ternary-against-4-bits-at-equal-memory).
- **On a CPU the gain is fewer bytes, not fewer multiplications.** A ternary kernel still runs on the multiply-add units of
  the CPU. It helps where generation waits for memory, because about 2 bits per weight are read instead of 4 to 5. We saw
  that on a desktop with slow memory, and the opposite on two servers.
- **Models without matrix multiplication are research.** They need training from scratch, and their advantage was shown on
  neuromorphic hardware and FPGAs. We found no kernel for phones or CPUs to adopt.

## MatMul-free language models

Zhu et al., [arXiv 2406.02528](https://arxiv.org/abs/2406.02528) (v7, CC BY 4.0), code in
[ridgerchu/matmulfreellm](https://github.com/ridgerchu/matmulfreellm) (Apache-2.0).

**Idea.** Weights are −1, 0 or +1, so a matrix product becomes additions and subtractions. Attention multiplies two
activations and cannot be made ternary that way; it is replaced by a gated recurrent unit with element-wise
products. Everything is trained from scratch with straight-through gradients.

**Reported.** Average zero-shot accuracy against a Transformer of the same size and training data:

| Parameters | Training tokens | MatMul-free | Transformer |
|---:|---:|---:|---:|
| 370 M | 15 B | 40.3 | 41.1 |
| 1.3 B | 100 B | 46.2 | 48.0 |
| 2.7 B | 100 B | 49.9 | 50.7 |

On Intel's Loihi 2 the 370 M model ran at 59.4 tokens/s and 70.8 mJ per token.

**What to keep in mind**

- The released code computes the ternary product with an ordinary floating-point `linear` on ternary values. The
  model does not *need* multiplications; the software still does them.
- The FPGA throughput is a projection. About 35 % of the ternary weights are zero, which GPUs cannot use.
- 100 B training tokens are few. Whether the gap stays small for well-trained models is open.

**The journal article.** [Nature Computational Science, s43588-026-01089-4](https://www.nature.com/articles/s43588-026-01089-4),
"Scalable MatMul-free language modeling on neuromorphic hardware", published 16 December 2026 by the same ten
authors, is the reviewed successor of the preprint. **We could not read the full text** (the site refused our
requests), only its abstract and metadata from Crossref, OpenAlex and Zenodo. The abstract reports models up to
2.7 B parameters, 61 % less training memory, 11.5 times less inference memory at 14 B, and on a multi-chip
neuromorphic system 5 times the throughput and 28 times less energy than Transformers on edge GPUs. That compares two kinds of
hardware *and* two kinds of model at once. Two authors work for the maker of the chip.

**Verdict: watch.** No suitable open model of useful quality, no CPU advantage shown.

## BitNet

[microsoft/BitNet](https://github.com/microsoft/BitNet) (MIT, built on a fork of llama.cpp),
[bitnet.cpp paper](https://arxiv.org/abs/2502.11880), [2B4T report](https://arxiv.org/abs/2504.12285).

- Transformers with ternary weights and 8-bit activations, trained that way. The 2B model saw 4 T tokens and scores
  54.19 on average against 55.23 for Qwen2.5-1.5B, with 0.4 GB of non-embedding weights.
- Kernels: `I2_S` (2 bits per weight), `TL1` for ARM (2 bits) and `TL2` for x86 (1.67 bits), the last two with
  lookup tables. Only some variants compute exactly what was trained.
- On an i7-13700H, 7B: TL2 20.7, I2_S 20.6 and llama.cpp's own TQ1_0 18.0 tokens/s **[s]**. The lookup tables are thus worth 15 %
  over what we already ship, and nothing over plain 2-bit packing.

**Two claims that need care**

- *1.4 to 6.2 times faster and 55 to 82 % less energy* compares with **full precision** (the repository says so). Nobody runs
  16-bit weights on a phone. The fair opponent is a 4-bit model.
- *0.028 J per token against 0.347 J* in the 2B4T report is **estimated from the cost of each arithmetic operation, not
  measured**, and leaves out moving data. Moving data is the larger part on a CPU.

**Verdict: use the idea, not the fork.** llama.cpp b13735 already has ternary formats (`TQ1_0`, `TQ2_0`,
`Q2_0`, `PTQ1_0`) and the `bitnet` architecture.

## Ternary versions of current models

PrismML's Ternary Bonsai 2 family (Apache-2.0) are ternary versions of Qwen3.5 with a Hadamard transform of the activations,
which llama.cpp supports. We tested the 2B model:

| File | Bits per weight in the block | Kernels in b13735 |
|---|---:|---|
| `Q2_0` | 2.25 | AVX2, NEON |
| `PTQ1_0` | 1.75 | generic C only, on x86 and ARM |

The smaller file is therefore the slower one today. A SIMD kernel for `PTQ1_0` belongs in llama.cpp, not here
([ADR 1](../adr/0001-llama-cpp-behind-a-shim.md)).

Related: FairyFuse ([2604.20913](https://arxiv.org/abs/2604.20913)) reports ternary CPU kernels at 1.24 times the speed of
llama.cpp's Q4_K_M on a Xeon, without energy. MoTE ([2506.14435](https://arxiv.org/abs/2506.14435)) trains ternary experts.
Ternary mixture-of-experts models exist and could double how many experts fit in a cache; Lithium knows the block
layouts, but **streaming ternary experts is not tested**.

## What nobody seems to have measured

We searched for these and found nothing. That is not proof that they do not exist.

1. Quality of ternary against 4-bit models **at equal memory**, on phones, in languages other than English.
2. **Measured** energy per token of ternary against 4-bit weights on a phone, data movement included.
3. Streaming of ternary experts from flash.

## Update 2027-01-02: BitNet read again

Source and issues read on GitHub, nothing built or run.

- **`microsoft/BitNet` computes its own 2B model wrongly.** Its llama.cpp fork (`390c3077`, `src/models/bitnet.cpp:133`) uses SiLU where `bitnet-b1.58-2B-4T` was trained
  with squared ReLU. Others report a perplexity of 99.8 instead of 17.1 ([BitNet #588](https://github.com/microsoft/BitNet/issues/588), open since July 2026).
- **llama.cpp fixed it on 2026-12-29** ([#36177](https://github.com/ggml-org/llama.cpp/pull/36177), `b20d25c`). **Our pin, `fd36a77`, is 60 commits older and has the same fault**
  (`src/models/bitnet.cpp:116`). Do not offer this model before the pin moves.
- The official GGUF file uses the fork's `I2_S` type (number 36), which llama.cpp does not have. The model has to be converted from the safetensors files.
- The fork joined llama.cpp last in July 2026. Its newer work is parallel `I2_S` kernels, embedding models (x86 only) and speech recognition.
- Nothing there plans memory or streams weights from storage, so it does not compete with expert streaming.
