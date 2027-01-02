# Projects we examined

One line for every project: how far we looked, how Lithium compares and what we took from it. New ones are added here. As of 2027-01-02.

**How far** is the important column. *Run* means measured by us under equal conditions. *Simulated* means that one part was rebuilt and compared. *Read* means source or documents only, and **says nothing about who is faster**.

| Project | How far | Result | What we took from it |
|---|---|---|---|
| [llama.cpp](engines.md#1-llamacpp) | Run | Lithium 1.2 to 7.0 times as fast when a mixture-of-experts model [does not fit](../benchmarks/README.md#models-that-do-not-fit); about equal when it fits; slower if it [almost fits](../benchmarks/README.md#when-the-model-almost-fits), until we changed that | Our backend, unmodified |
| [colibrì](engines.md#update-2027-01-02) | Run, one model on a Raspberry Pi 5 | Lithium [1.4 to 2.0 times as fast](../benchmarks/README.md#colibrì-on-a-raspberry-pi-5) as its best setting that we found | Ideas in the [roadmap](../../ROADMAP.md), not built |
| [MNN](engines.md#4-other-engines) | Run, small dense model | **MNN 1.8 to 1.9 times as fast on ARM64**, 1.1 times on x86-64: [table](../benchmarks/README.md#a-small-dense-model) | Nothing yet |
| [ONNX Runtime GenAI](engines.md#4-other-engines) | Run, small dense model | **ONNX Runtime 1.4 to 1.5 times as fast on ARM64**, 1.2 times on x86-64; failed at 700 MiB | Nothing |
| [LiteRT-LM](engines.md#4-other-engines) | Run, small dense model | Lithium slightly faster without a limit, far faster at 700 MiB | Nothing |
| [Magnitude](engines.md#2-magnitude) | Run, small dense model | Lithium generated faster; **on x86-64 Magnitude had the first word much earlier**. Streams experts on graphics cards only | Nothing |
| [chonk.cpp](engines.md#chonkcpp) | Simulated | Our eviction rule [hit 1.0 to 4.0 points more often](../benchmarks/README.md#against-the-rule-of-llamacpp-and-chonkcpp) than the one it shares with llama.cpp. On graphics cards it does what we cannot | `io_uring` is worth a test |
| [Ember Engine](engines.md#update-2027-01-02) | Read | Another goal: one NVIDIA card | [Long copies](../benchmarks/README.md#copying-long-passages) in one step |
| [llama.blood](engines.md#llamablood) | Read | Another goal: many agents with one prompt, on graphics cards | [States of chats on the disk](../benchmarks/README.md#chats-that-take-turns) |
| [microsoft/BitNet](ternary-and-matmul-free.md#update-2027-01-02-bitnet-read-again) | Read; ternary weights [measured](../benchmarks/README.md#ternary-against-4-bits-at-equal-memory) with another model | No competitor: no memory planning | A warning about its 2B model |
| [Edge0](engines.md#3-edge0) | Read | Runs one model on phones, and may change the output | Nothing |
| [Strata](engines.md#update-2027-01-02), [Atomic Engine](engines.md#update-2027-01-01) | Read | Experts on graphics card, RAM and SSD | Nothing |
| [PowerInfer, candle, burn, Cactus, MLC-LLM, ExecuTorch](engines.md#4-other-engines) | Read | No comparison | Nothing |

What we measured, with conditions and raw data: [benchmarks](../benchmarks/README.md). What did not work: [engineering log](../engineering-log.md).
