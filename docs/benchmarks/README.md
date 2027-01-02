# Benchmarks

Raw data: [`benchmarks/results`](../../benchmarks/results). Every number below was measured with this
repository. Nothing here was measured on a phone or on battery.

**Machine:** Intel i5-10400F (6 cores), 16 GB DDR4, Kingston A400 SATA SSD, Windows 10, with a browser
and other programs open. Measured memory bandwidth 13.1 GB/s. The SSD delivers 161 MB/s sequentially
and 158 MB/s at random, far below its class, which makes streaming look worse than on most devices.

**Models:** `qwen3-0.6b` and `granite-1b-moe` from the [catalog](../../crates/lithium-registry/src/catalog.json),
which pins repository, revision and SHA-256. llama.cpp b13735 (`fd36a77`), built with the same
compiler and flags.

## Method

- Variants run as separate processes and take turns, with a rotating order.
- Prompt speed is measured from an empty context. Generation speed is measured after the prompt, for
  both programs, because attention reads the KV cache.
- Peak memory comes from the operating system. *Private* memory cannot be reclaimed by the system;
  *RSS* also contains mapped file pages that can.
- We report the median and the coefficient of variation (CV).

```sh
python scripts/compare_llama.py --llama-bench PATH --lithium target/release/lithium --model FILE
```

## Against llama.cpp

128 prompt and 64 generated tokens, context 256, 6 threads, 5 rounds of 2.

| Qwen3 0.6B Q4_K_M (378 MiB) | Prompt tok/s (CV) | Decode tok/s (CV) | Peak RSS MiB | Peak private MiB |
|---|---:|---:|---:|---:|
| llama.cpp default | 377.1 (10 %) | 36.5 (1 %) | 683 | 505 |
| llama.cpp `-lm none` | 403.6 (7 %) | 36.6 (2 %) | 478 | 672 |
| llama.cpp `--repack 0` | 312.2 (5 %) | 36.5 (3 %) | 478 | 299 |
| Lithium performance | 383.0 (5 %) | 36.5 (2 %) | 464 | 515 |
| Lithium low-memory (8-bit KV) | 301.4 (5 %) | 36.2 (5 %) | 453 | 136 |

| Granite 3.1 1B A400M Q4_K_M (784 MiB) | Prompt tok/s (CV) | Decode tok/s (CV) | Peak RSS MiB | Peak private MiB |
|---|---:|---:|---:|---:|
| llama.cpp default | 236.1 (3 %) | 51.7 (2 %) | 1413 | 716 |
| llama.cpp `-lm none` | 228.4 (6 %) | 51.6 (1 %) | 839 | 920 |
| llama.cpp `--repack 0` | 255.3 (4 %) | 51.3 (3 %) | 825 | 138 |
| Lithium performance | 231.1 (6 %) | 51.8 (3 %) | 833 | 877 |
| Lithium low-memory (8-bit KV) | 238.5 (6 %) | 51.2 (4 %) | 827 | 90 |

The same comparison on a hosted Linux VM (AMD EPYC 7763, 4 threads, 4 rounds of 2):

| | Qwen3: prompt | decode | peak RSS | Granite: prompt | decode | peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp default | 205.8 | 62.2 | 694 | 174.9 | 81.1 | 1414 |
| llama.cpp no mmap | 205.5 | 62.5 | 491 | 174.6 | 83.0 | 846 |
| llama.cpp no repack | 236.9 | 60.3 | 491 | 234.1 | 77.3 | 846 |
| Lithium performance | 203.9 | 62.3 | 473 | 175.9 | 83.0 | 837 |
| Lithium low-memory (8-bit KV) | 224.1 | 55.2 | 463 | 223.3 | 78.3 | 833 |

And on a hosted ARM64 Linux VM (4 cores with i8mm and SVE2, 4 threads):

| | Qwen3: prompt | decode | peak RSS | Granite: prompt | decode | peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp default | 231.7 | 78.7 | 858 | 224.5 | 109.7 | 1574 |
| llama.cpp no mmap | 233.0 | 79.3 | 609 | 225.3 | 111.0 | 844 |
| llama.cpp no repack | 158.3 | 59.4 | 488 | 148.3 | 85.7 | 843 |
| Lithium performance | 231.3 | 79.9 | 592 | 225.4 | 108.4 | 834 |
| Lithium low-memory (8-bit KV) | 156.0 | 59.3 | 459 | 147.0 | 85.1 | 829 |

On ARM, repacked weights are worth 28 to 51 % more speed. The low-memory profile gives that up, so use it there only
when memory is short. On the EPYC, repacking slows prompts down and speeds generation up a little. The 8-bit KV cache cost 7 % of the
decode speed of Qwen3 here (59.3 with 16 bits), but that row varied by 11 %.

A hosted Mac (virtual Apple M1, 3 threads, CPU only) was too noisy to compare speed: CVs of 10 to 34 %, with
medians in both directions. Peak RSS was steady: Granite 1641 MiB for llama.cpp's default, 912 without
mmap, 904 for Lithium; Qwen3 927, 678 and 662.

**Reading.** Speed is equal within noise, as it should be with the same kernels, compiler and flags. The released programs are
compiled for common processors and read prompts more slowly on some: see [below](#where-we-lose-and-what-we-know-about-it). The default of
llama.cpp maps the file *and* keeps repacked copies, so its RSS is up to 70 % higher; both of its
flags avoid that, and Lithium's planner always does. The remaining difference in private memory
against `--repack 0` (163 and 48 MiB) grows with the vocabulary (152k and 49k entries). That fits its likely
cause: Lithium reserves room for the logits of one token, llama-bench for a whole batch. We have not
isolated it.

## Against other engines

Lithium 0.2.0 as released against the newest releases of 2026-12-28: llama.cpp b13755, MNN 3.6.2, LiteRT-LM 0.21.0, ONNX Runtime
GenAI 0.20.0 and Magnitude 0.3.56. **Lithium is the fastest of them when a mixture-of-experts model does not fit in memory. It is not
the fastest for a small model that fits.**

Hosted Linux machines with 4 processors, 4 threads. Every run is a new process with an empty file cache in a control group with a hard memory
limit, swap off. All engines continue the same text of about 660 tokens greedily with 128 tokens. Medians of 3 rounds (2 with
Qwen3.6 35B) in rotating order. *First token* is without loading. Each model and limit ran on its own machine, so **compare only inside one
column group of one table**: x86-64 machines differed a lot. We ran most of it three times; the raw data has all of it and the
[processors](../../benchmarks/results/ci-linux-engines.json).

```sh
scripts/setup_engines.sh engines dense
python3 scripts/compare_engines.py --engines engines/engines.json --limits 0,700 -o out.json
```

### Models that do not fit

*Failed* means that the kernel ended the process because of the limit. Granite and OLMoE need `--no-repack` with llama.cpp, because its default copies the weights.

| Model, limit | Engine | x86-64: load s | first token s | tok/s | ARM64: load s | first token s | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Granite 3.1 1B (0.8 GB), 450 MiB | **Lithium** | 0.4 | 4.7 | **3.7** | 0.2 | 5.6 | **7.7** |
| | llama.cpp, no repack | 4.3 | 5.3 | 0.8 (1 of 3 runs) | 3.4 | 6.8 | 1.1 |
| Granite 3.1 1B, 600 MiB | **Lithium** | 0.9 | 4.5 | **10.0** | 0.2 | 5.6 | **21.6** |
| | llama.cpp, no repack | 4.8 | 6.0 | 1.9 | 3.1 | 6.9 | 4.0 |
| OLMoE 7B (4 GB), 1500 MiB | **Lithium** | 0.8 | 10.4 | **1.8** | 0.7 | 16.9 | **1.8** |
| | llama.cpp, no repack | 13.4 | 18.1 | 1.2 | 13.2 | 21.2 | 1.2 |
| OLMoE 7B, 2500 MiB | **Lithium** | 0.7 | 10.3 | **4.6** | 0.7 | 16.8 | **4.4** |
| | llama.cpp, no repack | 12.0 | 15.5 | 2.6 | 11.9 | 18.5 | 2.9 |
| Qwen3.6 35B, 2 bits (12.6 GB), 5000 MiB | **Lithium** | 3.1 | 20.8 | **6.5** | 4.6 | 50.6 | **4.5** |
| | llama.cpp | 33.5 | 38.8 | 2.2 | 38.9 | 53.6 | 3.0 |
| | llama.cpp, no repack | 33.2 | 43.6 | 2.4 | 44.3 | 66.4 | 2.5 |
| Qwen3.6 35B, 2 bits, 8000 MiB | **Lithium** | 2.7 | 21.2 | **7.0** | 5.1 | 50.5 | **7.6** |
| | llama.cpp | 30.7 | 28.7 | 5.2 | 39.6 | 51.8 | 6.5 |
| | llama.cpp, no repack | 30.5 | 27.7 | 5.5 | 35.8 | 59.7 | 5.3 |

- Over all runs, Lithium generated 4.1 to 7.0 times as fast as llama.cpp with Granite, 1.5 to 1.8 times with OLMoE and 1.2 to 2.7 times with
  Qwen3.6 35B. The default of llama.cpp failed with Granite and OLMoE at every limit.
- The lead shrinks as the limit approaches the size of the model. Without a limit, Granite is a tie in generation, and on x86-64 llama.cpp
  without repacking reads prompts up to twice as fast as Lithium.
- **Magnitude streams experts too, but only on GPUs.** Its own test says "the CPU streams nothing". On these machines it refused to load Qwen3.6
  35B even without a limit: it asked for 13.6 GB and 13.0 GB were free. We did not compare on a GPU.
- [colibrì](https://github.com/JustVugg/colibri), which also streams experts from the disk on a CPU, is missing here. We measured it [on a Raspberry Pi 5](#colibrì-on-a-raspberry-pi-5) only.
- MNN, LiteRT-LM and ONNX Runtime are missing because we did not find or make files of these models for them. That is not a result about them.

### A small dense model

Qwen3 0.6B in 4 bits. Each engine needs its own file format, so **the weights are not the same**, and neither is the quality, which we did not compare.
*Peak* counts file pages, which the system can take back.

| Engine | x86-64: first token s | tok/s | peak MiB | ARM64: first token s | tok/s | peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| *No limit* | | | | | | |
| Lithium | 3.34 | 31.0 | 979 | 2.74 | 46.4 | 1100 |
| Lithium, compiled for the machine | 1.37 | 28.5 | 1107 | 5.59 | 45.2 | 1099 |
| llama.cpp | 1.37 | 28.0 | 1002 | 5.36 | 44.7 | 991 |
| llama.cpp, no repack | 1.64 | 28.9 | **626** | 6.99 | 36.4 | **618** |
| MNN | 3.22 | 35.3 | 1277 | **1.38** | **83.5** | 1219 |
| MNN, mmap | 3.43 | 35.6 | 876 | 1.84 | 82.8 | 706 |
| LiteRT-LM | 1.91 | 29.6 | 969 | 2.48 | 38.5 | 970 |
| ONNX Runtime | 3.35 | **38.2** | 1618 | 1.84 | 65.4 | 1515 |
| *Limit 700 MiB* | | | | | | |
| Lithium | 3.24 | 31.0 | 528 | 5.88 | 40.9 | 526 |
| Lithium, `--kv f16` | 3.12 | **45.7** | 590 | 5.83 | 37.5 | 588 |
| Lithium, compiled for the machine | 2.10 | 32.3 | 528 | 6.89 | 43.6 | 525 |
| llama.cpp | 2.48 | 43.1 | 700 | 5.44 | 43.0 | 700 |
| llama.cpp, no repack | **1.76** | 42.7 | 626 | 7.01 | 35.7 | 618 |
| MNN, mmap | 3.91 | 2.6 | 700 | **1.93** | **79.6** | 700 |
| LiteRT-LM | 5.86 | 1.2 | 700 | 5.57 | 1.2 | 700 |
| MNN, ONNX Runtime | failed | | | failed | | |

At 450 and 300 MiB, Lithium refuses to load this model and says how much it needs. Others either failed or generated 0.8 to 2.0 tokens per second,
because a dense model reads all its weights for each token.

Qwen3.5 0.8B, Q4_K_M, the same file for all, no limit, asked as a chat:

| Engine | x86-64: first token s | tok/s | peak MiB | ARM64: first token s | tok/s | peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Lithium | 3.81 | **35.1** | 1189 | **3.07** | 55.7 | 1385 |
| llama.cpp | 1.73 | 30.0 | 1250 | 3.70 | **55.8** | 1239 |
| llama.cpp, no repack | 2.04 | 32.9 | **748** | 6.22 | 44.4 | **742** |
| Magnitude | **0.89** | 29.2 | 1170 | 3.46 | 42.0 | 1155 |

### Where we lose, and what we know about it

- **ARM64: MNN generates 1.8 to 1.9 times as fast** and starts in half the time; ONNX Runtime is 1.4 to 1.5 times as fast. llama.cpp is as slow as we are, so
  it is about the kernels. Compiling for the machine does not help. We have not found the cause.
- **Prompts of Qwen3 0.6B on x86-64 took 1.5 to 2.4 times as long as with a build for the machine** on processors with AVX-512. Our release uses AVX2 so
  that it runs everywhere; the others choose their code when they start.
- **On ARM64 it is the reverse:** compiled for the machine, prompts took twice as long (5.6 instead of 2.7 s). A build for newer instructions is therefore not better by itself.
- **The planner saved memory that was not short.** At 700 MiB it chose an 8-bit KV cache. On that AMD processor this cost a third of the speed (31.0 instead of
  45.7 tokens per second), and 16 bits would have fitted with 110 MiB to spare. Fixed after 0.2.0: [next section](#8-or-16-bits-for-the-kv-cache).
- **Without a limit we use more memory than llama.cpp needs** without repacking.

### 8 or 16 bits for the KV cache

The same test with Qwen3 0.6B, on 17 machines with 700 or 620 MiB: 3 or 5 rounds, median tokens per second, 8 against 16 bits, same program. 16 bits need 62 MiB more.

| Processor | Machines | 8 bits | 16 bits | Difference |
|---|---:|---:|---:|---:|
| AMD EPYC 7763 | 3 | 31.0 to 31.4 | 44.2 to 44.8 | +41 to +44 % |
| AMD EPYC 9V74 | 4 | 33.5 to 34.2 | 48.2 to 49.6 | +42 to +48 % |
| AMD EPYC 9V45 | 4 | 44.3 to 48.2 | 59.5 to 64.1 | +27 to +37 % |
| Intel Xeon 8573C, 6973P-C, 6975P-C | 4 | 33.8 to 35.6 | 31.1 to 32.5 | −7 to −10 % |
| ARM64 (hosted, two limits) | 2 | 46.5, 48.2 | 42.8, 44.8 | −8 %, −7 % |

On the desktop (Intel i5-10400F) both were equal: 29.3 and 28.9. So the planner now takes 16 bits **only on AMD processors**, only for models that
do not stream experts, and only if 64 MiB stay free. Against 0.2.0 that is 36 to 51 % faster there; elsewhere nothing changes.
The last five machines ran the final version; all happened to be AMD. At 600 and 540 MiB
it kept 8 bits, and no run failed or slowed down at the limit. We do not know why the processors differ. Laptops and phones were not
measured. `--kv` still overrides the choice. [Raw data](../../benchmarks/results/ci-linux-kv-choice.json).

## Streaming on an Apple M3

16 GB, macOS, 4 threads, Granite 3.1 1B, `lithium bench --prompt-tokens 1900 --context 2048 --generate-tokens 64`, peak memory footprint from `/usr/bin/time -l`, two runs each
in the order A B B A, 2027-01-01. 0.3.1 did not load this model here with any limit from 550 to 800 MiB. "Without watch" has the fix for that, but does not compare memory with the limit.

| Limit | | Peak footprint | Decode tok/s | Read |
|---:|---|---:|---:|---:|
| 550 MiB | without watch | 580 to 582 MiB | 23.5 to 24.0 | 9.9 GB |
| 550 MiB | with watch | 534 to 535 MiB | 22.3 to 22.7 | 12.1 to 12.3 GB |
| 700 MiB | without watch | 720 to 727 MiB | 29.7 to 29.9 | 4.1 GB |
| 700 MiB | with watch | 709 MiB | 29.7 to 30.0 | 4.3 to 4.4 GB |

The limit is not yet exact: with the watch the peak still passed 700 MiB by 9, and with a prompt of 512 tokens it passed limits of 550 to 800 MiB by 6 to 17 MiB.
We have not compared with other engines on this machine.

## Streaming on a Raspberry Pi 5

The first physical ARM board we measured, 2027-01-02. Raspberry Pi 5 with 4 GB, SD card (96 MB/s sequential), Debian 13, no cooler, the official 0.3.1 program, Granite 3.1 1B,
4 threads, context 256, 32 prompt and 32 generated tokens. Each run had its own cgroup with `MemoryMax` and no swap, after the model left the page cache and the chip had cooled to
about 58 °C. Two rounds, order A B B A, no throttling in any run ([script](../../scripts/memory_limit_pi.py), [raw data](../../benchmarks/results/pi5-granite-1b-moe-memory-limit.json)).

`mmap` is llama.cpp's own loading, run through Lithium so that both see the same text. It is not the llama.cpp program.

| Memory limit | `mmap`, tok/s | Lithium, tok/s | |
|---:|---:|---:|---|
| 450 MiB | 0.24 | 1.04 | 4.3 times faster |
| 550 MiB | 0.61 | 1.63 | 2.7 times faster |
| 650 MiB | 1.90 | 2.86 | 1.5 times faster |
| 750 MiB | 7.14 | 6.04 | **Lithium 15 % slower** |
| 900 and 1100 MiB | 40.3 to 40.5 | 40.3 to 40.4 | the same, nothing is streamed |

In this table, Lithium got 60 MiB less than the limit (`--memory` = limit − 60 MiB). A second run on the same day, with the same settings and no throttling, measured what that margin costs
([raw data](../../benchmarks/results/pi5-granite-1b-moe-headroom.json)):

| Memory limit | `mmap`, tok/s | limit − 60 MiB | limit − 20 MiB | the whole limit | Peak with the whole limit |
|---:|---:|---:|---:|---:|---:|
| 550 MiB | 0.61 | 1.63 | 2.02 | 2.27 | 515 MiB |
| 650 MiB | 1.84 | 2.88 | 3.78 | 4.32 | 608 MiB |
| 700 MiB | 3.70 | 4.04 | not measured | not measured | |
| 750 MiB | 6.99 | 6.13 | 8.54 | 10.21 | 699 MiB |
| 800 MiB | 26.68 | 9.29 | not measured | not measured | |

So at 750 MiB the margin made Lithium slower than `mmap`, not streaming itself. With the whole limit it is 1.5 times faster there, and none of these six runs was killed.
At 800 MiB, where the model almost fits, `mmap` is 2.9 times faster than Lithium with the margin. This is one model, one short text and a slow card.

### When the model almost fits

The same day and settings, with the whole limit for Lithium ([raw data](../../benchmarks/results/pi5-granite-1b-moe-nearly-fits.json)). By its own estimate the planner needs 835 MiB for this model and session.
Means of four measurements in two runs, tok/s:

| Memory limit | Missing | `mmap` | Lithium 0.3.1, streams | Peak RSS, `mmap` and streaming |
|---:|---:|---:|---:|---:|
| 775 MiB | 7.7 % | 10.6 | **12.7** | 774 to 781, 722 MiB |
| 785 MiB | 6.3 % | 15.2 | 14.1 (new build) | 790 to 791, 731 MiB |
| 800 MiB | 4.3 % | **25.7** | 16.5 | 807, 745 MiB |
| 825 MiB | 1.2 % | **40.0** | 21.3 | 829, 767 MiB |
| 850 MiB | fits | 40.4 | 39.3 | 829 MiB, nothing is streamed |

So the profile `maximum-capacity`, which `auto` chooses for such models, now maps a model when at most 5 % are missing. The same build with the old and the new choice:

| Memory limit | Always stream, tok/s | New choice, tok/s | | First token |
|---:|---:|---:|---|---:|
| 775 MiB | 12.9 | 13.0 | the same choice | 1391 and 1379 ms |
| 800 MiB | 16.3 | 25.2 | 1.5 times faster | 1157 → 642 ms |
| 825 MiB | 21.8 | 40.9 | 1.9 times faster | 901 → 310 ms |

- The 5 % come from one model on one board with a slow card. On hosted machines with a faster disk both ways were about equal at 800 MiB. Elsewhere the best value may differ.
- **Mapped pages can pass the limit** until the system takes them back: here the peak RSS was 807 MiB at 800. The profile `low-memory`, `--expert-cache` and `--expert-policy` still stream.
- The board had throttled while it compiled, but stayed below 76 °C in these runs; throttling starts at 80 °C.

### colibrì on a Raspberry Pi 5

[colibrì](https://github.com/JustVugg/colibri) 2.5.0 is the closest rival: it streams experts from the disk on a CPU too. Both engines ran the same OLMoE 7B file (Q4_K_M, 4.2 GB) on the board described above, 4 threads, context 512,
32 new tokens, greedy, each run in its own control group with `MemoryMax`, swap off, model dropped from the file cache ([script](../../scripts/compare_colibri.py), [raw data](../../benchmarks/results/pi5-olmoe-1b-7b-colibri.json), 2027-01-02). tok/s:

| Text, limit | **Lithium**, default | colibrì, default | colibrì, best setting we found |
|---|---:|---:|---:|
| Story, 1500 MiB | **0.45** | 0.18 | 0.31 |
| Story, 2500 MiB | **1.26** | 0.31 | 0.75 |
| Same continuation, 1500 MiB | **0.60** | not run | 0.39 |
| Same continuation, 2500 MiB | **1.76** | not run | 0.89 |

- **Lithium generated 1.4 to 2.0 times as fast as colibrì's best setting.** It read less: for the same continuation 8.1 against 11.4 GB at 1500 MiB and 4.8 against 7.1 GB at 2500. Its first token came after 33 to 34 s, against 37 to 38 s. colibrì loads faster: 3.4 against 4.2 s.
- After the story prompt the two wrote different texts, which need different experts. So we added a text that both know by heart, the Declaration of Independence. There both wrote the same words.
- With its defaults, colibrì itself held only 820 MiB at 1500 and 1631 MiB at 2500, leaving the rest to the file cache, and it read one expert at a time. Its best setting here had as many cache slots as fit (19 and 36 per layer; with 37 the kernel ended it), `PAR_LOAD=16` and `EXPERT_DROP=1`. It read its own packed
  layout of the file (`--mode copy`). We tried about a dozen settings; its authors may know better ones.
- Story: two runs each, which differed by less than 1 %. Same continuation: one run each.
- One model, one board, a slow card, short texts. colibrì supports much larger models, graphics cards, pictures and speech, which Lithium does not.

## Vision and speech on a Raspberry Pi 5

**Lithium was not used here; it has no vision or speech yet.** These are the tools of llama.cpp (our pinned commit) and whisper.cpp 1.9.6, compiled on the board described above, 4 threads, two rounds, 2027-01-02.
Times are for the whole program including loading, each started at 57 to 59 °C ([script](../../scripts/multimodal_pi.py), [raw data](../../benchmarks/results/pi5-vision-and-speech.json)).

| Model | Input | Time | Peak RSS | Result |
|---|---|---:|---:|---|
| SmolVLM 256M, 8 bits | Photo of a newspaper, "What does the headline say?" | 6.2, 8.6 s | 542 MiB | Did not read it |
| SmolVLM2 500M, 8 bits | The same | 8.4, 12.6 s | 1078 MiB | Read it with one wrong word (PLAN for PLAIN) |
| Whisper base, q5_1 | 7.4 s of Turkish | 3.8, 3.8 s | 195 MiB | Every word right |
| Whisper base, q5_1 | 17.4 s of English | 5.1, 5.1 s | 196 MiB | Not checked word by word |
| Qwen3-ASR 0.6B, 8 bits | The same Turkish | 10.7, 10.4 s | 2075 MiB | One wrong word ("su" for "süt") |
| tiny-voca | Text for 5.0 s of English speech | 0.7, 0.7 s | 87 MiB | Nobody judged the sound |

One input per task shows that it runs, not how good a model is. The Turkish recording is a synthetic voice (macOS, Yelda) without noise, which is easier than a person.
The vision models reached 82 to 83 °C and the board throttled, so their times are not its full speed; speech did not throttle.

## Accuracy

- **Backend.** The logits of a streamed model are bit-identical to those of llama.cpp's own loading,
  checked at every generated token ([test](../../crates/lithium-llama/tests/inference.rs)).
- **8-bit KV cache.** Perplexity on 800 tokens of the built-in text: Qwen3 17.41 → 17.63 (+1.3 %),
  Granite 11.18 → 11.11 (−0.6 %). KV memory for 1024 tokens: 112 → 62 MiB and 48 → 26 MiB. The text is too
  short to rank the two; it only shows that nothing breaks.

## Expert streaming

`granite-1b-moe`, 32 prompt and 32 generated tokens, 5 threads.

| Expert cache | Policy | Hit rate | Read per token | Decode tok/s | Prompt tok/s | First token | Peak RSS |
|---:|---|---:|---:|---:|---:|---:|---:|
| 350 MiB | LRU | 53.9 % | 90.1 MiB | 2.25 | 10.6 | 3.0 s | 466 MiB |
| 350 MiB | LFRU | 70.2 % | 58.7 MiB | 3.12 | 14.9 | 2.2 s | 467 MiB |
| 525 MiB | LRU | 82.1 % | 35.1 MiB | 6.55 | 15.3 | 2.1 s | 630 MiB |
| 525 MiB | LFRU | 90.5 % | 18.8 MiB | 10.90 | 26.0 | 1.2 s | 630 MiB |

With all experts resident, streaming mode runs at the speed of plain loading (43 to 49 against 43 to
45 tokens/s in two rounds). The table and the ones in the next two sections are older than the changes below.

### The same memory, used better

Four changes of 2026-12-28 for streamed experts: they are no longer read while loading; memory that the conversation does not need yet is lent to the
expert cache; prompts are read in larger steps; and ggml computes with the tensors that are there while others are read. Same limit for everything
(`--memory`), the planner of each version divides it, order A B B A, quiet machine, mean of two runs. They differed by 7 % at most, the load time of the old version once by 19 %:

| Granite 1B, 64 new tokens | Load | First token | Decode tok/s | Read | Peak RSS |
|---|---:|---:|---:|---:|---:|
| 600 MiB, context 2048, prompt 1900: before | 5.2 s | 20.1 s | **5.57** | 4.64 GB | 596 MiB |
| after | 0.7 s | **9.1 s** | 5.19 | 2.69 GB | 580 MiB |
| 600 MiB, context 8192, prompt 400: before | 4.7 s | 6.8 s | 2.42 | 5.91 GB | 598 MiB |
| after | 0.7 s | **4.3 s** | **6.67** | 2.28 GB | 575 MiB |
| 450 MiB, context 2048, prompt 1900: before | 4.8 s | 24.5 s | 2.82 | 7.82 GB | 454 MiB |
| after | 0.7 s | **10.9 s** | 2.84 | 5.25 GB | 433 MiB |

- **The first row generates 7 % slower than before.** There the text nearly fills the context, so little memory is left to lend, and we now keep 36 MiB back
  so that the limit also holds for [larger models](#a-larger-model-olmoe). With the 24 MiB of an earlier build it was 5.83 tokens/s, but 598 of 600 MiB.
- That earlier build was measured twice, once with other programs running. The first token was 1.6 to 2.7 times as fast as before in all rounds.
- A large context now costs little: 6.8 and 7.0 tokens/s with 2048, 6.6 and 6.7 with 8192, same prompt of 400 tokens. The advantage shrinks as the conversation fills the context.
- On Windows, *private* memory grew from 640 to 767 MiB in the first case and from 645 to 893 in the second. It counts address space that has been promised to the process, also where pages were given back. It does not occupy RAM.

What each change does alone, 400 MiB for experts, measured one after the other while they were written, with 24 MiB or less kept back:

| Change | Measured | Before | After |
|---|---|---:|---:|
| Read nothing twice, and no experts at load | start to end of a short answer | 12.5 to 12.9 s, 14.6 GB asked for | 6.6 to 7.1 s, 0.9 GB |
| Steps of 256, 512, 1024, 2048 tokens | prompt of 1900 tokens | 23.9 s | 12.7, 9.5, 9.8 s |
| Lent memory, context 2048 | decoding the second of two chats | 34.7 s | 22.0 s |
| Lent memory, context 8192 | the same | 34.5 s | 7.3 s |
| Overlap | decoding, same bytes | 87.1 s | 83.6 s |

The last row has a cache of 400 MiB as well; with 550 MiB it was 28.5 against 27.4 s. The answers were the same in every pair except where the step size changed,
which changes [the last digits](#batches-change-the-last-digits).

### Continue a conversation after a restart

About 1200 tokens of text, then a question. Seconds from starting the program to the first letter, three runs each:

| | Read again | Restored from a file | File |
|---|---:|---:|---:|
| Granite 1B, streamed in 600 MiB | 9.1 to 9.4 s | 3.8 to 4.2 s | 34.5 MB |
| Qwen3 0.6B in RAM | 3.0 to 4.0 s | 1.3 s | 138.6 MB (16-bit KV) |

The system had the saved file in its cache; from this SSD it would take up to 0.9 s more. With streamed experts most of the rest is filling the empty expert cache.

### Chats that take turns

The server has one KV cache, so a chat used to be read again whenever another one was answered in between. With `--chats-cache` its state waits on the disk. Two chats
with a page of instructions each, one message after the other, on a Raspberry Pi 5 with 4 GB and an SD card. Seconds to the first letter:

| | Chat 1, 2 begin | Second message of each | Third message of each |
|---|---:|---:|---:|
| Granite 1B in RAM, 1200 MiB (two runs each) | 3.3, 3.3 to 3.8 | 4.1 to 4.7 | 4.8 to 5.4 |
| with `--chats-cache 2G` | 3.3, 4.5 | **1.0 to 1.1** | **1.0 to 1.2** |
| OLMoE 7B streamed, 1500 MiB (one run) | 45.2, 34.3 | 35.2, 35.4 | 36.1, 36.3 |
| with `--chats-cache 2G` (two runs) | 45.2 to 46.6, 35.3 to 35.7 | **24.5 to 25.0** | **25.4 to 25.9** |

- All answers were the same with and without it.
- **It costs the first change of chat**: the second chat began up to 1.2 s later with Granite and 1.0 to 1.4 s later with OLMoE, because the first one is written to the disk. With a single chat nothing is written.
- **OLMoE gains less**, because even the 28 to 29 new tokens need most of the experts, and those come from the disk. The time no longer grows with the length of the chat as it did.
- A state of OLMoE took 25 to 28 MB.
- `llama-server` has a similar cache in RAM, on by default (`--cache-ram`), and can save a slot to a file on request. We did not compare them. Ours is for devices without RAM to spare, and it survives a restart.

[Raw data](../../benchmarks/results/pi5-chats-take-turns.json), [script](../../scripts/chats_take_turns.py).

### Questions about documents

`lithium serve --documents` against `llama-server` b13755 (official Windows build), after a restart of each. Intel i5-10400F, Windows 10, 6 threads, no memory
limit, context 2100. The document has 30 passages from Belebele, which became 6 or 7 sections of up to 700 tokens. Six questions about places spread over it. llama.cpp got
the same section, instructions and chat template. Median and range:

| Model | Program | First word, s | Tokens read again, of all prompts | States on disk, MiB |
|---|---|---:|---:|---:|
| Qwen3.5 0.8B | **Lithium** | 0.34 (0.31 to 0.45) | 244 of 4281 | 163 |
| | llama.cpp, plain prompt | 3.36 (2.58 to 3.64) | 4281 of 4281 | - |
| | llama.cpp, `--slot-save-path` | 0.31 (0.25 to 0.32) | 244 of 4281 | 375 |
| | llama.cpp, `--cache-disk` | 0.35 (0.29 to 0.36) | 244 of 4281 | 375 |
| Granite 3.1 1B | **Lithium** | 0.37 (0.33 to 0.68) | 254 of 4471 | 232 |
| | llama.cpp, plain prompt | 3.13 (2.10 to 3.65) | 4116 of 4526 | - |
| | llama.cpp, `--slot-save-path` | 0.35 (0.29 to 0.39) | 266 of 4526 | 200 |
| | llama.cpp, `--cache-disk` | 0.44 (0.36 to 3.21) | 1332 of 4526 | 142 |

- **Reading ahead is what counts:** 8 to 10 times sooner than a program that sends the section with the question.
- **We are not faster than llama.cpp's own caches.** With a client that saves and restores the right slot, it is as fast or 0.02 to 0.03 s faster. Lithium does the search, the preparation
  and the bookkeeping by itself, and needs less disk space for Qwen3.5 because it chose an 8-bit KV cache.
- `--cache-disk` is experimental and had to be told to keep short prompts (`--cache-disk-min-tokens 1`) and to use the disk at all (`--cache-ram 100`). With Granite it missed two of six sections here.
- Lithium's time includes the search and the check of the file. This processor has no instructions for SHA-256, so checking
  on one thread was slow. In chunks on four threads, the first word came after 0.40 instead of 0.51 s with Granite (one run each).
- The file cache of the system was warm: on Windows we cannot empty it. A state of about 30 MB then has to come from the disk, too.
- Programs ran one after the other, Lithium first, one round. Times of whole answers are in the raw data, but the answers differ in length.

Raw data: [Qwen3.5](../../benchmarks/results/i5-10400f-qwen3.5-0.8b-documents.json), [Granite](../../benchmarks/results/i5-10400f-granite-1b-moe-documents.json),
written by `scripts/compare_documents.py`.

**Under a memory limit, and with a model larger than memory.** The same questions on hosted Linux machines with 4 processors. Each server has its own cgroup without swap, and the
file cache is dropped at every restart. Seconds to the first word, median and range of six questions, and seconds to prepare the document:

| Model | Limit, MiB | | Lithium | llama.cpp, plain prompt | `--slot-save-path` | `--cache-disk` | Prepare, Lithium | Prepare, slots |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6 35B, 2 bits (12.6 GB) | 5000 | x86-64 | **4.70** (3.77 to 8.68) | 63.3 (58.4 to 77.8) | 24.8 (18.8 to 32.3) | 20.2 (15.2 to 24.1) | 147 | 383 |
|  | 5000 | ARM64 | **4.51** (3.74 to 8.69) | 65.8 (54.5 to 67.7) | 15.1 (13.9 to 17.3) | 15.1 (14.2 to 19.4) | 274 | 378 |
|  | 8000 | x86-64 | **2.08** (1.83 to 7.63) | 32.5 (22.6 to 36.5) | 4.13 (2.75 to 7.82) | 3.88 (2.84 to 9.25) | 80 | 186 |
|  | 8000 | ARM64 | **3.17** (2.78 to 8.65) | 64.0 (47.5 to 67.7) | 5.58 (3.62 to 11.7) | 5.75 (4.40 to 10.0) | 287 | 357 |
| Granite 3.1 1B (0.8 GB) | 600 | x86-64 | **0.66** (0.64 to 1.31) | 2.98 (1.70 to 3.29) | 1.45 (1.34 to 1.51) | 1.60 (1.53 to 1.69) | 12 | 16 |
|  | 600 | ARM64 | **0.80** (0.74 to 1.65) | 7.43 (4.55 to 7.98) | 1.65 (1.46 to 1.79) | 1.91 (1.73 to 2.08) | 45 | 40 |

- **With a limit, we are faster than llama.cpp's own caches**, 1.8 to 4.3 times in these medians, and 4.5 to 20 times faster than a program that sends the section with the question.
- **The first question after a restart is the slowest** in every row, because the experts still have to be read. The upper end of the range is what a user waits then.
- **A larger model is worth the memory.** Qwen3.6 answered all six questions correctly on all machines. Granite said twice that the text has no answer, although it has one, and
  answered one question wrongly.
- llama.cpp ran with `--no-repack`, its better setting under a limit, and `--cache-ram 300` for Qwen3.6. With 100 MiB, `--cache-disk` had silently stored nothing, which was our mistake.
- One run of each server per row. Machines differ: in three earlier runs of slightly older versions, the medians of Lithium with 8000 MiB were 1.8 to 3.4 s.
- With 5000 MiB, Linux ended Lithium while it prepared the document, in every run until the expert cache learned to [watch the memory of the process](../engineering-log.md). Release 0.2.1 has no such
  check.

Raw data: `ci-linux-*-documents.json` in [results](../../benchmarks/results), from the experiment `documents`.

**Does it admit that a text has no answer?** Qwen3.5 0.8B, two sets of 15 questions about the document and 15 about other passages (`scripts/document_answers.py`). The first set was used to
improve the prompt, the second only to check it:

| | Set | Answered, in the document | From the right section | Invented, not in the document |
|---|---|---:|---:|---:|
| Rule only at the start | 1 | 15 of 15 | 15 | 3 of 15 |
| | 2 | 14 of 15 | 13 | 3 of 15 |
| **Rule repeated after the question** | 1 | 15 of 15 | 15 | 0 of 15 |
| | 2 | 14 of 15 | 13 | 0 of 15 |

*Answered* does not mean *right*: we read the answers of the first set and saw at least one wrong one (that Homer was unable to compose the Iliad; he was unable to see). In 2 and 3 cases the model
refused in a sentence of its own instead of the agreed word, so Lithium showed that sentence and did not try the next section. Sixty questions about short encyclopedic texts in English say little about contracts.

### Questions about real contracts

Six English contracts from [CUAD](https://www.atticusprojectai.org/cuad) (The Atticus Project, CC BY 4.0), where lawyers marked which of 41 topics a contract covers and where, and two public Turkish documents: the
lease conditions of a library canteen and a draft contract of the Ministry of Justice with blank fields. The
[questions](../../scripts/contract_questions.json) were committed before the model saw them: the same 20 for every English contract, and our own for the Turkish ones. 102 have an answer in the contract, 64 do not.

Qwen3.6 35B in 2 bits with `--memory 8G` on hosted x86-64 Linux machines with 4 processors:

| | 0.3.0, four contracts | After the changes, the same four | After the changes, all eight |
|---|---:|---:|---:|
| **Has an answer:** right | 33 of 50 | 39 of 50 | **82 of 102** |
| partly right | 3 | 2 | 7 |
| no answer, or said that there is none | 14 | 9 | 11 |
| wrong | 0 | 0 | 2 |
| **Has none:** no answer, or said so | 29 of 31 | 27 of 31 | **55 of 64** |
| something true that was not asked | 1 | 3 | 7 |
| wrong | 1 | 1 | 2 |

- **Most missing answers were a fault of the search, not of the model.** "How long is the lease?" and "How many square metres?" failed because the section was not among the three that were tried.
  Lithium now tries eight, and also compares the question with short windows of each section.
- **The changes were made because of four of these contracts.** The two that were added afterwards (`driven`, `icore`) are the fairer test: 17 of 20 right, 3 partly, none wrong; of 20 questions without an answer,
  1 got a wrong one.
- More tries also give more chances to say something beside the point.
- The first word came after 3.3 s in the median. The slowest took 25 s, because the eighth section had the answer. Reading ahead took 111 s for the shortest and 721 s for 33 sections.
- With 0.3.0, two contracts did not finish: 2 GB hold only 29 prepared sections of this model, and our script waited for the rest. Lithium itself reads them when asked. The limit is now 8 GB.
- **Limits of this test:** one reader, the coding agent that wrote the questions, graded it, and no lawyer checked that. Eight contracts are few. The two wrong answers in the Turkish contract were about
  the payment period and about passing the contract on, which matter in practice.

Right sections among the first ones tried, without a model, for 655 questions about the 80 contracts of CUAD's test set with six or more sections:

| | First | First 3 | First 6 | First 8 |
|---|---:|---:|---:|---:|
| Search of 0.3.0 | 45.6 % | **68.1 %** (what it tried) | 82.3 % | 86.7 % |
| With windows | 49.0 % | 70.5 % | 85.6 % | **88.1 %** (what is tried now) |

Raw data with every answer and grade: [0.3.0](../../benchmarks/results/ci-linux-x64-qwen3.6-35b-contracts-0.3.0.json), [after the changes](../../benchmarks/results/ci-linux-x64-qwen3.6-35b-contracts.json). Not graded:
Qwen3.5 0.8B with [0.3.0](../../benchmarks/results/i5-10400f-qwen3.5-0.8b-contracts-0.3.0.json) and [after the changes](../../benchmarks/results/i5-10400f-qwen3.5-0.8b-contracts.json). It often writes "the excerpt does not contain the answer" instead of the
agreed mark, which Lithium takes for an answer, so that it does not look further. Written by `scripts/contract_answers.py`, in the experiment `contracts`; the search by
`CUAD=directory cargo test -p lithium-documents --release cuad -- --nocapture`.

### Expert streaming against the page cache

Is a custom cache better than letting the kernel page a mapped file? Only a hard limit that includes
the page cache answers that. `scripts/memory_limit.py` runs both in a cgroup with `MemoryMax`.

`granite-1b-moe` (784 MiB file), 32 + 32 tokens, 4 threads, two processes of two repetitions each, file
cache dropped before every process, no swap. Hosted Linux VM, AMD EPYC 7763, storage 951 MB/s
sequential and 380 to 445 MB/s in random 256 KiB reads. Decode tokens/s, mean (lowest to highest):

| Limit for the process | Page cache (`mmap`) | Lithium LFRU | Lithium LRU | LFRU against `mmap` |
|---:|---:|---:|---:|---:|
| 350 MiB | 1.12 (1.10 to 1.14) | 3.59 (3.45 to 3.74) | 2.17 (2.15 to 2.17) | 3.2 × |
| 450 MiB | 1.97 (1.72 to 2.20) | 5.15 (4.92 to 5.39) | 3.67 (3.39 to 3.95) | 2.6 × |
| 550 MiB | 4.25 (3.65 to 4.68) | 8.11 (7.83 to 8.39) | 5.47 (4.56 to 6.39) | 1.9 × |
| 650 MiB | 11.43 (10.15 to 12.67) | 16.34 (15.38 to 17.24) | 9.20 (8.03 to 10.40) | 1.4 × |
| 800 MiB | 54.13 (47.25 to 58.60) | 54.69 (51.78 to 57.54) | 35.53 (33.02 to 38.05) | 1.0 × |
| 1100 MiB | 84.55 (84.27 to 84.79) | not needed: 82.93 | not needed: 82.50 | 1.0 × |

The same script on two other hosted machines, LFRU against `mmap` (decode, means):

| Limit | Intel Xeon 6973P-C, x86-64 | ARM64, 4 cores |
|---:|---:|---:|
| 350 MiB | 3.57 against 1.12, 3.2 × | 3.57 against 1.10, 3.2 × |
| 450 MiB | 5.14 against 1.83, 2.8 × | 5.14 against 2.07, 2.5 × |
| 550 MiB | 8.22 against 4.09, 2.0 × | 8.21 against 4.09, 2.0 × |
| 650 MiB | 16.62 against 11.82, 1.4 × | 16.68 against 11.20, 1.5 × |
| 800 MiB | 44.26 against 45.36, 1.0 × | 46.30 against 53.86, **0.9 ×** |

A second run on both kinds of machine gave the same picture. Over all five runs LFRU against `mmap` was
3.1 to 3.3 × at 350 MiB, 2.5 to 3.5 × at 450, 1.9 to 2.0 × at 550, 1.3 to 1.5 × at 650 and 0.9 to 1.0 × at 800.

**Reading.** The tighter the memory, the more the cache helps. Prompts gain less: 1.2 to 1.4 times up to
650 MiB. Lithium also stayed 70 to 90 MiB below the limit, which the page cache fills. The policy
is most of the gain: with LRU, Lithium *loses* to the page cache at 650 and 800 MiB. If
the model almost fits, `mmap` is as good or better, and simpler. Loading took 2.4 to 2.6 s against 2.1 s.

**Limits of this result.** One model, one text, hosted virtual machines, Linux. The baseline is `mmap` as
llama.cpp uses it, without `madvise` tuning.

### A larger model: OLMoE

`OLMoE-1B-7B-0924-Instruct` Q4_K_M: 4018 MiB, 64 experts per layer, 8 used. The same script, **one** process of two runs per row,
so differences below about 15 % mean little. Decode tokens/s, mean (lowest to highest):

| Limit | Page cache (`mmap`) | Lithium LFRU | LFRU against `mmap` | Lithium LRU |
|---:|---:|---:|---:|---:|
| Intel Xeon 6975P-C: 1500 MiB | 1.54 (1.51 to 1.58) | 1.98 (1.90 to 2.06) | 1.3 × | 1.91 (1.82 to 2.01) |
| 2250 MiB | 3.01 (2.77 to 3.26) | 4.20 (3.95 to 4.45) | 1.4 × | 3.43 (3.20 to 3.65) |
| 3000 MiB | 8.04 (6.98 to 9.11) | 10.48 (10.05 to 10.91) | 1.3 × | 9.91 (7.89 to 11.93) |
| ARM64, 4 cores: 1500 MiB | 1.38 (1.33 to 1.42) | 1.75 (1.68 to 1.81) | 1.3 × | 1.68 (1.59 to 1.78) |
| 2250 MiB | 2.81 (2.57 to 3.04) | 3.70 (3.48 to 3.91) | 1.3 × | 3.08 (2.97 to 3.19) |
| 3000 MiB | 6.97 (6.29 to 7.65) | 9.16 (8.61 to 9.72) | 1.3 × | 8.50 (6.47 to 10.52) |

A 4 GB model thus runs in 1.5 GB, slowly. The gain over the page cache is smaller than with Granite. One likely
reason, not tested: OLMoE's experts are about four times larger, so single page reads waste less.

[The changes of 2026-12-28](#the-same-memory-used-better) with this model, before → after, for a context of 2048 / 8192. Two runs per version in the order
A B B A on hosted machines with 4 threads. Each pair ran on one machine, but the x86-64 pairs on different ones, so compare only the numbers around an arrow.

| Prompt of 1900 tokens, then 48 new ones | First token, s | Decode tok/s | Read, GB | Peak RSS, MiB |
|---|---:|---:|---:|---:|
| x86-64, 1500 MiB | 61.4 → 17.5 / 84.8 → 20.0 | 1.74 → 1.72 / 1.41 → 1.52 | 34.3 → 14.7 / 36.3 → 14.7 | 1501 → 1482 / 1500 → 1482 |
| x86-64, 2500 MiB | 44.8 → 16.0 / 61.7 → 21.2 | 3.74 → 3.77 / 2.09 → 2.44 | 20.7 → 8.9 / 22.5 → 9.0 | 2491 → 2473 / 2491 → 2471 |
| ARM64, 1500 MiB | 80.9 → 50.3 / 78.2 → 47.9 | 1.76 → 1.76 / 1.63 → 1.76 | 34.3 → 14.8 / 36.3 → 14.8 | 1499 → 1479 / 1498 → 1479 |
| ARM64, 2500 MiB | 70.2 → 50.2 / 74.9 → 53.1 | 3.74 → 3.79 / 3.31 → 3.73 | 20.8 → 8.9 / 22.5 → 9.0 | 2489 → 2469 / 2488 → 2469 |

| Three recorded chats, 384 new tokens | Prompts, s | Decoding, s | Read, GB | Peak RSS, MiB |
|---|---:|---:|---:|---:|
| x86-64, 1500 MiB | 86.7 → 65.8 / 49.8 → 37.4 | 308 → 279 / 208 → 164 | 96.2 → 85.1 / 106.5 → 83.3 | 1502 → 1495 / 1501 → 1495 |
| x86-64, 2500 MiB | 26.0 → 20.6 / 32.1 → 23.8 | 67.2 → 58.7 / 89.0 → 66.8 | 44.0 → 37.4 / 50.0 → 37.4 | 2492 → 2484 / 2492 → 2484 |
| ARM64, 1500 MiB | 52.1 → 39.0 / 54.5 → 38.9 | 193 → 177 / 212 → 177 | 99.4 → 88.5 / 108.2 → 88.5 | 1499 → 1491 / 1499 → 1491 |
| ARM64, 2500 MiB | 36.4 → 28.5 / 38.8 → 29.0 | 83.6 → 70.8 / 95.4 → 70.9 | 46.8 → 39.3 / 52.7 → 39.4 | 2489 → 2480 / 2490 → 2480 |

- The first token of a long prompt came 2.8 to 4.3 times sooner on x86-64 and 1.4 to 1.6 times on ARM64, probably
  because computing takes a larger part of the time there.
- In chats, prompts took 21 to 29 % less time and decoding 9 to 26 % less. A context of 8192 is now as fast as one of 2048
  (ARM64 rows, always the same kind of machine).
- The runs of a pair differed by at most 1 % in chats. In the prompt test seven of the 32 values are means of runs that differed by 10 to 25 %.
- The new version stayed below its limit in all 32 runs. The old one exceeded 1500 MiB by up to 2.1 MiB on x86-64.
- The texts of the chats differ between the versions, because [larger steps change the last digits](#batches-change-the-last-digits), and one old run was 7 tokens shorter.
  Within a version they are equal.

### The table of token embeddings stays in the file

A model with an output matrix of its own reads only a few rows of its table of token embeddings per evaluation. With streamed experts that table is now mapped from the file, and the expert cache gets
its memory. Same limit before and after, runs in the order before, after, after, before.

OLMoE on the Raspberry Pi 5 (SD card), 32 prompt and 24 generated tokens, two runs each, own cgroup without swap, model out of the page cache ([raw data](../../benchmarks/results/pi5-olmoe-1b-7b-lookup.json)):

| Limit | Expert cache, MiB | Decode tok/s | | Read |
|---:|---:|---:|---:|---:|
| 800 MiB | 421 → 477 | 0.284 → 0.295 | +4 % | −2.5 % |
| 1000 MiB | 621 → 677 | 0.326 → 0.340 | +4 % | −2.7 % |
| 1500 MiB | 1121 → 1177 | 0.509 → 0.537 | +5 % | −3.1 % |

Granite 3.1 1B on an Apple M3, 64 and 64 tokens, context 2048, four runs each ([raw data](../../benchmarks/results/macos-m3-granite-1b-untied-lookup.json)). The published file has no output matrix of its own, so nothing changes
for it. We stored its table twice ([`lab/untie.py`](../../lab/untie.py)) to have a small model for the test:

| Limit | Decode tok/s, mean (lowest to highest) | | Read |
|---:|---:|---:|---:|
| 350 MiB | 17.4 (16.6 to 18.0) → 19.1 (18.0 to 19.7) | +10 % | −12 % |
| 400 MiB | 19.7 (18.1 to 20.2) → 22.1 (20.5 to 22.9) | +12 % | −14 % |
| 500 MiB | 26.3 (24.0 to 27.6) → 30.1 (27.4 to 31.5) | +14 % | −15 % |

- The logits are bit-identical to those of the mapped model: the test `streamed_experts_give_identical_logits` passed with this file.
- The gain depends on the size of the table compared with the cache: 55 MiB in OLMoE, 333 MiB in Qwen3.6 35B (UD-Q2_K_XL), which we have not measured.
- The chip's throttling flags were already set from earlier work, so they cannot tell whether a run on the board was throttled. Runs of a pair differed by at most 0.1 %.
- Not on Windows, where the table is loaded as before.

## Expert cache policies

Since December 2026 the default is `forecast`. On test traces of six models it has 6 to 14 % fewer misses than LFRU, and in real chats with two
of them it read 5 to 9 % fewer bytes and generated 5 to 9 % faster: [report](../research/adaptive-cache.md). The tables below are older. They
explain why we left LRU, and contain no chats. The streaming results above were measured with LFRU, too.

Hit rate in percent, simulated on routing recorded from `granite-1b-moe` (600 to 768 tokens, the first
fifth is warm-up). *Capacity* is the share of all 768 experts. *Optimal* knows the future.

| Text | Capacity | LRU | LFU | LFRU | Layer LRU | Layer LFRU | Optimal |
|---|---:|---:|---:|---:|---:|---:|---:|
| benchmark text | 20 % | 0.0 | 37.2 | 41.0 | 34.6 | 40.7 | 56.5 |
| | 50 % | 67.2 | 72.9 | 77.7 | 72.7 | 77.3 | 88.4 |
| | 80 % | 95.1 | 94.5 | 96.2 | 94.8 | 95.7 | 98.5 |
| English prose | 20 % | 0.0 | 39.3 | 40.8 | 36.9 | 40.5 | 58.8 |
| | 50 % | 70.6 | 75.5 | 77.0 | 75.4 | 76.6 | 89.0 |
| C++ code | 20 % | 0.0 | 45.7 | 45.1 | 33.9 | 45.0 | 57.6 |
| | 50 % | 76.6 | 83.9 | 84.5 | 80.7 | 83.9 | 91.5 |

OLMoE has 1024 experts, 64 per layer. The frequency policies lead there too, by less:

| Text | Capacity | LRU | LFU | LFRU | Optimal |
|---|---:|---:|---:|---:|---:|
| English prose | 20 % | 46.7 | 57.2 | 58.7 | 74.7 |
| | 50 % | 85.0 | 88.3 | 88.5 | 94.0 |
| | 80 % | 98.1 | 98.1 | 98.2 | 99.1 |
| Rust code | 20 % | 51.8 | 58.9 | 59.6 | 74.8 |
| | 50 % | 86.1 | 86.3 | 87.1 | 94.0 |
| | 80 % | 97.1 | 97.3 | 97.4 | 98.9 |

```sh
lithium moe trace granite-1b-moe -o trace.txt --text FILE
lithium moe simulate trace.txt
```

### Against the rule of llama.cpp and chonk.cpp

llama.cpp keeps experts in the memory of a graphics card and evicts them with *ClassLRU*; [chonk.cpp](../research/engines.md#chonkcpp) took the rule over. Lithium has no such cache, so the engines cannot be compared there. We wrote the rule anew for our simulator
([`lab/class_lru.py`](../../lab/class_lru.py)) and recorded two traces of Granite 3.1 1B: eight questions in four chats, one of them in Turkish, and a text. Hit rate in percent, 2027-01-02:

| Trace | Capacity | LRU | LFRU | ClassLRU | Lithium (`forecast`) | Optimal |
|---|---:|---:|---:|---:|---:|---:|
| chats | 20 % | 0.0 | 41.7 | 40.3 | **42.6** | 58.1 |
|  | 35 % | 51.1 | 62.5 | 60.4 | **63.9** | 77.1 |
|  | 50 % | 69.0 | 78.8 | 76.3 | **79.4** | 88.4 |
|  | 65 % | 83.5 | 90.0 | 88.9 | **90.4** | 95.3 |
| benchmark text, 1500 tokens | 20 % | 0.0 | 42.5 | 38.8 | **42.8** | 57.1 |
|  | 35 % | 47.7 | 63.0 | 60.6 | **63.7** | 77.1 |
|  | 50 % | 67.4 | 78.3 | 76.5 | **79.0** | 88.5 |
|  | 65 % | 85.2 | 89.1 | 88.4 | **89.4** | 95.0 |

Our rule hit 1.0 to 4.0 points more often in all eight cases. This compares the rules on one small model, not the engines: theirs is made to be computed on the graphics card, where a simple rule may be worth more.
[Raw data](../../benchmarks/results/granite-1b-moe-policies-class-lru.json).

## Drafting from the text

`--speculate N` guesses up to N tokens from the prompt and the answer so far, without a second model
([ADR 6](../adr/0006-drafts-from-the-text.md)). i5-10400F, greedy.

Qwen3 0.6B in RAM, 96 tokens, median (lowest to highest) of three runs:

| Task | Without | Draft 4 | | Draft 8 | |
|---|---:|---:|---:|---:|---:|
| edit code | 37.9 (35.9 to 38.0) | 58.8 (58.7 to 59.8) | 1.55 × | 55.0 (54.0 to 58.3) | 1.45 × |
| repeat a text with a change | 36.4 (36.3 to 36.6) | 105.3 (103.2 to 106.4) | 2.90 × | 113.3 (106.6 to 115.2) | 3.11 × |
| list facts from a text | 36.5 (36.4 to 37.0) | 45.8 (44.4 to 46.6) | 1.25 × | 45.4 (43.4 to 45.7) | 1.24 × |
| story | 38.7 (37.1 to 38.8) | 38.7 (36.5 to 39.3) | 1.00 × | 38.4 (37.6 to 39.1) | 0.99 × |

With streamed experts (`granite-1b-moe`, 300 MiB cache, 64 tokens, **one run each**, so look at the bytes, which do not
depend on what else the machine does):

| Task | Draft | Decode tok/s | Speedup | Drafts right | Read per token |
|---|---:|---:|---:|---:|---:|
| edit code | 0 | 3.3 | | | 59.9 MiB |
| | 2 | 3.8 | 1.13 | 38 of 44 | 57.1 MiB |
| | 4 | 4.3 | 1.31 | 48 of 51 | 51.7 MiB |
| | 8 | 4.6 | 1.37 | 53 of 54 | 52.1 MiB |
| repeat a text with a change | 0 | 2.6 | | | 75.8 MiB |
| | 2 | 2.9 | 1.11 | 36 of 41 | 71.9 MiB |
| | 4 | 3.0 | 1.16 | 43 of 55 | 71.8 MiB |
| | 8 | 3.4 | 1.29 | 49 of 64 | 66.8 MiB |
| list facts from a text | 0 | 2.9 | | | 69.7 MiB |
| | 2 | 2.7 | 0.93 | 12 of 23 | 75.6 MiB |
| | 4 and 8 | 2.7 | 0.92 | 13 of 28 | 76.3 MiB |
| story | 0 | 2.6 | | | 77.0 MiB |
| | 2, 4 and 8 | 2.4 | 0.95 | 1 of 4 | 80.6 MiB |

The same with OLMoE on hosted machines (2000 MiB cache, 64 tokens, one run each), speed and bytes against no drafts:

| Task | Xeon: draft 4 | Draft 8 | ARM64: draft 4 | Draft 8 |
|---|---:|---:|---:|---:|
| edit code | 0.91 ×, +6 % bytes | 0.82 ×, +13 % | 0.89 ×, +7 % | 0.88 ×, +7 % |
| repeat a text with a change | 0.97 ×, +2 % | 0.95 ×, +3 % | 0.98 ×, +2 % | 1.00 ×, +0 % |
| list facts from a text | 0.87 ×, +10 % | 0.87 ×, +10 % | 0.93 ×, +5 % | 0.93 ×, +5 % |
| story | 0.87 ×, +9 % | 0.87 ×, +9 % | 0.88 ×, +8 % | 0.89 ×, +8 % |

**Reading.** In RAM, drafting pays where the answer repeats its input and costs nothing elsewhere. With streamed experts it is not
worth using without a test: OLMoE never gained, even with 46 of 54 guesses right, because a batch of tokens needs more
experts than it saves evaluations. In every row, speed rose only if the bytes per token fell. The gate limits the loss
but does not prevent it. The planner says so when both are requested.

### Copying long passages

A guess now has full length at once when at least 16 tokens before it match, and it follows the passage that is being copied instead of the latest place with the same three tokens. After a copy that ended early, a longer match is needed.
The idea of a separate mode for long matches is from [Ember Engine](https://github.com/Kryzern/ember-engine); the code is ours. Apple M3, models in RAM, `--speculate 32`, mean of two runs in the order old, new, new, old
([raw data](../../benchmarks/results/macos-m3-draft-copies.json)):

| Model, task | No drafts | Before | Now | | Drafts right, before and now |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B, rewrite a file of 1.4 kB with one change | 143 | 423 | **669** | 1.58 × | 305 of 518, 315 of 334 |
| Qwen3 0.6B, edit code | 154 | 221 | 219 | 0.99 × | 49 of 104, the same |
| Qwen3 0.6B, repeat a text with a change | 154 | 569 | 577 | 1.01 × | 84 of 84, the same |
| Qwen3 0.6B, list facts from a text | 155 | 174 | 172 | 0.98 × | 22 of 47, 24 of 62 |
| Granite 1B, rewrite a file | 188 | 623 | **830** | 1.33 × | 351 of 440, 355 of 364 |
| Granite 1B, edit code | 196 | 457 | **641** | 1.40 × | 68 of 78, 69 of 78 |
| Granite 1B, repeat a text with a change | 195 | 300 | **366** | 1.22 × | 80 of 119, 82 of 105 |
| Granite 1B, list facts from a text | 195 | 202 | 203 | 1.00 × | 29 of 52, the same |

- Every answer was the same as without drafts. Stories do not change.
- The length matters as much: with the old build, `--speculate 32` instead of 8 took the file with Qwen3 from 357 to 423 tok/s.
- With streamed experts (300 MiB cache) the file needed 12.1 instead of 13.8 MiB per token. We give no speeds, because other programs used the machine. OLMoE, which lost with drafts before, was not tried again.
- Two small models and one processor. Not measured on x86-64 or on a phone.
- OLMoE streamed from the SD card of a Raspberry Pi 5, the file task, 96 tokens, **one run each** ([1500 MiB](../../benchmarks/results/pi5-olmoe-1b-7b-draft-1500.json),
  [2500 MiB](../../benchmarks/results/pi5-olmoe-1b-7b-draft-2500.json)): drafts of 8 and 32 gave 1.01 and 1.01 times the speed at 1500 MiB, and 0.91 and 1.10 times at 2500. The text was the same. Long copies hardly help
  when the disk decides.

### Batches change the last digits

The largest change of any logit after eight tokens, against evaluating them one at a time
(`cargo run --release -p lithium-llama --example batches MODEL`):

| | Range of the logits | 2 at a time | 4 at a time | 8 at a time | 1 plus 3 rejected guesses |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B, repacked | 30.4 | 0 | 0.74 | 0.69 | 0.74 |
| Qwen3 0.6B, not repacked | 30.9 | 0 | 0 | 0.71 | 0 |
| Granite 1B, repacked | 38.9 | 0.87 | 1.78 | 0.62 | 1.78 |
| Granite 1B, not repacked | 39.4 | 1.27 | 1.27 | 1.22 | 1.27 |

These are llama.cpp's kernels on x86-64; they round activations differently for other batch shapes. The same batch
always gives the same logits, and rejected guesses leave no trace. We thought before that only ARM does this.
In the runs above, one task of four gave another text with drafts.

## Ternary against 4 bits at equal memory

Two models of the same family and almost the same file size: a ternary one with 2 B parameters and a 4-bit one with
0.8 B. i5-10400F, 6 threads, 128 prompt and 32 generated tokens, two processes of two runs each, taking turns.

| Model | File | Decode tok/s | Prompt tok/s | Peak RSS |
|---|---:|---:|---:|---:|
| Ternary Bonsai 2 2B `Q2_0` | 521 MiB | 24.9 (24.5 to 25.2) | 45.8 (44.4 to 46.2) | 648 MiB |
| Ternary Bonsai 2 2B `PTQ1_0` | 409 MiB | 15.8 (14.2 to 16.0) | 23.5 (23.1 to 23.9) | 536 MiB |
| Qwen3.5 0.8B `Q4_K_M` | 507 MiB | 27.4 (27.2 to 27.4) | 294.9 (289.7 to 315.7) | 630 MiB |

On hosted machines (4 threads, three processes of two runs each, taking turns; median, lowest to highest):

| Model | File | Xeon 8370C: decode | Prompt | ARM64: decode | Prompt |
|---|---:|---:|---:|---:|---:|
| Ternary 2B `Q2_0` | 521 MiB | 17.4 (16.7 to 17.4) | 31.0 | 19.2 (19.2 to 19.3) | 29.0 |
| Qwen3.5 0.8B `Q4_K_M` | 507 MiB | 32.0 (20.6 to 32.1) | 194.7 | 56.2 (50.9 to 57.9) | 216.3 |
| Qwen3.5 2B 2-bit `IQ2_XXS` | 733 MiB | 10.1 (9.8 to 10.1) | 108.7 | 20.3 (20.1 to 20.4) | 30.1 |
| Qwen3.5 2B `Q4_K_M` | 1221 MiB | 16.1 (15.9 to 16.3) | 87.7 | 27.4 (24.2 to 27.6) | 96.5 |

Quality. *Questions*: the first 500 English questions of Belebele, four choices, chance is 25 %. *Text*: bits per byte on four files of this
repository that no model can have seen (1800 tokens each; two English texts, two Rust files); lower is better.

| Model | File | Questions right | English text | Rust code |
|---|---:|---:|---:|---:|
| Ternary 2B `Q2_0` | 521 MiB | **66.2 %** | 1.25 and 1.34 | 0.76 and 0.68 |
| Qwen3.5 0.8B `Q4_K_M` | 507 MiB | 60.6 % | 1.19 and 1.27 | 0.66 and 0.60 |
| Qwen3.5 2B 2-bit `IQ2_XXS` | 733 MiB | 40.6 % | | |
| Qwen3.5 2B `Q4_K_M` | 1221 MiB | 76.2 % | | |

**Reading.**

- **Quality at equal size is mixed.** The ternary model answers more questions than the small 4-bit one (67 questions only it got
  right, 39 only the other; exact McNemar test, p = 0.008), but predicts new text 5 to 14 % worse on all four files. One
  measure alone would have given one or the other answer.
- **Training for ternary weights matters.** Squeezing the finished 2 B model to 2 bits gives 40.6 %, far below the 4-bit model of
  0.8 B, although the file is larger. If memory allows 1.2 GB, the 4-bit 2 B model is clearly best.
- **Speed depends on what the machine waits for.** On the desktop with slow memory, equal bytes gave nearly equal
  generation speed. On servers with fast memory, arithmetic decides, and the ternary model is 1.8 and 2.9 times slower.
- **Prompts are always slower,** 6.3 to 7.5 times. b13735 has a ternary kernel for one row at a time only, while the 4-bit formats also
  have kernels for several. This could be fixed in llama.cpp. `PTQ1_0` has no SIMD kernel at all and is slower still.

**Limits.** One ternary family, one question set in English, one prompt format without examples. No phone and no energy.

## What did not work

| Tried | Expected | Result |
|---|---|---|
| Evicting by predicted next use (layer distance plus use rate, one or two half-lives) | Closer to the optimum | At most 1 point better than LFRU on the tuning text. Dropped, then [taken up again](../research/adaptive-cache.md): with prompts counted per token and more half-lives it is the default |
| Spinning worker threads (`poll` 50 instead of 0) | Faster decode | 36.2, 36.4, 34.0 against 36.0, 35.7, 34.1 tokens/s. No gain. Off by default |
| Skipping expert data while loading by triggering llama.cpp's rule against prefetching | Instant load | The rule only applies with GPU layers. Later we hid the names of the tensors instead, which [works](#the-same-memory-used-better) |
| Compressing experts without loss | A third fewer bytes, as in one paper | Q4_K codes of Granite carry 3.86 of 4 bits. With scales, 94.6 % of the size would remain at best (`lab/entropy.py`). Not built |
| Compute memory of a prompt step limited to a third of the expert cache | Safe choice | Too careful: with equal total memory, steps were faster up to an equal share |
| Router scores as an eviction signal: a model fitted on two texts predicts the next use on the third | Closer to the optimum, because the router also scores experts that it does not choose | No effect. Hit rates with and without the scores differ by at most 0.3 points at 20, 35, 50 and 65 % capacity. The best fit is about 1 point above LFRU, the optimum 3 to 17 points. [`lab/`](../../lab) has the simulator |
| Drafting with the threads meant for prompts (12 on 6 cores) | Faster check of a guess | One small batch stalled for 0.9 s, and runs varied by a factor of three. Drafts now use the threads for generation |
| First comparison with llama-bench | | Lithium looked 8 % slower. Half of it was real (a thread pool created per graph, slow greedy sampling; both fixed), half was our mistake: llama-bench measured decode from an empty context |

## Not measured

- **Phones, Apple hardware owned by a user, GPUs.** Hosted CI machines are virtual and shared.
- **Energy.** `lithium bench` reads RAPL counters and batteries on Linux and Android, but we had no device that offers
  them. See [energy](../research/energy.md).
- **Heat.** `lithium bench --sustained 300` records speed over time. It needs a real device.
- **Quality on standard tests.** Only the perplexity check above.
