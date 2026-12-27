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

**Reading.** Speed is equal within noise, as it should be with the same kernels. The default of
llama.cpp maps the file *and* keeps repacked copies, so its RSS is up to 70 % higher; both of its
flags avoid that, and Lithium's planner always does. The remaining difference in private memory
against `--repack 0` (163 and 48 MiB) grows with the vocabulary (152k and 49k entries). That fits its likely
cause: Lithium reserves room for the logits of one token, llama-bench for a whole batch. We have not
isolated it.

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
45 tokens/s in two rounds). Its load time is worse: 5.5 s, because the file is read once in full.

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

## Expert cache policies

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

```sh
lithium moe trace granite-1b-moe -o trace.txt --text FILE
lithium moe simulate trace.txt
```

## What did not work

| Tried | Expected | Result |
|---|---|---|
| Evicting by predicted next use (layer distance plus use rate, one or two half-lives) | Closer to the optimum | At most 1 point better than LFRU on the tuning text. Dropped |
| Spinning worker threads (`poll` 50 instead of 0) | Faster decode | 36.2, 36.4, 34.0 against 36.0, 35.7, 34.1 tokens/s. No gain. Off by default |
| Skipping expert data while loading by triggering llama.cpp's rule against prefetching | Instant load | The rule only applies with GPU layers. Not possible without a patch |
| First comparison with llama-bench | | Lithium looked 8 % slower. Half of it was real (a thread pool created per graph, slow greedy sampling; both fixed), half was our mistake: llama-bench measured decode from an empty context |

## Not measured

- **Phones, Apple hardware owned by a user, GPUs.** Hosted CI machines are virtual and shared.
- **Energy.** No energy counter is read. On phones, `BatteryManager` could give a coarse value.
- **Heat.** `lithium bench --sustained 300` records speed over time. It needs a real device.
- **Quality on standard tests.** Only the perplexity check above.
