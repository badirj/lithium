# Research survey: memory-, I/O- and energy-bound LLM inference on consumer devices

Compiled 2026-12-27 for Lithium, from arXiv abstract/HTML pages.

**How to read this**

- "Reported" = the authors' own number, on their setup. We reproduced none of it. Most 2026 items are preprints.
- **[D]** = derived here by arithmetic from cited or stated inputs. Not a measurement.
- Verdicts are for Lithium v0.x: **ADOPT** (build now), **EXPERIMENT** (behind a flag, needs our own data), **SKIP**.
- Depth: we worked from extracted page text. The four required papers were covered most thoroughly (mechanism, setup, results, ablations), then the main cache/prefetch papers; those marked *partial* only via abstract, setup and headline results. Figures were not inspected visually.

**Identity checks**

- [arXiv 2609.14643](https://arxiv.org/abs/2609.14643) exists and **is BigMoMo**: "BigMoMo: Efficient Inference of Large-Scale MoE with Speculative Decoding on Mobile Devices" (Peking/Tianjin Univ.; v2, 3 Oct 2026). The two items on our list are one paper.
- The [Apple page](https://machinelearning.apple.com/research/efficient-large-language) and [arXiv 2312.11514](https://arxiv.org/abs/2312.11514) describe the same work.

## 0. Conclusions that change the design

1. **Bytes per token decide decode speed.** Fit the fast tier first (quantize, shrink KV, pick a smaller-active model); stream second.
2. **Prefetch hides I/O; it does not remove it.** When storage is saturated, even perfect prediction gave roughly nothing ([2609.04238](https://arxiv.org/abs/2609.04238)). It pays when the bottleneck is serialized latency with spare bandwidth ([2609.18063](https://arxiv.org/abs/2609.18063)). The planner must know which regime it is in.
3. **Start with recency plus frequency, with per-layer protection.** LRU leaves a large gap to Belady, but cheap learned predictors have mixed evidence. Short *true* lookahead is what closes the gap ([2611.15842](https://arxiv.org/abs/2611.15842)).
4. **Expert cache and KV cache are one budget** ([2606.21868](https://arxiv.org/abs/2606.21868)).
5. **Lossless by default.** Several headline speedups change the routed experts. Lithium should label those modes approximate.

## 1. Required papers

### 1.1 PowerInfer-2 ([2406.06282](https://arxiv.org/abs/2406.06282))

- **Mechanism:** splits FFN matrices into neuron clusters. Dense "hot" clusters run on the NPU, sparse "cold" ones on the CPU behind an activation predictor. Segmented cache (fixed region for attention/KV; hot and cold regions, both LRU at different granularity), Gate/Up/Down bundles on flash, and a cluster-level compute/I/O pipeline that crosses matrix boundaries.
- **Conditions:** OnePlus 12 (SD 8 Gen 3, 24 GB, 19 GB usable, UFS 4.0) and Ace 2 (SD 8+ Gen 1, 16 GB, UFS 3.1); INT4; mostly 50% of FFN weights on flash; rooted Android. LLMFlash was re-implemented by the authors.
- **Reported, OnePlus 12 decode:** 3.84x mean over LLMFlash; 24.6x mean, 27.8x max over llama.cpp (mmap). TurboSparse-Mixtral-47B: 11.68 tok/s at 19 GB, but 2.13 tok/s at 7 GB. Mean miss rate 3.5%, P99 18.9%; P99 token latency 40.9% above mean.
- **Hardware facts worth reusing:** UFS 4.0 sequential reads go from 450 MB/s (4 KB) to 4 GB/s (512 KB); random 512 KB reaches 3.5 GB/s. Multi-core I/O can *lose* up to 40% (single command queue). CPU 43.9, NPU 56, both together 59.6 GB/s.
- **Quality:** close to llama.cpp INT4 (Qwen2-7B average 78.3 vs 79.25). The models matter: the best gains need sparsified/ReLU-family models; SiLU Mistral-7B got 2.4x over LLMFlash, not 4.6x.
- **Caution:** the ablation text is inconsistent (4.18 tok/s "times 1.29" is given as 9.60).
- **Verdict: SKIP** neuron-level sparsity (needs special models and predictors). **ADOPT** the UFS rules: big blocks, few I/O threads, fast core, P99 reporting.

### 1.2 EdgeMoE ([2308.14352](https://arxiv.org/abs/2308.14352))

- **Mechanism:** non-experts stay in RAM, experts on storage. (a) Per-expert bitwidth chosen offline by sensitivity; (b) preload from a table of P(expert | experts in the two previous layers); (c) eviction score `-f / ((S - i + I) mod S)`: evict infrequent experts whose layer is far from execution. The printed formula gives the distance *since* the layer ran; what the text describes is `(i - I) mod S`.
- **Conditions:** Switch Transformers (top-1) and GPTSAN on Jetson TX2 (SATA SSD, 550 MB/s spec) and Raspberry Pi 4B (SD card); buffer of 10 experts; 2% tolerated loss. One phone test: MiniCPM-MoE 8x2B on Xiaomi 14.
- **Reported:** 2.63-3.01x over on-demand loading on SSD, 4.49-4.76x on HDD; 1.19-2.12x over INT4 on-demand loading. Phone: only 25% faster than INT4 on-demand, 63% less memory than fully resident. Ablation (ST-base-8, TX2): 0.789 s; quantization 0.392; preload 0.305; cache 0.245 s/token.
- **Quality:** **not** lossless. Rouge-2 loss 0.89-1.95%; all of it from quantization, since mispredicted experts are reloaded.
- **Limits:** the authors exclude prefill and multi-token batches. Top-1 encoder-decoder models are far from today's top-8 fine-grained MoEs.
- **Verdict: EXPERIMENT** with the layer-distance eviction term (cheap). **SKIP** the path table as first predictor. Note that quantization gave the largest single gain.

### 1.3 BigMoMo ([2609.14643](https://arxiv.org/abs/2609.14643))

- **Mechanism:** uses the multi-token verification window of speculative decoding so one expert load serves several tokens. (a) *Admission*: prune draft nodes by expected acceptance and experts by routing impact per movement cost; (b) *flash layout*: swap experts on flash so co-loaded ones become contiguous (last K=3 rounds); (c) *scheduling*: batch ready experts on the NPU while others are still loading, with double-buffered VTCM.
- **Conditions:** llama.cpp + Hexagon backend (~5k LoC), Q4_0; OnePlus 15 (SD 8 Elite Gen 5, 16 GB, UFS 4.1), OnePlus 13 (24 GB), Ace 5 (12 GB); Qwen3-30B-A3B, LFM2-24B-A2B, Gemma-4-26B-A4B, ERNIE-4.5-21B-A3B with small drafts; draft length 2, width 2; 128-256 output tokens. Baselines re-implemented by the authors.
- **Reported:** 4.83x over on-demand autoregressive, 3.00x over speculative on-demand. Per-token time: 304.4 ms (OnePlus 15), 74.1 ms (OnePlus 13), 579.4 ms (Ace 5). Cumulative normalized TPOT for Qwen3: admission 0.82, layout 0.57, scheduling 0.36. NPU utilization 19-45% to 84-98%.
- **Useful negative:** longer drafts hurt (length 4, width 2: 432 vs 304 ms). Before pruning, rejected drafts caused 81.8% of expert-movement time.
- **Quality:** node pruning left scores unchanged; expert pruning cost 0.05-0.18 points on three benchmarks. It is **approximate**: output is no longer the target model's.
- **Cautions:** (i) gain over best baseline is 1.82x in the abstract, 1.76x in section 5.2; (ii) the OnePlus 15 breakdown for Qwen3-30B sums to 57 ms/token, versus 304 ms in the device table, unexplained; (iii) relocation writes 13.42 MiB per output token, about **14 TB per million tokens [D]**, which is a flash-wear problem.
- **Verdict: EXPERIMENT** with short-draft speculation plus request merging. **ADOPT** "compute whatever is ready". **SKIP** online relocation; do any layout work once, offline.

### 1.4 LLM in a Flash ([2312.11514](https://arxiv.org/abs/2312.11514))

- **Mechanism:** attention and embeddings stay in DRAM; FFN neurons load on demand using a low-rank ReLU-activity predictor. *Windowing* keeps neurons used by the last ~5 tokens; *bundling* stores the up-projection column with the down-projection row to double read size; preallocated buffers avoid copies.
- **Conditions:** OPT-6.7B, sparsified Falcon-7B and Llama 2, Persimmon-8B, Phi-2; FP16/FP32; M1 Max, M2 Ultra, RTX 4090; ~50% of the model in memory (65% for Phi-2); batch 1. The naive baseline uses *theoretical best* I/O time.
- **Reported (OPT-6.7B, M1 Max):** I/O 2196 ms (load everything) to 87 ms: flash traffic falls 13.4 GB to 0.2 GB while throughput falls 6.1 to 1.25 GB/s, recovering to 2.25 with bundling. End to end: 3182 to 669 ms (CPU), 2218 to 84 ms (RTX 4090).
- **Quality:** the predictor barely moves zero-shot scores (HellaSwag 50.3 to 49.8), but the approach needs ~90%+ FFN sparsity, which some models only get by fine-tuning.
- **Energy (qualitative):** lower power, but *higher total energy* because runs take longer.
- **Negative:** bundling by co-activation failed, since hot neurons were loaded repeatedly.
- **Verdict: SKIP** neuron streaming. **ADOPT** the cost model: `latency = I/O + memory management + compute`, and trade throughput for fewer bytes.

## 2. Flash-backed MoE, expert caching and eviction

### 2.1 Eviction evidence side by side

Hit rates are **not comparable across rows**: models, capacity, batch and replay rules differ.

| Source | Setup | Result |
|---|---|---|
| [2608.18261](https://arxiv.org/abs/2608.18261) | Qwen3-30B-A3B traces, 13.4% of experts, one layer, code | hit: LRU 65.9, LFU 60.1, static 59.2, Belady 79.1% |
| [2608.12103](https://arxiv.org/abs/2608.12103) | same model, 8 slots/layer (= top-k) | hit: LRU 30.1, **LFU 36.0**, static 33.9% |
| same | same model, 32 slots/layer | LRU 75 vs static 73% (a tie) |
| same | Kimi-K3 (896 experts), 32 slots/layer | LRU 44, static 23, Belady 62% |
| [2608.07911](https://arxiv.org/abs/2608.07911) | Qwen3-30B, 40% resident, 8 streams, simulated | miss: LRU 19.30, Least-Stale 19.30, LFU 19.14, **LFRU 18.01**, Belady 9.93% |
| same | same, 2 streams | miss: static 21.50, LFRU 12.84, Belady 6.37% |
| same | **not our LFRU:** theirs is frequency divided by age, ours a decayed use rate (LRFU with a fixed decay) | |
| [2611.15842](https://arxiv.org/abs/2611.15842) | OLMoE, 32 of 64 slots, L40S, real copies | copies/token: LRU 9.6, farthest-future 4.6 |
| [2504.05897](https://arxiv.org/abs/2504.05897) HybriMoE | 25% cached | score-based vs LRU hit: Mixtral 36.2 vs 30.2, Qwen2 52.8 vs 45.0, DeepSeek-V2-Lite 52.7 vs 47.7% |
| [2601.17063](https://arxiv.org/abs/2601.17063) FlashMoE | OLMoE, Qwen3-30B; PCIe 5 SSD, RTX 5070 Ti | small MLP on recency+frequency: up to 21% better hit rate than LRU, 51% than LFU; also ahead of ARC and LeCaR; speed +22% (OLMoE), +7% (Qwen3) |
| [2602.03921](https://arxiv.org/abs/2602.03921) SpecMD | OLMoE, 5% capacity, A100 | collision misses: Least-Stale 1.6-1.9, LRU 4.5-12.6, **score-based 42.6-60.9%** |

**How we reconcile the conflicts** (interpretation, not a cited result):

- *LFU vs LRU:* frequency wins only when slots are about top-k, because LRU then evicts before reuse. With several times top-k slots, recency wins or ties.
- *Least-Stale vs LRU:* its benefit is avoiding eviction of experts from *upcoming layers* in a tiny shared pool. With per-layer quotas that failure cannot occur, and 2608.07911 finds the two identical. So: use per-layer quotas, or a global pool with layer-aware protection.
- *Global vs per-layer:* within 2.7 points on one trillion-scale trace (2608.12103).
- *Score-based:* good when scores are recent and averaged (HybriMoE), bad when stale scores pin old layers (SpecMD).
- *Learned eviction:* FlashMoE wins on its own data split; 2608.07911 trained a causal next-use predictor that recovered **-11.4%** of the oracle gap (worse than LFRU) and picked an optimal victim 3.4% of the time vs 20.6% for LRU. Treat learned eviction as unproven.
- *What works:* true demand for the next 16 tokens recovers 96% of the LRU-to-oracle gain; decayed past counts recover 27% (2611.15842).

**Evaluation traps** ([2608.07911](https://arxiv.org/abs/2608.07911)): evicting *inside* a layer's expert set inflates LRU misses by 27% and can invert rankings; same-template prompts fake locality; always report (distinct experts per step) / (slots per layer).

### 2.2 Systems

**Mixtral-offloading** ([2312.17238](https://arxiv.org/abs/2312.17238)). Per-layer LRU, one-layer-ahead speculative loading, mixed quantization. *Reported:* Mixtral-8x7B at 2-4 tok/s on T4, RTX 3060 and RTX 3080 Mobile. *Quality:* cache is lossless; the 2-4 bit experts are not (MMLU 70.5% FP16; 65.6% with 4-bit attention and 2-bit experts). **ADOPT** as the reference baseline: simple and lossless.

**MoE-Infinity** ([2401.14361](https://arxiv.org/abs/2401.14361), *partial*). Matches the request's activation trace to stored traces to drive eviction and prefetch. *Reported:* 3.1-16.7x lower per-token latency than vLLM, Ollama, DeepSpeed, BrainStorm; DeepSeek-V2-Lite at 155 ms/token on an RTX A5000 over PCIe 4. Lossless. **EXPERIMENT:** baselines were weak on expert granularity, and the backing tier is RAM, not flash.

**Fiddler** ([2402.07033](https://arxiv.org/abs/2402.07033), *partial*). Runs a missing expert on the CPU where it already sits when that beats copying it. *Reported:* 1.26x single-batch over the best baseline (llama.cpp), 1.30x long prefill, 11.57x beam search; FP16 Mixtral, 24 and 48 GB GPUs. Lossless. **ADOPT the rule, not the code:** `run where resident if t_cpu < t_copy + t_gpu`. It vanishes on unified memory, where there is no copy.

**HybriMoE** ([2504.05897](https://arxiv.org/abs/2504.05897), *partial*). Balances experts across CPU and GPU per layer, with impact-driven prefetch and score-aware caching. *Reported:* 1.70x decode, 1.33x prefill over KTransformers (RTX A6000, 10 Xeon cores). Lossless. **EXPERIMENT** with its score only as an eviction feature.

**SSD-LLaMA** ([2609.18110](https://arxiv.org/abs/2609.18110)). Built on llama.cpp: repacks gate/up/down of each expert into one aligned block, concurrent direct reads, RAM+VRAM cache on frequency+recency, temporary slots so one cold access does not evict a hot expert, optional lossless compression. *Conditions:* RTX 5090, 16 GB RAM, 9 GiB/s NVMe, batch 1, Q4/FP4. *Reported:* 1T-parameter Kimi-K2.7 at 1.03 tok/s with 32 GB RAM; expert pack alone 2.6-4.1x over GGUF reads; VRAM cache 2.78x over none; 77.7% of peak SSD bandwidth. Prefetch could hide only ~5% of transfer time for GLM-5.2. Decode speedup ranges differ between the abstract (2.10-15.58x) and section 5.2 (1.35-3.44x over llama.cpp). *Quality:* lossless. **ADOPT** the packed layout, direct reads and admission control; closest published design to Lithium's.

**Page cache as expert cache** ([2608.12103](https://arxiv.org/abs/2608.12103)). *Conditions:* 1.45 TB pool, GH200, Linux. *Reported:* an oracle-pinned arena is only 1.09-1.11x faster than the kernel page cache at equal enforced memory; static hot sets drop to 21-45% hit under domain shift while LRU holds 70-71%. Lossless. **ADOPT as a mandatory baseline:** Lithium's cache must beat plain `mmap` at *equal, enforced* memory. Does not transfer directly to Android/Windows reclaim.

**Bytes-per-token roofline** ([2609.04238](https://arxiv.org/abs/2609.04238)). *Conditions:* Qwen3-30B-A3B, 4-bit (18 GB), 8 GB RK3588, eMMC ~277 MB/s, llama.cpp. *Reported:* 0.19 tok/s at 40960 context, 0.51 at 2048, because the KV reservation starved the expert cache. Last-token prefetch: 0.19 to 0.12. **Perfect oracle: 0.12 to 0.13.** At 2.6 MB per expert, scattered reads already matched sequential. The Q2_K file fits a 16 GB M4: 11.5 tok/s, but at 2-bit quality. **ADOPT** as the planner's core model: closest to our hardware class.

**WiSP** ([2606.21868](https://arxiv.org/abs/2606.21868)). Expert pager plus marginal-value split of memory between experts and KV. *Conditions:* Qwen3-30B-A3B, RTX 3090 24 GB, PCIe 4. *Reported:* up to 2.0x over static offload; prefetch *lowered* decode by 38-60%; online resizing up to 1.19x over the best fixed split. Output byte-identical. **ADOPT** the joint budget.

**Edge0** ([2609.18063](https://arxiv.org/abs/2609.18063)). A trained head predicts next-token routing, and the prediction *replaces* the router; a LoRA repairs quality. *Conditions:* Qwen3.6-35B-A3B int4 at K=4 instead of 8. *Reported:* 20.4 tok/s at 2.9 GiB on a 24 GB M4 Pro; +80-84% from prefetch on a 16 GB M2, whose disk was busy at most 12% of the step. *Quality:* 3.9 points below FP16. **SKIP** the training; **ADOPT** the lesson: measure disk busy time before enabling prefetch.

**On phones:**

- **Cache-conditional routing, "MoCCE"** ([2412.00099](https://arxiv.org/abs/2412.00099), *partial*): biases the router toward cached experts. >50% fewer misses, 0.1-3% perplexity change; up to 2x over LRU in llama.cpp CPU on 12 and 16 GB Snapdragon phones (Qwen1.5-MoE, 4/8-bit). Also shows over-large caches backfire when Android evicts KV and activations. Approximate. **EXPERIMENT**, off by default.
- **CECAR** ([2611.20119](https://arxiv.org/abs/2611.20119), *partial*): routes by predicted reuse distance. Qwen3-30B: 96.6% hit, 12.5 tok/s, 4.5x over exact routing on a 16 GB GPU + SSD; mean score change -0.5 points. Notes that even Belady gives only 84.2% with 24 of 128 slots. **EXPERIMENT** later: exceeds the lossless ceiling only by changing outputs.
- **SliceMoE** ([2512.12990](https://arxiv.org/abs/2512.12990), *partial*): caches high and low bit-slices separately. Up to 1.81x latency and 2.85x energy on DeepSeek-V2-Lite/Qwen1.5-MoE, on a *modelled* memory hierarchy. **SKIP:** needs a new weight format.
- **ZipMoE** ([2601.21198](https://arxiv.org/abs/2601.21198), *partial*): lossless compression + cache-affinity scheduling; up to 72.77% lower latency on Jetson AGX Orin with a 3.5 GB/s SSD vs MoE-Infinity, DeepSpeed, Accelerate. **SKIP** for Q4: its gain comes from redundancy in unquantized weights.
- **EStream** ([2609.06551](https://arxiv.org/abs/2609.06551), *partial*): prefill only. Pages expert groups through a fixed NPU arena; 2.25-27.57x faster TTFT than the fastest baseline on OnePlus 15, Q4, 7-16B MoEs. Small numeric drift (Qwen3 perplexity +5.5%). **EXPERIMENT** with group-by-expert streaming for prefill.
- **MobileMoE** ([2605.27358](https://arxiv.org/abs/2605.27358), *partial*): small MoEs *designed to fit RAM* (0.68-2.75 GB INT4). The S model decodes at 138 tok/s vs 61 for a similar-size dense model (Galaxy S25, CPU, 256 tokens) at similar average score (44.0 vs 45.5), falling to 25.8 tok/s at 8k tokens. **ADOPT** as target model class if licence and conversion allow.

### 2.3 Predictive routing and prefetch

| Source | Predictor quality | Effect on speed |
|---|---|---|
| [2609.04238](https://arxiv.org/abs/2609.04238) eMMC | oracle | ~0 (saturated) |
| [2606.21868](https://arxiv.org/abs/2606.21868) PCIe 4 | online co-activation | -38 to -60% |
| [2608.12103](https://arxiv.org/abs/2608.12103) NVMe | 64.7% recall / oracle | +0.3% / +5.0% as readahead hints; none via blocking reads |
| [2603.19289](https://arxiv.org/abs/2603.19289) PCIe 4, NVLink | next-layer guess *executed as is* | 5-14% lower TPOT; approximate |
| [2608.11688](https://arxiv.org/abs/2608.11688) APEX | >99% overlap via adaptive over-fetch | up to 26% lower latency, in a *simulator* |
| [2609.18063](https://arxiv.org/abs/2609.18063) Mac SSD | replaces router | +80-84% (disk mostly idle) |
| [2612.13265](https://arxiv.org/abs/2612.13265) | ~70% of next-step experts | used for *eviction*: 12-14% modelled decode time saved |
| [2612.35846](https://arxiv.org/abs/2612.35846) H-OPT | draft model lookahead | 3.3-17.5% lower TPOT over best baseline (vLLM) |

- Prefetch precision falls as the cache grows, because the easy experts are already cached ([2611.04794](https://arxiv.org/abs/2611.04794)).
- **Verdict: EXPERIMENT**, gated by measured disk idle time. Use predictions first to choose *what to keep*, then what to fetch.

### 2.4 Energy cost of streaming

[2508.06978](https://arxiv.org/abs/2508.06978) models datacenter flash reads at 102.4 pJ/bit vs 4.2 for HBM; storing DeepSeek-R1 experts on SSD costs ~4.9x energy per token, and latency hiding does not reduce it. SliceMoE assumes 103 pJ/bit for UFS 3.1. Both imply **about 0.82 J per GB read [D]**. At 0.18 GB/token that adds ~0.15 J, comparable to the *whole* 0.146 J/token measured for a 1.5B model on a Galaxy S24 Ultra ([2603.23640](https://arxiv.org/abs/2603.23640)). **ADOPT:** report bytes read per token as an energy proxy.

## 3. Speculative decoding

**Foundation** ([2211.17192](https://arxiv.org/abs/2211.17192)). A draft proposes g tokens, the target verifies them in one pass; the output distribution is unchanged. Speedup = `(1 - a^(g+1)) / ((1 - a)(g c + 1))`, with a = acceptance and c = draft/target cost. *Reported:* 2-3x on T5-XXL (11B). Assumes verification costs about one pass, which is true for memory-bound dense models. **ADOPT** for dense models through llama.cpp.

**It breaks for MoE.** Verified tokens touch the *union* of their experts:

- Cascade ([2506.20675](https://arxiv.org/abs/2506.20675), *partial*): verification takes 2-3x longer on GPU-resident MoEs, up to 1.5x net slowdown. Turning speculation on and off by measured utility caps the loss at 5% and gains 7-14% over static settings. Lossless. **ADOPT** the utility gate.
- Footprint cost model ([2612.32635](https://arxiv.org/abs/2612.32635), *partial*): counting distinct experts lifts cost-model R² from 0.78 to 0.92. **ADOPT** the term in the planner.
- DraftExpert ([2607.24434](https://arxiv.org/abs/2607.24434), *partial*): one trained draft expert per layer, exact verification. DeepSeek-V2-Lite, Q4_0, flash to NPU phone: 10.18 to 15.47 tok/s (fully resident reference: 14.36). Lossless. **SKIP** for now: per-model training.

## 4. KV-cache quantization

- **KIVI** ([2402.02750](https://arxiv.org/abs/2402.02750)): 2-bit, keys per-channel, values per-token, recent tokens kept at full precision. 2.6x lower peak memory; ~2% GSM8K drop; Llama, Falcon, Mistral on GPU. Naive 2-bit fails badly (Llama-2-13B CoQA 66.4 to 52.9) while 4-bit matched 16-bit there. **SKIP** 2-bit; needs custom kernels.
- **KVQuant** ([2401.18079](https://arxiv.org/abs/2401.18079), *partial*): 3-bit with <0.1 perplexity loss, using pre-RoPE keys and outlier handling. **SKIP** for the same reason.
- **Adaptive-bit KV** ([2604.04722](https://arxiv.org/abs/2604.04722), *partial*): within 0.30 points of FP16 on HellaSwag, but only on SmolLM 135M-1.7B. **SKIP:** evidence too narrow.
- **Contention-aware KV compression** ([2612.27983](https://arxiv.org/abs/2612.27983), *partial*): on a Galaxy S25 beside a 3D game, LLM decode latency rose 3.5x. A static compression policy kept as little as 3% of the best policy's accuracy in the worst case. **ADOPT the warning:** never compress KV silently under pressure.
- **Lithium default:** FP16 or Q8 KV, Q4 opt-in. Context length is the bigger lever: Qwen3-30B-A3B needs 4.0 GB of FP16 KV at 40960 tokens, 0.2 GB at 2048 **[D]**.

## 5. Heterogeneous CPU/GPU/NPU

- **HeteroInfer** ([2501.14794](https://arxiv.org/abs/2501.14794), *partial*): splits tensors between GPU and NPU with fast synchronization. SD 8 Gen 3: any single processor reaches 40-45 GB/s in decode, GPU+NPU 59.5 (68 theoretical). Llama-8B 14.0 tok/s decode, 1.34-6.02x end to end. No activation quantization, so accuracy is preserved. Fast sync alone gives up to 24% in prefill and 2.2-4x in decode, where kernels are short. **EXPERIMENT** after v0.1: needs QNN and custom sync.
- **llm.npu** ([2407.05858](https://arxiv.org/abs/2407.05858), *partial*): static chunked NPU graphs, float outliers on CPU/GPU. Mean 22.4x faster prefill and 30.7x energy saving; >1000 tok/s prefill on ~1.8B models (Redmi K70/K60 Pro, INT8). **EXPERIMENT:** NPU for prefill first.
- **MixMoMo** ([2611.33981](https://arxiv.org/abs/2611.33981), *partial*): groups experts by precision and splits groups across GPU and NPU from profiled times. Qwen3-Next-80B on OnePlus 15: 1111 to 328 ms/token (GSM8K). Mixed precision alone gave 1.01x; placement and dequantization gave the rest. Small quality loss reported. **EXPERIMENT:** profile-based splitting fits our planner.
- **Conflict:** PowerInfer-2 found the mobile GPU slower than CPU and NPU and avoids it for UI contention; HeteroInfer and MixMoMo rely on it. **Measure per device; hard-code nothing.**

## 6. Thermal and energy-aware scheduling

- **Sustained load** ([2603.23640](https://arxiv.org/abs/2603.23640)): Qwen2.5-1.5B 4-bit, 20 warm runs. iPhone 16 Pro lost ~40% within three runs, settling at 23.7 tok/s; Galaxy S24 Ultra lost ~15%, settling near 10 tok/s at 1.6 W. **ADOPT:** benchmark cold *and* sustained; plan from the plateau.
- **FUSE** ([2507.02135](https://arxiv.org/abs/2507.02135), *partial*): Android's CPU, GPU and memory governors work against each other. Pinning a jointly chosen frequency set cuts time per token 25.4-36.8% at equal energy (Pixel 7/7 Pro). No quality effect. **SKIP** control (unavailable to normal apps); keep the insight that waiting on memory lowers clocks.
- **PELM** ([2609.09662](https://arxiv.org/abs/2609.09662), *partial*): DVFS + speculation + variable verification depth; up to 52.4% less energy, on Jetson boards rather than phones. Reduced depth is approximate. **SKIP.**
- **Battery study** ([2609.11940](https://arxiv.org/abs/2609.11940), *partial*): 18 configurations, Pixel 8 and iPhone 14; energy per token is not monotonic in bitwidth, and Q4_0 was the sweet spot. **ADOPT** Q4_0 as default candidate on ARM.
- **Android profiling** ([2603.26603](https://arxiv.org/abs/2603.26603), *partial*): a 7B-total MoE had the energy profile of a 1-2B dense model. Supports small resident MoEs.

**Lithium policy:** without root, the available levers are thread count, device choice, model choice and pacing. Drive them from thermal state and measured tok/s.

## 7. What limits inference: bounds

### 7.1 Decode, everything resident

```
tok/s <= B_mem / b_tok
b_tok = W_dense + L*k*S + KV_read        S = bytes per expert, L = MoE layers, k = active experts
KV_read ~= 2 * L_all * n_kv * d_head * ctx * bytes_per_value
```

- 8B dense at Q4_0 (4.5 bits/weight) = 4.5 GB/token: 10.0 tok/s at 45 GB/s, 13.3 at 60 **[D]**. HeteroInfer's 14.0 at 59.5 GB/s implies ~4.25 GB/token, i.e. it sits on the bound.
- **Compute check.** At 4 bits a pass does ~4n operations per weight byte for n tokens. Example assumption: a processor sustaining 10 TOPS at 45 GB/s balances at ~222 ops/byte, so n = ~56. Single-token decode is memory-bound there and long prefill is compute-bound. A CPU sustaining 0.2 TOPS balances near n = 1, so its prefill is compute-bound almost at once **[D]**.

### 7.2 Decode, experts streamed

```
V     = L * k * S                       expert bytes needed per token
M     = (1 - h) * V                     missed bytes, h = byte hit rate
t_io  = M / B_eff + n_req * t_lat / QD
tok/s = 1 / (t_c + t_io)                no overlap (routing known only at the layer)
tok/s <= 1 / max(t_c, t_io)             perfect overlap
required h >= 1 - B_eff * (1/R - t_c) / V        for target rate R, no overlap
```

I/O-only ceilings **[D]**, Q4_0 (4.5 bits), with `S = 3*d*d_ff*4.5/8` from the public model configs ([Granite 1B](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base/blob/main/config.json), [Granite 3B](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-base/blob/main/config.json), [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0125/blob/main/config.json), [Qwen3-30B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)):

| Model | S | V/token | expert pool | SATA 0.5 GB/s: h=0 / 0.8 / 0.95 | h for 10 tok/s, SATA | same, UFS 4 at 3.5 GB/s |
|---|---|---|---|---|---|---|
| Granite-3.1-1B-A400M | 0.88 MB | 170 MB | 0.68 GB | 2.9 / 14.7 / 58.9 tok/s | 0.71 | 0 |
| Granite-3.1-3B-A800M | 1.33 MB | 340 MB | 1.70 GB | 1.5 / 7.4 / 29.4 | 0.85 | 0 |
| OLMoE-1B-7B | 3.54 MB | 453 MB | 3.62 GB | 1.1 / 5.5 / 22.1 | 0.89 | 0.23 |
| Qwen3-30B-A3B | 2.65 MB | 1019 MB | 16.3 GB | 0.49 / 2.5 / 9.8 | 0.95 | 0.66 |

Reading: at the lossless Belady hit rates in section 2.1 (roughly 80-90%), Qwen3-30B on SATA cannot reach 10 tok/s **whatever the policy**. Fewer bytes or faster storage are the only exits.

### 7.3 What prefetch can buy

```
max speedup = (t_c + t_io) / max(t_c, t_io) <= 2          same bytes, same B_eff
bytes issued = M * (1 - r + r/p)                          r = recall, p = precision
```

- OLMoE on SATA, assuming t_c = 30 ms: h=0.8 gives t_io = 181 ms and at most 1.17x; h=0.95 gives 45 ms and at most 1.66x **[D]**. The better the cache, the more overlap can help, but the harder prediction gets.
- With storage saturated, any p < 1 adds bytes and slows decode. Gains above the bound mean B_eff improved (larger or parallel reads), as in Edge0.

### 7.4 Speculation with streamed experts

```
gain ~= T(g) * (t_c + M(1)) / (t_draft + t_c(g+1) + M(g+1)),   T = (1 - a^(g+1)) / (1 - a),  M as time
```

With independent uniform routing, 3 tokens on a 64-expert, top-8 layer touch 21 experts, 2.6x one token. With no cache, g=2 then needs acceptance above ~0.88 to break even **[D]**. Real locality and caching lower that, so measure miss bytes per *accepted* token.

### 7.5 Prefill

Long prompts touch nearly all experts, so `t >= ceil(P / ubatch) * pool / B`. One sweep on SATA costs 1.4 s (Granite 1B), 7.2 s (OLMoE), 33 s (Qwen3-30B) **[D]**. Use large micro-batches, load each expert once per sweep, never let prefill flush the decode cache.

### 7.6 Which models are bound by what

| Case | Bound | Lever |
|---|---|---|
| Dense, fits RAM, decode | memory bandwidth | fewer bits, speculation, two processors |
| Any model, long prefill in RAM | compute | NPU/GPU, large batches |
| Small MoE, fits RAM | memory bandwidth (low); KV at long context | keep resident, manage KV |
| MoE larger than RAM, decode | storage I/O | quantize to fit, cache, then overlap |
| Dense larger than RAM | storage I/O, hopeless | every weight is read: 4.5 GB / 0.5 GB/s = 9 s/token if none is cached. Refuse or choose another model |
| Sustained phone use | thermal | plan from the plateau |

### 7.7 When weight streaming makes sense

- **Yes:** low active fraction (small `L*k*S` relative to the pool), experts of ~1 MB or more so reads are efficient, slots of at least 3-4x top-k per layer, router known early.
- **No:** dense models without real activation sparsity; coarse MoEs with huge experts (Mixtral reads ~25% of expert bytes per token); batch serving, where the union approaches all experts.

### 7.8 Splitting work across processors

1. **Prefill:** NPU if the operator set and static shapes fit, else GPU. CPU handles unsupported operators and I/O.
2. **Decode, resident:** the fastest *single* processor by default. Two only if measured aggregate bandwidth rises more than sync costs; split so `x * b/B1 = (1-x) * b/B2`.
3. **Decode, streamed:** compute is not the bottleneck. Keep it simple, give one fast core to I/O, start experts as they arrive.
4. **Discrete GPU:** attention and hot experts in VRAM; a missed expert runs on the CPU if `t_cpu < t_copy + t_gpu`.
5. Always keep a CPU-only path and choose from on-device microbenchmarks.

## 8. Falsifiable hypotheses for a desktop with a SATA SSD

**Common protocol:** Granite-3.1-1B/3B and OLMoE at Q4_0; batch 1; greedy; at least 4 prompt domains with varied templates; at least 5 runs, medians with spread; expert cache size enforced explicitly; **OS file cache bypassed or verified cold** (these models fit in desktop RAM, so buffered reads would silently hide all I/O); count bytes at the I/O layer; eviction only at layer-event boundaries. Thresholds are our proposals. Small models cover only part of the regime: Granite's 32-40 experts at top-8 says little about 128+ expert models.

| # | Hypothesis | Metric | Refuted if |
|---|---|---|---|
| H1 | `1/(t_c + t_io)` with measured t_c, B_eff and h predicts streamed decode | tok/s error over >= 12 (model, cache size) points | median absolute error > 20% |
| H2 | With t_io >= 5 t_c, perfect one-layer-ahead prefetch gains at most 20%, and last-token prefetch gains nothing | tok/s vs no prefetch, same read size and queue depth | oracle > 1.25x, or last-token > 1.05x |
| H3 | With per-layer quotas at 25-50% residency, recency+frequency (LFRU) misses fewer bytes than LRU, and Least-Stale equals LRU | miss bytes/token | LFRU saves < 3%, or Least-Stale differs from LRU by > 3% |
| H4 | LFU beats LRU only when slots per layer <= ~1.5x top-k | hit rate at 1, 1.5, 2, 3, 4x top-k | LRU wins at 1x, or LFU still wins at >= 3x |
| H5 | True demand for the next 16 tokens recovers >= 80% of the LRU-to-Belady gap, so draft lookahead is worth building | miss bytes, trace replay | < 50% recovered |
| H6 | An explicit cache with packed experts and direct reads beats `mmap` at equal enforced memory when residency < 50% | tok/s, bytes read/token | < 1.05x, or mmap wins |
| H7 | Packing gate/up/down together matters only for small slices: >= 1.3x B_eff for Granite 1B (~0.3 MB slices), < 1.15x for OLMoE (~1.2 MB) at queue depth >= 4 | MB/s on real expert request traces | either threshold missed |
| H8 | At fixed total memory, moving bytes from unused KV reservation (8k to 2k context) to expert slots raises tok/s as H1 predicts | tok/s vs KV/expert split | no gain, or > 25% off prediction |
| H9 | For streamed MoE, speculation with g=2 helps only if miss bytes per accepted token fall; g=4 is worse than g=2 | tok/s, miss bytes per accepted token | speedup without fewer bytes per token, or g=4 wins on most domains |
| H10 | Streamed prefill time scales with the number of micro-batch sweeps: 512 to 2048 on a 2048-token prompt cuts TTFT >= 2x | TTFT, bytes read | < 1.4x |

**Order:** H1, H6 and H4 first: they validate the planner, the reason for a custom cache at all, and the default policy. H2 decides whether prefetch ships enabled. An H6 refutation should stop custom-cache work in favour of OS paging plus hints.

**Results, 2026-12-28.** H10 depends on how small the first step was. With a 400 MiB cache and a prompt of 1900 tokens, Granite 1B needed 12.7 s at 512 and 9.8 s at 2048, only
1.3 times faster, so H10 is *refuted* as written. From 256, which our planner used, to 1024 it was 2.5 times. H8 is *confirmed in direction*: moving unused KV memory
to the experts made decoding up to 4.8 times faster ([benchmarks](../benchmarks/README.md#the-same-memory-used-better)); we did not test the predicted size.

## 9. Gaps and caveats

- No independent replication was found for BigMoMo, Edge0, SSD-LLaMA, CECAR, FlashMoE or MixMoMo; several re-implement their baselines.
- We found no phone study combining expert streaming, sustained thermal load and measured energy. That is an open niche for Lithium.
- SATA evidence is thin: among the papers read, only EdgeMoE reported using a SATA SSD, with 2021-era models. Section 7 SATA figures assume 0.5 GB/s; measure ours.
- Flash energy per bit comes from models and assumptions in the cited papers, not from phone measurements.
- arXiv searches surfaced more late-2026 work not reviewed here, e.g. [APRO-MoE](https://arxiv.org/abs/2612.16084), [PagedMoE](https://arxiv.org/abs/2611.03173), [Tideway](https://arxiv.org/abs/2611.14848) (abstract only: 1.61x TPOT over the fastest baseline on an RTX 5090 with an SSD) and [SPICE](https://arxiv.org/abs/2608.21240).
- Model licences were not checked here; verify before shipping any default model.

## 10. Second pass, 2026-12-28

Read again with a question in mind: what should Lithium build next? **[s]** marks numbers taken from a machine-made summary, not checked in the text.

### 10.1 Eviction is close to what causal signals allow

- FlashMoE ([2601.17063](https://arxiv.org/abs/2601.17063)) ranks experts with one small network per layer (about 113 KB), trained to imitate the optimal policy from recency and frequency. No code or energy figures.
- SpecMD ([2602.03921](https://arxiv.org/abs/2602.03921)) evicts what earlier passes used first. The rule is not fully specified, and the paper gives several different factors for the same improvement (from 2.6 to 85). No code.
- **Our test.** Neither uses the router's scores for experts that were *not* chosen. We recorded them and asked how much they help to predict the next use: nothing that matters. [Result](../benchmarks/README.md#what-did-not-work). **SKIP** learned eviction for this model size.

- **Corrected on the same day.** We wrote here that eviction is close to its limit and that learned eviction should be skipped.
  Better use of the same signals, several half-lives and the size of prompts, did help. The third pass is in
  [an adaptive expert cache](adaptive-cache.md), with 25 more papers.

### 10.2 Precision that depends on the cache

APRO-MoE ([2612.16084](https://arxiv.org/abs/2612.16084)), SliceMoE ([2512.12990](https://arxiv.org/abs/2512.12990)) and DyMoE ([2603.19172](https://arxiv.org/abs/2603.19172)) keep experts in several precisions and use a coarse copy when the exact one is missing or the expert matters little. That removes reads that no cache policy can remove.

Three things we did not find in them:

- whether the same prompt gives the same answer twice, when precision depends on what the cache happened to hold;
- a control that drops or degrades the same number of experts at random ranks;
- results on 1 to 7 B models on CPUs or phones.

*Corrected on 2026-12-28.* We first listed quality per router rank as open. It is partly answered, mostly on models of 14 B parameters and more:

- Replacing the first-ranked expert breaks a model; models with many experts tolerate changes from the second or third rank on ([2412.00099](https://arxiv.org/abs/2412.00099)).
- In a 2-bit model, restoring the upper ranks helps far more than restoring the lower ones ([2512.17073](https://arxiv.org/abs/2512.17073)).
- Rank is an imperfect measure of what an expert contributes ([2612.18209](https://arxiv.org/abs/2612.18209)), but complicated skipping rules did not beat a plain smaller top-k systematically ([2610.28369](https://arxiv.org/abs/2610.28369)).
- With fewer experts, low-resource languages degrade first, partly because the remaining weights are scaled up again ([2612.13386](https://arxiv.org/abs/2612.13386)) **[s]**. A lossy mode must be tested in more than English.

**Verdict: EXPERIMENT, but only with precision decided by the input alone**, so that output stays reproducible, and only as a mode that is requested by name ([ADR 3](../adr/0003-lossless-by-default.md)). Not implemented.

### 10.3 Speculation with streamed experts

- Consecutive tokens share experts: reuse of 0.36 to 0.49 between neighbours is reported, and the best draft length moves in steps ([2610.34440](https://arxiv.org/abs/2610.34440)). Storage streaming and drafts from the text itself are not covered **[s]**.
- [2609.22156](https://arxiv.org/abs/2609.22156) gives an upper bound of about 2.34 times for Qwen3-Coder **[s]**.
- Cascade ([2506.20675](https://arxiv.org/abs/2506.20675)) switches speculation off where it does not pay. **ADOPTED**: Lithium drafts from the text without a second model, and a gate compares time saved with time spent ([ADR 6](../adr/0006-drafts-from-the-text.md)).

### 10.4 Elsewhere

[Ternary weights and MatMul-free models](ternary-and-matmul-free.md) and [energy](energy.md) have their own pages.
