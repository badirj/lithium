# What the world knows about our problem

Survey of 2026-12-28, by region. The question: how can a model larger than memory answer faster, start faster and stay safe on
a phone or a laptop, **without changing its output**?

**How to read this.** Numbers are the authors' own, on their machines. We searched in English, Chinese, Korean, Japanese, Russian,
Ukrainian, Polish, Czech, German, Turkish, Portuguese, Spanish, Persian, Arabic and Vietnamese, with AI tools. Marks:

- **T**: passages read in the text. **R**: read through a tool that summarises, so check a number before you cite it.
- **A**: abstract only. **S**: only seen in search results.
- A country follows the first author's institution. Many 2026 items are preprints.

Works that [papers.md](papers.md) or the [cache study](adaptive-cache.md) already cover are only named where they decide something.

## What came out of it

Reports that did not know of each other named the same few ideas. We measured each before keeping it.

| Idea | Who points to it | What we did |
|---|---|---|
| Read a prompt in fewer, larger steps, because each step touches nearly all experts | Seoul (Layered Prefill), Huawei (MoE-CORE), llama.cpp #33946 and #35007 | **Built.** First token 1.6 to 2.3 times sooner, together with the next one |
| Lend memory that is reserved for the conversation, but not used yet, to the experts | Nokia (WiSP), San Diego (VAMP), Colombo (Write, Return, Reserve), Budgeting Bytes | **Built.** With a large context, 2.8 times faster in the same memory |
| Compute with the tensors that are here while others are read | MIPT and Yandex, ds4, BigMoeOnEdge, llama.cpp #23324 | **Built.** 4 % here; phones should gain more, not measured |
| Do not read the experts when loading | REAP (Edinburgh), ServerlessLLM (Edinburgh) | **Built.** Loading takes 0.7 instead of 5 seconds |
| Save the state of a conversation and continue later | Keio (Distributed Prompt Caching), Persistent Q4 KV | **Built**, with a checksum as proposed at the Institute of Science Tokyo |
| Compress experts without loss | HKUST (SSD-LLaMA), IBM (ZipNN), Austin (LazyWeights) | **Refuted for Q4_K.** 3.86 of 4 bits are used, see below |
| Predict and read the next layer's experts | Many | **Not built.** With storage busy all the time even a perfect oracle won almost nothing |
| Guess tokens to save reads | KAIST (SpecMoE), Yandex (SpecExec) | **Not built.** Loses to a cache for a single user |

Our numbers are in [benchmarks](../benchmarks/README.md#the-same-memory-used-better).

## China, Hong Kong, Taiwan

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [Ferry](https://arxiv.org/abs/2612.14885) 2026 | Tang, SKL Mathematical Engineering and SJTU | T | Separates what to fetch from what to keep. Keeping alone gives 1.27 to 1.93 times over LRU. The better the cache, the less a prefetch finds to do | GPU, PCIe, 16-bit |
| [SSD-LLaMA](https://arxiv.org/abs/2609.18110) 2026 | Liang, HKUST, SIAT, SUSTech | T | llama.cpp with one block per expert, direct reads, integrity check, and rANS: 33 % fewer bytes per token | The model of that figure is not named |
| [PagedMoE](https://arxiv.org/abs/2611.03173) 2026 | Lin, Tsinghua | T | Runs ready experts while others load. Half of the decode time is still waiting after that | Main gain changes precision |
| [Budgeting Bytes](https://arxiv.org/abs/2609.04238) 2026 | Zhang, affiliation not stated | T | On eMMC a *perfect* prefetch gives 0.13 instead of 0.12 tokens/s. A context of 2048 instead of 40960 tokens gives 0.51 instead of 0.19 | Single runs |
| [MoE-CORE](https://arxiv.org/abs/2610.01950) 2026 | Yang, Huawei | T | Long prompts load whole layers instead of single experts | First token slightly later on 4 of 5 loads |
| [Lever](https://arxiv.org/abs/2605.16786) 2026 | Wang, Tsinghua | R | Chooses the draft tree by expected tokens per time | Dense models |
| [Klotski](https://arxiv.org/abs/2502.06888) 2025 | Fang, Sun Yat-sen, HKUST, Huawei | R | Runs hot experts first, others as they arrive: 19.1 to 22.4 tokens/s | Several batches, GPU |
| [MoEpic](https://arxiv.org/abs/2509.08342) 2025 | Yan | R | Caches the top part of more experts and loads the rest while computing | Needs a fast bus |
| [Neuralink](https://arxiv.org/abs/2410.19274), first called Ripple, 2024 | Wang, Tsinghua | T | Phone flash is limited by the number of reads below 24 KB | Sparse models |
| [PowerInfer-2](https://arxiv.org/abs/2406.06282) 2024 | Xue, SJTU | T | One I/O thread on a big core; several cost up to 40 % | One family of phones |
| [ActiveFlow](https://arxiv.org/abs/2504.08378) 2025 | Jia, Central South, Tsinghua, Microsoft | T | The opposite: loader on a *little* core with io_uring | Changes the output |
| [TZ-LLM](https://arxiv.org/abs/2511.13717) 2026 | Wang, SJTU | R | Starts the prompt while later layers still load: first token up to 41 % sooner | Dense models |
| [SeqMoE](https://arxiv.org/abs/2609.12978) 2026 | Wang, USTC | T | A trained model predicts experts eight steps ahead: 97 % hits against 88.5 % with LRU | Predictor of 112 to 228 MB, RAM to GPU |
| [ZipMoE](https://arxiv.org/abs/2601.21198) 2026 | Yang, Nanjing | R | Compressed exponents, one schedule for reading and decoding | 16-bit weights |
| [Compute misses on the CPU](https://arxiv.org/abs/2512.16473) 2025 | Huang, NTU and NTHU, Taiwan | R | About 1.6 times over Fiddler | No storage |

## South Korea

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [File fragmentation](https://www.usenix.org/system/files/fast24-jun.pdf) FAST 2024 | Jun, SKKU and Samsung | T | Fragments that land on the same flash chips read slowly: up to 27 % slower on SATA, 79 % on NVMe. Deep queues do not hide it | Made artificially |
| [Zoned UFS](https://csl.snu.ac.kr/papers/fast26.pdf) FAST 2026 | Kim, SK hynix, Google, SNU | T | Phones keep about 1 MB of the flash map in memory, so reads that jump through a large file get slower. Above 128 KB the effect shrinks | Mostly curves |
| [Read retry](https://arxiv.org/abs/2104.09611) ASPLOS 2021 | Park, ETH Zürich, SNU, Kyungpook | T | Old data needs repeated sensing: after six months half of the pages needed seven tries or more | Bare chips, aged by heat |
| [STRAW](https://arxiv.org/abs/2501.02517) 2025 | Chun | T | Reading disturbs neighbours. The worst case bears 400,000 reads of its block | Savings simulated |
| [DUAL-BLADE](https://discos.sogang.ac.kr/file/2026/intl_conf/ICDCS_2026_B_Jeong.pdf) ICDCS 2026 | Jeong, Sogang, Samsung | T | Passing the file system by is worth 3 % of latency at 128 KB; most of the gain is avoiding the page cache | Needs a raw partition |
| [Layered Prefill](https://arxiv.org/abs/2510.08055) MLSys 2026 | Lee, SNU | T | One token uses 6 % of Qwen3's experts, 512 tokens use 98 %. Loading layer by layer reads 39 % less | GPU memory |
| [SpecMoE](https://arxiv.org/abs/2604.10152) DAC 2026 | Bang, KAIST, UNIST | T | Drafts with resident experts only: 2.25 times with an SSD. **Loses to a cache at batch size 1** | |
| [ELMoE-3D](https://arxiv.org/abs/2604.14626) 2026 | Choi, KAIST, GIST, Samsung | T | Drafts from the upper bits of the weights | Simulated memory |
| [Rethinking I/O caching](https://www.mdpi.com/2227-7390/13/22/3689) 2025 | Kim, Ewha | T | Weights are read in loops, so pinning beats LRU | Simulated |

## Japan

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [Distributed Prompt Caching](https://arxiv.org/abs/2602.22812) EuroMLSys 2026 | Matsutani, Keio | T | Saves the state of llama.cpp: first token after 0.87 instead of 12.59 s on a Pi Zero 2W | Slower over Wi-Fi on a Pi 5 |
| [Bit flips in shared KV blocks](https://arxiv.org/abs/2604.17249) 2026 | Yamamoto, Institute of Science Tokyo | T | A flipped bit mostly gives plausible, wrong text. SHA-256 per block found 120 of 120 | Faults were injected |
| [Expert tiering](https://arxiv.org/abs/2612.15161) 2026 | Nishiuchi | T | Prefetching raises traffic; with a quarter of the experts in memory this cancels the gain | |
| CLAP, [IPSJ 241056](https://ipsj.ixsq.nii.ac.jp/records/241056) 2024 | Suzuki, Kioxia | A | Polling and light threads for flash, up to 50 % more throughput | Databases, small reads |
| [AIFV codes](https://arxiv.org/abs/1507.08733) 2015 | Yamamoto, Tokyo | T | Beat Huffman codes | Cannot beat entropy |

## USA and Canada

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [ZipNN](https://arxiv.org/abs/2411.05239) 2025 | Hershcovitch, IBM, MIT, Boston, Dartmouth | T | 16-bit files shrink well; GGUF files do not | One sentence about GGUF |
| [LazyWeights](https://arxiv.org/abs/2611.17108) 2026 | Sanyal, Austin | T | Quantises so that the codes compress: 6 to 31 % smaller at equal quality | Needs new model files |
| [WiSP](https://arxiv.org/abs/2606.21868) 2026 | Zhang, Nokia | T | Moves memory between KV cache and experts while running: up to 1.19 times over the best fixed split, same output | GPU |
| [VAMP](https://arxiv.org/abs/2609.13537) 2026 | Kim, San Diego | A | The same idea on servers: p90 of the first token 26 to 1.1 s | Tokens 31 % slower |
| [Speculating Experts](https://arxiv.org/abs/2603.19289) 2026 | Madan, Maryland | T | Overlap saves at most the smaller of copy and compute time per layer | Not exact |
| [Cacheable by Design?](https://arxiv.org/abs/2608.18261) and [235B on 32 GB](https://arxiv.org/abs/2612.15529) 2026 | Suram, Cumberlands | T | Negative results, announced beforehand: prefetching by topic did not help. Four tokens need 19 different experts per layer | One author |
| [GAAC](https://arxiv.org/abs/2610.38210) 2026 | Guo, Notre Dame | T | Lossless KV compression: 1.4 times for BF16, 1.1 for 8 bits | Own kernel |
| [Who owns the expert cache](https://arxiv.org/abs/2608.12103) 2026 | Si, Waterloo | T | Perfect knowledge of the next layer: +5.0 %. A real predictor: +0.3 % | One machine |
| [Bonfire](https://research.cs.wisc.edu/wind/Publications/bonfire-fast13.html) FAST 2013 | Wisconsin, NetApp | A | Fills a cold cache from a log | Servers |
| [Data corruption](https://www.usenix.org/legacy/event/fast08/tech/full_papers/bairavasundaram/bairavasundaram.pdf) FAST 2008 | Bairavasundaram, Wisconsin, NetApp, Toronto | A | 400,000 wrong checksums on 1.5 million disks in 41 months | Data centres |
| [Prefetching and caching](https://homes.cs.washington.edu/~karlin/papers/sigmetrics.pdf) 1995 | Cao, Princeton | T | Never evict what is needed sooner than what you fetch | Knows the future |

## Russia and Eastern Europe

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [MoE with offloading](https://arxiv.org/abs/2312.17238) 2023 | Eliseev, MIPT, Yandex | T | Loading one or two likely experts early, on top of LRU: 5 to 34 % | RAM to GPU |
| [SpecExec](https://arxiv.org/abs/2406.02532) 2024 | Svirschevski, Yandex, HSE | T | Large draft trees: 8.9 times for a dense model, 3.5 for Mixtral | RAM to GPU |
| [AQUA-KV](https://arxiv.org/abs/2501.19392) 2025 | Shutova, HSE, Yandex | T | KV cache in 2 to 3 bits with little loss | Changes the output |
| [Fuzzing llama.cpp](https://github.com/ispras/oss-sydr-fuzz/tree/master/projects/llama.cpp) 2026 | ISP RAS | T | Eight targets; led to fixes [29384](https://github.com/ggml-org/llama.cpp/pull/29384), [29382](https://github.com/ggml-org/llama.cpp/pull/29382) and [32551](https://github.com/ggml-org/llama.cpp/pull/32551) | |
| [Models on CPUs](https://ceur-ws.org/Vol-4164/paper11.pdf) 2025 | Malakhov, Glushkov Institute, Ukraine | T | Hyper-threading adds 10 % at most and sometimes costs | No MoE |
| [Efficiency of ANS](https://arxiv.org/abs/2201.02514) 2022 | Kosolobov, St Petersburg, Ural | T | The coder loses almost nothing. If data does not shrink, the data is the limit | Theory |

Nothing on streamed experts from Poland, Czechia, Hungary, Romania, the Baltics, Belarus or Kazakhstan turned up.

## Europe, Israel, Türkiye

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [REAP](https://arxiv.org/abs/2101.09355) 2021 | Ustiugov, Edinburgh, EPFL | T | Records which pages a start touches and reads them at once: 3.7 times faster | Server functions |
| [ServerlessLLM](https://arxiv.org/abs/2401.14351) OSDI 2024 | Fu, Edinburgh | R | Direct reads of 16 MB, staged: loads 3.6 to 8.2 times faster | Loads everything |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) 2024 | Xue, Edinburgh | R | Matches the history of experts with earlier requests | RAM to GPU |
| [PACER](https://arxiv.org/abs/2612.02987) 2026 | Oliveira, Huawei Zürich, ETH | R | Prefetches only with idle bandwidth; that step alone gives at most 7 % | Simulated flash |
| [HBFetch](https://arxiv.org/abs/2612.17137) 2026 | Atassi, Oxford | R | The gain ends when a transfer takes longer than a layer | Simulated |
| [AdapLLM](https://arxiv.org/abs/2612.22987) 2026 | Luo, St Andrews | R | Reads later layers while computing, and removes I/O threads that slow computing: 2.0 times | Dense, changes the output |
| [io_uring for databases](https://arxiv.org/abs/2512.04859) 2025 | Jasny, Darmstadt, Munich | R | Replacing the calls gives 6 %, a new design up to 2 times | Eight fast SSDs |
| [Layered LRU](https://arxiv.org/abs/2509.02408) 2025 | Angelopoulos, CNRS, Lyon | R | Theory of caches for layers: a fixed share per layer can be 3 times worse | |
| [KVSwap](https://arxiv.org/abs/2511.11907) 2025 | Zhang, Leeds | R | A KV cache on eMMC works only if few entries are read | Changes the output |
| [KV retention](https://github.com/aFEeki/unikv-measurement) 2026 | Ekinci, Sabancı, Türkiye | R | A second store in the same memory is slower than simply a larger cache | One laptop |
| [Loading models safely](https://arxiv.org/abs/2509.06703) 2025 | Digregorio, Milan | R | Six new holes in model loaders; scanners miss attacks | |

## India, Singapore, Gulf, Africa, Latin America, Oceania

| Work | Who | Read | Finding | Limits |
|---|---|---|---|---|
| [ExpertFlow](https://arxiv.org/abs/2410.17954) 2024 | He, A\*STAR, NTU, Singapore | R | Grouping tokens by experts gives 3 to 17 % | GPU |
| [DAOP](https://arxiv.org/abs/2501.10375) 2025 | Zhang, NUS, Singapore | R | Runs predicted experts early | One test fell from 59 to 34 % |
| [Shannon-bound coding](https://arxiv.org/abs/2606.15789) 2026 | Tan, NUS, HUST, ETH | T | Some 4-bit formats lie 1.1 to 1.3 times above their entropy | GPU, not GGUF |
| [FlexInfer](https://arxiv.org/abs/2503.03777) 2025 | Du, CityU Hong Kong, MBZUAI, UAE | R | Direct reads ahead of time, same locked share per layer: 4 to 12 times over `mmap` | Dense |
| [Write, Return, Reserve](https://arxiv.org/abs/2612.02487) 2026 | Kethisvarasuthan, IIT Colombo, Sri Lanka | T | After 100 tokens 99.4 % of llama.cpp's KV memory for 16k tokens had never been written | Patches llama.cpp |
| [Memory tiers](https://sol.sbc.org.br/index.php/sscad/article/view/46650) 2026 | Cattai, UNESP, Brazil | A | KV cache in slow memory: 4 % slower at first, 47 % with long text | Dense |
| [Models on a Pi 4B](https://sol.sbc.org.br/index.php/sscad/article/view/46664) 2026 | Silva, UFRPE, Brazil | A | 630 requests; most to the largest model timed out | Fits in RAM |
| [Single-board computers](https://arxiv.org/abs/2511.07425) 2025 | Nguyen, BillulloNex, UTS Australia | R | 25 models; four big cores are best | No storage data |

Nothing on our question turned up from New Zealand, Indonesia, Egypt, Bangladesh, Nigeria, Kenya or Mexico, and only titles from India,
Saudi Arabia, Iran, Malaysia, Thailand, Vietnam, Pakistan, South Africa, Argentina and Chile.

## Programs, not papers

- [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) is close to Lithium, with changes in ggml. Overlap helps with a warm cache on a phone (3.47 to 3.98 tokens/s)
  and **hurts without one** (1.71 to 1.27). Two readers were best on UFS for blocks of 4 MiB.
- [ds4](https://github.com/antirez/ds4/commit/a8047900c) waits per tensor as we do now and gains about 3 %. We measured 4 %.
- llama.cpp: [#35007](https://github.com/ggml-org/llama.cpp/pull/35007) reads ahead for prompts, +22 %; [discussion 23324](https://github.com/ggml-org/llama.cpp/discussions/23324): overlap gives 9 to 30 %,
  most at 75 % hits; [#34233](https://github.com/ggml-org/llama.cpp/issues/34233): six guesses help 6 %, ten hurt.
- [flash-moe](https://github.com/danveloper/flash-moe) tried many ideas. Guessing from the last token cost 18 %, compression 13 %.
- [lcmoe](https://github.com/LordVennin/lcmoe) compressed OLMoE: 1.044 times for Q4_K. Experts have nothing in common that could be stored once.

## Where sources disagree

- **Compression of 4-bit weights.** SSD-LLaMA saves 33 %, [Rothstein](https://ijcaonline.org/archives/volume187/number120/rotem-ijca-2026-a71cdd2650e6.pdf) finds a ceiling of 7.6 % for Q4_K tensors, lcmoe reached 4 %. We counted Granite's codes with
  [`lab/entropy.py`](../../lab/entropy.py) and side with the latter two. SSD-LLaMA does not name its model; perhaps weights trained in 4 bits behave differently.
- **Which core should read?** SJTU says a big one, Central South a little one. We have no phone to ask.
- **How many readers?** One to four, depending on device and block size. We keep four until we can measure.
- **Does overlap help?** Only if hits leave something to compute while reading. That explains all results above.

## Not worth trying

Reading ahead with storage that is already busy; coding differences between experts or layers; a KV cache on disk for every token; lossless KV
compression in RAM; raw access to the SSD; guessing tokens to save reads for one user.

## Not tried yet

- Try reader counts and block sizes on the phone at the first start.
- Old files may read slower than fresh ones (see fragmentation and read retry). Lithium could tell the user.
- A checksum per expert, so that a bad read becomes an error instead of a wrong answer.
- Fuzz the whole path from file to first token, not only our parser.
- Save the list of cached experts, to start warm. We expect at most 2 to 3 seconds on our disk.
- Stop drafts by the bytes they would read, not by time.

## What we could not reach

CNKI, CQVIP and Ruan Jian Xue Bao (China); RISS, DBpia and KCI (Korea); parts of IPSJ (Japan); CyberLeninka and eLibrary (Russia); TRDizin, and no
search in the thesis centre of YÖK (Türkiye); ACM full texts; OpenAlex after its daily limit. Theses and domestic conferences are therefore thin,
above all for China, Korea and Russia. "Nothing turned up" means that our searches did not find it, not that it does not exist.
