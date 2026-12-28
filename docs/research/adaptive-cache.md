# An adaptive expert cache

*Technical report, December 2026. Code, experiments and text by the Lithium project, written with an AI assistant (Claude Code). Not peer-reviewed.*

**Question.** Can a cache for the experts of a mixture-of-experts (MoE) model adapt itself to the model and the text, without
changing the output, and win more than its own decisions cost?

**Answer.** Yes, but not in the way we expected.

- The new policy has **6 to 14 % fewer misses** than our old one (LFRU) on the average of each of six models, and fewer in all 72 test cases.
- Choosing among known policies while running, the usual meaning of "adaptive", gave less than a better estimate did.
- Learning the weights of that estimate online was **no better than constants** that were learned once on another model.
- Over half of the gain comes from a simple correction: **a prompt of 100 tokens is 100 uses, not one**.
- The one thing worth learning while running is **whether prompts say something about answers**. It differs between models and loads, but adds only about 0.5 points.
- In real chats on a desktop with a SATA disk: 8 to 9 % fewer bytes read and 5 to 8 % less time for generating, with identical answers. On hosted Linux machines: 5 to 9 % fewer bytes.
- The gap to the theoretical optimum stays wide: about a fifth of it is closed.

## 1. The problem

Each layer of an MoE model chooses a few of its experts for every token, for example 8 of 64. If they do not all fit in memory,
the missing ones are read from storage, which dominates the time ([measurements](../benchmarks/README.md#expert-streaming)). A cache
policy decides which expert leaves when room is needed. It cannot change the output: every expert that the model chooses is loaded. So
a policy is judged by its misses, its bytes read, and the time it takes to decide.

Two properties make this unlike a web or disk cache:

1. *Layers run in a cycle.* After a use, an expert cannot be needed again before all other layers have run. LRU evicts exactly
   the layer that comes next; with a small cache it never hits.
2. *Every outcome is visible.* The model's choices do not depend on what is cached. Each visit of a layer therefore shows for all experts,
   cached or not, whether they were needed. One can replay any policy on the side. Bandit algorithms pay for exploration
   because they see only the outcome of the arm they pulled; here there is nothing to explore.

## 2. Related work

T: we read the text, S: a summary of it, A: the abstract, C: code or notes in a repository.

| Work | What it does | What it means here |
|---|---|---|
| ARC [1], LeCaR [2], LRFU [3], S3-FIFO [4] | Classic adaptive or decaying caches. LRFU is the family that LFRU belongs to; its authors already saw that the best decay depends on the cache size | Baselines. All of them assume single, independent requests |
| Gramacy et al. 2002 [5] | Imaginary caches and online weights. Following the best policy without moving data was worse than the best fixed one | A warning against switching |
| moeStream [6] C | Replays recent routing over several half-lives and switches if it pays. Found no better policy than its default | Closest to "tune yourself"; so online tuning of a half-life is not new |
| MoE-Infinity [7] A, and studies in its repository [8] C | LCNU: evict the longest expected wait. CostFit and FOLLOW: choose between LCNU and S3-FIFO with imaginary caches | The strongest rivals. We take the idea of the expected wait from here |
| Fate [9] T | ARC per layer for experts | Baseline ARC |
| Ferry [10] T | Decayed use in which a prompt counts by how many of its tokens used an expert | Closest to our weighting of prompts. The strength is a constant |
| FlashMoE [11] T, CECAR [12] T | Small networks that imitate the optimum | CECAR reports that FlashMoE's network fails on other data than it was trained on |
| Bacon et al. [13] T | Learned scorers end up close to decayed frequency and close 25 to 33 % of the gap from LRU | Suggests that little is hidden in the past. Their code is public |
| Dong et al. [14] A | Routing is mostly predictable one token ahead and hardly 64 tokens ahead | Explains the wide gap that remains |
| Zhang et al. [15] T | Rules for simulating expert caches, and how to get them wrong. Changing the topic matters little | We follow the rules, see section 4. Their "LFRU" is another policy than ours |
| SpecMD [16] T, EdgeMoE [17] T, DALI [18] T, HybriMoE [19] T | Evict by layer order, frequency, windows, router scores | The layer distance is common knowledge since EdgeMoE |
| HOBBIT [20] T | Mixed precision for missing experts | Changes the output, so not comparable |
| PowerInfer-2 [21] T | Measured flash of phones: large blocks, few I/O threads | Bytes matter more than requests |
| MoE-CORE [22], Rimuru [23], APEX [24, 25], Mira [26], COPE [27], AdaOffload [28], MoE-SpAc [29], all T | Balance memory between experts and other data, or prefetch | Other questions; useful for later |
| MatMul-free LM on neuromorphic hardware [30] | Models without matrix products | No cache question. We read the preprint; the journal text was not reachable. [Notes](ternary-and-matmul-free.md) |

We also searched for Chinese work on online or bandit methods for expert caches and found none, but CNKI, theses and Baidu Scholar were not reachable, so
this says little. Two things we did not find anywhere: a published comparison of ARC, LeCaR and expert-specific policies on one set of MoE traces under
the rules of [15], and a cache that learns whether prompts are worth counting. Absence from our search is not proof of novelty.

## 3. The policy

For every expert, estimate the number of layer steps until it is needed, and evict the largest:

```
wait = d + L · (1 − p) / p
```

`L` is the number of layers and `d` the steps until the expert's layer runs again, which is known. If each run of the layer chose the expert with
chance `p`, independently, it would on average be passed over `(1 − p) / p` times first. This form is LCNU's [8]. The difference is how `p` is
estimated:

```
logit(p) = 0.12 · logit(r₁) + 0.23 · logit(r₁₆) + 0.34 · logit(r₆₄) + 0.20 · logit(r₂₅₆)
```

`r_h` is the share of tokens that used the expert, where a token loses half of its weight every `h` tokens. A prompt of `n` tokens counts as `n` visits
with the average use of the prompt, because the cache is only asked once per batch.

**The part that adapts.** All rates are kept twice, with and without prompts. When a single token arrives, both estimates are
scored by their log loss on all experts of the layer. The difference is summed, and old differences fade (half after 2,000 layer visits).
The estimate that is ahead decides. No imaginary caches are needed.

**Cost.** About 100 bytes per expert (77 KB for 768 experts) and 0.4 to 0.7 s of deciding in runs of one and a half to seven minutes. The policy took 1 to 8 % of the disk time that it saved, LFRU's own cost included.

## 4. Protocol

- **Models.** Granite 3.1 1B (24 layers × 32 experts, 8 used), Granite 3.1 3B, Granite 4.0 H Tiny, OLMoE 1B-7B (16 × 64, 8 used), gpt-oss 20B (24 × 32, 4 used),
  Qwen3 30B-A3B (48 × 128, 8 used), all as published 2 to 4-bit GGUF files, pinned by checksum.
- **Loads.** 40 chats with two questions each, answers of up to 64 tokens, greedy. `phases`: MT-Bench questions sorted by topic. `mixed`: the
  same questions shuffled. `languages`: Belebele passages with instructions in blocks of five languages. The cache survives between chats.
- **Two halves.** Questions with odd numbers for tuning, with even numbers for judging.
- **No future.** A policy is called with one visit at a time. Bounds that do know the future are marked.
- **Capacity** is a share of *all* experts of the model. Our older scripts used the experts that occurred in the trace. The error was small here
  (767 or 765 of 768 occurred, up to 0.2 points of hit rate), but gpt-oss used only 749 of 768 on one load.
- **A layer is one request.** Its experts are looked up together and never evict each other.
- **Counting starts when the cache is full**, for all policies at the same visit.
- **Rivals** were written from their papers or code. LCNU and FOLLOW were compared line by line with the repository at a fixed commit, and LCNU also runs in
  the variant that ignores prompts, which is stronger on most of these loads.
- **The engine's own code was checked** against an independent version in Python (`lab/cache.py`): equal hit rates to nine decimals.

## 5. Results in simulation

Change in misses against LFRU in percent, mean of all test loads and of caches of 20, 35, 50 and 70 %. Lower is better. *Worst case* is the
worst of the 72 combinations.

| Policy | Granite 3.1 1B | Granite 3.1 3B | Granite 4.0 H Tiny | OLMoE 1B-7B | gpt-oss 20B | Qwen3 30B-A3B | Mean | Worst case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Forecast (new default) | -5.6 | -6.7 | -14.0 | -9.2 | -9.2 | -11.7 | -9.4 | -2.4 |
| Forecast, prompts always count | -5.6 | -6.6 | -13.9 | -9.1 | -7.2 | -10.6 | -8.8 | -2.0 |
| Forecast, weights learned online | -5.8 | -6.5 | -13.2 | -8.9 | -6.6 | -9.0 | -8.3 | 0.0 |
| Half-life chosen by shadow caches | -2.6 | -2.9 | -13.2 | -6.7 | -5.6 | -10.5 | -6.9 | +2.2 |
| LFRU, prompts per token | -2.1 | -2.6 | -11.0 | -5.7 | -3.2 | -7.1 | -5.3 | +2.9 |
| LFRU (old default) | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 |
| LCNU, without prompts | -0.9 | -2.4 | +6.7 | -1.5 | -3.2 | +3.0 | +0.3 | +48.7 |
| LCNU | +0.9 | +1.3 | +5.4 | +4.2 | +1.5 | +4.0 | +2.9 | +26.4 |
| FOLLOW | +1.1 | +1.5 | -1.5 | +1.2 | +0.6 | -0.7 | +0.3 | +11.4 |
| S3-FIFO | +19.6 | +16.2 | +0.9 | +6.3 | +7.8 | +2.6 | +8.9 | +27.0 |
| LeCaR | +19.6 | +14.2 | +1.2 | +8.8 | +5.1 | -2.6 | +7.7 | +27.6 |
| ARC | +46.2 | +34.8 | +17.2 | +19.8 | +28.2 | +22.0 | +28.0 | +63.9 |
| LRU | +51.8 | +32.9 | +18.1 | +20.7 | +30.0 | +23.5 | +29.5 | +75.6 |
| LFU | +13.1 | +14.4 | +81.0 | +34.2 | +33.4 | +40.2 | +36.1 | +173.7 |
| Bound: best half-life per topic | -0.7 | -0.7 | -4.9 | -2.5 | -3.7 | -6.6 | -3.2 | +0.0 |
| Bound: Belady | -39.6 | -42.8 | -52.6 | -46.9 | -47.9 | -52.2 | -47.0 | -24.4 |

![Change in misses by policy](adaptive-cache-policies.svg)

![Misses by cache size](adaptive-cache-sizes.svg)

**Where does the gain come from?** Counting the tokens of a prompt, with LFRU otherwise unchanged, gives 5.3 of the 9.4 %. Four half-lives and the layer distance bring it to 8.8, and the choice about prompts to 9.4.
On the tuning data, the forecast closed 14.6 % of the gap, without the layer distance 10.6 %, and with prompts counted once 8.9 %.

**When does adapting pay?** Switching the half-life at every change of topic, *with knowledge of the future and at no cost*, would save 3.2 % of the misses on average, and 0.7 to 6.6 % by model. (These bounds count a prompt once, as LFRU does.)
A controller cannot reach such a bound.

Prompts are the other thing that could be adapted. Change in misses of the forecast in percent, by how many tokens a prompt counts for at most:

| Prompt counts as | Granite 3.1 1B | Granite 3.1 3B | Granite 4.0 H Tiny | OLMoE 1B-7B | gpt-oss 20B | Qwen3 30B-A3B | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| nothing | -4.0 | -5.4 | -6.7 | -6.9 | -8.1 | -6.0 | -6.2 |
| at most 32 tokens | -5.2 | -6.3 | -11.7 | -8.5 | -9.1 | -11.3 | -8.7 |
| at most 64 tokens | -5.4 | -6.5 | -12.9 | -9.0 | -8.6 | -11.4 | -9.0 |
| all its tokens | -5.6 | -6.6 | -13.9 | -9.1 | -7.2 | -10.6 | -8.8 |
| **learned while running** | -5.6 | -6.7 | -14.0 | -9.2 | -9.2 | -11.7 | -9.4 |

On the `languages` load of gpt-oss, counting prompts gives -6.9 % and ignoring them -11.1 %. On its `mixed` load it is the other way round, -7.7 against -5.4 %.
Learning is as good as or better than every constant in this table, on every model. **But the extra gain is small:** 0.6 points over always counting, and 0.4 over
the best constant, which we could only pick after seeing this table. We keep it because it costs little and needs no choice for a new model.

**Is it chance?** The intervals below draw whole chats again (10,000 times), because neighbouring tokens are not independent.

Change in misses in percent at a cache of 50 %, with 95 % intervals:

| Model | `phases` | `mixed` | `languages` |
|---|---:|---:|---:|
| Granite 3.1 1B | -6.7 (-7.7 to -5.1) | -7.5 (-8.4 to -6.1) | -6.4 (-7.0 to -5.6) |
| Granite 3.1 3B | -7.0 (-7.8 to -5.7) | -7.9 (-8.8 to -6.6) | -7.6 (-8.3 to -6.8) |
| Granite 4.0 H Tiny | -7.9 (-9.5 to -6.2) | -9.2 (-11.3 to -7.0) | -16.5 (-17.6 to -15.4) |
| OLMoE 1B-7B | -8.6 (-9.8 to -7.1) | -9.2 (-10.5 to -7.7) | -10.2 (-11.1 to -9.5) |
| gpt-oss 20B | -6.3 (-7.3 to -5.2) | -6.7 (-8.5 to -4.9) | -9.6 (-10.5 to -9.0) |
| Qwen3 30B-A3B | -15.4 (-16.7 to -13.9) | -14.9 (-16.8 to -12.8) | -17.4 (-18.4 to -15.9) |

**Changing memory.** Taking away 40 % of the cache and giving it back every 10,000 visits (`mixed` loads, caches of 35, 50
and 70 %) shrinks the gain from 9.6 to 7.9 %, and the forecast stays ahead of LFRU in all 18 cases, by at least 3.6 %. LRU has 22 % more misses than LFRU here.

## 6. Results in real chats

`scripts/compare_policies.py` runs the same chats with both policies in alternating order. All answers were identical.

| Machine | Model, cache | Hits | Read | Decode s, LFRU | Decode s, forecast | Change | Deciding s, LFRU | Deciding s, forecast |
|---|---|---|---|---:|---:|---:|---:|---:|
| Desktop, i5-10400F, SATA SSD | Granite 3.1 1B, 550 MiB | 93.3 → 93.8 % | 13.8 → 12.6 GB (-8.2 %) | 78.0 / 76.4 | 72.2 / 72.8 | -5.4 % | 0.30 / 0.30 | 0.44 / 0.43 |
| Desktop, i5-10400F, SATA SSD | Granite 3.1 1B, 400 MiB | 80.7 → 82.5 % | 39.2 → 35.7 GB (-8.8 %) | 197.6 / 197.7 | 182.6 / 183.2 | -7.6 % | 0.50 / 0.51 | 0.69 / 0.70 |
| GitHub-hosted x86-64 | OLMoE 1B-7B, 1200 MiB | 56.0 → 59.7 % | 182.5 → 167.0 GB (-8.5 %) | 369.2 / 571.9 | 334.8 / 334.7 | -9.3 % | 0.27 / 0.32 | 0.41 / 0.42 |
| GitHub-hosted x86-64 | OLMoE 1B-7B, 1900 MiB | 75.7 → 77.0 % | 100.9 → 95.3 GB (-5.5 %) | 189.5 / 189.7 | 177.6 / 177.5 | -6.3 % | 0.40 / 0.39 | 0.54 / 0.54 |
| GitHub-hosted ARM64 | OLMoE 1B-7B, 1200 MiB | 57.2 → 60.3 % | 177.6 → 164.5 GB (-7.4 %) | 356.5 / 509.2 | 327.4 / 327.4 | -8.2 % | 0.28 / 0.28 | 0.42 / 0.42 |
| GitHub-hosted ARM64 | OLMoE 1B-7B, 1900 MiB | 75.9 → 77.1 % | 100.0 → 94.7 GB (-5.4 %) | 186.9 / 187.2 | 176.0 / 176.6 | -5.8 % | 0.26 / 0.25 | 0.41 / 0.39 |

With 1,200 MiB, the last LFRU run on both hosted machines waited 1.5 to 1.6 times longer for the disk than the first one, for the same bytes. Hosted disks
change speed, so the column *Change* compares the faster run of each policy, and the bytes are the safer number.

An earlier version of the forecast, without the choice about prompts, ran on the same hosted machines with ten chats and four rounds: 8 % fewer bytes
with 1,900 MiB, and there too the disk became up to 1.7 times slower during the test.

## 7. What did not work

| Tried | Result |
|---|---|
| ARC, LeCaR, S3-FIFO as they are | Mostly worse than LFRU. ARC and LRU suffer from the cycle of layers |
| FOLLOW, which switches between two policies | About equal to LFRU here. It was made for generation without prompts |
| Choosing the half-life with imaginary caches | A real gain, but smaller than the forecast, and it needs six imaginary caches |
| Learning the weights online | Beat LFRU, but not the constants from another model; worse on Qwen3 and gpt-oss. It lowers the log loss, which is not the same as misses |
| Weights for each layer | At best 0.6 points of the gap on tuning data. Not worth the state |
| A memory of which experts each *token* used before | Helped a little on tuning data (12.3 to 13.8 % of the gap), at the price of one array per word of the vocabulary. Not pursued |
| Knowing the true choices of the rest of the evaluation | A bound: LCNU improved from 0.6 to 8 % of the gap. Predicting the next layers can therefore not do much for eviction |
| Limiting how many tokens a prompt counts for | The best limit was different for each model, which led to the part that adapts. A limit of 64 comes close, see section 5 |

## 8. Mistakes we made

- LCNU's first version here ignored when an expert was first seen, and FOLLOW compared its caches too often. Both were corrected after the first
  round. Their numbers hardly changed. The variant without prompts was missing and *did* change the picture: it beat our method on one load.
- In the first timed run, 300 MiB saved only 1.5 % of the reads. A simulation of the same five chats agreed with the engine: the long half-lives
  need some hundred tokens before they help. Short sessions gain less than the table says.
- An earlier study of ours dropped the expected wait because it gained one point on one text. It had no prompts in it.
- A draft of this report said that prompts mislead on one load of gpt-oss only. When we checked it, ignoring them was slightly better on a second one.

## 9. Limits

- 40 chats per load, answers of 64 tokens, two sources of questions. `phases` and `mixed` contain the same questions.
- The second round was designed after seeing the first test results. Only Granite 4.0 H Tiny and two gpt-oss loads were untouched when the final method was fixed. The
  other numbers of the final method are therefore slightly optimistic in principle; on the untouched data the result was the same or better.
- One session at a time. With several, their experts mix.
- Real speed was measured on one desktop and on hosted virtual machines, with two models. **No phone was measured.** Faster storage makes every miss cheaper and the gain smaller.
- We adapt to the model and the text. Adapting to the *storage*, such as the number of reads at once, was not studied. Our probes show that it can
  matter: four reads at once were 3.5 times faster than one on a hosted Mac, and between 0.3 and 8.6 times as fast on hosted Linux machines, whose disks are too
  unsteady to draw conclusions from.

## 10. Repeat it

```sh
python scripts/fetch_chats.py -o chats
lithium moe trace granite-1b-moe -o g1-mixed-test.txt --chats chats/mixed-test.jsonl --routing-only --context 4096
CHATS=1 cargo run --release -p lithium-moe --example adaptive -- --set final2 --sizes 20,35,50,70 g1-*-test.txt > test.tsv
python scripts/plot_adaptive.py test.tsv .
python scripts/compare_policies.py --lithium target/release/lithium --model granite-1b-moe --chats chats/mixed-test.jsonl --caches 550M -o real.json
```

The traces of the larger models come from the workflow `Experiments`, choice `routing`. Raw results:
[`adaptive-cache-*`](../../benchmarks/results).

## 11. The frozen plans and what became of them

The plans are copied unchanged from the commits that preceded the test data (`b44cd19`, `989a6eb`).

### First plan

Written on 2026-12-28, after tuning on three loads of one model (Granite 3.1 1B, questions with odd numbers) and before
any test trace was evaluated. The code is [`examples/adaptive`](../../crates/lithium-moe/examples/adaptive), `--set final`.

**Test data.** The questions with even numbers, three loads (`phases`, `languages`, `mixed`), on Granite 3.1 1B and four models
that had no part in tuning: Granite 3.1 3B, OLMoE 1B-7B, gpt-oss 20B, Qwen3 30B-A3B. Cache sizes of 20, 35, 50 and 70 % of all
experts of the model.

**Measure.** Misses against today's LFRU (decayed use rate, half-life 16), counted from the moment the cache is full.

**Expectations, and what refutes them.**

1. *Choosing a half-life is not worth a controller.* Refuted if the best half-life for each part of a load, chosen with
   knowledge of the future, closes more than 5 % of the gap to Belady's optimum on the average of any model.
2. *A learned forecast of the next use beats LFRU and is not worse than LCNU and FOLLOW*, the best published rivals we found.
   Refuted if the average over any model says otherwise.
3. *Learning is needed because constants do not transfer.* Refuted if the weights learned on Granite 1B and then fixed are
   within 1 % of the learned ones on the four other models. Then the constants are simpler and win.

**Rule for the engine.** A method is built in only if it has at least 2 % fewer misses than LFRU on the average of every model, no
single case is more than 1 % worse, and in real runs its own computing time is below a tenth of the time it saves.

**Outcome of the first plan.** Expectation 1 was **refuted**: knowing the best half-life for each part would close 1.5 to 10.8 %, and more than 5 % on OLMoE, gpt-oss, Qwen3 and later Granite 4.0 H Tiny, of the gap. Expectation 2 held on four models and was **refuted**
on gpt-oss, where LCNU without prompts won (23.9 against 13.1 % on the load that was ready first). Expectation 3 was **refuted**: constants were as good or better.

### Second plan

Written on 2026-12-28 after the first round. The fixed forecast won on four models, but on one load of gpt-oss 20B LCNU without
prompt statistics was clearly better. Tuning on the odd questions of all five models led to `Trust in prompts by log loss,
memory 2000`: two forecasts, one that learns from prompts and one that does not, and the one that predicted single tokens
better lately decides.

**Test data.** Granite 4.0 H Tiny (three loads), a model that nobody has looked at, and the two gpt-oss loads whose even questions were not
evaluated yet.

**Expectation.** On the average of each model it closes at least as much of the gap as the fixed forecast minus 0.5 points, and more than
LFRU and every rival from the first round. Otherwise the fixed forecast stays.

**Outcome of the second plan.** Held. Granite 4.0 H Tiny: 26.0 % of the gap against 25.8 % for the fixed forecast. gpt-oss, the two new loads: 16.5 against 14.7 %, and 10.6 % for
the best rival.

## References

1. Megiddo, Modha. ARC: A Self-Tuning, Low Overhead Replacement Cache. FAST 2003.
2. Vietri et al. Driving Cache Replacement with ML-based LeCaR. HotStorage 2018.
3. Lee et al. LRFU: A Spectrum of Policies that Subsumes the Least Recently Used and Least Frequently Used Policies. IEEE Trans. Computers, 2001.
4. Yang et al. FIFO Queues Are All You Need for Cache Eviction. SOSP 2023.
5. Gramacy, Warmuth, Brandt, Ari. Adaptive Caching by Refetching. NIPS 2002.
6. [moeStream](https://github.com/SrujanPendurthi/moeStream), `docs/self-tuning.md`.
7. Xue et al. MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache. [2401.14361](https://arxiv.org/abs/2401.14361)
8. MoE-Infinity, [cache simulator and studies](https://github.com/EfficientMoE/MoE-Infinity/tree/3270651685ecaacf9ce827affd08634c8e89d171/benchmarks/cache_simulator), Apache-2.0. We wrote our own versions from the descriptions; no code was copied.
9. Fang et al. Fate: Fast Edge Inference of Mixture-of-Experts Models via Cross-Layer Gate. [2502.12224](https://arxiv.org/abs/2502.12224)
10. Tang et al. Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading. [2612.14885](https://arxiv.org/abs/2612.14885)
11. Kim et al. FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement. [2601.17063](https://arxiv.org/abs/2601.17063)
12. Kim et al. CECAR: Cache & Expert Co-Aware Routing. [2611.20119](https://arxiv.org/abs/2611.20119)
13. Bacon et al. Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading. [2611.15842](https://arxiv.org/abs/2611.15842)
14. Dong et al. How Predictable Is Expert Routing in MoE Models? [2612.13265](https://arxiv.org/abs/2612.13265)
15. Zhang et al. Reproducible Evaluation of MoE Expert Caching. [2608.07911](https://arxiv.org/abs/2608.07911)
16. Hoang et al. SpecMD: A Comprehensive Study On Speculative Expert Prefetching. [2602.03921](https://arxiv.org/abs/2602.03921)
17. Yi et al. EdgeMoE. [2308.14352](https://arxiv.org/abs/2308.14352)
18. Zhu et al. DALI: A Workload-Aware Offloading Framework. [2602.03495](https://arxiv.org/abs/2602.03495)
19. Zhong et al. HybriMoE. [2504.05897](https://arxiv.org/abs/2504.05897)
20. Tang et al. HOBBIT. [2411.01433](https://arxiv.org/abs/2411.01433)
21. Xue et al. PowerInfer-2. [2406.06282](https://arxiv.org/abs/2406.06282)
22. Yang et al. MoE-CORE. [2610.01950](https://arxiv.org/abs/2610.01950)
23. Fang et al. Rimuru. [2610.40305](https://arxiv.org/abs/2610.40305)
24. Kanani et al. APEX: Adaptive Expert Prefetching. [2608.11688](https://arxiv.org/abs/2608.11688)
25. Lv et al. Efficient CPU-GPU collaborative MoE inference via Adaptive Expert Assignment. [2610.23006](https://arxiv.org/abs/2610.23006)
26. Yadav et al. Mira. [2609.38090](https://arxiv.org/abs/2609.38090)
27. Zhang et al. COPE. [2610.33404](https://arxiv.org/abs/2610.33404)
28. Zheng et al. Multi-GPU MoE Inference with Adaptive Expert Offloading. [2611.10219](https://arxiv.org/abs/2611.10219)
29. Li et al. MoE-SpAc. [2603.09983](https://arxiv.org/abs/2603.09983)
30. Zhu et al. Scalable MatMul-free Language Modeling. [2406.02528](https://arxiv.org/abs/2406.02528)
