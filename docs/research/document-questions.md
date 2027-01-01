# Questions about documents on a computer without a GPU

Read in December 2026 for `lithium serve --documents`. Numbers in the first two sections are the authors' claims; the last section is ours.

## The slow part is reading

A 1.5B model needed 27.8 s and a 4B model 70.9 s for one answer in a study of question answering over retrieved Russian texts that ran GGUF models on
a CPU only ([2606.30062](https://arxiv.org/abs/2606.30062)). A user waits for the prompt first, and the same passages are read again for every question. So
several works keep the state (KV cache) of a passage:

| Work | Idea | What it costs |
|---|---|---|
| [CAG](https://arxiv.org/abs/2412.15605) | Keep the state of all documents, search nothing | Everything must fit into the context |
| [TurboRAG](https://arxiv.org/abs/2410.07590) | States of passages made ahead and joined | The model has to be fine-tuned for it |
| [CacheBlend](https://arxiv.org/abs/2405.16444) | Joined, then some tokens are computed again | An approximation with a quality knob |
| [CacheClip](https://arxiv.org/abs/2510.10129), [FusionRAG](https://arxiv.org/abs/2601.12904) | Better joining | Both report clear losses for joining without correction: 15 to 17 points, and 0.14 to 0.15 F1 |
| [PerCache](https://arxiv.org/abs/2601.11553) | Several levels of caches on a phone, filled ahead | |

A state depends on everything before it. Joined states of passages that did not see each other are therefore not what the model would have computed. **We
join nothing**: each section has its own state, right after the same instructions, and a question continues from exactly one of them. That fits
[ADR 3](../adr/0003-lossless-by-default.md). The price is that an answer can only use one section.

llama.cpp can do the same with `--slot-save-path` or the experimental `--cache-disk`. We [measured both](../benchmarks/README.md#questions-about-documents).

[APRO-MoE](https://arxiv.org/abs/2612.16084) keeps experts in low precision in RAM and refines them from the disk, with large gains for prompts. The output then depends on
what was loaded. Not for us, for the same reason.

## Finding the section

A study of question answering over Turkish documents found no dense or hybrid method significantly better than plain TF-IDF over characters, while models differed a lot in
admitting that a text has no answer: 9 to 19 of 20 ([2609.28007](https://arxiv.org/abs/2609.28007)). A second model for embeddings would also take memory and reading time. So we compared methods that need none.

## What we measured

Belebele has 900 questions about 488 passages in each of 122 languages. We searched all passages of a language for each question. Half of the questions chose the
method, the other half gave these numbers: the right passage came first / was among the first three, in %.

| BM25 over | English | Turkish | German |
|---|---:|---:|---:|
| whole words | 83.6 / 90.4 | 66.2 / 78.9 | 70.7 / 79.1 |
| the first five letters of words | 84.7 / 92.2 | 77.1 / 88.7 | 78.0 / 86.7 |
| **sequences of four letters** (chosen) | 84.4 / 90.7 | 79.3 / 88.2 | 84.7 / 90.4 |
| sequences of three to five letters | 83.3 / - | 80.0 / - | 84.2 / - |

Languages that build long words gain 13 to 14 points over whole words, and English loses nothing. The passages are short and about different things; sections of one long contract
resemble each other more, so expect less there.

They do. For contracts we [measured it](../benchmarks/README.md#questions-about-real-contracts) and added windows of about 60 tokens: the score of a section is its own plus half of its best window's, each
relative to the best one. For the short passages above, that changes little (first / among the first three): English 84.4 / 91.1, Turkish 80.2 / 87.1, German 83.1 / 90.7. With the full weight,
contracts gained a little more, but these passages lost up to 2.5 points.

**Rejected: search words from the model.** Questions and contracts use different words: "when does it end" and "term". We let Qwen3.6 35B write words that a document might use, and
searched with them after three sections without an answer. In two samples of CUAD's training contracts, a right section was among six tries for 91.5 and 91.0 % of the questions, and for 91.9 and
93.2 % with the words in every search. Eight tries without the words reached 89.1 and 92.0 %, in a similar time, and need no good model: writing the words took about 7 s, in Turkish it turned
"kira süresi" (term of the lease) into "kara süresi", and models with about 1B parameters wrote nothing useful. (These samples were measured with a prototype in Python.)

The questions are Belebele ([Bandarkar et al.](https://arxiv.org/abs/2308.16884)), CC BY-SA 4.0. We do not redistribute them. To repeat the chosen row, put the original files `eng_Latn.jsonl`,
`tur_Latn.jsonl` and `deu_Latn.jsonl` in a directory:

```sh
BELEBELE=directory cargo test -p lithium-documents --release belebele -- --nocapture
```
