# Lab

Small tools for your own experiments. Python 3.9 or newer, no packages. Read them; they are short on purpose.

| File | What it does |
|---|---|
| [`cache.py`](cache.py) | Simulates expert caches on recorded routing. Add your own eviction policy in ten lines |
| [`compare.py`](compare.py) | Says whether a difference between two measurements could be chance |
| [`entropy.py`](entropy.py) | How far lossless compression could shrink the experts of a GGUF file |
| [`untie.py`](untie.py) | Gives a model an output matrix of its own, to test what Lithium does with such models |
| [`test_lab.py`](test_lab.py) | Checks them, and the simulator against `lithium moe simulate` |

## Three experiments to start with

**Invent an eviction policy.**

```sh
lithium moe trace granite-1b-moe -o trace.txt --text my_text.txt
lithium moe trace granite-1b-moe -o trace.txt --chats my_chats.jsonl   # or chats, one JSON object per line
python lab/cache.py trace.txt
```

Copy `Lfru` into your own file, change `score`, run again with `--policy my_policy.py:MyPolicy`. Write down
what you expect *before* you run it. Tune on one text and report another one.
The bar is `Forecast`: [how it was found](../docs/research/adaptive-cache.md), including what did not work.

`python scripts/fetch_chats.py -o chats` makes chats like those of the study. Cache sizes are a share of all experts of the model.

**Compare the quality of two models.**

```sh
python scripts/fetch_questions.py eng_Latn -o questions
lithium --json eval MODEL_A --questions questions/belebele-eng_Latn.jsonl > a.json
lithium --json eval MODEL_B --questions questions/belebele-eng_Latn.jsonl > b.json
python lab/compare.py questions a.json b.json
```

`lithium eval MODEL --text FILE` reports bits per byte, which works for any text and compares models with different
vocabularies. Lower is better.

**Compare speed or energy.** Alternate the variants (A B B A), at least five runs each, on an idle machine, then
`compare.py samples "..." "..."`. For energy, read [how to measure](../docs/research/energy.md#how-to-measure-so-that-the-number-means-something) first.

## Rules that save you from yourself

1. One change at a time, and a baseline that you ran yourself on the same day.
2. Decide what result would prove you wrong before you measure.
3. "No significant difference" does not mean "equal".
4. Keep raw data and failed attempts. Both are results.
