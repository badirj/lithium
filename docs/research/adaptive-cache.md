# An adaptive expert cache

Can a controller that learns while the model runs beat a fixed eviction policy, without changing the output?

## Plan, frozen before the test data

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

## Second plan, frozen before its test data

Written on 2026-12-28 after the first round. The fixed forecast won on four models, but on one load of gpt-oss 20B LCNU without
prompt statistics was clearly better. Tuning on the odd questions of all five models led to `Trust in prompts by log loss,
memory 2000`: two forecasts, one that learns from prompts and one that does not, and the one that predicted single tokens
better lately decides.

**Test data.** Granite 4.0 H Tiny (three loads), a model that nobody has looked at, and the two gpt-oss loads whose even questions were not
evaluated yet.

**Expectation.** On the average of each model it closes at least as much of the gap as the fixed forecast minus 0.5 points, and more than
LFRU and every rival from the first round. Otherwise the fixed forecast stays.
