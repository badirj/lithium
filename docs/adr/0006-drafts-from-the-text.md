# 6. Drafts come from the text, and a gate decides whether to use them

**Context.** One evaluation of several tokens reads the weights once, so checking guessed tokens is cheap when
memory is the limit. Guesses usually come from a second model, which costs memory, the resource that
Lithium is short of. For mixture-of-experts models, more tokens also touch more experts, so guessing can lose.

**Decision.** Look up the last three (or two) tokens in the prompt and the answer so far, and guess that what
followed then follows now. If at least 16 tokens match, the answer copies a passage: the guess then has full length at once, and it
follows that passage while the text agrees. The model checks the guess. Each token is sampled from the model's own logits;
nothing is accepted because it is likely. A gate compares the time of each round with plain evaluations and pauses
drafting, for longer each time, while it does not pay. Off by default (`speculate`, `--speculate N`). Models
that cannot rewind their state, such as hybrids with linear attention, do not draft.

**Evidence.** See [benchmarks](../benchmarks/README.md#drafting-from-the-text).

**Limit.** With streamed experts, a guess can cost more reads than it saves. One model gained up to 1.4 times, another lost up
to 18 %. The gate notices late, because wrong guesses also push useful experts out of the cache. The planner warns.

**Consequences.** No second model, no extra weights; logits for the drafted positions need memory (vocabulary × 4 bytes each).
Text that repeats nothing gains nothing.

Kernels round differently for batches of another size, on x86-64 too, so a near tie between two tokens may resolve
otherwise than without drafts. Prompts have always been evaluated in batches, so this is no loss of quality, but
*because the gate uses the clock, the same greedy prompt may give two texts*. That is why drafting is off
unless asked for. Rejected drafts leave no trace; a test compares logits.
