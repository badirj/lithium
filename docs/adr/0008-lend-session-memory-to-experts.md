# 8. Memory of a session that is not used yet belongs to the experts

**Context.** A session reserves its KV cache for the whole context, and compute buffers for its largest batch. Most of that is unused
most of the time: after 500 tokens in a context of 8192, 94 % of the KV cache is empty. Meanwhile the expert cache is too small and every token waits for
storage. A fixed split is wrong at one end of the conversation or at the other.

**Decision.** With streamed experts, the session lends its unused memory to the expert cache:

- the KV cells after the text, the compute memory that the last batch did not touch, and the part of the planner's estimate that
  the buffers did not need. 36 MiB of the sum stay back for what we cannot see;
- before each batch the cache gives back what the batch can touch, and evicts experts for it;
- the operating system gets the pages back (`DiscardVirtualMemory`, `madvise`, or a new mapping on Apple systems), only where nothing is stored.

The setting for the expert cache is thus the *smallest* size; it is reached when the context is full. Prompts may use larger steps, because their
compute memory is only borrowed. The planner picks 2048, 1024 or 512 tokens if the cache keeps its minimum size and at least as much memory as the step computes with.

**Evidence.** See [benchmarks](../benchmarks/README.md#the-same-memory-used-better). Others found the same idea on GPUs: [survey](../research/literature-by-region.md).

**Rejected.** A smaller context: the user pays when the conversation grows. Moving KV data between places: needs another attention kernel.

**Consequences.** Speed falls while a conversation grows. An error in the estimate of what a batch touches costs memory, never a result,
because discarded pages are only those without data. That needs an attention layout in which rows are cells, so flash attention must be on; otherwise nothing is lent.
