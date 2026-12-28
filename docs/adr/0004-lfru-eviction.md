# 4. LFRU is the default eviction policy

*Replaced by [ADR 7](0007-evict-by-expected-wait.md).*

**Context.** Layers run in a cycle. With LRU, a cache that holds less than one cycle evicts each
expert just before it is needed again.

**Decision.** Evict the expert with the lowest exponentially decayed use rate (half-life: 16 visits
of its layer), over all layers.

**Evidence.** On three texts and every cache size up to 90 %, it is the best online policy or within
0.6 points of it. LRU has a hit rate of 0 % at 20 % capacity, LFRU 41 to 45 %. End to end that is 39 % and
66 % more tokens per second at two cache sizes. Predicting the next use from layer order and use
rate gained at most one more point, so it was dropped. See
[benchmarks](../benchmarks/README.md#expert-cache-policies).

**Consequences.** Between 20 % and 60 % capacity, Belady's optimum is still 4 to 18 points better. It knows
the future; more history does not close that gap. One model was measured, so this needs checking on others.
