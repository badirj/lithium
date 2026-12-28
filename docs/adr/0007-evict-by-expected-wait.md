# 7. Evict the expert with the longest expected wait

Replaces [ADR 4](0004-lfru-eviction.md).

**Context.** LFRU forgets at one speed, and it counted a prompt of 100 tokens like a single token. Other half-lives are better for
other models, sizes and texts.

**Decision.** Estimate for each expert how long it will not be needed: the known distance to the next run of its layer,
plus the expected number of rounds in which the layer does not choose it. That chance comes from use rates over four half-lives,
in which every token of a prompt counts. Two such estimates run side by side, with and without prompts, and the one that
predicted the last tokens better decides. That adds only about half a point, but spares a constant that would fit some models and not others.

**Evidence.** On test traces of six models, 6 to 14 % fewer misses than LFRU on average, and at least 2 % fewer in each of 72 cases.
In real chats with two models, 5 to 9 % fewer bytes
read and the same answers. The rule for accepting a method was written down before the test traces were read. See [the report](../research/adaptive-cache.md).

**Rejected.** Choosing a half-life or a policy with shadow caches: more state, smaller gain. Learning the weights while the model runs:
not better than constants. Neural scorers were not tested here.

**Consequences.** 100 bytes of state per expert and 20 to 40 microseconds per layer and token. ADR 4 dropped a similar idea because it
gained one point on one text; what was missing were the prompts, more half-lives and more than one model.
