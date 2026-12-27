# 3. Never change what the model computes

**Context.** Some published systems gain speed by running predicted or cached experts instead of the
routed ones. Their output differs from the model's.

**Decision.** Lithium's streaming is bit-identical to running in RAM, and a test compares logits. An
approximate mode would have to be requested by name and be labelled in benchmarks. Quantizing the KV
cache is lossy; it is used in the memory-saving profiles, stated in the plan, and measured.

**Consequences.** Speed under streaming is bounded by storage and hit rate. We accept that.
