# 2. Experts live in a virtual memory arena

**Context.** Experts must be loaded between the routing decision and the matrix multiplication.
Options: `mmap` with hints, copying experts into slots and remapping indices, or giving every expert
a fixed address and committing memory on demand.

**Decision.** The third. Address space is free on 64-bit systems. The file offset and the address
agree modulo 16 KiB, so direct reads land in place.

**Alternatives.** `mmap` offers no hard limit and no say in eviction. Slots need changed graphs or
kernels. `llama_model_init_from_user` would let us place every tensor, but it creates optional
tensors that the file does not have.

**Consequences.** Works with unmodified graphs and all CPU kernels. Pages at expert borders are
shared, so up to 32 KiB per expert is overhead. GPUs cannot use the arena.
