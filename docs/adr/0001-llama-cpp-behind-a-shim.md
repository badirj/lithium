# 1. llama.cpp behind a small C++ shim

**Context.** Writing competitive kernels for every CPU and GPU would take years. llama.cpp has them,
but its API changes often and its structs are passed by value.

**Decision.** Pin llama.cpp as an unmodified submodule. `shim.cpp` exposes about twenty C functions
with our own structs. Rust never sees a llama.cpp type, and there is no generated binding.

**Consequences.** An update means fixing one C++ file, and the compiler finds the places. We cannot
use a feature before the shim exposes it. Staying unmodified also has a price: see the load time of
streamed models in [the architecture](../architecture.md).
