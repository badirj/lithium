# 5. JSON at the C boundary

**Context.** Four languages bind to the C ABI, and options change often before 1.0.

**Decision.** Handles and callbacks are plain C. Configuration and results are JSON strings, parsed
by the same `serde` types that Rust callers use. Unknown fields at the top level are errors.

**Consequences.** New options do not break the ABI. Parsing costs microseconds per call and nothing
per token: generated text is passed directly. Typos are found at run time, not by the C compiler.
