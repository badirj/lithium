# Engineering log

What was done, in order, and what comes next. Details are in the commits; results in
[benchmarks](benchmarks/README.md).

## 2026-12-27 and 28: from nothing to 0.1.0

- **Machine.** Development runs on a Windows desktop without administrator rights, not on the MacBook
  planned in the brief. macOS, Linux, Android and iOS are covered by GitHub's hosted machines. No phone was
  available.
- **Toolchain.** Rust with the `gnullvm` target and LLVM-MinGW, because Visual Studio is not
  installed. `scripts/env.sh` sets the paths. CI uses MSVC.
- **Research** came first and changed the plan. An expert cache as such is not new, so the target
  became a CPU-only cache under an absolute budget with unchanged output.
- **Built** in this order: ledger, GGUF and direct I/O, expert store and simulator, llama.cpp shim,
  planner, registry, engine, benchmark, server, command line, C ABI, JNI, SDKs.
- **Placing expert tensors** took three attempts. `llama_model_init_from_user` creates tensors that the
  file does not have. Plain overrides allocate all memory. A custom buffer type that claims not to be
  host memory while loading works.
- **Measured** against llama.cpp. Found and fixed our own slowdown, then an error in our method.
- **cgroups.** The first version read only the root group and counted clean file pages as used. In a
  container it would have planned with too little or too much memory.
- **What other platforms and real clients taught us.** Streams did not end for clients that keep connections
  open; our test closed them and hid it. A browser showed it at once. On a Mac with Metal, the
  planner took GPU memory for extra memory, although the GPU shares the RAM. And on ARM, a prompt that is
  evaluated in different batches can round differently, so a reused prefix may change a near tie.

## Next

See the [roadmap](../ROADMAP.md). The most valuable single step is a run on a real phone.
