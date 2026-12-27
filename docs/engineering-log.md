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
- **The Windows build had no optimisation.** With Visual C++, the `cmake` crate replaces CMake's release
  flags, and `/O2` and `NDEBUG` were gone. Nothing failed until a test asked for logits that do not
  exist, which aborts the process only without `NDEBUG`. `build.rs` now sets the flags and `shim.cpp`
  refuses to compile without them. We develop with a GNU toolchain, so only CI could find this.
- **H6 confirmed on Linux.** Under a hard cgroup limit the expert cache beats the page cache by 3.2 times
  at 350 MiB, down to 1.4 times at 650 MiB, and ties from 800 MiB (10 % slower on ARM). With LRU it would have lost at 650 MiB.
- **Exit is part of the lifecycle.** The Swift tests passed and then crashed. ggml destroys its
  devices at process exit, while our generation thread still used them; with Metal it even aborts on
  purpose if a model is still loaded. Every application that is closed does this. `shim.cpp` now
  stops calls and frees what is left in an exit handler, and `tests/exit.rs` exits in mid-generation.

## Next

See the [roadmap](../ROADMAP.md). The most valuable single step is a run on a real phone.
