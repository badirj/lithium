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

## 2026-12-28: second round

- **Read first, again.** BitNet, MatMul-free models, energy, cache and precision papers. Two popular energy claims turned out to be
  estimates or comparisons with 16-bit weights. The Nature Computational Science article could not be opened.
- **Router scores do not improve eviction.** An idea of our own, refuted offline, before any engine code.
  We extended the trace first, so the test cost little.
- **Drafting looked bad because of threads.** Runs varied threefold. Logging each evaluation showed one batch of two
  tokens that took 0.9 s, on 12 threads and 6 cores. With the generation threads the loss was gone.
- **A different text was not a bug, but had to be proven.** With drafts one story changed. Logits showed that rejected
  tokens leave no trace, and that batch size alone changes logits by up to 1.8, on x86-64 too. Our note that only ARM
  does this was wrong.
- **Our first quality test was too slow.** Scoring each choice evaluated the prompt again, because hybrid models cannot
  rewind: 17 s per question. Comparing the letters A to D needs one evaluation.
- **An experiment found a bug that no test had.** The first run on hosted machines stopped at a 2-bit model: our table said that
  an `IQ3_XXS` block has 104 bytes, it has 98, and the reader called a valid file corrupt since 0.1.0. We had typed the table
  by hand. It is now compared with ggml's own.
- **Ternary weights** ran without changes. On the desktop they generated at the speed that their bytes predict, and we nearly
  wrote that down as a rule. Two servers disagreed. Two quality measures disagreed as well.
- **Drafts lose with OLMoE.** They had helped Granite, so one model was not enough to recommend them with streaming.

## Next

See the [roadmap](../ROADMAP.md). The most valuable single step is a run on a real phone.
