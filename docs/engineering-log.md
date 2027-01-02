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

## 2026-12-28: an adaptive expert cache

The whole story with tables is in [the report](research/adaptive-cache.md).

- **We wanted a controller and needed a better estimate.** Choosing among policies with imaginary caches won less than one good
  estimate of the next use. Learning its weights online won nothing over constants from another model.
- **The biggest gain was a mistake of ours.** LFRU counted a prompt of 100 tokens as one use. Our old test texts had no real chats,
  so no test could show it. Correcting only this gives over half of the improvement.
- **Two of three expectations in our frozen plan were wrong**, and the third on one model. A stronger variant of a rival (LCNU without
  prompts) was missing at first and beat us on gpt-oss. That led to the choice about prompts.
- **The adaptive part is worth little, and we say so.** It is never worse than the best constant on any model, but adds only about half a point.
  We found this by checking a sentence of the draft, which was wrong as well.
- **Capacity was computed from the experts seen in the trace.** Fixed. The effect was at most 0.2 points here.
- **Hosted disks slow down in mid-test**, up to 1.7 times. Alternating order (A B B A) made it visible; one run of each would have given a false result.
- **A run without partial results is lost at the time limit.** The comparison script now saves after every run.
- **A rival gave other numbers on each run.** Our LeCaR walked through a hash map in random order. Found by comparing two result files.

## 2026-12-28: looking around the world

Seven surveys by region, then the best ideas in the order of what they could win. Sources: [survey](research/literature-by-region.md).

- **Independent reports named the same ideas.** Four asked for larger prompt steps, two for lending KV memory, five for overlap, three for saved conversations. That
  was a better ranking than any single paper's headline number.
- **The most cited idea was the first to fall.** One paper compresses 4-bit experts by a third. Counting the codes of our own model took four seconds: about 5 % at best. No decoder was written.
- **The best speedup was memory we already had.** With a context of 8192 the session held memory that it did not use, while the experts waited for the disk.
- **Our own reader asked for 13 GB too much.** `seek` on a buffered reader drops the buffer, and we called it for every word of the vocabulary. The system's file cache hid it. Only
  counting the bytes that the process asked for showed it.
- **Skipping expert data was "not possible without a patch"**, we wrote before. That was wrong: llama.cpp cannot read a tensor whose name it does not find. We had looked for a switch and not
  asked what the loader needs.
- **An estimate must not be spent to the last byte.** Lending all of it put the peak 20 MiB over the limit, because allocators and thread stacks belong to nobody. We kept 24 MiB back, which was enough
  for Granite and 8 MiB too little for OLMoE; now it is 36.
- **A larger model broke the limit by 8 MiB.** ggml's threads keep a list of rows per expert and an 8-bit copy of the input. Nothing reports that memory, it grows with the
  prompt, and Granite was too small to show it. We found it because the comparison on hosted machines records the peak, and now count it.
- **One test run crashed, once.** The same tests then passed five times under a debugger. Without it the fourth repetition failed again, and the memory dump of
  Windows named the line: llama.cpp describes its build in one shared string that it rewrites at every call. Our new check of saved conversations asked for it
  at every load, so two models that loaded at the same time corrupted the heap. A test with eight threads failed three times out of three without the fix. Two lessons: a crash
  that does not repeat is still a bug, and a shell can switch off the crash dumps of the programs that it starts (`CREATE_DEFAULT_ERROR_MODE` switches them on again).
- **A checker that finds nothing must first find something.** All tests with real models now also run under ThreadSanitizer and AddressSanitizer, C++ included
  (`sanitizers` in the Experiments workflow), without a report. To trust that, we put the bug above back on a temporary branch: ThreadSanitizer
  named the function, AddressSanitizer stayed silent and only the new test failed. So a clean run says something about races, and less about what
  they destroy. The very first run failed because of us: we had changed how much memory is lent and pushed before running all tests.
- **The safety margin has a price.** 36 instead of 24 MiB kept back cost 8 to 11 % of the decoding speed of Granite in 450 and 600 MiB. We keep it: a limit that holds only for small models is not a limit.
- **Our first rule for prompt steps was too careful.** It allowed the compute memory a third of the cache. Measured with equal total memory, equal shares were better.
- **We compared two changes at once without noticing.** The older program had another default cache policy, which made the new one look much better than it was. All comparisons were repeated with the same policy.
- **One text edit silently failed** and we measured an unchanged program. The identical byte counts gave it away. Now each build is checked for the new behaviour first.
- **Overlap gives 4 % here.** The program waits for the disk most of the time, so there is little work to hide it behind. On fast phone storage it should be more; without a phone this stays a guess.
- **A release page is not the changelog.** GitHub keeps the line breaks of the notes and cannot follow relative links, so the page of 0.1.0 has lines that break in
  the middle. The release workflow now joins wrapped lines and writes whole addresses. Its last step runs only for a tag, so a trial run cannot test it; we ran
  the same commands on the changelog by hand first. After 0.2.0 was published we downloaded all files, compared their checksums, verified the attestation and ran the Windows program.

## 2026-12-28: against other engines

- **We are not the best engine, and now we know where.** Best for expert models larger than memory, behind for small models that fit. Before this we had only compared with llama.cpp,
  built with our own flags, which hides everything that our release does differently. [Tables](benchmarks/README.md#against-other-engines).
- **Our explanation was wrong within the hour.** Prompts were slow on x86-64, our release has no AVX-512, so "compile for the machine" looked like the answer for ARM64 as
  well. Measured, it made ARM64 prompts twice as slow.
- **A mode that saves memory should ask whether memory is short.** With 700 MiB the planner took an 8-bit KV cache with 110 MiB to spare, and lost a third of the speed on an AMD processor.
- **The first comparison with Qwen3.6 35B was unfair, in our favour.** Asked as a chat, the engines used different templates: ours answered in 41 to 43 tokens, llama.cpp
  thought for 128. Repeated with plain text. The rows are kept in the raw data and marked.
- **The only rival with the same idea could not take part.** Building Magnitude took 25 to 28 minutes. It then refused the model, and its source says that it streams nothing on a CPU. A
  small model that fits gave at least one fair comparison.
- **Hosted x86-64 machines are five different processors.** The same job gave 31 or 64 tokens per second depending on the machine. Only rows from one job may be compared.

- **One processor is not "x86-64".** We had written that the 8-bit KV cache costs a third of the speed on x86-64 and changed the planner accordingly. Measured on more machines, that was
  true for AMD only: Intel and ARM64 became up to 10 % slower. The first version of the fix would have made phones slower. Now the choice depends on the processor.
- **A test for one thing found another.** With `auto`, Qwen3 0.6B loads with a limit of 720 MiB and is refused with 750 to 820: the fast profile is chosen by a rough estimate,
  does not fit, and nothing fell back to the saving one. The gap was wider than those three tries: from about 730 to 893 MiB. Now `auto` plans again with a saving profile, and a
  test checks at every 10 MiB that `auto` loads whatever a saving profile loads. Fallen back, the plan needs 521 MiB, so up to 370 MiB stay unused: a middle way is not built.
- **A test that measures time fails on a busy computer.** `battery_integrates_power_in_either_unit` allows 10 % of 60 ms. It failed once while the tests with real models ran beside it and
  took four times as long as usual, and passed alone. The load is the likely reason, not a proven one.

- **Let a stranger follow the instructions.** The README now has a prompt that lets a coding agent install Lithium. An agent that knew nothing about the project tried the first
  version on Windows and got stuck where we never look: the archive has a folder inside, the program is not on the PATH, and `models inspect` does not always know the licence.
- **DeepSeek V4.1 Flash does not run, and we know why.** We read only the headers. The standard files come in several parts: `models download` does not find them, and we stream experts
  from one file only. The smallest needs 104 GB plus a table of 111 GB that llama.cpp takes with `--ple`, which we do not pass on. Another file of 366 GB uses its own field names, and we
  read 0 layers from it. The shape would suit us: 240 of 15360 experts per token, by calculation about 1.6 GB to read if none is cached.

## 2026-12-30: questions about documents

- **The rival already had our idea.** We wanted prepared sections as an advantage over llama.cpp. Its server saves slots, and since recently has a disk cache. Our first comparison showed the disk cache
  as useless; it only writes what falls out of its memory cache, and we had not known. Set up properly, it is as fast as we are. The advantage left is that nobody has to set it up.
- **A checksum can be the slowest part.** With Granite we lost 0.16 s to llama.cpp. The state is hashed before use, and this processor has no SHA instructions. Hashing in
  chunks on four threads won 0.11 s of it. Files of version 0.2 stay readable.
- **Repeat the rule next to the question.** With "write only NOT_FOUND" at the top, a page before the question, a 0.8B model invented answers to 6 of 30 questions that the
  text does not answer. One more sentence after the question: 0 of 30, and as many real answers as before.
- **Words are the wrong unit for search in Turkish.** Sequences of four letters found the right passage first in 79 % instead of 66 % of the questions, without any model.
- **Joining prepared passages** would let answers use several sections. We did not build it: the papers that measured it report worse answers unless they correct them.
- **A cancellation can come too early.** A request interrupts the preparation of documents, but each evaluation begins by forgetting old cancellations. In a window of
  microseconds, the request would have waited for a whole section. It now repeats the cancellation until it has the session. Found by reading, not by a test.
- **Full disk space hid finished work.** With the budget for states used up, a restart showed 0 prepared sections, and states of another model kept the space for ever. Both came up while reading our own code.

## 2026-12-31: a crash, and a very small chip

- **We fixed the same crash three times without fixing it.** Preparing a document with Qwen3.6 35B in 5000 MiB ended with the kernel killing us. Three fixes measured the memory after each evaluation and changed
  the margins; they looked right and changed nothing. Then we logged the numbers: a long prompt is one evaluation of 24 to 53 seconds, and the cache fills completely inside it. The fourth fix asks before the
  experts of each layer are read, and the crash is gone on x86-64 and ARM64. The log line should have come first.
- **A green job is not a result.** The step piped its output into `tee`, which hid the failure of the program before it. The job now runs with `pipefail`.
- **A rival with the wrong option again.** `--cache-disk` with `--cache-ram 100` stored 0 MiB of Qwen3.6, because one state is larger than that. With 300 it works. Those rows are not used.
- **Lithium's idea fits in 320 KiB, its cache does not matter there.** A model with 23.7 M parameters runs on an emulated chip because it reads two experts per layer from flash. With ten experts in
  memory, 2 % of the requests were hits: these models choose their experts evenly. [Study](research/microcontrollers.md).
- **The same bits without an operating system, at the first try.** Integer sums, a fixed order and `libm` instead of the mathematics of each system make a chip and a PC agree in every logit. That turns
  an emulator into a real test.
- **The reference was wrong, not the engine.** The new engine seemed 2.5 % worse than our program in Python, which had counted a line break as six bytes.

## 2027-01-01: real contracts

- **Test with the documents that people have.** With passages from Belebele, everything looked fine. With a lease, "How long is the lease?" had no answer, because every section speaks about the lease.
- **Look where the error is before blaming the model.** 14 of 50 answers of the large model were missing. Most were in a section that was never tried. Trying eight sections instead of three helped most, a better
  search a little.
- **A script that waits for "everything is ready" can wait for ever.** Two jobs ran into their limit of 2.5 hours, because the space for prepared sections was full and the rest is read later on purpose. It also
  showed that 2 GB were too little for one long contract.
- **Search words from the model were not worth it.** See [the research notes](research/document-questions.md#what-we-measured).
- **Read the answers, also the ones you count.** A small model "answered" 62 of 64 questions that have no answer. Many of these answers say that there is none, in other words than agreed. Still open: Lithium
  takes them for answers and stops searching.

## 2027-01-01: the first run on an Apple laptop

- **Zero GPU layers was not the CPU alone.** llama.cpp gives large steps to a GPU that is built in, whatever holds the weights. On an M3 that read experts which nobody had
  waited for (`SIGBUS` in our own test) and took 206 MiB that the planner did not know of, so Granite 1B did not load with 550 to 800 MiB. The same hid in the reference of a
  test: "CPU" logits were partly GPU logits.
- **CI did not see it.** The tests run on a hosted Mac, and the memory-limit step skips macOS. We assume that its virtual GPU takes other paths; we did not check.
- **The memory watch costs reads.** With a prompt of 1900 tokens at 550 MiB, it kept the peak at 535 instead of 580 MiB and read 12.1 instead of 9.9 GB.

## 2027-01-02: the first physical ARM board

- **The margin was the cause, not the planner.** On a Raspberry Pi 5 at 750 MiB, Lithium was 15 % slower than `mmap`, and we blamed the planner. Our script had held back 60 MiB. With the whole
  limit, Lithium was 1.5 times faster, and the peak stayed 51 MiB below the limit. Near the size of the model, every MiB for the cache counts.
- **Near the size of the model, the planner was wrong.** Without the margin, `mmap` was still 1.6 times faster at 800 MiB and 1.9 times at 825; at 775, streaming won. The planner now maps a model when at most
  5 % are missing. One model on one board decided that number.
- **All tests passed and the program failed.** The first version of this change loaded the model on the board and then refused the session: the weights had reserved all memory. The fault was older than the
  change and hit every mapped model that is too large, but our tests asked only the planner. One now loads such a model and compares its answer with that of a roomy run.
- **Vision and speech run on the board**, with the tools of llama.cpp and whisper.cpp, not with Lithium. Whisper base wrote a Turkish sentence without a mistake, twice as fast as it was spoken, in 195 MiB. That makes it
  the first candidate. Vision models made the board throttle: it has no cooler.
- **We had missed the closest rival.** colibrì streams experts on a CPU, and our notes said that we had found nobody who does. Asking "are we ahead of everyone?" found it in minutes. Search again before every such claim.
- **Tune the rival, too.** With its defaults colibrì looked 2.5 to 4 times slower than Lithium on the board; with more cache slots and parallel reads the gap was 1.4 to 2.0. Our first guess at its best setting was not the best either.
  The two also wrote different texts, so a second prompt that both continue alike was needed for a fair count of bytes.
- **A rival of another kind had a good idea.** Ember Engine, for graphics cards, copies long passages in one step. Our drafts grew slowly and jumped to the latest place with the same three tokens, which in code is often the wrong one. Following the passage raised the
  hits in a file with Qwen3 from 305 of 518 to 315 of 334. Our old tasks were too short to show it.
- **Look at what is in memory, not only at what moves.** The disk was busy 95 % of the time, so only fewer bytes could help. Listing the tensors by size showed a table in RAM of which a token needs one row.
  Mapping it gave 4 to 5 % on the board. colibrì, llama.blood and Ember Engine did not point to it; a list of sizes did.
- **The same program twice.** The build on the board failed (`cmake` was not in the path), `tail` hid it, and we compared the old program with itself for a quarter of an hour. Equal byte counts gave it away. The script now stops if the build fails or both files are equal.
- **Long copies do not help a busy disk.** On the board, OLMoE gained nothing at 1500 MiB and 10 % at best at 2500.
- **A test failed on a hosted x86-64 machine only.** It compared an answer under a tight limit with one under a wide limit. On AMD's processors the planner takes a 16-bit KV cache where there is room, and with 8 bits Granite continues differently.
  Setting both types by hand on the Mac gave exactly the two texts from CI. The test now fixes the type.
- **A background shell without `cargo` in its path reported success**, because the last command of the line decides. Look at the number of tests, not at the exit code.
- **Saved states are only as good as the tokens that come back.** We deleted an earlier state of a chat if the new one began with it. On the board, OLMoE left five files for two chats: the end of an answer is split into other tokens when it returns inside the next
  prompt. A state now also counts as outdated if fewer than 64 tokens differ at its end. Only the list of files showed it; every answer and every time was right.
- **A short prompt is not a cheap prompt with streamed experts.** With a restored state OLMoE had to read 28 tokens instead of 380, but the first letter came only 30 % earlier, because those few tokens need most of the experts.
- **A rival's rule can be tested without its hardware.** chonk.cpp needs a graphics card, but its eviction rule is 30 lines in our simulator. Ours was better on both traces. We first called the rule chonk's own; the same constants in llama.cpp showed where it comes from. Look upstream before you give credit.

## Next

See the [roadmap](../ROADMAP.md). The most valuable single step is a run on a real phone.
