# Speech and vision: engine and model survey

Research date: 2026-12-27. Nothing here was built or run for this survey. On 2027-01-02 we ran five of these models
with the tools of llama.cpp and whisper.cpp [on a Raspberry Pi 5](../benchmarks/README.md#vision-and-speech-on-a-raspberry-pi-5); Lithium itself does not support them yet.

**How to read the evidence labels**

- **[S]** verified in source: read in the repository, tag, model file listing or licence text linked beside it.
- **[C]** claimed: stated by the project or model author, not checked by us.
- **[I]** our inference from the evidence. Test it before relying on it.

Source revisions read: llama.cpp [`fd36a77`](https://github.com/ggml-org/llama.cpp/tree/fd36a77cf9f29abaabf0ab43dbd0667110077e15) (the commit Lithium's submodule is pinned to), whisper.cpp [`c331e9c`](https://github.com/ggml-org/whisper.cpp/tree/c331e9ca30b539cb5104150cabd654b6d6cd011c) and tag `v1.9.6`, sherpa-onnx [`372085d`](https://github.com/k2-fsa/sherpa-onnx/tree/372085d359e260744843084ba9f5849a62ff96cb), KittenTTS [`7dbd28f`](https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c), pocket-tts [`796abfa`](https://github.com/kyutai-labs/pocket-tts/tree/796abfa0037a4172e9334566b3cfbf6df8eec240).

## 1. Recommendation

| | Integrate first | First model | Why |
|---|---|---|---|
| **STT** | **whisper.cpp v1.9.6**, compiled against llama.cpp's ggml | Whisper `base` q5_1, multilingual, 59.7 MB | Small models, MIT code, plain C API, same GPU backends as the LLM, no second runtime |
| **TTS** | **llama.cpp's own `libmtmd`** audio generation | Kokoro-82M, 270 MB in two GGUFs, Apache-2.0 | Already in Lithium's submodule, no new native dependency, no espeak-ng |
| **Vision** | **`libmtmd`** as well | SmolVLM2-500M, 546 MB at Q8_0, Apache-2.0 | Same library as TTS |

This keeps the binary to one tensor library (ggml) and adds one new source dependency (whisper.cpp).

**Second choices, and when to switch**

- **Pocket TTS** through the same `libmtmd` path, if frame-level streaming, voice cloning or European languages matter more than ready-made official GGUFs. It needs no phonemizer.
- **sherpa-onnx**, if true low-latency streaming STT on small devices becomes a requirement. It brings ONNX Runtime as a second inference runtime.
- **Qwen3-ASR-0.6B** through `libmtmd`, if avoiding even whisper.cpp is worth about 1 GB of weights.

## 2. Can whisper.cpp and llama.cpp share one ggml?

**Yes. whisper.cpp supports an external ggml, and Lithium should ship exactly one copy: llama.cpp's.**

### What the source says

- whisper.cpp only adds its bundled ggml [`if (NOT TARGET ggml)`](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/CMakeLists.txt#L161-L188); otherwise it "assume[s] ggml is added by a parent CMakeLists.txt". The option `WHISPER_USE_SYSTEM_GGML` uses `find_package(ggml)` instead. Both are present in tag [v1.9.6](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/CMakeLists.txt#L89-L162). **[S]**
- llama.cpp has the same guard and a matching [`LLAMA_USE_SYSTEM_GGML`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/CMakeLists.txt#L216-L270). **[S]**
- Upstream links both into one program: whisper.cpp's [`talk-llama` example](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/examples/talk-llama/CMakeLists.txt) fetches llama.cpp with `FetchContent` after ggml already exists as a target, so both use one ggml. **[S]**
- whisper.cpp's Android CI has a job named ["Build with external ggml"](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/.github/workflows/build-android.yml#L57-L61). **[S]**

### Which versions match

| Release | Date | Bundled ggml |
|---|---|---|
| whisper.cpp [v1.9.4](https://github.com/ggml-org/whisper.cpp/blob/v1.9.4/ggml/CMakeLists.txt) | | 0.23.0 |
| whisper.cpp [v1.9.5](https://github.com/ggml-org/whisper.cpp/blob/v1.9.5/ggml/CMakeLists.txt) | | 0.26.0 |
| **whisper.cpp [v1.9.6](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6) (latest)** | 2026-11-23 | **1.0.0** |
| whisper.cpp [master `c331e9c`](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/ggml/CMakeLists.txt#L6-L8) | 2026-12-11 | 1.2.0 |
| llama.cpp [v1.0.0](https://github.com/ggml-org/llama.cpp/blob/v1.0.0/ggml/CMakeLists.txt) | 2026-11-13 | **1.0.0** |
| llama.cpp [v1.1.1](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/ggml/CMakeLists.txt) | 2026-12-04 | 1.2.0 |
| llama.cpp [v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) (latest) | 2026-12-16 | 1.3.0 |
| **Lithium's pin, [`fd36a77`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/CMakeLists.txt#L6-L8)** | 2026-12-27 | **1.3.0** |

All version numbers are read from `ggml/CMakeLists.txt` at each revision. **[S]**

Exact pairs: whisper.cpp v1.9.6 with llama.cpp v1.0.0, and whisper.cpp master with llama.cpp v1.1.1. **No whisper.cpp revision bundles the 1.3.0 that Lithium pins.**

### Is the 1.0.0 to 1.3.0 gap safe?

We compared the public headers of ggml v1.0.0 and v1.3.0 with a script (a text comparison, not a compile):

- No public function was removed. Two changed signature: `ggml_flash_attn_ext_add_sinks` and `ggml_gated_delta_net`. **[S]**
- `whisper.cpp` v1.9.6 calls 102 public ggml functions and `parakeet.cpp` calls 100. None is missing or changed in 1.3.0. **[S]**
- `struct ggml_tensor` is identical. **[S]**
- New entries were inserted into `enum ggml_op`, so numeric values moved. Objects compiled against different ggml headers must never be linked together. **[S]** for the enum, **[I]** for the rule.
- ggml 1.x marks incompatible cleanups as [waiting for v2](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/include/ggml.h), which suggests additive changes within 1.x. We found no written ggml compatibility promise. **[I]**

So a source build of v1.9.6 against ggml 1.3.0 should compile. Behaviour and speed on that combination are untested.

### What goes wrong with two copies

Both ggml copies export the same unprefixed C symbols ([`GGML_API`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/include/ggml.h)). Statically linked, expect duplicate-symbol errors, or one copy silently winning. As shared libraries, both want the names `ggml`, `ggml-base` and `ggml-cpu`. **[I]**

This rules out the obvious crates side by side: [`whisper-rs-sys`](https://codeberg.org/tazz4843/whisper-rs/src/branch/master/sys/build.rs) (0.15.0) builds and links its own `ggml`, `ggml-base` and `ggml-cpu`, with no external-ggml switch in its build script. **[S]**

### Integration recipe

1. Add whisper.cpp at tag `v1.9.6` as a second submodule.
2. Write one small parent `CMakeLists.txt`: `add_subdirectory(llama.cpp)` first, then `add_subdirectory(whisper.cpp)`. The `NOT TARGET ggml` guard skips the bundled copy.
3. Set `WHISPER_BUILD_EXAMPLES`, `WHISPER_BUILD_TESTS` and `WHISPER_BUILD_SERVER` to `OFF`.
4. Fail the build if more than one `ggml-base` is produced. At start-up, log `ggml_version()`.
5. On every llama.cpp bump, rerun the header comparison and a transcription test.

## 3. Engines

| Engine | Latest release | Code licence | Formats | Runtime dependency | Platforms |
|---|---|---|---|---|---|
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp/tree/c331e9ca30b539cb5104150cabd654b6d6cd011c) | **[v1.9.6](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6)** (2026-11-23) | [MIT](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/LICENSE) | ggml `.bin` | ggml | Desktop, iOS, Android, WASM |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/tree/372085d359e260744843084ba9f5849a62ff96cb) | **[v2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)** (2026-12-09) | [Apache-2.0](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/LICENSE) | ONNX | ONNX Runtime ([1.32.0 prebuilt](https://github.com/k2-fsa/sherpa-onnx/blob/372085d359e260744843084ba9f5849a62ff96cb/cmake/onnxruntime-android-aarch64.cmake)), MIT | Desktop, iOS, Android, HarmonyOS, WASM |
| [llama.cpp `libmtmd`](https://github.com/ggml-org/llama.cpp/tree/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/mtmd) | [v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) (2026-12-16) | [MIT](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/LICENSE) | GGUF + mmproj GGUF | ggml, libllama | As llama.cpp |
| [KittenTTS](https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c) | [0.8.1](https://github.com/KittenML/KittenTTS/releases/tag/0.8.1) (2026-02-24) | [Apache-2.0](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/LICENSE) | ONNX, safetensors, GGUF for one model | Python; ONNX Runtime or PyTorch | Python hosts |
| [pocket-tts](https://github.com/kyutai-labs/pocket-tts/tree/796abfa0037a4172e9334566b3cfbf6df8eec240) | [v4.0.1](https://github.com/kyutai-labs/pocket-tts/releases/tag/v4.0.1) (2026-10-21) | [MIT](https://github.com/kyutai-labs/pocket-tts/blob/796abfa0037a4172e9334566b3cfbf6df8eec240/LICENSE) | safetensors | PyTorch, or its own [Rust port](https://github.com/kyutai-labs/pocket-tts/tree/796abfa0037a4172e9334566b3cfbf6df8eec240/rust) (CPU only) | Linux, macOS, Windows |

sherpa-onnx's GitHub "latest release" is a rolling `nightly`; v2.0.4 is the newest version tag.

### whisper.cpp

- Also contains a separate [`parakeet` library and C header](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/include/parakeet.h) on the same ggml, present in v1.9.6. One submodule therefore covers two model families. **[S]**
- Built-in [Silero VAD](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/README.md#voice-activity-detection-vad); the model file is [0.9 MB](https://huggingface.co/ggml-org/whisper-vad/tree/main). **[S]**
- **Streaming:** no true streaming. The project calls its microphone tool a ["naive example"](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/README.md#real-time-audio-input-example) that re-runs on a sliding window. The C API does have [new-segment and abort callbacks](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/include/whisper.h#L566-L579). **[S]**
- **llvm-mingw:** CI builds with [MSYS2 CLANG64](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/.github/workflows/build-windows.yml), the closest upstream coverage. **[S]** The Android app and [XCFramework script](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/build-xcframework.sh) are in the tree. **[S]**

### llama.cpp `libmtmd`

- **Speech output** is broad: [Qwen3-TTS, Pocket TTS, Kokoro, tiny-voca, Chatterbox and others](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/multimodal/tts.md). Kokoro, Pocket TTS and tiny-voca are all in tag v1.2.0. **[S]**
- **Speech input** covers audio-capable LLMs and LLM-style ASR, such as [Qwen3-ASR and Voxtral](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/multimodal.md). Whisper and Parakeet appear only as encoders for other models, not as standalone transcribers. **[S]**
- **Streaming input** works only for [seven projector types](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/mtmd/mtmd.cpp#L6130-L6138), including Voxtral Realtime, LFM3-Audio and Gemma 4 audio. Qwen3-ASR is not one of them. **[S]**
- **Streaming output:** [`mtmd_helper_gen_audio`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/mtmd/mtmd-helper.h#L298-L416) has a `stream` flag that returns only new audio after each step. **[S]**
- **Stability warning:** the header says the API is ["experimental and subject to many BREAKING CHANGES"](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/mtmd/mtmd.h#L22). Keep the FFI behind one internal module and pin the commit. **[S]**
- **Build:** [`LLAMA_BUILD_MTMD=ON`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/CMakeLists.txt#L216-L270) builds the library without the tools. The [XCFramework script](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/build-xcframework.sh) enables it for iOS. Set `MTMD_VIDEO=OFF` on mobile, because video input needs an ffmpeg binary. CI covers [MSYS2 CLANG64](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/.github/workflows/build-msys.yml). **[S]**

### sherpa-onnx

- The widest model coverage and the only surveyed engine with small, truly streaming ASR. It has a C API and an official [Rust crate](https://crates.io/crates/sherpa-onnx) (2.0.4). **[S]**
- **Version 2.0.0 [removed espeak-ng and piper-phonemize](https://github.com/k2-fsa/sherpa-onnx/blob/372085d359e260744843084ba9f5849a62ff96cb/CHANGELOG.md?plain=1#L202-L228).** Older advice that sherpa-onnx carries GPL code applies to 1.x only. **[S]**
- The GPL can still return: the `*_phonemize` Rust examples use the optional [`piper-phonemize` crate](https://github.com/k2-fsa/sherpa-onnx/blob/372085d359e260744843084ba9f5849a62ff96cb/rust-api-examples/Cargo.toml#L19-L30), which is [GPL-3.0-or-later](https://crates.io/crates/piper-phonemize). Use the lexicon variants. **[S]**
- **llvm-mingw problem:** the crate's build script downloads prebuilt Windows archives that are [static-CRT `MT` builds named `*.lib`](https://github.com/k2-fsa/sherpa-onnx/blob/372085d359e260744843084ba9f5849a62ff96cb/sherpa-onnx/rust/sherpa-onnx-sys/build.rs#L413-L436), i.e. MSVC output. Linking them statically into a `*-windows-gnullvm` target is unlikely to work; the shared DLL through its C API might. **[I]**
- **Size:** the [v2.0.4 Android archive](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4) is 53 MB compressed for all ABIs. **[S]**

## 4. Text-to-speech models

| Model | Weight licence | Size | Phonemizer | Streaming | Engines |
|---|---|---|---|---|---|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 | [61.8 + 208.5 MB](https://huggingface.co/ggml-org/Kokoro-82M-GGUF/tree/main) GGUF | English built into the GGUF; other languages need phonemes supplied | By sentence | mtmd, sherpa-onnx |
| [Pocket TTS](https://huggingface.co/kyutai/pocket-tts) | **CC-BY-4.0** (attribution); some voices non-commercial | ~100M params; [152 MB](https://huggingface.co/EryriLabs/pocket-tts-GGUF) community GGUF pair | None needed | Per frame | mtmd, sherpa-onnx, own Rust port |
| [tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) | Apache-2.0 | [12.2 + 13.6 MB](https://huggingface.co/ggml-org/tiny-voca-GGUF/tree/main) GGUF | Built in, English only | By sentence | mtmd |
| [Kitten TTS 2 pico / nano / mini](https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c) | [Apache-2.0](https://huggingface.co/KittenML/kitten-tts-2-pico) | 4 / 8.8 / 48 MB int4 ONNX | English without espeak-ng; **other languages use espeak-ng (GPL)** ([docs](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/docs/kitten-tts-2-tiny.md)) | By chunk | KittenTTS only |
| [Kitten TTS 2 (1.7B)](https://huggingface.co/KittenML/kitten-tts-2) | **Custom, not open source** | 492 MB | None listed | By chunk | llama.cpp fork |
| [Kitten TTS 0.8 nano int8](https://huggingface.co/KittenML/kitten-tts-nano-0.8-int8) | Apache-2.0 | 25 MB ONNX | Needed | By chunk | sherpa-onnx ([0.8 scripts](https://github.com/k2-fsa/sherpa-onnx/blob/372085d359e260744843084ba9f5849a62ff96cb/scripts/kitten-tts/README.md)) |
| [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) | **OpenRAIL-M** (use restrictions) | 398 MB ONNX | None listed | Not checked | sherpa-onnx |
| [Piper voices](https://huggingface.co/rhasspy/piper-voices) | **Differs per voice** | [63 MB](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium) for `lessac` medium | espeak-ng (**GPL**) in the engine | By sentence | piper1-gpl, sherpa-onnx |
| [Qwen3-TTS 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Apache-2.0 | [1,036 + 446 MB](https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/tree/main) (Q4_K_M + Q8_0) | None needed | Per frame | mtmd |
| [Spero-1](https://huggingface.co/cloud0day3/spero-1) | Apache-2.0 claimed | 462 MB adapter **on top of** Qwen3-TTS 1.7B | None needed | Claimed | Own CUDA-oriented stack |

### Notes that affect the choice

- **Kokoro.** Not autoregressive: it [generates a whole utterance at once](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/mtmd/mtmd-helper-gen.cpp#L1161), so Lithium must split text into sentences and stream those. Text input is [English only](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/multimodal/tts.md); for other languages the caller must supply phonemes, and the documented way is espeak-ng (GPL).
- **Kokoro has one FFI gap.** Its text-to-phoneme step is a chat template rendered by [`common_chat_get_tts_prompt`](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/common/chat.h#L557-L562), a C++ function in llama.cpp's `common` library, not in the C API. Lithium needs a small `extern "C"` shim and must build `common`. tiny-voca needs the same shim; Pocket TTS and Qwen3-TTS do not. **[S]** for the function, **[I]** for the shim.
- **Pocket TTS.** The [official repository](https://huggingface.co/kyutai/pocket-tts) is access-gated; the [variant without voice cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) is not. ggml-org publishes no GGUF of it, so Lithium would use a [community conversion](https://huggingface.co/EryriLabs/pocket-tts-GGUF) or convert its own.
- **Supertonic.** The upstream repository says it is [archived and that support has ended](https://github.com/supertone-inc/supertonic). Not a good foundation.
- **Piper.** The original [MIT repository](https://github.com/rhasspy/piper) is archived. The successor is [`piper1-gpl`](https://github.com/OHF-Voice/piper1-gpl) v1.9.2, GPL-3.0, embedding espeak-ng.
- **Spero.** "Spero TTS" exists as Spero-1 and a hosted API. It has a [paper](https://arxiv.org/abs/2612.08475) and [code](https://github.com/0daycloud/spero-1), but the speed figures are for data-centre GPUs. Not a mobile candidate. Its sibling [Odesa-1 Pro](https://huggingface.co/SperoAI/odesa-1-pro) (STT) is **CC-BY-NC-4.0**; Odesa-1 Mini is Apache-2.0.

## 5. Speech-to-text models

| Model | Weight licence | Size | Languages | Streaming | Engines |
|---|---|---|---|---|---|
| [Whisper](https://huggingface.co/ggerganov/whisper.cpp/tree/main) tiny / base / small, q5_1 | MIT ([code and models](https://github.com/openai/whisper)); some Hugging Face cards say [Apache-2.0](https://huggingface.co/openai/whisper-base) | 32 / 60 / 190 MB | Multilingual, incl. [Turkish](https://github.com/ggml-org/whisper.cpp/blob/c331e9ca30b539cb5104150cabd654b6d6cd011c/src/whisper.cpp#L272) | No (sliding window) | whisper.cpp, sherpa-onnx |
| Whisper large-v3-turbo, q5_0 | MIT | 574 MB | Multilingual | No | whisper.cpp, sherpa-onnx |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | **CC-BY-4.0** | [356 MB](https://huggingface.co/ggml-org/parakeet-GGUF) q4_0, 669 MB q8_0 | 25 European | Chunked only | whisper.cpp (`parakeet`), sherpa-onnx |
| [Nemotron Speech Streaming 0.6B](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) | **NVIDIA Open Model License** | 0.6B params | English | **Yes**, cache-aware | sherpa-onnx ([int8 package](https://github.com/k2-fsa/sherpa-onnx/blob/372085d359e260744843084ba9f5849a62ff96cb/scripts/apk/generate-asr-apk-script.py#L498)) |
| [Zipformer en-20M](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17) | Apache-2.0 | 42.8 MB int8 encoder | English | **Yes** | sherpa-onnx |
| [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | Apache-2.0 | [805 + 214 MB](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/tree/main) Q8_0 | Multilingual | No in mtmd | mtmd, sherpa-onnx |
| [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Apache-2.0 | [2,551 + 1,064 MB](https://huggingface.co/ggml-org/Voxtral-Mini-4B-Realtime-2602-GGUF/tree/main) | 13 | **Yes** | mtmd |
| [Kitten-ASR Tiny](https://huggingface.co/KittenML/kitten-asr-tiny) | **None stated** | 134 MB (int2) to 900 MB | Not checked | No | KittenML Python only |

Notes:

- The [ggml-org Parakeet GGUF](https://huggingface.co/ggml-org/parakeet-GGUF) is labelled MIT, but its base model is CC-BY-4.0. Treat it as CC-BY-4.0 and keep the attribution.
- Kitten-ASR is [post-trained from Qwen3-ASR](https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c); its model card gives no licence, so do not ship it.

## 6. Published performance

Conditions differ, so these rows are **not** comparable with each other. RTF is processing time divided by audio time; below 1 is faster than real time. All **[C]**.

| Model and engine | Result | Conditions |
|---|---|---|
| Whisper base, whisper.cpp | [40.6 ms encoder pass, 2.2 ms per decode step](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/scripts/bench-all-gg.txt) | M1 Pro, Metal, flash attention, old commit |
| Whisper tiny.en int8, sherpa-onnx | [RTF 0.547 (1 thread), 0.386 (4)](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html) | Raspberry Pi 4 |
| Parakeet TDT 0.6B **v2** int8, sherpa-onnx | [RTF 0.220 (1 thread), 0.088 (4)](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html) | RK3588, Cortex-A76 |
| Zipformer en-20M, sherpa-onnx | [RTF 0.049](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) | 1 thread, CPU not named |
| Kokoro v1.0, sherpa-onnx | [**RTF 7.6 (1 thread), 3.2 (4)**](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html) | Raspberry Pi 4 |
| Pocket TTS, PyTorch | [~6x real time, ~200 ms to first audio](https://github.com/kyutai-labs/pocket-tts/tree/796abfa0037a4172e9334566b3cfbf6df8eec240) | MacBook Air M4, 2 CPU cores |
| Pocket TTS, llama.cpp | [~5.5 to 6x real time](https://huggingface.co/EryriLabs/pocket-tts-GGUF) | Desktop CPU, by the community converter |
| tiny-voca | [~70x real time](https://huggingface.co/n4ze3m/tiny-voca) | 4 CPU threads, CPU not named |
| Kitten TTS 2 Pico | [faster than real time, 40 to 50 MB peak memory](https://github.com/KittenML/KittenTTS/tree/7dbd28f8d5183a2c1657675977813c91fb6d2c0c) | One smartphone CPU thread, phone not named |
| Qwen3-TTS | [97 ms latency](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | Hardware not stated on the card |

**Risk:** Kokoro is far slower than real time on a Raspberry Pi 4. That is an old CPU and a different engine, but low-end phones need measuring before Kokoro becomes the default. tiny-voca uses the same integration path at 26 MB and is the natural fallback.

## 7. Licence traps

1. **espeak-ng is [GPL-3.0](https://github.com/espeak-ng/espeak-ng).** Do not link it, or anything that embeds it: `piper1-gpl`, the `piper-phonemize` crate, or sherpa-onnx **1.x** builds with TTS enabled.
2. **Two default Pocket TTS voices are non-commercial.** `cosette` comes from [Expresso and `jean` from EARS](https://huggingface.co/kyutai/tts-voices), both CC-BY-NC-4.0. They ship inside the [voice pack](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) under a CC-BY-4.0 label. Remove both from anything Lithium converts or offers. We did not trace the source terms of every other voice; check each one before shipping it.
3. **Kitten TTS 2 (1.7B)** uses the [Stellon Labs Community License](https://huggingface.co/KittenML/kitten-tts-2/blob/main/LICENSE.md): commercial users must register, and free use ends above US $1M revenue or funding. The pico, nano and mini weights are Apache-2.0, but their non-English text frontend [uses espeak-ng](https://github.com/KittenML/KittenTTS/blob/7dbd28f8d5183a2c1657675977813c91fb6d2c0c/docs/kitten-tts-2-tiny.md).
4. **Supertonic's OpenRAIL-M** [use restrictions](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE) must be passed on to downstream users.
5. **CC-BY-4.0 weights** (Pocket TTS, Parakeet) need attribution shown by Lithium's model registry.
6. **Piper voices:** the collection is tagged MIT, but the project [grants no licence over the voices](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/LICENSING.md) and points to each `MODEL_CARD`.
7. **Kokoro GGUF:** its dictionary comes from [misaki](https://github.com/hexgrad/misaki) (Apache-2.0). llama.cpp replaces espeak-ng for unknown words with [a model learned from that dictionary](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/multimodal/tts.md), so the English path has no GPL code.

Lithium should store code licence, weight licence and per-voice licence as separate registry fields.

## 8. Vision

Use `libmtmd`; it needs no extra dependency. Official GGUFs, sizes at Q8_0 unless noted:

| Model | Weight licence | Text model + projector |
|---|---|---|
| [SmolVLM-256M](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF) | Apache-2.0 | 175 + 104 MB |
| [SmolVLM2-500M-Video](https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF) | Apache-2.0 | 437 + 109 MB |
| [Qwen3-VL-2B](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF) | Apache-2.0 | 1,834 + 445 MB |
| [Gemma 4 E2B](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) (image and audio) | Apache-2.0 | 2,842 (Q4_0) + 557 MB |

Use SmolVLM-256M for automated tests and SmolVLM2-500M as the small default. We did not compare answer quality.

## 9. What we could not verify

- That whisper.cpp v1.9.6 compiles and runs correctly on ggml 1.3.0. Only signatures were checked.
- Any build with standalone llvm-mingw. Upstream CI covers MSYS2 CLANG64, which is related but not identical.
- Speed or memory of any `libmtmd` speech model on a phone. We found no published figures.
- How closely llama.cpp's Kokoro matches the original on names and rare words. Upstream says such words [can sound different](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/docs/multimodal/tts.md).
- Whether sherpa-onnx links under a Rust `gnullvm` target.
- Quality claims by Spero, Kitten and Supertonic.

## 10. Suggested order of work

1. Parent CMake build with one ggml: llama.cpp, `libmtmd`, whisper.cpp. Prove it on llvm-mingw and Android arm64 first.
2. STT: Whisper base q5_1 plus Silero VAD, with segments delivered through the new-segment callback.
3. TTS: Kokoro through `libmtmd` with the template shim and sentence-by-sentence streaming. Use tiny-voca in tests.
4. Measure Kokoro, tiny-voca and Pocket TTS on a real phone, then choose the mobile default.
5. Add Parakeet, which needs no new dependency.
