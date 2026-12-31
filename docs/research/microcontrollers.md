# Can the idea run on a microcontroller?

December 2026. **Yes, for tiny models that tell children's stories. Tried on an emulated chip, not on a real one.**

Lithium itself cannot run there: it needs an operating system, and sets 36 MiB aside for itself alone. The idea can: keep the model in slow, large
memory, and bring in only the experts that a token needs. On a microcontroller the slow memory is flash.

## What we built

[`lithium-micro`](../../crates/lithium-micro/src/lib.rs) is a separate engine of less than 1000 lines, without an allocator, an operating system or unsafe code.
Memory holds the weights that every token needs, the KV cache in 8 bits and one or more experts. Everything else stays in flash.

The models are [tlm26](https://huggingface.co/h1matthew/tlm26) (MIT), trained by others on synthetic children's stories: 5 layers, 512 tokens of vocabulary, 256 tokens of
context, and 8, 32 or 128 experts in each layer, of which every token uses two.

## Measured

On an emulated RISC-V chip (RV32IMFC, QEMU 8.2, no operating system). The linker allows the program no more than the memory in the table: code, stack, KV cache for
256 tokens and everything else. 128 tokens of a story:

| Parameters | Weights of experts | Flash | **Memory, all included** | Experts in memory | Instructions per token |
|---:|---:|---:|---:|---:|---:|
| 1.6 M | 4 bits | 0.9 MB | 288 KiB | 2 of 40 | 5.9 M |
| 6.0 M | 4 bits | 3.4 MB | 288 KiB | 1 of 160 | 6.0 M |
| **23.7 M** | 4 bits | 13.4 MB | **320 KiB** | 1 of 640 | 6.3 M |
| 23.7 M | 4 bits | 13.4 MB | 512 KiB | 10 of 640 | 6.3 M |
| 23.7 M | 8 bits | 25.2 MB | 512 KiB | 5 of 640 | 6.7 M |

**Every logit has the same bits as on a PC**, with any amount of memory; the run stops if not. The largest model wrote, after "Once upon a time, a little robot":

> named Robby was walking in the park. He saw a big tree and decided to climb it. When he got to the top, he saw a little girl named Lily. "Hi, Robby!" said Lily. "Do you want to climb the tree with me?"

**More experts in flash make the model better at almost the same cost.** Bits per byte of 60 stories from the validation file of TinyStories (15 243 tokens), lower is better:

| Experts in each layer | 8 bits | 4 bits |
|---:|---:|---:|
| 8 | 0.686 | 0.825 |
| 32 | 0.590 | 0.634 |
| 128 | 0.518 | **0.536** |

The large model in 4 bits is far better than the small one in 8 bits. Small models suffer more from 4 bits. They were not trained for it.

**A cache of experts hardly helps here.** Share of experts of the 128-expert model that were already in memory:

| Memory for the model | Longest unused leaves | Forecast |
|---:|---:|---:|
| 0.33 MB | 0 % | 1 % |
| 1.1 MB | 8 % | 9 % |
| 3.6 MB | 29 % | 33 % |
| 6.9 MB | 58 % | 60 % |

These models spread their choices evenly, because training rewards it. So every token reads almost all of its 10 experts, 207 KB in 4 bits. In large models, where Lithium's
cache [earns its place](adaptive-cache.md), use is much more uneven. What makes the small chip possible is reading on demand, not the cache.

## What this does not say

- **No speed.** QEMU counts instructions. It knows nothing about the clock, the caches or the flash of a chip, and one instruction can take many cycles. The code has no vector instructions either.
- **No ESP32 yet.** The ESP32-P4 has RISC-V cores with these instructions, but we have no board and no driver for its flash. The ESP32-S3 has another processor (Xtensa), for which we have
  not even compiled. Both also run system software that takes memory.
- **Not useful as an assistant.** The models continue simple English stories. They cannot answer questions, follow commands or write Turkish. That needs a model trained
  for the task.

## Others

- [esp32-ai](https://github.com/slvDev/esp32-ai) runs a story model with 28.9 M parameters on an ESP32-S3 and reports 9.9 tokens per second. 25 M of them are a table of embeddings in flash, of
  which each token reads a few rows. That is the same principle with tables instead of experts, on a real chip.
- [p-for-llm](https://github.com/cyfrit/p-for-llm) reports about 9 tokens per second for a ternary model with 180.9 M parameters and 29 experts per layer on an ESP32-P4. The experts are in 32 MB of external memory.
- The authors of tlm26 have an engine in C that reads mapped flash, for up to 64 experts. We use their models, not their code, and did not compare.

These numbers are the authors' claims.

## A small chip can also ask a large model

For real answers, let the chip handle the microphone, the display or the sensors and send its question over Wi-Fi to a computer with `lithium serve`. The server speaks the OpenAI
API over plain HTTP; use `--address` and a key in `LITHIUM_API_KEY`, and stay inside your own network. We have not tried it with a chip.

## Repeat it

```sh
sudo apt-get install qemu-system-misc python3-numpy
rustup target add riscv32imafc-unknown-none-elf
python3 experiments/microcontroller/run.py work -o result.json
cargo run --release -p lithium-micro --example measure -- work/e128-4.lmic work/stories.txt
```

Raw data: [chip](../../benchmarks/results/microcontroller-riscv32-qemu.json), [quality and cache](../../benchmarks/results/microcontroller-models.json). On GitHub it is the experiment `microcontroller`.
