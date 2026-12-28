# Energy per token

Compiled 2026-12-28. Numbers are the authors' claims. **We have not measured energy on any device.** `lithium bench` reads
counters where the system offers them; the development machine offers none.

## Where the energy goes

Energy per token = average power × time per token. Three things spend it: arithmetic, moving data from DRAM, and,
with streaming, reading flash. On top comes what the device uses anyway (screen, radio, leakage), which is why finishing sooner
often saves energy even at higher power.

## What others found

| Work | Finding | How measured |
|---|---|---|
| [MNN-AECS](https://arxiv.org/abs/2506.19884) | Fewer cores while generating: 23 % less energy without loss of speed, because generation waits for memory | Android `BatteryManager`, every 50 ms |
| [EnerInfer](https://arxiv.org/abs/2606.23001) | Choosing NPU and DRAM clocks by prediction: 65 % more tokens per joule on phones, 12 % on a laptop, 24 % on a board, with a floor for speed | Power monitor |
| [DVFS governors](https://arxiv.org/abs/2507.02135) | Default governors are up to 40.4 % slower at equal energy, because CPU, GPU and memory clocks are set separately | Monsoon power monitor |
| [Battery Price](https://arxiv.org/abs/2609.11940) | On two phones `Q4_0` uses least energy; `Q2_K` uses more although it is smaller, since it decodes slowly **[s]** | Phones |
| [Does MoE help on edge](https://arxiv.org/abs/2606.21428) | OLMoE uses 0.96 J per token on a Jetson, Llama 3.2 1B 0.45 J | Jetson sensors |

**[s]**: from a machine-made summary, not checked in the text.

None of them covers reading weights from flash, streamed experts or ternary weights.

## What Lithium does with it

- The planner already uses few cores for generation, for the reason that MNN-AECS measured.
- Lithium does not set clocks. On phones that needs root.
- `lithium bench` reports joules per token from two sources (experimental; the reader is tested with simulated
  files, not on a device):

| Source | Where | Covers | Limits |
|---|---|---|---|
| `rapl` | Linux on Intel and AMD | Processor package, and DRAM if exposed | Often readable by root only; no storage |
| `battery` | Android and Linux laptops on battery | The whole device | Some systems refuse access to apps; updates slowly |

## How to measure so that the number means something

1. Unplug the charger, use flight mode and fixed brightness, and close other apps.
2. Measure idle power first and report both values: with and without it.
3. Run for minutes. Battery gauges update slowly, some only every few seconds.
4. Start each run at the same temperature, and alternate the variants (A B B A).
5. Report joules per token *and* tokens per second. One without the other hides the trade.
6. Do not compare devices by battery gauge. Calibration differs; compare variants on one device.
