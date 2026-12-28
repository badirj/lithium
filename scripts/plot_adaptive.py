#!/usr/bin/env python3
"""Tables, confidence intervals and charts for docs/research/adaptive-cache.md. Needs matplotlib.

    python3 scripts/plot_adaptive.py benchmarks/results/adaptive-cache-test.tsv docs/research

The input is what `CHATS=1 ... --example adaptive -- --set final2` prints for the test traces.
"""

import os
import random
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
MODELS = {"g1": "Granite 3.1 1B", "granite-3b": "Granite 3.1 3B", "granite-4-tiny": "Granite 4.0 H Tiny",
          "olmoe": "OLMoE 1B-7B", "gpt-oss": "gpt-oss 20B", "qwen3-30b": "Qwen3 30B-A3B"}
FULL = "[1.0, 4.0, 16.0, 64.0, 256.0] "
NAMES = {"Trust in prompts by log loss, memory 2000": "Forecast (new default)",
         f"Forecast {FULL}rate 0 from Granite": "Forecast, prompts always count",
         f"Forecast {FULL}rate 0.02": "Forecast, weights learned online",
         "Shadow 2000": "Half-life chosen by shadow caches", "Rate 16, per token": "LFRU, prompts per token",
         "Rate 16": "LFRU (old default)", "LCNU, single tokens": "LCNU, without prompts", "LCNU": "LCNU",
         "FOLLOW": "FOLLOW", "S3-FIFO": "S3-FIFO", "LeCaR": "LeCaR", "ARC": "ARC", "LRU": "LRU", "LFU": "LFU",
         "= Best per part": "Bound: best half-life per topic", "= Belady": "Bound: Belady"}


def mean(v):
    return sum(v) / len(v)


def read(path):
    rows = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            trace, cache, policy, miss, ratio, gap, *chats = line.rstrip("\n").split("\t")
            if policy in NAMES:
                model = next(m for m in MODELS if trace.startswith(m + "-"))
                chats = [int(c) for c in chats[0].split(",")] if chats else []
                rows[NAMES[policy]][model, trace, int(cache)] = float(miss), float(ratio), float(gap), chats
    return rows


def per_model(rows, name, column):
    return {m: mean([v[column] for k, v in rows[name].items() if k[0] == m]) for m in MODELS}


def interval(new, old, times=10000):
    """95 % interval of the change in misses when whole chats are drawn again. A chat is one unit in all
    loads of its trace, so neighbouring tokens are not counted as independent."""
    rng, n = random.Random(1), len(new)
    ratios = []
    for _ in range(times):
        pick = [rng.randrange(n) for _ in range(n)]
        ratios.append(sum(new[i] for i in pick) / max(sum(old[i] for i in pick), 1) - 1)
    ratios.sort()
    return ratios[int(times * 0.025)], ratios[int(times * 0.975)]


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)


def save(fig, folder, name):
    path = os.path.join(folder, name)
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    with open(path, encoding="utf-8") as f:
        text = re.sub(r"[ \t]+\n", "\n", f.read())
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    rows, folder = read(sys.argv[1]), sys.argv[2]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                         "text.color": INK, "svg.hashsalt": "lithium", "svg.fonttype": "none"})

    print("| Policy | " + " | ".join(MODELS.values()) + " | Mean | Worst case |")
    print("|---|" + "---:|" * (len(MODELS) + 2))
    order = [n for n in NAMES.values() if n in rows]
    for n in order:
        d = {m: 100 * (v - 1) for m, v in per_model(rows, n, 1).items()}
        worst = max(100 * (v[1] - 1) for v in rows[n].values())
        print(f"| {n} | " + " | ".join(f"{v:+.1f}" for v in d.values()) + f" | {mean(list(d.values())):+.1f} | {worst:+.1f} |")

    print("\n| Model | Fewer misses than LFRU at 50 %, by load | 95 % interval |\n|---|---:|---:|")
    new, old = rows["Forecast (new default)"], rows["LFRU (old default)"]
    for (model, trace, cache), v in sorted(new.items()):
        if cache == 50 and v[3]:
            a, b = interval(v[3], old[model, trace, cache][3])
            print(f"| {trace} | {100 * (v[1] - 1):+.1f} % | {100 * a:+.1f} to {100 * b:+.1f} % |")

    # Change in misses against LFRU: mean of the models, and the range from the best to the worst model.
    shown = [n for n in order if n not in ("LRU", "ARC", "LFU", "Bound: Belady", "LFRU (old default)", "LCNU")]
    shown.sort(key=lambda n: mean(list(per_model(rows, n, 1).values())))
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=1)
    for y, n in enumerate(reversed(shown)):
        d = [100 * (v - 1) for v in per_model(rows, n, 1).values()]
        color = BLUE if n == "Forecast (new default)" else GRAY
        ax.plot([min(d), max(d)], [y, y], color=color, linewidth=2, solid_capstyle="round", alpha=0.55)
        ax.plot(mean(d), y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{mean(d):+.1f} %", (1, y), (4, 0), xycoords=("axes fraction", "data"), va="center",
                    textcoords="offset points", fontsize=9, color=INK if color == BLUE else MUTED)
    ax.set_yticks(range(len(shown)), reversed(shown))
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Misses compared with LFRU in percent. Dot: mean of six models. Line: best to worst model",
                  fontsize=9, color=MUTED)
    ax.margins(x=0.08)
    ax.set_title("Half of the gain comes from counting prompts correctly", loc="left", fontsize=12, color=INK)
    save(fig, folder, "adaptive-cache-policies.svg")

    # Miss rate by cache size.
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.8), sharex=True, layout="constrained")
    lines = [("Bound: Belady", GRAY, "--"), ("LCNU, without prompts", ORANGE, "-"), ("LFRU (old default)", AQUA, "-"),
             ("Forecast (new default)", BLUE, "-")]
    for ax, (m, title) in zip(axes.flat, MODELS.items()):
        style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for n, color, dash in lines:
            by = defaultdict(list)
            for (model, _, cache), v in rows[n].items():
                if model == m:
                    by[cache].append(v[0])
            x = sorted(by)
            ax.plot(x, [mean(by[c]) for c in x], dash, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", label=n)
        ax.set_ylim(0, 65)
        ax.set_xticks([20, 35, 50, 70])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.supxlabel("Cache size in percent of all experts", fontsize=9, color=MUTED)
    fig.supylabel("Misses in percent of lookups", fontsize=9, color=MUTED)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper left", ncols=4, frameon=False, fontsize=9)
    save(fig, folder, "adaptive-cache-sizes.svg")


if __name__ == "__main__":
    main()
