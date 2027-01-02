#!/usr/bin/env python3
"""Measure drafting from the text (`--speculate`) on tasks that repeat their prompt and tasks that do not.

    python scripts/speculation.py --lithium PATH --model NAME [--expert-cache 250M] -o out.json
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

PASSAGE = (
    "The harbour master, Ms Okafor, keeps a log of every vessel. On Tuesday the ferry Northern Star "
    "arrived at 06:40 with 212 passengers, the trawler Blue Heron at 07:15 with nine tonnes of cod, and "
    "the tanker Meridian at 11:05 with 4,300 tonnes of fuel oil. The Northern Star left again at 08:30. "
    "Because of the storm warning, the Blue Heron stayed until Thursday, and the Meridian waited outside "
    "the breakwater for two days before the pilot boat could reach her."
)
CODE = """def total(items, tax):
    result = 0
    for item in items:
        result = result + item.price * item.count
    result = result + result * tax
    return result

def average(items):
    result = 0
    for item in items:
        result = result + item.price
    return result / len(items)
"""
FILE = """class Inventory:
    def __init__(self, name, capacity):
        self.name = name
        self.capacity = capacity
        self.items = {}
        self.history = []

    def add(self, sku, count, price):
        if count <= 0:
            raise ValueError("count must be positive")
        if self.total_count() + count > self.capacity:
            raise OverflowError("the store is full")
        old = self.items.get(sku, (0, price))
        self.items[sku] = (old[0] + count, price)
        self.history.append(("add", sku, count))

    def remove(self, sku, count):
        if sku not in self.items:
            raise KeyError(sku)
        have, price = self.items[sku]
        if count > have:
            raise ValueError("not enough in stock")
        if count == have:
            del self.items[sku]
        else:
            self.items[sku] = (have - count, price)
        self.history.append(("remove", sku, count))

    def total_count(self):
        return sum(count for count, _ in self.items.values())

    def total_value(self):
        return sum(count * price for count, price in self.items.values())

    def report(self):
        lines = [f"Inventory of {self.name}"]
        for sku, (count, price) in sorted(self.items.items()):
            lines.append(f"{sku}: {count} at {price:.2f}")
        lines.append(f"Value: {self.total_value():.2f}")
        return "\\n".join(lines)
"""
TASKS = {
    "rewrite file": f"Change the text \"the store is full\" to \"no space left\" in this file. Answer with the whole file only.\n\n{FILE}",
    "edit code": f"Rename the variable `result` to `amount` in this code. Answer with the full code only.\n\n{CODE}",
    "correct text": f"Repeat this text word for word, but write every time without a colon.\n\n{PASSAGE}",
    "question": f"{PASSAGE}\n\nList each vessel with its arrival time and its cargo.",
    "story": "Write a short story about a lighthouse that nobody has visited for years.",
}


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--expert-cache")
    a.add_argument("--drafts", default="0,4,8")
    a.add_argument("--tokens", type=int, default=96)
    a.add_argument("--tasks", help="comma-separated subset of the tasks")
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--suffix", default="", help="added to every prompt, for example ' /no_think'")
    a.add_argument("-o", "--output")
    a = a.parse_args()
    a.lithium = os.path.abspath(a.lithium)
    tasks = {k: v for k, v in TASKS.items() if not a.tasks or k in a.tasks.split(",")}
    drafts = [int(d) for d in a.drafts.split(",")]
    runs = {}
    for _ in range(a.rounds):
        for task, prompt in tasks.items():
            for d in drafts:
                cmd = [a.lithium, "--json", "run", a.model, "--prompt", prompt + a.suffix, "--temperature", "0"]
                cmd += ["-n", str(a.tokens), "--context", "1024", "--speculate", str(d)]
                if a.expert_cache:
                    cmd += ["--expert-cache", a.expert_cache]
                p = subprocess.run(cmd, capture_output=True, encoding="utf-8")
                if p.returncode:
                    sys.exit(p.stderr)
                runs.setdefault((task, d), []).append(json.loads(p.stdout)["result"])
    rows = []
    print("| Task | Draft | Tokens/s | Speedup | Drafts right | Read per token | Same text |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for (task, d), rs in runs.items():
        def speed(x):
            return (x["stats"]["generated_tokens"] - 1) / x["stats"]["decode"] * 1e3
        s, base = rs[0]["stats"], runs[(task, drafts[0])]
        row = {
            "task": task,
            "draft": d,
            "tokens": s["generated_tokens"],
            "tok_s": [speed(x) for x in rs],
            "drafted": s["drafted_tokens"],
            "accepted": s["accepted_tokens"],
            "bytes_per_token": s["moe"]["bytes_read"] / s["generated_tokens"] if s["moe"] else None,
            "same_text": sum(x["text"] == base[0]["text"] for x in rs) / len(rs),
        }
        rows.append(row)
        gain = statistics.median(row["tok_s"]) / statistics.median(speed(x) for x in base)
        right = f"{s['accepted_tokens']}/{s['drafted_tokens']}"
        read = f"{row['bytes_per_token'] / 2**20:.1f} MiB" if s["moe"] else "-"
        print(f"| {task} | {d} | {statistics.median(row['tok_s']):.1f} | {gain:.2f} | {right} | {read} | {100 * row['same_text']:.0f} % |")
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            # Names only: the folders of a machine are nobody's business.
            setup = vars(a) | {"lithium": os.path.basename(a.lithium), "model": os.path.basename(a.model), "output": None}
            json.dump({"arguments": setup, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
