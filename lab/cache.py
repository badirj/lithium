"""A small simulator for expert caches, made to be read and changed. Python standard library only.

    lithium moe trace granite-1b-moe -o trace.txt --text FILE
    python lab/cache.py trace.txt --sizes 20,35,50

A trace has one line per layer and evaluation: which experts the router chose, how many tokens chose
each (`7*3`), and optionally the router's score of every expert. The policies here do what `lithium moe simulate` does and are
checked against it, so a policy of your own is compared with numbers that you can trust.

Your own policy: copy a class, change `score`, and pass it with --policy lab/my_policy.py:MyPolicy.
"""

import argparse
import bisect
import importlib.util
import math
from collections import defaultdict
from typing import NamedTuple


class Visit(NamedTuple):
    layer: int
    experts: list
    scores: list
    counts: list = ()


class Trace(list):
    """Visits, plus the number of experts of the whole model and the marks (visit, label)."""

    experts, marks = 0, ()

    def capacity(self):
        """Experts that a full cache holds. Old traces do not name the model's number, so for them it
        is what was seen, which is too small if the text did not use every expert."""
        return max(self.experts, len({(v.layer, e) for v in self for e in v.experts}))


def read_trace(path):
    trace = Trace()
    trace.marks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                word, _, value = line[1:].strip().partition(" ")
                if word == "experts":
                    trace.experts = int(value)
                elif word == "mark":
                    trace.marks.append((len(trace), value))
                continue
            if line.startswith("@"):  # the tokens of the next evaluation
                continue
            layer, rest = line.strip().split(":", 1)
            experts, _, scores = rest.partition("|")
            items = [e.partition("*") for e in experts.split(",")]
            trace.append(Visit(int(layer), [int(e) for e, _, _ in items],
                               [float(s) for s in scores.split(",") if s], [int(n or 1) for _, _, n in items]))
    return trace


class Policy:
    """The cache evicts the expert with the lowest score. A key is (layer, expert)."""

    def visit(self, visit):
        """Learn from a visit. Called before the experts of the visit are looked up."""

    def score(self, key):
        raise NotImplementedError


class Lru(Policy):
    """Least recently used."""

    def __init__(self):
        self.clock, self.last = 0, {}

    def visit(self, v):
        for e in v.experts:
            self.clock += 1
            self.last[v.layer, e] = self.clock

    def score(self, key):
        return self.last[key]


class Lfu(Policy):
    """Least frequently used since the start."""

    def __init__(self):
        self.count = defaultdict(int)

    def visit(self, v):
        for e in v.experts:
            self.count[v.layer, e] += 1

    def score(self, key):
        return self.count[key]


class Lfru(Policy):
    """Use rate that halves after 16 visits of the layer: frequency that forgets."""

    half_life = 16

    def __init__(self):
        self.decay = 0.5 ** (1 / self.half_life)
        self.rate, self.seen, self.visits = defaultdict(float), {}, defaultdict(int)

    def visit(self, v):
        self.visits[v.layer] += 1
        now = self.visits[v.layer]
        for e in v.experts:
            key = v.layer, e
            self.rate[key] = self.rate[key] * self.decay ** (now - self.seen.get(key, 0)) + 1
            self.seen[key] = now

    def score(self, key):
        return self.rate[key] * self.decay ** (self.visits[key[0]] - self.seen[key])


class Forecast(Policy):
    """Longest expected wait: the known time until the layer runs again, plus the expected number of
    rounds in which it does not choose the expert. See docs/research/adaptive-cache.md."""

    rates = (1, 0.12), (16, 0.23), (64, 0.34), (256, 0.20)  # half-life in tokens, weight
    memory = 2000

    def __init__(self, visits):
        self.layers = sorted({v.layer for v in visits})
        self.width = max(visits.experts // len(self.layers), 1 + max(e for v in visits for e in v.experts))
        self.per_token = min(len(v.experts) for v in visits)  # a constant of the model
        size = len(self.layers) * self.width
        self.rate = [[[0.0] * 4 for _ in range(size)] for _ in range(2)]  # with and without prompts
        self.mass = [[[0.0] * 4 for _ in self.layers] for _ in range(2)]
        self.chance = [[self.guess([0.0] * 4, [0.0] * 4)] * size for _ in range(2)]
        self.lead, self.now = 0.0, 0

    def guess(self, rate, mass):
        x = 0.0
        for r, m, (_, weight) in zip(rate, mass, self.rates):
            p = min(max(r / max(m, 1), 0.002), 0.998)
            x += weight * math.log(p / (1 - p))
        return 1 / (1 + math.exp(-x))

    def visit(self, v):
        self.now = self.layers.index(v.layer)
        first, tokens = self.now * self.width, max(sum(v.counts) // self.per_token, 1)
        used = dict(zip(v.experts, v.counts))
        self.lead *= 0.5 ** (1 / self.memory)
        if tokens == 1:
            for e in range(self.width):
                a, b = (min(max(c[first + e], 0.002), 0.998) for c in self.chance)
                self.lead += math.log(a / b if e in used else (1 - a) / (1 - b))
        for rate, mass, chance in list(zip(self.rate, self.mass, self.chance))[:2 if tokens == 1 else 1]:
            m = mass[self.now]
            for h, (half_life, _) in enumerate(self.rates):
                decay = 0.5 ** (1 / half_life)
                keep = decay ** tokens
                added = (1 - keep) / (1 - decay)
                m[h] = m[h] * keep + added
                for e in range(self.width):
                    rate[first + e][h] = rate[first + e][h] * keep + added * used.get(e, 0) / tokens
            for k in range(first, first + self.width):
                chance[k] = self.guess(rate[k], m)

    def score(self, key):
        layer, n = self.layers.index(key[0]), len(self.layers)
        p = self.chance[0 if self.lead >= 0 else 1][layer * self.width + key[1]]
        return -(((layer - self.now) % n or n) + n * (1 - p) / p)


class Optimal(Policy):
    """Belady's policy: evict what is needed last. It knows the future, so it is a bound."""

    def __init__(self, visits):
        self.now, self.uses = -1, defaultdict(list)
        for i, v in enumerate(visits):
            for e in v.experts:
                self.uses[v.layer, e].append(i)

    def visit(self, v):
        self.now += 1

    def score(self, key):
        uses = self.uses[key]
        i = bisect.bisect_right(uses, self.now)
        return -uses[i] if i < len(uses) else float("-inf")


def simulate(visits, policy, slots, warmup=None):
    """Hit rate with room for `slots` experts. The first fifth of the visits is not counted.

    All experts of a visit are needed at once, so none of them can be evicted for another one.
    Checking them one after the other instead would give wrong hit rates.
    """
    warmup = len(visits) // 5 if warmup is None else warmup
    cache, hits, lookups = set(), 0, 0
    for i, v in enumerate(visits):
        policy.visit(v)
        need = {(v.layer, e) for e in v.experts}
        missing = need - cache
        if i >= warmup:
            lookups += len(need)
            hits += len(need) - len(missing)
        over = len(cache) + len(missing) - slots
        if over > 0:
            victims = sorted(cache - need, key=lambda k: (policy.score(k), k))
            cache.difference_update(victims[:over])
        cache |= missing
    return hits / max(lookups, 1)


def load_policy(spec):
    path, _, name = spec.rpartition(":")
    module = importlib.util.spec_from_file_location("own_policy", path)
    m = importlib.util.module_from_spec(module)
    module.loader.exec_module(m)
    return getattr(m, name)


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("traces", nargs="+")
    a.add_argument("--sizes", default="20,35,50,65,80", help="cache sizes in percent of all experts")
    a.add_argument("--policy", action="append", default=[], metavar="FILE:CLASS")
    a = a.parse_args()
    policies = [Lru, Lfu, Lfru, Forecast] + [load_policy(p) for p in a.policy]
    print("| Trace | Cache | " + " | ".join(p.__name__ for p in policies) + " | Optimal |")
    print("|---|---:|" + "---:|" * (len(policies) + 1))
    for path in a.traces:
        visits = read_trace(path)
        experts = visits.capacity()
        widest = max(len(v.experts) for v in visits)
        for size in map(int, a.sizes.split(",")):
            slots = max(experts * size // 100, widest)
            rates = [simulate(visits, p(visits) if p is Forecast else p(), slots) for p in policies] + [simulate(visits, Optimal(visits), slots)]
            print(f"| {path} | {size} % | " + " | ".join(f"{100 * r:.1f}" for r in rates) + " |")


if __name__ == "__main__":
    main()
