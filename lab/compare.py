"""Is the difference between two measurements real? Python standard library only.

    lithium --json eval MODEL_A --questions q.jsonl > a.json
    lithium --json eval MODEL_B --questions q.jsonl > b.json
    python lab/compare.py questions a.json b.json

    python lab/compare.py samples "36.1 35.9 36.4 36.0 36.2" "38.0 37.5 38.3 37.9 38.1"

`questions` compares two models on the same questions (exact McNemar test). Only questions that one
model gets right and the other gets wrong carry information.
`samples` compares repeated measurements, such as tokens per second or joules per token
(permutation test on the difference of the means).
"""

import argparse
import json
import math
import random
import statistics


def mcnemar(a, b):
    """(only a right, only b right, two-sided p)"""
    if len(a) != len(b):
        raise SystemExit("the two files do not answer the same questions")
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_a, only_b, min(p, 1.0)


def permutation(a, b, rounds=20000, seed=1):
    """Two-sided p: how often would shuffled labels give a difference at least this large?"""
    diff = abs(statistics.fmean(a) - statistics.fmean(b))
    pool, rng, extreme = list(a) + list(b), random.Random(seed), 0
    for _ in range(rounds):
        rng.shuffle(pool)
        d = abs(statistics.fmean(pool[:len(a)]) - statistics.fmean(pool[len(a):]))
        extreme += d >= diff - 1e-12
    return (extreme + 1) / (rounds + 1)


def verdict(p):
    return ("The difference is unlikely to be chance." if p < 0.05 else
            "This could be chance. It does not show that the two are equal; more data may tell.")


def right(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)["questions"]["right"]


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("kind", choices=["questions", "samples"])
    a.add_argument("a")
    a.add_argument("b")
    a = a.parse_args()
    if a.kind == "questions":
        x, y = right(a.a), right(a.b)
        only_a, only_b, p = mcnemar(x, y)
        print(f"A {100 * sum(x) / len(x):.1f} % right, B {100 * sum(y) / len(y):.1f} %, {len(x)} questions")
        print(f"only A right: {only_a}, only B right: {only_b}, p = {p:.4f}")
    else:
        x, y = [[float(v) for v in s.replace(",", " ").split()] for s in (a.a, a.b)]
        p = permutation(x, y)
        mx, my = statistics.fmean(x), statistics.fmean(y)
        print(f"A {mx:.4g}, B {my:.4g}, B is {100 * (my / mx - 1):+.1f} % different, p = {p:.4f}")
    print(verdict(p))


if __name__ == "__main__":
    main()
