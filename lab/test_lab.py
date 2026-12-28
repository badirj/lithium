"""python lab/test_lab.py [--lithium PATH]   With a binary, the simulator is compared with Lithium's."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache  # noqa: E402
import compare  # noqa: E402
import entropy  # noqa: E402

LITHIUM = None


def routing(visits=1500, layers=4, experts=16, used=4):
    """Random routing with favourites that change, so that the policies differ, and some prompts."""
    rng = random.Random(7)
    weights = [[rng.random() ** 3 for _ in range(experts)] for _ in range(layers)]
    for i in range(visits):
        layer = i % layers
        if rng.random() < 0.02:
            rng.shuffle(weights[layer])
        w = weights[layer]
        counts = [0] * experts
        for _ in range(20 if i // layers % 30 == 0 else 1):  # tokens
            for e in sorted(range(experts), key=lambda e: rng.random() ** (1 / (w[e] + 1e-3)))[-used:]:
                counts[e] += 1
        yield layer, [f"{e}*{n}" if n > 1 else str(e) for e, n in enumerate(counts) if n]


class Lab(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.writelines(f"{l}:{','.join(e)}\n" for l, e in routing())
        self.path = f.name
        self.addCleanup(os.remove, f.name)

    def test_small_example(self):
        visits = [cache.Visit(0, [e], []) for e in [0, 1, 0, 2, 0, 1]]
        # Two slots: LRU evicts 1 for 2 and misses it at the end; 0 always hits.
        self.assertEqual(cache.simulate(visits, cache.Lru(), 2, 0), 2 / 6)
        self.assertEqual(cache.simulate(visits, cache.Optimal(visits), 2, 0), 2 / 6)

    def test_optimal_is_a_bound(self):
        visits = cache.read_trace(self.path)
        for slots in (8, 20, 40):
            best = cache.simulate(visits, cache.Optimal(visits), slots)
            for p in (cache.Lru, cache.Lfu, cache.Lfru):
                self.assertLessEqual(cache.simulate(visits, p(), slots), best)

    def test_same_numbers_as_lithium(self):
        if not LITHIUM:
            self.skipTest("no --lithium")
        out = subprocess.run([LITHIUM, "--json", "moe", "simulate", self.path, "--sizes", "20,50,80"],
                             capture_output=True, text=True, check=True).stdout
        visits = cache.read_trace(self.path)
        for row in json.loads(out)["rows"]:
            for name, policy in (("lru", cache.Lru()), ("lfu", cache.Lfu()), ("lfru", cache.Lfru()),
                                 ("forecast", cache.Forecast(visits)),
                                 ("optimal", cache.Optimal(visits))):
                self.assertAlmostEqual(cache.simulate(visits, policy, row["slots"]), row[name], places=9, msg=name)

    def test_entropy(self):
        block = bytes(2) + bytes(16)
        self.assertEqual(entropy.share_left(block * 9, 18, 2), (0, 0))
        every_code = b"".join(bytes([0, 0]) + bytes([i * 17] * 16) for i in range(16))
        bits, left = entropy.share_left(every_code, 18, 2)
        self.assertAlmostEqual(bits, 4)
        self.assertAlmostEqual(left, 16 / 18)

    def test_statistics(self):
        self.assertEqual(compare.mcnemar([1, 1, 0], [1, 1, 0]), (0, 0, 1.0))
        self.assertAlmostEqual(compare.mcnemar([1] * 10, [0] * 10)[2], 2 / 1024)
        self.assertLess(compare.permutation([1, 2, 1, 2, 1], [9, 8, 9, 8, 9]), 0.02)
        self.assertGreater(compare.permutation([1, 2, 1, 2, 1], [2, 1, 2, 1, 2]), 0.5)


if __name__ == "__main__":
    if "--lithium" in sys.argv:
        i = sys.argv.index("--lithium")
        LITHIUM = os.path.abspath(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    unittest.main()
