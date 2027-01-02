"""ClassLRU, the eviction rule of llama.cpp's expert cache for graphics cards (MIT, src/llama-moe-cache.cpp at
b13735), which chonk.cpp uses, too. Written anew for lab/cache.py:

    python lab/cache.py trace.txt --policy lab/class_lru.py:ClassLru
"""

import math
from collections import defaultdict


class ClassLru:
    """Evicts the largest age / 2^class. The class is the binary logarithm of a use count that halves every
    128 tokens, as it was at the last use; the age is counted in tokens of the expert's own layer."""

    half_life, classes = 128, 8

    def __init__(self):
        self.clock, self.pending = defaultdict(int), defaultdict(int)
        self.uses, self.last = defaultdict(float), {}
        self.layer, self.per_token = None, None

    def visit(self, v):
        if self.layer is not None:
            self.clock[self.layer] += self.pending.pop(self.layer)
        self.layer = v.layer
        total = sum(v.counts)
        self.per_token = min(self.per_token or total, total)
        self.pending[v.layer] = max(total // self.per_token, 1)
        now = self.clock[v.layer]
        for e in v.experts:
            key = v.layer, e
            self.uses[key] = self.uses[key] * 0.5 ** ((now - self.last.get(key, now)) / self.half_life) + 1
            self.last[key] = now

    def score(self, key):
        c = min(self.classes - 1, int(math.log2(self.uses[key])))
        return -(self.clock[key[0]] - self.last[key]) / 2 ** c
