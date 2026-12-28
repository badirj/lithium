#!/usr/bin/env python3
"""How much could lossless compression shrink the experts of a GGUF file at most?

    python3 lab/entropy.py MODEL.gguf

Counts how often each 4-bit code occurs (order-0 entropy). A coder that looks at single codes cannot do
better. The scales in front of each block are counted per byte position.
"""

import argparse
import math
import struct
import sys
from collections import Counter

# ggml type: name, bytes per block, bytes of scales in front of the 4-bit codes
FORMATS = {2: ("Q4_0", 18, 2), 12: ("Q4_K", 144, 16), 39: ("MXFP4", 17, 1)}
WEIGHTS = {2: 32, 12: 256, 39: 32}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def tensors(f):
    """Yield name, dimensions, type and file offset of every tensor."""
    def number(kind):
        return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))[0]

    def value(kind):
        if kind == 8:
            return f.read(number("Q"))
        if kind == 9:
            kind, n = number("I"), number("Q")
            return [value(kind) for _ in range(n)]
        return number(SCALARS[kind])

    if f.read(4) != b"GGUF":
        sys.exit("not a GGUF file")
    number("I")
    count, pairs = number("Q"), number("Q")
    alignment = 32
    for _ in range(pairs):
        key = f.read(number("Q"))
        v = value(number("I"))
        if key == b"general.alignment":
            alignment = v
    found = []
    for _ in range(count):
        name = f.read(number("Q")).decode()
        dims = [number("Q") for _ in range(number("I"))]
        found.append((name, dims, number("I"), number("Q")))
    base = (f.tell() + alignment - 1) // alignment * alignment
    return [(name, dims, kind, base + at) for name, dims, kind, at in found]


def entropy(counts):
    n = sum(counts.values())
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def share_left(data, block, scales):
    """Bits per code, and the size after ideal coding as a share of the size before."""
    codes = Counter()
    for i in range(scales, block):
        for byte, n in Counter(data[i::block]).items():
            codes[byte & 15] += n
            codes[byte >> 4] += n
    bits = entropy(codes)
    rest = sum(entropy(Counter(data[i::block])) for i in range(scales))
    return bits, (bits * 2 * (block - scales) + rest) / 8 / block


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("model")
    a.add_argument("--sample", type=int, default=1 << 20, help="bytes to read per tensor")
    a = a.parse_args()
    results = {}
    with open(a.model, "rb") as f:
        for name, dims, kind, at in tensors(f):
            if "_exps" not in name or kind not in FORMATS:
                continue
            label, block, scales = FORMATS[kind]
            size = math.prod(dims) // WEIGHTS[kind] * block
            f.seek(at)
            data = f.read(min(size, a.sample) // block * block)
            results.setdefault((name.split(".")[-2], label), []).append(share_left(data, block, scales))
    if not results:
        sys.exit("no experts in a 4-bit format that this script knows")
    for (part, label), r in sorted(results.items()):
        bits, left = (sum(x) / len(r) for x in zip(*r))
        print(f"{part:16} {label:5}  {len(r):3} tensors  {bits:.3f} of 4 bits per code, {left:.1%} of the size left")


if __name__ == "__main__":
    main()
