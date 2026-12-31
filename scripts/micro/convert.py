"""Make a file for crates/lithium-micro from a checkpoint of https://huggingface.co/h1matthew/tlm26.

    python scripts/micro/convert.py model.pt tok512.vocab model.lmic --bits 4

The checkpoint is a pickle, which could run programs. This reads only tensors and plain values from it.
"""

import argparse
import pickle
import struct
import zipfile
from collections import OrderedDict

import numpy as np

GROUP = 64
STORAGES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "LongStorage": np.int64}


class Storage:
    def __init__(self, kind):
        self.kind = kind


def rebuild(storage, offset, size, stride, *_):
    step = storage.itemsize
    view = np.lib.stride_tricks.as_strided(storage[offset:], size, [s * step for s in stride])
    return np.array(view)


class Checkpoint(pickle.Unpickler):
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        name = next(n for n in self.zip.namelist() if n.endswith("/data.pkl"))
        self.root = name.split("/")[0]
        super().__init__(self.zip.open(name))

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch" and name in STORAGES:
            return Storage(STORAGES[name])
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild
        raise pickle.UnpicklingError(f"refused: {module}.{name}")

    def persistent_load(self, pid):
        return np.frombuffer(self.zip.read(f"{self.root}/data/{pid[2]}"), dtype=pid[1].kind)


def quantized(weights, bits):
    """Scales of all groups, then the weights. The layout is described in crates/lithium-micro/src/tensor.rs."""
    most = 2 ** (bits - 1) - 1
    groups = weights.astype(np.float32).reshape(-1, GROUP)
    scales = np.abs(groups).max(1, keepdims=True) / most
    scales[scales == 0] = 1
    numbers = np.clip(np.round(groups / scales), -most, most).astype(np.int8).view(np.uint8)
    if bits == 4:
        numbers = (numbers[:, : GROUP // 2] & 15) | (numbers[:, GROUP // 2 :] << 4)
    return scales.astype("<f4").tobytes() + numbers.tobytes()


def pieces(path):
    texts = []
    for line in open(path, encoding="utf-8").read().split("\n"):
        if line:
            texts.append(line.rsplit("\t", 1))
    # The engine takes the number of a token as its rank when it merges.
    ranks = [float(score) for _, score in texts[259:]]
    assert ranks == sorted(ranks, reverse=True) and len(set(ranks)) == len(ranks)
    out = b""
    for i, (text, _) in enumerate(texts):
        if i < 3:
            text = b""
        elif i < 259:
            assert text == f"<0x{i - 3:02X}>"
            text = bytes([i - 3])
        else:
            text = text.replace("\u2581", " ").encode()
        out += bytes([len(text)]) + text
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("vocabulary")
    p.add_argument("out")
    p.add_argument("--bits", type=int, choices=[4, 8], default=4, help="for each weight of an expert")
    a = p.parse_args()
    data = Checkpoint(a.checkpoint).load()
    args, w = data["model_args"], data["model"]
    width, layers, experts = args["dim"], args["n_layers"], args["n_experts"]
    hidden = w["layers.0.feed_forward.experts.0.w1.weight"].shape[0]

    core = b""
    for i in range(layers):
        at = f"layers.{i}."
        for name in ("attention.wq", "attention.wk", "attention.wv", "attention.wo", "feed_forward.gate"):
            core += quantized(w[f"{at}{name}.weight"], 8)
    core += quantized(w["output.weight"], 8)
    for i in range(layers):
        for name in ("attention_norm", "ffn_norm"):
            core += w[f"layers.{i}.{name}.weight"].astype("<f4").tobytes()
    core += w["norm.weight"].astype("<f4").tobytes()
    text = pieces(a.vocabulary)

    # Flash is mapped and erased in pages.
    experts_at = -(-(64 + len(core) + len(text)) // 4096) * 4096
    numbers = [width, layers, args["n_heads"], args["n_kv_heads"], hidden, args["vocab_size"]]
    numbers += [args["max_seq_len"], experts, args["moe_top_k"], a.bits, len(core), len(text), experts_at]
    out = b"LMIC" + struct.pack("<14I", 1, *numbers)
    out = (out.ljust(64, b"\0") + core + text).ljust(experts_at, b"\0")
    with open(a.out, "wb") as f:
        f.write(out)
        for i in range(layers):
            for e in range(experts):
                for part in ("w1", "w3", "w2"):
                    f.write(quantized(w[f"layers.{i}.feed_forward.experts.{e}.{part}.weight"], a.bits))
        parameters = sum(v.size for k, v in w.items() if k != "tok_embeddings.weight")
        print(f"{a.out}: {parameters:,} parameters, {f.tell():,} bytes, {len(core):,} of them for every token")


if __name__ == "__main__":
    main()
