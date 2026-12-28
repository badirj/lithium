#!/usr/bin/env python3
"""Compare two builds of lithium with the same memory limit: load time, a long prompt, and real chats.

    python3 scripts/compare_versions.py --old PATH --new PATH --model MOE.gguf --memory 1500M \\
        --chats chats/mixed-test.jsonl -o out.json

The planner of each build divides the memory. Runs alternate (old, new, new, old), so that a machine that
gets slower hits both. The texts of the chats may differ between builds that read prompts in steps of
another size, because kernels then round differently; the output says whether they do.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys


def run(cmd):
    """Output and peak resident memory in bytes, or None where it cannot be read."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr)
    out = p.stdout.read().decode("utf-8")
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        *((n, ctypes.c_size_t) for n in "peak now a b c d e f".split())]

        p.wait()
        c = Counters(cb=ctypes.sizeof(Counters))
        get = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        peak = c.peak if get(int(p._handle), ctypes.byref(c), c.cb) else None
        code = p.returncode
    else:
        _, status, usage = os.wait4(p.pid, 0)
        code = p.returncode = os.waitstatus_to_exitcode(status)
        peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if code:
        sys.exit(f"{cmd} failed with {code}")
    return out, peak


def mib(size):
    return float(size[:-1]) * {"M": 1, "G": 1024}[size[-1]]


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--old", required=True)
    a.add_argument("--new", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--memory", required=True, help="limits, for example 1500M,2G")
    a.add_argument("--contexts", default="2048,8192")
    a.add_argument("--prompt", type=int, default=1900, help="tokens of the long prompt, 0 to skip that test")
    a.add_argument("--chats", help="chats from scripts/fetch_chats.py")
    a.add_argument("--count", type=int, default=6, help="chats to hold")
    a.add_argument("--skip", type=int, default=2, help="chats that only fill the cache")
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--extra", default="", help="more options for lithium, for example '--threads 4'")
    a.add_argument("-o", "--output", required=True)
    a = a.parse_args()
    builds = {"old": os.path.abspath(a.old), "new": os.path.abspath(a.new)}
    rows, part = [], a.output + ".part"

    def add(row):
        rows.append(row)
        with open(a.output, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")
        print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{v}" for k, v in row.items()
                        if k != "text_sha256"), flush=True)

    def common(memory, context):
        return ["--profile", "maximum-capacity", "--context", context, *a.extra.split()], ["--memory", memory]

    for memory in a.memory.split(","):
        for context in a.contexts.split(","):
            options, limit = common(memory, context)
            order = [b for r in range(a.rounds) for b in (["old", "new"], ["new", "old"])[r % 2]]
            for build in order if a.prompt else []:
                run([builds[build], "--json", *limit, "bench", a.model, *options, "--prompt-tokens", str(a.prompt),
                     "--generate-tokens", "48", "--repetitions", "1", "--warmup", "0", "-o", part])
                with open(part, encoding="utf-8") as f:
                    d = json.load(f)
                os.remove(part)
                add({"test": "prompt", "memory": memory, "context": context, "build": build,
                     "load_s": d["load_ms"] / 1e3, "first_token_s": d["first_token_ms"]["median"] / 1e3,
                     "decode_tok_s": d["decode_tok_s"]["median"], "read_gb": d["moe"]["bytes_read"] / 1e9,
                     "peak_mib": d["memory"]["peak_rss"] / 2**20})
            if not a.chats:
                continue
            with open(a.chats, encoding="utf-8") as f:
                chats = f.readlines()[:a.count]
            with open(part, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(chats)
            skip = sum(len(json.loads(c)["messages"]) for c in chats[:a.skip])
            for build in order:
                out, peak = run([builds[build], *limit, "moe", "chats", a.model, part, *options])
                answers = [json.loads(line) for line in out.splitlines()]
                stats = [x["stats"] for x in answers[skip:]]
                text = "\0".join(x["text"] for x in answers)
                add({"test": "chats", "memory": memory, "context": context, "build": build,
                     "prefill_s": sum(s["prefill"] for s in stats) / 1e3,
                     "decode_s": sum(s["decode"] for s in stats) / 1e3,
                     "tokens": sum(s["generated_tokens"] for s in stats),
                     "read_gb": sum(s["moe"]["bytes_read"] for s in stats) / 1e9,
                     "peak_mib": peak and peak / 2**20, "text_sha256": hashlib.sha256(text.encode()).hexdigest()[:12]})
            os.remove(part)
    texts = {(r["memory"], r["context"], r["text_sha256"]) for r in rows if "text_sha256" in r}
    cells = {t[:2] for t in texts}
    print("all texts are equal" if len(texts) == len(cells) else "some texts differ")
    for r in rows:
        over = (r["peak_mib"] or 0) - mib(r["memory"])
        if over > 0:
            print(f"{r['build']} used {over:.1f} MiB more than {r['memory']} in {r['test']}, context {r['context']}")


if __name__ == "__main__":
    main()
