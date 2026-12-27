#!/usr/bin/env python3
"""Compare Lithium with unmodified llama.cpp on the same model, threads and context.

Every variant runs as its own process. Variants take turns, so that a change in background load hits
all of them. Peak memory comes from the operating system, not from the programs.

    python scripts/compare_llama.py --llama-bench PATH --lithium PATH --model FILE -o out.json
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time


def run(cmd):
    """Run a command; return (stdout, seconds, peak resident bytes, peak private bytes)."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=out, stderr=err)
        if os.name == "nt":
            p.wait()
            peak, private = windows_peak(int(p._handle))
        else:
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            # Linux reports KiB, macOS bytes.
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            private = None
        seconds = time.perf_counter() - start
        out.seek(0)
        err.seek(0)
        if p.returncode:
            sys.exit(f"{cmd} failed with {p.returncode}:\n{err.read().decode(errors='replace')}")
        return out.read().decode(), seconds, peak, private


def windows_peak(handle):
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t)
            for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    f = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not f(handle, ctypes.byref(c), c.cb):
        raise ctypes.WinError()
    return c.PeakWorkingSetSize, c.PeakPagefileUsage


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--llama-bench", required=True)
    a.add_argument("--lithium", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--threads", type=int, default=6)
    a.add_argument("--prompt", type=int, default=128)
    a.add_argument("--generate", type=int, default=64)
    a.add_argument("--rounds", type=int, default=4)
    a.add_argument("--repetitions", type=int, default=3)
    a.add_argument("--variants", help="comma-separated subset of variants")
    a.add_argument("-o", "--output")
    a = a.parse_args()
    a.llama_bench, a.lithium = map(os.path.abspath, (a.llama_bench, a.lithium))
    ctx = -(-(a.prompt + a.generate) // 256) * 256
    p, n, t, r = map(str, (a.prompt, a.generate, a.threads, a.repetitions))
   
    llama = [a.llama_bench, "-m", a.model, "-t", t, "-r", r, "-ngl", "0", "-o", "json"]
    # Prefill is measured from an empty context and decode after the prompt, as Lithium does it.
    # llama-bench alone would measure decode from an empty context, which reads less KV cache.
    llama += ["-p", p, "-n", n, "-d", f"0,{p}", "-ub", "512", "-b", "512"]
    lithium = [a.lithium, "--json", "bench", a.model, "--threads", t, "--repetitions", r]
    lithium += ["--prompt-tokens", p, "--generate-tokens", n, "--context", str(ctx), "--no-tuned"]
    lithium += ["--gpu-layers", "0"]  # as -ngl 0 above
    variants = {
        "llama.cpp default": llama,
        "llama.cpp no mmap": llama + ["-lm", "none"],
        "llama.cpp no repack": llama + ["--repack", "0"],
        "lithium performance": lithium + ["--profile", "performance"],
        "lithium low-memory": lithium + ["--profile", "low-memory"],
        "lithium low-memory f16": lithium + ["--profile", "low-memory", "--kv", "f16"],
    }
    if a.variants:
        variants = {k: v for k, v in variants.items() if k in a.variants.split(",")}
    rows = {k: [] for k in variants}
    for i in range(a.rounds):
        # Rotate the order, so that no variant always follows the same one.
        names = list(variants)
        for name in names[i % len(names):] + names[: i % len(names)]:
            out, seconds, peak, private = run(variants[name])
            d = json.loads(out)
            if isinstance(d, list):
                prefill = next(x for x in d if x["n_prompt"] and not x["n_depth"])["samples_ts"]
                decode = next(x for x in d if x["n_gen"] and x["n_depth"])["samples_ts"]
            else:
                prefill, decode = d["prefill_tok_s"]["samples"], d["decode_tok_s"]["samples"]
            rows[name].append({"prefill": prefill, "decode": decode, "seconds": seconds,
                               "peak_rss": peak, "peak_private": private})
    result = {"schema": 1, "model": os.path.basename(a.model), "bytes": os.path.getsize(a.model),
              "system": f"{platform.system()} {platform.machine()}", "threads": a.threads,
              "prompt_tokens": a.prompt, "generated_tokens": a.generate, "context": ctx,
              "rounds": a.rounds, "repetitions": a.repetitions, "runs": rows}
    if a.output:
        with open(a.output, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=1)
    print(f"{result['model']}, {a.threads} threads, {a.prompt} + {a.generate} tokens, "
          f"context {ctx}, median / best of {a.rounds} x {a.repetitions} (coefficient of variation)\n")
    print("| variant | prefill tok/s | decode tok/s | peak RSS MiB | peak private MiB |")
    print("|---|---:|---:|---:|---:|")
    for name, rs in rows.items():
        def cell(key):
            v = [x for q in rs for x in q[key]]
            cv = 100 * statistics.pstdev(v) / statistics.mean(v)
            return f"{statistics.median(v):.1f} / {max(v):.1f} ({cv:.0f} %)"
        rss = statistics.median(q["peak_rss"] for q in rs) / 2**20
        priv = [q["peak_private"] for q in rs if q["peak_private"]]
        priv = f"{statistics.median(priv) / 2**20:.0f}" if priv else "-"
        print(f"| {name} | {cell('prefill')} | {cell('decode')} | {rss:.0f} | {priv} |")


if __name__ == "__main__":
    main()
