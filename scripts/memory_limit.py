#!/usr/bin/env python3
"""Expert streaming against the OS page cache when both get the same hard memory limit (Linux).

Every run happens in its own cgroup with MemoryMax set and swap off, after dropping the file cache.
Mapped file pages count towards the limit, so the kernel's page cache competes on equal terms.
The baseline is llama.cpp's own mmap path, run through Lithium so that both see the same text;
`llama-bench` uses random tokens, which have an unrealistic expert routing.

    python3 scripts/memory_limit.py --lithium PATH --model MOE.gguf -o out.json
"""

import argparse
import getpass
import json
import os
import platform
import subprocess
import sys


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--limits", default="350,450,550,650,800,1100", help="MiB")
    a.add_argument("--threads", type=int, default=os.cpu_count())
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--timeout", type=int, default=240)
    a.add_argument("-o", "--output")
    a = a.parse_args()
    lithium, model = os.path.abspath(a.lithium), os.path.abspath(a.model)
    subprocess.run(["sudo", "swapoff", "-a"], check=True)
    bench = [lithium, "--json"]
    work = ["bench", model, "--threads", str(a.threads), "--context", "256", "--kv", "f16",
            "--prompt-tokens", "32", "--generate-tokens", "32", "--repetitions", "2", "--no-tuned"]
    rows = []
    for limit in map(int, a.limits.split(",")):
        # What the process needs besides the planned model memory: code, tokenizer, buffers.
        budget = f"{limit - 60}M"
        variants = {
            "page cache (mmap)": bench + ["--memory", "64G"] + work + ["--profile", "low-memory"],
            "lithium lfru": bench + ["--memory", budget] + work + ["--profile", "maximum-capacity"],
            "lithium lru": bench + ["--memory", budget] + work
            + ["--profile", "maximum-capacity", "--expert-policy", "lru"],
        }
        for i in range(a.rounds):
            for name, cmd in variants.items():
                subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=True)
                scope = ["sudo", "systemd-run", "--scope", "--quiet", "-p", f"MemoryMax={limit}M",
                         "-p", "MemorySwapMax=0", f"--uid={getpass.getuser()}", "--setenv=HOME=/tmp"]
                row = {"limit_mib": limit, "variant": name, "round": i}
                try:
                    p = subprocess.run(scope + ["timeout", str(a.timeout)] + cmd, capture_output=True, text=True)
                    if p.returncode:
                        row["error"] = f"exit {p.returncode}: {p.stderr.strip()[-300:]}"
                    else:
                        d = json.loads(p.stdout)
                        moe = d["moe"] or {}
                        row |= {"decode": d["decode_tok_s"]["samples"], "prefill": d["prefill_tok_s"]["samples"],
                                "first_token_ms": d["first_token_ms"]["samples"], "load_ms": d["load_ms"],
                                "peak_rss": d["memory"]["peak_rss"],
                                "streaming": d["plan"]["load"]["expert_store"] is not None,
                                "hit_rate": moe["hits"] / moe["lookups"] if moe else None}
                except ValueError as e:
                    row["error"] = f"bad output: {e}"
                rows.append(row)
                print(row, file=sys.stderr, flush=True)
    result = {"schema": 1, "model": os.path.basename(model), "bytes": os.path.getsize(model),
              "system": f"{platform.system()} {platform.machine()}", "threads": a.threads, "rows": rows}
    if a.output:
        with open(a.output, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=1)
    print("| limit MiB | variant | decode tok/s | prefill tok/s | hit rate | peak RSS MiB |")
    print("|---:|---|---:|---:|---:|---:|")
    mean = lambda v: sum(v) / len(v)
    for limit in sorted({r["limit_mib"] for r in rows}):
        for name in dict.fromkeys(r["variant"] for r in rows):
            rs = [r for r in rows if r["limit_mib"] == limit and r["variant"] == name]
            ok = [r for r in rs if "error" not in r]
            if not ok:
                print(f"| {limit} | {name} | failed: {rs[0]['error'].splitlines()[-1][:80]} | | | |")
                continue
            decode = [x for r in ok for x in r["decode"]]
            hit = [r["hit_rate"] for r in ok if r["hit_rate"] is not None]
            print(f"| {limit} | {name} | {mean(decode):.2f} ({min(decode):.2f} to {max(decode):.2f}) "
                  f"| {mean([x for r in ok for x in r['prefill']]):.1f} "
                  f"| {f'{100 * mean(hit):.0f} %' if hit else '-'} "
                  f"| {max(r['peak_rss'] for r in ok) / 2**20:.0f} |")


if __name__ == "__main__":
    main()
