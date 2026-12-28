#!/usr/bin/env python3
"""Compare expert cache policies in real chats: same answers, same memory, alternating runs.

    python3 scripts/compare_policies.py --lithium PATH --model MOE.gguf --chats chats/mixed-test.jsonl -o out.json

`scripts/fetch_chats.py` makes the chats. The first chats only fill the cache and are not counted.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--chats", required=True)
    a.add_argument("--caches", required=True, help="cache sizes, for example 300M,500M")
    a.add_argument("--policies", default="lfru,forecast")
    a.add_argument("--count", type=int, default=12, help="chats to hold")
    a.add_argument("--skip", type=int, default=3, help="chats that are not counted")
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--extra", default="", help="more options for lithium, for example '--threads 4'")
    a.add_argument("-o", "--output", required=True)
    a = a.parse_args()
    with open(a.chats, encoding="utf-8") as f:
        chats = f.readlines()[:a.count]
    part = a.output + ".chats.jsonl"
    with open(part, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(chats)
    skip = sum(len(json.loads(c)["messages"]) for c in chats[:a.skip])
    policies = a.policies.split(",")
    rows = []
    for cache in a.caches.split(","):
        for r in range(a.rounds):
            # Forwards, then backwards, so that a slow drift of the machine hits all policies alike.
            for policy in policies if r % 2 == 0 else policies[::-1]:
                cmd = [os.path.abspath(a.lithium), "moe", "chats", a.model, part, "--expert-cache", cache,
                       "--expert-policy", policy, "--context", "2048", *a.extra.split()]
                p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
                if p.returncode:
                    sys.exit(f"{policy} with {cache}: {p.stderr[-500:]}")
                answers = [json.loads(line) for line in p.stdout.splitlines()]
                text = "\0".join(x["text"] for x in answers)
                stats = [x["stats"] for x in answers[skip:]]
                moe = [s["moe"] for s in stats]
                row = {"cache": cache, "policy": policy, "round": r,
                       "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "tokens": sum(s["generated_tokens"] for s in stats),
                       "prefill_s": sum(s["prefill"] for s in stats) / 1e3,
                       "decode_s": sum(s["decode"] for s in stats) / 1e3}
                for k in ("lookups", "hits", "bytes_read", "io_wait_ns", "policy_ns"):
                    row[k] = sum(m[k] for m in moe)
                rows.append(row)
                print(f"{cache:>6} {policy:10} hit {row['hits'] / row['lookups']:.4f}  "
                      f"{row['bytes_read'] / 1e9:7.2f} GB  wait {row['io_wait_ns'] / 1e9:6.2f} s  "
                      f"policy {row['policy_ns'] / 1e6:7.1f} ms  prefill {row['prefill_s']:6.2f} s  "
                      f"decode {row['decode_s']:6.2f} s", file=sys.stderr, flush=True)
                save(a, rows)  # after every run, so that a long measurement is never lost
    os.remove(part)
    if len({r["text_sha256"] for r in rows}) != 1:
        sys.exit("the answers differ between runs")


def save(a, rows):
    result = {"schema": 1, "model": os.path.basename(a.model), "chats": os.path.basename(a.chats),
              "count": a.count, "skip": a.skip, "system": f"{platform.system()} {platform.machine()}",
              "rows": rows}
    with open(a.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
