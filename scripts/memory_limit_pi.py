#!/usr/bin/env python3
"""scripts/memory_limit.py without sudo, with a cool-down before every run.

The model leaves the page cache through posix_fadvise, so that mapped pages are charged to the
run's own cgroup. Order of the two variants alternates between rounds (A B, B A).
"""
import json, os, subprocess, sys, time

L = os.path.expanduser("~/lithium/lithium")
M = os.path.expanduser("~/models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf")
OUT = os.path.expanduser("~/results/limit.json")
COOL = 58.0


def vc(*a):
    return subprocess.run(["vcgencmd", *a], capture_output=True, text=True).stdout.strip()


def temp():
    return float(vc("measure_temp").split("=")[1].split("'")[0])


def drop():
    fd = os.open(M, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


work = ["bench", M, "--threads", "4", "--context", "256", "--kv", "f16", "--prompt-tokens", "32",
        "--generate-tokens", "32", "--repetitions", "2", "--no-tuned"]
rows = []
for i in range(2):
    for limit in (450, 550, 650, 750, 900, 1100):
        variants = [
            ("mmap", ["--memory", "64G", *work, "--profile", "low-memory"]),
            ("lithium", ["--memory", f"{limit - 60}M", *work, "--profile", "maximum-capacity"]),
        ]
        for name, args in variants if i % 2 == 0 else variants[::-1]:
            start = time.time()
            while temp() > COOL and time.time() - start < 600:
                time.sleep(10)
            os.sync()
            drop()
            row = {"limit_mib": limit, "variant": name, "round": i, "start_temp": temp()}
            p = subprocess.run(
                ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={limit}M", "-p",
                 "MemorySwapMax=0", "timeout", "600", L, "--json", *args],
                capture_output=True, text=True)
            row["end_temp"] = temp()
            row["throttled"] = vc("get_throttled").split("=")[1]
            try:
                d = json.loads(p.stdout)
                moe = d["moe"] or {}
                row |= {"decode": d["decode_tok_s"]["samples"], "prefill": d["prefill_tok_s"]["samples"],
                        "first_token_ms": d["first_token_ms"]["samples"], "peak_rss": d["memory"]["peak_rss"],
                        "streaming": d["plan"]["load"]["expert_store"] is not None,
                        "read": moe.get("bytes_read")}
            except (ValueError, KeyError):
                row["error"] = f"exit {p.returncode}: {p.stderr.strip()[-300:]}"
            rows.append(row)
            print(json.dumps(row), flush=True)
            with open(OUT, "w") as f:
                json.dump({"model": os.path.basename(M), "rows": rows}, f, indent=1)
print("ALL-DONE", flush=True)
