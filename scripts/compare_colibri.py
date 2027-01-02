#!/usr/bin/env python3
"""Lithium and colibrì on the same GGUF file under the same hard memory limit (Linux, no root needed).

Every run is a new process in its own control group with MemoryMax set and swap off. The model leaves the
file cache first, so that its pages are read again and charged to the run. Both engines are servers that are
timed from outside: Lithium over HTTP, colibrì over the pipe protocol of its own gateway. Both get the same
raw text, continue it greedily, and use the same number of threads.

    python3 scripts/compare_colibri.py --lithium LITHIUM --colibri colibri/c/olmoe --gguf MODEL.gguf \
        --colibri-model DIR --limits 1500,2500 -o out.json

DIR comes from `python3 colibri/c/tools/gguf_import.py MODEL.gguf DIR --mode copy`.
"""

import argparse
import http.client
import json
import os
import subprocess
import time

PORT = 8097
TEXT = ("A lighthouse keeper on a small island wrote a letter to the harbour every evening. He described the "
        "weather, the ships that had passed, and the birds that had rested on the rocks. One winter the supply "
        "boat could not reach him for six weeks, and")


def drop(paths):
    os.sync()
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def disk_read():
    """Bytes that all real disks have read since the start of the machine."""
    return sum(int(x.split()[5]) * 512 for x in open("/proc/diskstats") if os.path.exists(f"/sys/block/{x.split()[2]}/device"))


def temperature():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except OSError:
        return 0.0


def ask_lithium(p, prompt, count, started, timeout):
    while True:
        try:
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                break
        except (OSError, http.client.HTTPException):
            pass
        if p.poll() is not None:
            raise RuntimeError(f"exit {p.returncode}")
        time.sleep(0.02)
    load = time.perf_counter() - started
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    t = time.perf_counter()
    c.request("POST", "/v1/completions", json.dumps(
        {"model": "m", "prompt": prompt, "stream": True, "stream_options": {"include_usage": True},
         "max_tokens": count, "temperature": 0}), {"Content-Type": "application/json"})
    times, text, usage = [], "", {}
    for line in c.getresponse():
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if "error" in d:
            raise RuntimeError(str(d["error"])[:300])
        usage = d.get("usage") or usage
        for choice in d.get("choices", []):
            if choice.get("text"):
                times.append(time.perf_counter() - t)
                text += choice["text"]
    return load, times, text, usage["completion_tokens"], usage["prompt_tokens"]


def ask_colibri(p, prompt, count, started):
    def line():
        s = p.stdout.readline()
        if not s:
            raise RuntimeError(f"exit {p.wait()}")
        return s

    while b"READY" not in line():
        pass
    load = time.perf_counter() - started
    data = prompt.encode()
    t = time.perf_counter()
    p.stdin.write(f"SUBMIT r1 0 {len(data)} {count} 0 1\n".encode() + data + b"\n")
    p.stdin.flush()
    times, text = [], b""
    while True:
        s = line().split()
        if s[:2] == [b"DATA", b"r1"]:
            text += p.stdout.read(int(s[2]))
            times.append(time.perf_counter() - t)
        elif s[:2] == [b"ERROR", b"r1"]:
            raise RuntimeError(b" ".join(s).decode())
        elif s[:2] == [b"DONE", b"r1"]:
            return load, times, text.decode(errors="replace"), int(s[3]), int(s[7])


def run(name, limit, a, number, files):
    start = time.time()
    while temperature() > a.cool and time.time() - start < 300:
        time.sleep(3)
    drop(files)
    unit = f"colibri-{os.getpid()}-{number}.scope"
    env = os.environ | {"OMP_NUM_THREADS": str(a.threads)}
    if name.startswith("lithium"):
        command = [a.lithium, "serve", a.gguf, "--address", f"127.0.0.1:{PORT}", "--memory", f"{limit}M",
                   "--threads", str(a.threads), "--context", str(a.context),
                   *({"lithium": [], "lithium f16": ["--kv", "f16"]}[name])]
    else:
        # "auto": what its launcher does without options. "ram": the limit given as --ram. A number: slots per layer.
        # After it, its environment variables, for example "colibri 16 PAR_LOAD=4".
        setting = name.split()[1]
        env |= {"SERVE": "1", "SNAP": os.path.abspath(a.colibri_model), "CTX": str(a.context)}
        if setting == "ram":
            env["RAM_GB"] = f"{limit * 2**20 / 1e9:.3f}"
        env |= dict(x.split("=", 1) for x in name.split()[2:])
        command = [a.colibri, setting if setting.isdigit() else "0", "8"]
    row = {"limit_mib": limit, "engine": name, "start_temp": temperature()}
    log = open("engine.log", "w+", encoding="utf-8", errors="replace")
    before, started = disk_read(), time.perf_counter()
    p = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "-p", "MemorySwapMax=0",
                          "-p", f"MemoryMax={limit}M", "timeout", str(a.timeout), *command],
                         env=env, stdin=subprocess.PIPE, stdout=log if name.startswith("lithium") else subprocess.PIPE,
                         stderr=log)
    group = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{unit}/"
    try:
        load, times, text, tokens, prompt_tokens = (
            ask_lithium(p, a.text, a.tokens, started, a.timeout) if name.startswith("lithium")
            else ask_colibri(p, a.text, a.tokens, started))
        row |= {"load_s": load, "first_token_s": times[0], "tokens": tokens, "prompt_tokens": prompt_tokens,
                "decode_tok_s": (tokens - 1) / (times[-1] - times[0]), "text": text}
    except Exception as e:  # a failed run is a result, too
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    row["read_gb"] = (disk_read() - before) / 1e9
    try:
        row["peak_mib"] = int(open(group + "memory.peak").read()) / 2**20
        row["anon_mib"] = int(dict(x.split() for x in open(group + "memory.stat"))["anon"]) / 2**20
    except OSError:
        pass  # the group is gone if its process has ended
    subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", unit], capture_output=True)
    p.wait()
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    row["end_temp"] = temperature()
    log.seek(0)
    row["log"] = [x for x in log.read().splitlines() if "[cache]" in x or "error" in x.lower()][-3:]
    log.close()
    return row


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--colibri", required=True)
    a.add_argument("--gguf", required=True)
    a.add_argument("--colibri-model", required=True)
    a.add_argument("--engines", default="lithium,colibri auto,colibri ram")
    a.add_argument("--limits", default="1500,2500", help="MiB")
    a.add_argument("--text", default=TEXT, help="a text that both engines continue alike gives both the same work")
    a.add_argument("--tokens", type=int, default=48)
    a.add_argument("--context", type=int, default=512)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--timeout", type=int, default=300)
    a.add_argument("--cool", type=float, default=60.0, help="wait until the processor is below this, in Celsius")
    a.add_argument("-o", "--output", required=True)
    a = a.parse_args()
    files = [a.gguf] + [os.path.join(a.colibri_model, f) for f in os.listdir(a.colibri_model) if f.endswith(".gguf")]
    rows = []
    for i in range(a.rounds):
        cases = [(m, n) for m in map(int, a.limits.split(",")) for n in a.engines.split(",")]
        for limit, name in cases if i % 2 == 0 else cases[::-1]:
            row = {"round": i} | run(name, limit, a, len(rows), files)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with open(os.path.expanduser(os.environ.get("LIVE_LOG", "/dev/null")), "a") as f:
                f.write(f"tur {i + 1}  {limit} MiB  {name:<22}" + (
                    f"{row['decode_tok_s']:6.2f} jeton/s  ilk {row['first_token_s']:.1f} sn  {row['end_temp']:.0f} C\n"
                    if "error" not in row else row["error"] + "\n"))
            with open(a.output, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"schema": 1, "tokens": a.tokens, "context": a.context, "threads": a.threads, "prompt": a.text,
                           "rows": rows}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
