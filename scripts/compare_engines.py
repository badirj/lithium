#!/usr/bin/env python3
"""Lithium and other engines under the same hard memory limit (Linux).

Every run is a new process in its own cgroup with MemoryMax set and swap off, after dropping the file
cache. Mapped file pages count towards the limit. All engines get the same text, continue it greedily,
and use the same number of threads. Servers are timed by a client outside the cgroup. Engines that are
Python packages run in a small Python program inside it; run `python` as an engine to see what that costs.

    python3 scripts/compare_engines.py --engines engines.json --limits 0,700,450 -o out.json

engines.json maps a name to {"kind": "server", "command": [...], "chat": false} or
{"kind": "mnn" | "litert" | "onnx" | "python", "model": PATH, "python": PATH}. In a command, {port} and
{threads} are replaced, and an item with {limit} is replaced or, without a limit, left out together with
the option before it. A limit of 0 means none.
"""

import argparse
import getpass
import http.client
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time

PORT = 8099


def child(kind, model, threads, count, prompt):
    """Run one Python engine: print one JSON object, then wait, so that the parent can read the cgroup."""
    started = time.perf_counter()
    out = {}
    if kind == "mnn":
        import MNN.llm as mnn
        options = json.loads(model)
        llm = mnn.create(options.pop("config"))
        llm.set_config({"thread_num": threads, "max_new_tokens": count, "sampler_type": "greedy",
                        "reuse_kv": False, "use_template": False, **options})
        llm.load()
        out["load_s"] = time.perf_counter() - started
        ids = llm.tokenizer_encode(prompt)
        t = time.perf_counter()
        text = llm.response(prompt, False)
        out["wall_s"] = time.perf_counter() - t
        c = mnn.Context(llm._c_obj)
        out |= {"prompt_tokens": len(ids), "prompt_tokens_seen": c.prompt_len, "tokens": c.gen_seq_len,
                "first_token_s": c.prefill_us / 1e6, "decode_s": (c.decode_us + c.sample_us) / 1e6, "text": text}
    elif kind == "litert":
        import litert_lm as l
        engine = l.Engine(model, backend=l.Backend.CPU(thread_count=threads), max_num_tokens=1280)
        session = engine.create_session(apply_prompt_template=False, max_output_tokens=count,
                                        sampler_config=l.SamplerConfig(top_k=1, top_p=1.0, temperature=1.0))
        out["load_s"] = time.perf_counter() - started
        t = time.perf_counter()
        session.run_prefill([prompt])
        times, text = [], ""
        for r in session.run_decode_stream():
            times.append(time.perf_counter() - t)
            text += r.texts[0]
        out |= {"tokens": len(times), "first_token_s": times[0], "decode_s": times[-1] - times[0], "text": text}
    elif kind == "onnx":
        import onnxruntime_genai as og
        og.disable_telemetry_events()
        config = og.Config(model)
        config.overlay(json.dumps({"model": {"decoder": {"session_options": {"intra_op_num_threads": threads}}}}))
        m = og.Model(config)
        tokenizer = og.Tokenizer(m)
        ids = tokenizer.encode(prompt)
        params = og.GeneratorParams(m)
        params.set_search_options(max_length=len(ids) + count, do_sample=False)
        generator = og.Generator(m, params)
        out["load_s"] = time.perf_counter() - started
        t = time.perf_counter()
        generator.append_tokens(ids)
        times, tokens = [], []
        while not generator.is_done():
            generator.generate_next_token()
            tokens.append(int(generator.get_next_tokens()[0]))
            times.append(time.perf_counter() - t)
        out |= {"prompt_tokens": len(ids), "tokens": len(times), "first_token_s": times[0],
                "decode_s": times[-1] - times[0], "text": tokenizer.decode(tokens)}
    print("RESULT " + json.dumps(out), flush=True)
    sys.stdin.readline()
    os._exit(0)


def ask(chat, count, prompt, deadline):
    """Send the prompt to a server and time the pieces of its answer."""
    body = {"model": "m", "stream": True, "stream_options": {"include_usage": True}, "max_tokens": count,
            "temperature": 0}
    body |= {"messages": [{"role": "user", "content": prompt}]} if chat else {"prompt": prompt}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=max(1, deadline - time.monotonic()))
    t = time.perf_counter()
    c.request("POST", "/v1/chat/completions" if chat else "/v1/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"status {r.status}: {r.read()[:300]}")
    times, text, usage = [], "", {}
    for line in r:
        if time.monotonic() > deadline:
            raise TimeoutError("too slow")
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if "error" in d:
            raise RuntimeError(str(d["error"])[:300])
        usage = d.get("usage") or usage
        for choice in d.get("choices", []):
            delta = choice.get("delta") or {}
            piece = choice.get("text") or delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
            if piece:
                times.append(time.perf_counter() - t)
                text += piece
    return {"prompt_tokens": usage.get("prompt_tokens"), "tokens": usage.get("completion_tokens"),
            "pieces": len(times), "first_token_s": times[0], "decode_s": times[-1] - times[0], "text": text}


def sudo(*command, **options):
    return subprocess.run(["sudo", *command], capture_output=True, text=True, **options)


def run(engine, limit, a, prompt, number):
    sudo("sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches", check=True)
    unit = f"compare-{os.getpid()}-{number}.scope"
    scope = ["sudo", "systemd-run", "--scope", "--quiet", f"--unit={unit}", "-p", "MemorySwapMax=0",
             f"--uid={getpass.getuser()}", "--setenv=HOME=/tmp"]
    if limit:
        scope += ["-p", f"MemoryMax={limit}M"]
    server = engine["kind"] == "server"
    if server:
        command = []
        for item in engine["command"]:
            if "{limit}" in item and not limit:
                command.pop()
                continue
            command.append(item.replace("{port}", str(PORT)).replace("{threads}", str(a.threads))
                           .replace("{limit}", str(limit)))
    else:
        command = [engine.get("python", sys.executable), os.path.abspath(__file__), "--child", engine["kind"],
                   engine.get("model", ""), str(a.threads), str(a.tokens), prompt]
    row = {}
    started, deadline = time.perf_counter(), time.monotonic() + a.timeout
    log = open("engine.log", "w+", encoding="utf-8", errors="replace")
    p = subprocess.Popen(scope + command, stdin=subprocess.PIPE, stdout=log if server else subprocess.PIPE,
                         stderr=log, text=True)
    try:
        if server:
            while True:
                try:
                    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
                    c.request("GET", "/v1/models")
                    if c.getresponse().status == 200:
                        break
                except (OSError, http.client.HTTPException):
                    pass
                if p.poll() is not None:
                    raise RuntimeError(f"exit {p.returncode}")
                if time.monotonic() > deadline:
                    raise TimeoutError("too slow to load")
                time.sleep(0.02)
            row["load_s"] = time.perf_counter() - started
            row |= ask(engine.get("chat", False), a.tokens, prompt, deadline)
        else:
            lines = queue.Queue()
            threading.Thread(target=lambda: [lines.put(x) for x in p.stdout] and None or lines.put(None),
                             daemon=True).start()
            while True:
                try:
                    line = lines.get(timeout=max(0.1, deadline - time.monotonic()))
                except queue.Empty:
                    raise TimeoutError("too slow") from None
                if line is None:
                    raise RuntimeError(f"exit {p.wait()}")
                if line.startswith("RESULT "):
                    row |= json.loads(line[7:])
                    break
        if row.get("tokens", 0) and row["tokens"] > 1 and row["decode_s"]:
            row["decode_tok_s"] = (row["tokens"] - 1) / row["decode_s"]
    except Exception as e:  # a failed run is a result, too
        row["error"] = f"{type(e).__name__}: {e}"[:400]
    group = f"/sys/fs/cgroup/system.slice/{unit}/"
    try:
        row["peak_mib"] = int(open(group + "memory.peak").read()) / 2**20
        stat = dict(x.split() for x in open(group + "memory.stat"))
        row["anon_mib"], row["file_mib"] = int(stat["anon"]) / 2**20, int(stat["file"]) / 2**20
        row["refaults"] = int(stat.get("workingset_refault_file", 0))
        row["oom_kills"] = int(dict(x.split() for x in open(group + "memory.events"))["oom_kill"])
    except (OSError, KeyError):
        pass  # the group is gone if every process in it has ended
    sudo("systemctl", "kill", "-s", "KILL", unit)
    p.wait()
    sudo("systemctl", "reset-failed", unit)
    if "error" in row:
        log.seek(0)
        row["log"] = log.read()[-700:]
    log.close()
    return row


def main():
    if sys.argv[1:2] == ["--child"]:
        kind, model, threads, count, prompt = sys.argv[2:]
        return child(kind, model, int(threads), int(count), prompt)
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--engines", required=True)
    a.add_argument("--limits", default="0", help="MiB")
    a.add_argument("--prompt", default=os.path.join(os.path.dirname(__file__), "../crates/lithium-bench/src/workload.txt"))
    a.add_argument("--ask", default="", help="a request to add to the text, for engines that only chat")
    a.add_argument("--tokens", type=int, default=128)
    a.add_argument("--threads", type=int, default=os.cpu_count())
    a.add_argument("--rounds", type=int, default=3)
    a.add_argument("--timeout", type=int, default=180)
    a.add_argument("-o", "--output", required=True)
    a = a.parse_args()
    engines = json.load(open(a.engines, encoding="utf-8"))
    prompt = open(a.prompt, encoding="utf-8").read().strip()
    if a.ask:
        prompt += "\n\n" + a.ask
    sudo("swapoff", "-a", check=True)
    # Once without a limit, so that engines which prepare files next to the model have done so.
    first = {name: run(e, 0, a, prompt, f"first-{i}") for i, (name, e) in enumerate(engines.items())}
    for name, row in first.items():
        print("first", name, json.dumps(row), file=sys.stderr, flush=True)
    rows, names = [], list(engines)
    names = [n for n in names if engines[n]["kind"] != "python"]
    for limit in map(int, a.limits.split(",")):
        for i in range(a.rounds):
            for j in range(len(names)):
                name = names[(i + j) % len(names)]
                row = {"limit_mib": limit, "engine": name, "round": i}
                row |= run(engines[name], limit, a, prompt, len(rows))
                rows.append(row)
                print(json.dumps(row), file=sys.stderr, flush=True)
    cpu = next((x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "")
    with open(a.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"schema": 1, "system": f"{platform.system()} {platform.machine()}", "cpu": cpu,
                   "threads": a.threads, "tokens": a.tokens, "first": first, "rows": rows}, f, indent=1)
    print("| limit MiB | engine | load s | first token s | decode tok/s | peak MiB | own memory MiB |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for limit in sorted({r["limit_mib"] for r in rows}):
        for name in names:
            rs = [r for r in rows if r["limit_mib"] == limit and r["engine"] == name]
            ok = [r for r in rs if "error" not in r]
            if not ok:
                print(f"| {limit} | {name} | failed: {rs[0]['error'][:60]}, oom {rs[0].get('oom_kills')} | | | | |")
                continue
            def cell(k, digits):
                v = sorted(r[k] for r in ok if r.get(k) is not None)
                return f"{v[len(v) // 2]:.{digits}f} ({v[0]:.{digits}f} to {v[-1]:.{digits}f})" if v else "-"
            failed = f", {len(rs) - len(ok)} failed" if len(ok) < len(rs) else ""
            print(f"| {limit} | {name}{failed} | {cell('load_s', 2)} | {cell('first_token_s', 2)} "
                  f"| {cell('decode_tok_s', 1)} | {cell('peak_mib', 0)} | {cell('anon_mib', 0)} |")


if __name__ == "__main__":
    main()
