#!/usr/bin/env python3
"""Time to the first word of answers about a document, after a restart: Lithium and llama.cpp.

    python3 scripts/fetch_questions.py eng_Latn -o questions
    python3 scripts/compare_documents.py --lithium target/release/lithium --llama llama-server \\
        --model m.gguf --questions questions/belebele-eng_Latn.jsonl -o out.json

The document is made of passages from Belebele. Lithium reads it ahead, is restarted, and answers one
question about each of several sections. llama-server is restarted, too, and gets the same sections with
the same instructions in the format of the same chat template, in three ways:

- `read`: the prompt as it is, which is what a program does that knows nothing about caches;
- `slots`: a client that saved the state of every section to a file and restores the right one;
- `disk cache`: its experimental --cache-disk, filled with every section before the restart.

With --limit (MiB, Linux) every server runs in its own cgroup with that much memory and without swap, and
the file cache is dropped at every restart. Which section is right is Lithium's choice in all cases; the
time for that is only part of Lithium's result.
"""

import argparse
import http.client
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

PORT = 8098
MARK = "@@question@@"
HERE = os.path.dirname(os.path.abspath(__file__))


def call(method, path, body=None, headers=None, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    if isinstance(body, dict):
        body, headers = json.dumps(body), {"Content-Type": "application/json"}
    c.request(method, path, body, headers or {})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{path}: status {r.status}: {r.read()[:300]}")
    return r


def events(response):
    for line in response:
        if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
            yield json.loads(line[6:])


class Server:
    """A server process, with a memory limit on Linux."""

    def __init__(self, command, limit, ready):
        self.unit, self.samples, self.held = None, [], 0
        if limit:
            subprocess.run(["sudo", "sh", "-c", "swapoff -a; sync; echo 3 > /proc/sys/vm/drop_caches"], check=True)
            self.unit = f"documents-{os.getpid()}-{time.monotonic_ns()}.scope"
            command = ["sudo", "systemd-run", "--scope", "--quiet", f"--unit={self.unit}", "-p", "MemorySwapMax=0",
                       "-p", f"MemoryMax={limit}M", f"--uid={os.getuid()}", *command]
        self.log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        started = time.perf_counter()
        if self.unit:
            threading.Timer(1, self.watch).start()
        self.p = subprocess.Popen(command, stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL)
        while True:
            try:
                call("GET", ready, timeout=5).read()
                break
            except (OSError, http.client.HTTPException, RuntimeError):
                if self.p.poll() is not None or time.perf_counter() - started > 600:
                    self.stop()
                    raise RuntimeError(f"no start: {self.tail()}") from None
                time.sleep(0.05)
        self.load_s = time.perf_counter() - started

    def watch(self):
        """Remember the last seconds of the cgroup's memory, to explain a program that was killed."""
        group = f"/sys/fs/cgroup/system.slice/{self.unit}/"
        started = time.perf_counter()
        try:
            while True:
                stat = dict(x.split() for x in open(group + "memory.stat"))
                kills = dict(x.split() for x in open(group + "memory.events"))["oom_kill"]
                keys = ("anon", "file", "file_dirty", "file_writeback", "kernel")
                self.samples.append([round(time.perf_counter() - started, 1), int(kills)]
                                    + [int(stat[k]) >> 20 for k in keys])
                self.held = max(self.held, sum(int(stat[k]) for k in ("anon", "kernel")) >> 20)
                del self.samples[:-60]
                time.sleep(0.1)
        except (OSError, KeyError, ValueError):
            pass  # the group is gone

    def tail(self):
        self.log.seek(0)
        text = self.log.read()
        return text if len(text) < 4000 else f"{text[:1500]}\n...\n{text[-2500:]}"

    def stop(self):
        """Ask it to end, so that it can write its cache. Returns the peak of its memory in MiB."""
        peak = None
        if self.unit:
            try:
                peak = int(open(f"/sys/fs/cgroup/system.slice/{self.unit}/memory.peak").read()) / 2**20
            except OSError:
                pass
            subprocess.run(["sudo", "systemctl", "kill", "-s", "TERM", self.unit], capture_output=True)
        elif os.name == "posix":
            self.p.send_signal(signal.SIGTERM)
        else:
            self.p.kill()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            if self.unit:
                subprocess.run(["sudo", "systemctl", "kill", "-s", "KILL", self.unit], capture_output=True)
            self.p.kill()
            self.p.wait()
        return peak


def document_rows(path, count):
    """Different passages, each with a question that makes sense without the four choices of Belebele."""
    rows, seen = [], set()
    for line in open(path, encoding="utf-8"):
        passage, question = json.loads(line)["question"].rsplit("\n", 1)
        fits = re.match(r"(What|When|Where|Who|How|Why)\b", question) and not re.search("following|passage", question)
        if fits and passage not in seen:
            seen.add(passage)
            rows.append((passage, question))
        if len(rows) == count:
            break
    return rows


def document(path, passages, questions):
    """Passages as one text, and questions about places that are spread over it."""
    rows = document_rows(path, passages)
    step = len(rows) / questions
    return "\n\n".join(p for p, _ in rows), [rows[int((i + 0.5) * step)][1] for i in range(questions)]


def lithium(a, home, text, questions):
    # Session memory: enough for one section, the question and the answer in both programs.
    command = [a.lithium, *(["--memory", f"{a.limit}M", "--log", "warn,lithium_moe=debug,lithium_llama=debug"] if a.limit else []), "serve", a.model, "--documents",
               "--address", f"127.0.0.1:{PORT}", "--threads", str(a.threads), "--context", str(a.context), "--no-tuned"]
    os.environ["LITHIUM_HOME"] = home
    api = "/v1/lithium/documents"
    out = {}
    s = Server(command, a.limit, "/health")
    try:
        t = time.perf_counter()
        call("POST", api, text.encode(), {"Content-Type": "application/octet-stream", "X-File-Name": "document.txt"}).read()
        while True:
            state = json.load(call("GET", api))
            d = state["documents"][0]
            if d["prepared"] == d["sections"]:
                break
            if time.perf_counter() - t > a.prepare_timeout:
                raise RuntimeError(f"only prepared {d}")
            time.sleep(0.2)
        out |= {"sections": d["sections"], "prepare_s": time.perf_counter() - t, "states_mib": state["cache"]["bytes"] / 2**20}
    except Exception as e:
        raise RuntimeError(f"{type(e).__name__}: {e}; exit {s.p.poll()}; [s, kills, anon, file, dirty, writeback, kernel MiB]: "
                           f"{s.samples}; log: {s.tail()}") from e
    finally:
        out["prepare_peak_mib"] = s.stop()
        out["prepare_held_mib"] = s.held  # without pages of files, which the system can take back
    s = Server(command, a.limit, "/health")
    out["load_s"], out["rows"], asked = s.load_s, [], []
    try:
        for q in questions:
            t, first, answer, sources = time.perf_counter(), None, "", []
            for e in events(call("POST", api + "/ask", {"question": q})):
                if "error" in e:
                    raise RuntimeError(e["error"])
                if "source" in e:
                    sources.append(e["source"])
                if "text" in e:
                    first = first or time.perf_counter() - t
                    answer += e["text"]
                done = e.get("done")
            row = {"question": q, "sections": [x["section"] for x in sources], "state": done.get("state"),
                   "first_s": first, "total_s": time.perf_counter() - t, "text": answer}
            if done["found"]:
                row |= {k: done["stats"][k] for k in ("prompt_tokens", "cached_tokens")}
            out["rows"].append(row)
            asked.append((q, sources))
            print("lithium", json.dumps(row), file=sys.stderr, flush=True)
    finally:
        out["peak_mib"] = s.stop()
    return out, asked


def llama(a, kind, asked, directory):
    """Ask llama-server about the first section that Lithium looked at."""
    source = open(os.path.join(HERE, "../crates/lithium-server/src/documents.rs"), encoding="utf-8").read()
    rules, reminder = (re.search(rf'const {name}: &str =\s*"(.*)";', source)[1] for name in ("RULES", "REMINDER"))
    command = [a.llama, "-m", a.model, "--port", str(PORT), "-t", str(a.threads), "-c", str(a.context), "-np", "1",
               "--no-webui", "--offline", "--no-warmup", *a.llama_options.split()]
    if kind == "slots":
        command += ["--slot-save-path", directory]
    if kind == "disk cache":
        command += ["--cache-disk", directory, "--cache-disk-min-tokens", "1", "--cache-ram", str(a.cache_ram)]

    def prompt(source, question):
        text = f"Document: {source['name']}\n\n<excerpt>\n{source['text']}\n</excerpt>\n\n{question}"
        body = {"messages": [{"role": "system", "content": rules}, {"role": "user", "content": text}],
                "chat_template_kwargs": {"enable_thinking": False}}
        return json.load(call("POST", "/apply-template", body))["prompt"]

    out = {}
    sections = {s["section"]: s for _, sources in asked for s in sources[:1]}
    if kind != "read":
        s = Server(command, a.limit, "/health")
        try:
            t = time.perf_counter()
            for n, source in sections.items():
                before = prompt(source, MARK).rsplit(MARK, 1)[0]
                call("POST", "/completion", {"prompt": before, "n_predict": 0, "cache_prompt": True}).read()
                if kind == "slots":
                    call("POST", "/slots/0?action=save", {"filename": f"{n}.bin"}).read()
            out["prepare_s"] = time.perf_counter() - t
            if kind == "disk cache":
                # Prompts go to the disk only when newer ones push them out of the memory.
                for i in range(3):
                    other = f"{i} " + "Something else entirely. " * 60
                    call("POST", "/completion", {"prompt": other, "n_predict": 0, "cache_prompt": True}).read()
        finally:
            s.stop()
        out["states_mib"] = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(directory) for f in fs) / 2**20
    s = Server(command, a.limit, "/health")
    out["load_s"], out["rows"] = s.load_s, []
    try:
        for q, sources in asked:
            if not sources:
                continue
            body = {"prompt": prompt(sources[0], f"Question: {q}\n\n{reminder}"), "n_predict": 400, "temperature": 0, "stream": True,
                    "cache_prompt": True}
            t, first, answer, last = time.perf_counter(), None, "", {}
            if kind == "slots":
                call("POST", "/slots/0?action=restore", {"filename": f"{sources[0]['section']}.bin"}).read()
            for e in events(call("POST", "/completion", body)):
                if "error" in e:
                    raise RuntimeError(e["error"])
                if e.get("content"):
                    first = first or time.perf_counter() - t
                    answer += e["content"]
                last = e
            timings = last.get("timings", {})
            row = {"question": q, "section": sources[0]["section"], "first_s": first, "total_s": time.perf_counter() - t,
                   "text": answer, "prompt_tokens": last.get("tokens_evaluated"), "cached_tokens": timings.get("cache_n")}
            out["rows"].append(row)
            print("llama.cpp", kind, json.dumps(row), file=sys.stderr, flush=True)
    finally:
        out["peak_mib"] = s.stop()
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--llama", required=True, help="llama-server")
    a.add_argument("--llama-options", default="", help="more options for llama-server, such as --no-repack")
    a.add_argument("--model", required=True)
    a.add_argument("--questions", required=True)
    a.add_argument("--passages", type=int, default=30)
    a.add_argument("--ask", type=int, default=6)
    a.add_argument("--kinds", default="read,slots,disk cache")
    a.add_argument("--cache-ram", type=int, default=100, help="MiB for `disk cache`, small so that it uses the disk")
    a.add_argument("--limit", type=int, default=0, help="MiB, on Linux")
    a.add_argument("--context", type=int, default=2100)
    a.add_argument("--threads", type=int, default=os.cpu_count())
    a.add_argument("--prepare-timeout", type=int, default=3000)
    a.add_argument("-o", "--output", required=True)
    a = a.parse_args()
    a.lithium, a.llama, a.model = map(os.path.abspath, (a.lithium, a.llama, a.model))
    text, questions = document(a.questions, a.passages, a.ask)
    work = tempfile.mkdtemp(prefix="documents-", dir=os.path.dirname(os.path.abspath(a.output)))
    result = {"schema": 1, "system": f"{platform.system()} {platform.machine()}", "model": os.path.basename(a.model),
              "limit_mib": a.limit, "threads": a.threads, "context": a.context, "engines": {}}
    try:
        out, asked = lithium(a, os.path.join(work, "home"), text, questions)
        result["engines"]["Lithium"] = out
        for kind in filter(None, a.kinds.split(",")):
            directory = os.path.join(work, kind.replace(" ", "-"))
            os.makedirs(directory)
            try:
                out = llama(a, kind, asked, directory)
            except Exception as e:  # a failed run is a result, too
                out = {"error": f"{type(e).__name__}: {e}"[:900]}
            result["engines"][f"llama.cpp, {kind}"] = out
    finally:
        shutil.rmtree(work, ignore_errors=True)
        with open(a.output, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
    print(f"{result['model']}, limit {a.limit or 'none'}, median (range) of {len(questions)} questions\n")
    print("| program | first word s | whole answer s | read again, of prompt | prepared in s | on disk MiB | peak MiB |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, e in result["engines"].items():
        rows = [r for r in e.get("rows", []) if r["first_s"]]
        if not rows:
            print(f"| {name} | failed: {e.get('error', 'no answers')[:80]!r} | | | | | |")
            continue
        def cell(key):
            v = sorted(r[key] for r in rows)
            return f"{(v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2:.2f} ({v[0]:.2f} to {v[-1]:.2f})"
        known = [r for r in rows if r.get("prompt_tokens") and r.get("cached_tokens") is not None]
        again = sum(r["prompt_tokens"] - r["cached_tokens"] for r in known)
        whole = sum(r["prompt_tokens"] for r in known)
        number = lambda k: f"{e[k]:.0f}" if e.get(k) else "-"
        print(f"| {name} | {cell('first_s')} | {cell('total_s')} | {again} of {whole} | {number('prepare_s')} "
              f"| {number('states_mib')} | {number('peak_mib')} |")


if __name__ == "__main__":
    main()
