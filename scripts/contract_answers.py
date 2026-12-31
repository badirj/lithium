#!/usr/bin/env python3
"""Answers of `lithium serve --documents` about real contracts, to be read by a person.

    python3 scripts/contract_answers.py --lithium target/release/lithium --model m.gguf -o answers.json

Downloads the contracts named in contract_questions.json, asks its questions about each one and writes
every answer next to what the document says. The script counts only what needs no judgement: whether there was an
answer, and whether a section with the right place was tried. Whether an answer is true has to be read.
"""

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile

from compare_documents import HERE, PORT, Server, call, events

API = "/v1/lithium/documents"


def fetch(source, cache):
    path = os.path.join(cache, source["sha256"])
    if not os.path.exists(path):
        request = urllib.request.Request(source["url"], headers={"User-Agent": "generic-client"})
        with urllib.request.urlopen(request, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise SystemExit(f"{source['url']} has changed")
        with open(path, "wb") as f:
            f.write(data)
    with open(path, "rb") as f:
        return f.read()


def contracts(names, cache):
    """Name, file name, bytes, and rows of question, answer (None: not in the document), pieces of the right place."""
    with open(os.path.join(HERE, "contract_questions.json"), encoding="utf-8") as f:
        spec = json.load(f)
    cuad = spec["cuad"]
    if set(names) & set(cuad["contracts"]):
        with zipfile.ZipFile(io.BytesIO(fetch(cuad, cache))) as z:
            data = json.loads(z.read("test.json"))["data"]
    for name in names:
        if name in cuad["contracts"]:
            (paragraph,) = [d["paragraphs"][0] for d in data if d["title"].startswith(cuad["contracts"][name])]
            spans = {q["id"].split("__")[-1]: [a["text"] for a in q["answers"]] for q in paragraph["qas"]}
            rows = [(q, " | ".join(spans[k]) or None, spans[k]) for k, q in cuad["questions"].items()]
            yield name, name + ".txt", paragraph["context"].encode(), rows
        else:
            d = spec["turkish"][name]
            rows = [(q, a, [w] if isinstance(w, str) else w or []) for q, a, w in d["questions"]]
            yield name, name + ".pdf", fetch(d, cache), rows


def has(section, piece):
    """The place is in the section, or most of it if it is long: 60 characters without spaces from any part."""
    a, b = "".join(section.split()), "".join(piece.split())
    return b in a or any(b[i:i + 60] in a for i in range(0, len(b) - 59, 20))


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--only", default="agape,biopure,golf,musclepharm,driven,icore,kira,hizmet")
    a.add_argument("--memory", help="limit for Lithium, such as 8G")
    a.add_argument("--cache", default="contracts", help="directory for the downloads")
    a.add_argument("-o", "--output", required=True)
    a = a.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    documents = list(contracts(a.only.split(","), a.cache))
    home = tempfile.mkdtemp(prefix="contracts-")
    os.environ["LITHIUM_HOME"] = home
    memory = ["--memory", a.memory] if a.memory else []
    server = Server([os.path.abspath(a.lithium), *memory, "serve", os.path.abspath(a.model), "--documents", "--address",
                     f"127.0.0.1:{PORT}", "--context", "2100"], 0, "/health")
    out = {"model": os.path.basename(a.model), "memory": a.memory, "machine": f"{platform.system()} {platform.machine()}",
           "contracts": {}}
    try:
        for name, file, data, rows in documents:
            started = time.perf_counter()
            r = call("POST", API, data, {"Content-Type": "application/octet-stream", "X-File-Name": urllib.parse.quote(file)})
            added = json.loads(r.read())["added"]
            while True:
                listed = json.load(call("GET", API))
                (d,) = [d for d in listed["documents"] if d["id"] == added]
                # When the space for prepared sections is full, the others are read when a question needs them.
                if d["prepared"] >= d["sections"] or listed["cache"]["bytes"] >= listed["cache"]["limit"]:
                    break
                time.sleep(0.5)
            results = []
            print(f"\n## {name}: {d['sections']} sections, read in {time.perf_counter() - started:.0f} s\n", flush=True)
            for question, truth, places in rows:
                tried, text, done = [], "", {}
                for e in events(call("POST", API + "/ask", {"question": question, "documents": [added]})):
                    if "source" in e:
                        text = ""  # what came before was no answer
                        tried.append(any(has(e["source"]["text"], p) for p in places))
                    text += e.get("text", "")
                    done = e.get("done", done)
                    if not done.get("found", True):
                        text = ""
                    if "error" in e:
                        text += f"ERROR {e['error']}"
                results.append({"question": question, "document_says": truth, "answer": text.strip() or None,
                                "right_section": tried, "first_text_ms": done.get("first_text_ms")})
                print(f"- {question}\n  - says: {' '.join((truth or '(nothing)').split())[:300]}\n"
                      f"  - answer: {' '.join(text.split()) or '(none)'}  {tried}", flush=True)
            out["contracts"][name] = {"sections": d["sections"], "results": results}
            with open(a.output, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
            there = [r for r in results if r["document_says"]]
            absent = [r for r in results if not r["document_says"]]
            print(f"\n{name}: in the document {len(there)}, answered {sum(bool(r['answer']) for r in there)}, "
                  f"right place among the sections tried {sum(any(r['right_section']) for r in there)}; "
                  f"not in the document {len(absent)}, answered {sum(bool(r['answer']) for r in absent)}", flush=True)
    finally:
        server.stop()
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main()
