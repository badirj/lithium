#!/usr/bin/env python3
"""Write chats for `lithium moe trace --chats`: realistic loads for the expert cache.

    python3 scripts/fetch_chats.py -o chats/

Questions: MT-Bench (Zheng et al., https://arxiv.org/abs/2306.05685), Apache-2.0, 80 chats of two turns in
eight subjects. Languages: passages of Belebele (https://arxiv.org/abs/2308.16884), CC BY-SA 4.0. Neither is
redistributed here.

Every load exists twice. `tune` has the questions with odd numbers and `test` those with even numbers, so
a method can be chosen on one half and judged on the other:

    phases     one subject after the other: the load changes abruptly, then stays
    mixed      the same chats in random order: the load changes all the time
    languages  five languages, one after the other
"""

import argparse
import hashlib
import json
import os
import random
import urllib.request

CHATS = ("https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/"
         "fastchat/llm_judge/data/mt_bench/question.jsonl")
CHATS_SHA256 = "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"
PASSAGES = ("https://huggingface.co/datasets/facebook/belebele/resolve/"
            "c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/{}.jsonl")
LANGUAGES = {"eng_Latn": "English", "deu_Latn": "German", "ces_Latn": "Czech", "jpn_Jpan": "Japanese",
             "spa_Latn": "Spanish"}


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def rows(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("-o", "--output", default="chats")
    a.add_argument("--tokens", type=int, default=64, help="longest answer")
    a = a.parse_args()
    os.makedirs(a.output, exist_ok=True)

    data = fetch(CHATS)
    if hashlib.sha256(data).hexdigest() != CHATS_SHA256:
        raise SystemExit("the questions are not the expected file")
    chats = [{"label": q["category"], "messages": q["turns"], "tokens": a.tokens, "id": q["question_id"]}
             for q in rows(data)]
    passages = {}
    for code in LANGUAGES:
        seen = {q["link"] + q["flores_passage"]: q for q in rows(fetch(PASSAGES.format(code)))}
        passages[code] = [seen[k] for k in sorted(seen)][:16]

    for half, odd in (("tune", 1), ("test", 0)):
        phases = [c for c in chats if c["id"] % 2 == odd]
        mixed = phases[:]
        random.Random(odd).shuffle(mixed)
        languages = [{"label": LANGUAGES[code], "tokens": a.tokens,
                      "messages": [f"{q['flores_passage']}\n\nSummarize this in {LANGUAGES[code]}.", q["question"]]}
                     for code in LANGUAGES for q in passages[code][1 - odd::2]]
        for name, load in (("phases", phases), ("mixed", mixed), ("languages", languages)):
            path = os.path.join(a.output, f"{name}-{half}.jsonl")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                for c in load:
                    f.write(json.dumps({k: c[k] for k in ("label", "messages", "tokens")}, ensure_ascii=False) + "\n")
            print(f"{path}: {len(load)} chats")


if __name__ == "__main__":
    main()
