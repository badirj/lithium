#!/usr/bin/env python3
"""Download reading questions in any of 122 languages and write them for `lithium eval`.

    python3 scripts/fetch_questions.py tur_Latn eng_Latn -o questions/

The questions are Belebele (Bandarkar et al., https://arxiv.org/abs/2308.16884), CC BY-SA 4.0. The same
900 questions exist in every language and are written in the same order here, so two languages or two
models can be compared question by question. We do not redistribute them; keep the licence if you do.
"""

import argparse
import json
import os
import urllib.request

REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
URL = "https://huggingface.co/datasets/facebook/belebele/resolve/{}/data/{}.jsonl"


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("languages", nargs="+", help="FLORES-200 codes, such as tur_Latn")
    a.add_argument("-o", "--output", default="questions")
    a = a.parse_args()
    os.makedirs(a.output, exist_ok=True)
    for lang in a.languages:
        req = urllib.request.Request(URL.format(REVISION, lang), headers={"User-Agent": "python"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rows = [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]
        # Same order in every language, and neighbours come from different passages.
        rows.sort(key=lambda q: (q["question_number"], q["link"]))
        path = os.path.join(a.output, f"belebele-{lang}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for q in rows:
                f.write(json.dumps({
                    "question": f"{q['flores_passage']}\n{q['question']}",
                    "choices": [q[f"mc_answer{i}"] for i in range(1, 5)],
                    "answer": int(q["correct_answer_num"]) - 1,
                }, ensure_ascii=False) + "\n")
        print(f"{path}: {len(rows)} questions")


if __name__ == "__main__":
    main()
