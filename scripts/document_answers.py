#!/usr/bin/env python3
"""Does `lithium serve --documents` answer what a document says, and admit what it does not say?

    python3 scripts/fetch_questions.py eng_Latn -o questions
    python3 scripts/document_answers.py --lithium target/release/lithium --model m.gguf \\
        --questions questions/belebele-eng_Latn.jsonl

Adds a document of 30 passages from Belebele, then asks 15 questions about it and 15 about other passages.
Counts answers, and whether the last section shown was the right one. Whether an answer is true, and whether
an answer to an absent question is an invention or a refusal in other words, has to be read: all are printed.
"""

import argparse
import os
import shutil
import tempfile

from compare_documents import PORT, Server, call, document_rows, events


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--lithium", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--questions", required=True)
    a.add_argument("--skip", type=int, default=0, help="passages to skip, to test on others than before")
    a = a.parse_args()
    rows = document_rows(a.questions, a.skip + 45)[a.skip:]
    home = tempfile.mkdtemp(prefix="answers-")
    os.environ["LITHIUM_HOME"] = home
    api = "/v1/lithium/documents"
    server = Server([os.path.abspath(a.lithium), "serve", os.path.abspath(a.model), "--documents", "--address",
                     f"127.0.0.1:{PORT}", "--context", "2100"], 0, "/health")
    try:
        text = "\n\n".join(passage for passage, _ in rows[:30])
        call("POST", api, text.encode(), {"Content-Type": "application/octet-stream", "X-File-Name": "d.txt"}).read()
        for name, part in (("in the document", rows[:15]), ("not in the document", rows[30:])):
            answered = right = 0
            for passage, question in part:
                section, answer = "", ""
                for e in events(call("POST", api + "/ask", {"question": question})):
                    section = e.get("source", {}).get("text", section)
                    answer += e.get("text", "")
                answered += bool(answer)
                right += bool(answer) and passage[:60] in section
                print(f"- {question.strip()} -> {answer.strip() or '(no answer)'}")
            print(f"{name}: {answered} of {len(part)} answered, {right} from the right section\n", flush=True)
    finally:
        server.stop()
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main()
