"""Run lithium-micro on an emulated chip and compare it with this computer, bit by bit.

    python3 experiments/microcontroller/run.py work -o result.json

Needs numpy, qemu-system-riscv32 and `rustup target add riscv32imafc-unknown-none-elf`. Downloads the models
(MIT licence) and 22 MB of test stories, and checks both against known hashes. QEMU executes the real
instructions of the chip's program within the real memory limit, but it knows nothing about the speed of
a chip: neither its clock, nor its caches, nor its flash.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TARGET = "riscv32imafc-unknown-none-elf"
MODELS = "https://huggingface.co/h1matthew/tlm26/resolve/804c2137003ede3820fc57608221deb620c2d6d7/moe_d64_e{}/model.pt"
FILES = {
    "e8.pt": (MODELS.format(8), "c12f73ec224a8ee9de02ff81402eb5777c1658e7151ff31998cb0accc358e2a0"),
    "e32.pt": (MODELS.format(32), "db9ae1e513ae1e19c5af610eb2850ae8d1ec14d7afa180fc539b5504427ca511"),
    "e128.pt": (MODELS.format(128), "bdb2fa45535cffaf6816570b97008480ec9d19277fe91193e2a8343f70f17d89"),
    "tok512.vocab": (
        "https://raw.githubusercontent.com/ANRGUSC/tlm26/967a9270ff81220421e062393ae56babe6152888/tinylm/data/tok512.vocab",
        "2e9250b58087f2eca24b298a3328de3ce2f8ff22dddd464c40a72dda174bb1bc",
    ),
    "stories.txt": (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt",
        "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
    ),
}
# Experts in each layer, bits for each of their weights, memory of the chip in KiB.
RUNS = [(8, 4, 288), (8, 8, 320), (32, 4, 288), (128, 4, 320), (128, 4, 512), (128, 8, 512), (128, 4, 8192)]


def fetch(work):
    for name, (url, want) in FILES.items():
        path = work / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "generic-client"})
            with urllib.request.urlopen(request, timeout=120) as answer:
                path.write_bytes(answer.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            sys.exit(f"{path} is not the expected file")


def last_line(command, **options):
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", **options)
    if done.returncode != 0:
        sys.exit(f"{command} failed\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    text, _, result = done.stdout.strip().rpartition("\n")
    return text.strip(), json.loads(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    fetch(a.work)
    cargo = ["cargo", "build", "--release", "--quiet"]
    subprocess.run(cargo, cwd=HERE, check=True)
    version = subprocess.run(["qemu-system-riscv32", "--version"], capture_output=True, text=True, check=True)
    rows = []
    for experts, bits, ram in RUNS:
        model = a.work / f"e{experts}-{bits}.lmic"
        convert = [ROOT / "scripts/micro/convert.py", a.work / f"e{experts}.pt", a.work / "tok512.vocab", model]
        subprocess.run([sys.executable, *convert, "--bits", str(bits)], check=True, stdout=subprocess.DEVNULL)
        environment = {**os.environ, "MICRO_RAM_KIB": str(ram)}
        subprocess.run([*cargo, "--target", TARGET], cwd=HERE, check=True, env=environment)
        chip = ["qemu-system-riscv32", "-machine", "virt", "-cpu", "rv32", "-m", "256M", "-smp", "1"]
        chip += ["-nographic", "-monitor", "none", "-bios", "none", "-icount", "shift=0", "-no-reboot"]
        chip += ["-device", f"loader,file={model},addr=0x88000000,force-raw=on"]
        chip += ["-kernel", HERE / "target" / TARGET / "release" / "microcontroller"]
        text, row = last_line(chip, timeout=1200)
        text_here, here = last_line([HERE / "target/release/microcontroller", model])
        if (text, row["check"]) != (text_here, here["check"]):
            sys.exit(f"the chip computed something else: {row} {here}\n{text}\n{text_here}")
        row = {"experts": experts, "expert_bits": bits, "model_bytes": model.stat().st_size, **row, "story": text}
        print(json.dumps(row), flush=True)
        rows.append(row)
    result = {"qemu": version.stdout.splitlines()[0], "target": TARGET, "same_bits_as_this_computer": True}
    a.out.write_text(json.dumps({**result, "rows": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
