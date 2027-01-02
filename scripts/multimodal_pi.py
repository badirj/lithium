"""Time llama.cpp's and whisper.cpp's own tools on vision and speech models. This is a baseline: Lithium is not used.

python3 scripts/multimodal_pi.py LLAMA_BIN WHISPER_BIN MODELS OUT.json LIVE.log [rounds] [threads]
"""
import json, os, re, subprocess, sys, tempfile, threading, time, wave

LB, WB, M, OUT, LIVE = (os.path.expanduser(a) for a in sys.argv[1:6])
ROUNDS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
T = sys.argv[7] if len(sys.argv) > 7 else "4"
PI = os.path.exists("/usr/bin/vcgencmd")
TTS_TEXT = "Hello! Lithium is running on a Raspberry Pi. This voice was made without the internet."


def vc(what):
    return subprocess.check_output(["vcgencmd", what], text=True).strip().split("=")[1] if PI else None


def temp():
    return float(vc("measure_temp").split("'")[0]) if PI else None


def say(line):
    print(line, flush=True)
    with open(LIVE, "a") as f:
        f.write(line + "\n")


def seconds(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def f(name):
    return os.path.join(M, name)


def run(cmd):
    """Run `cmd`; return its exit code, output, wall time and the peak resident size."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.monotonic()
        p = subprocess.Popen(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        timer = threading.Timer(600, p.kill)
        timer.start()
        seen, done = [0], threading.Event()

        def watch():
            while PI and not done.wait(2):
                seen[0] |= int(vc("get_throttled"), 16) & 0xF

        threading.Thread(target=watch, daemon=True).start()
        _, status, usage = os.wait4(p.pid, 0)
        wall = time.monotonic() - start
        timer.cancel()
        done.set()
        p.returncode = os.waitstatus_to_exitcode(status)
        out.seek(0), err.seek(0)
        peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        return p.returncode, out.read().decode(errors="replace"), err.read().decode(errors="replace"), wall, peak, hex(seen[0])


def vision(model, image):
    return [f"{LB}/llama-mtmd-cli", "-m", f(model), "--mmproj", f("mmproj-" + model), "--image", f(image),
            "-p", "What does the headline say?", "-n", "64", "--temp", "0", "-t", T, "-c", "4096"]


def asr(audio):
    m = "Qwen3-ASR-0.6B-Q8_0.gguf"
    return [f"{LB}/llama-mtmd-cli", "-m", f(m), "--mmproj", f("mmproj-" + m), "--audio", f(audio),
            "-p", "Transcribe the audio.", "-n", "128", "--temp", "0", "-t", T, "-c", "4096"]


def whisper(audio, lang):
    return [f"{WB}/whisper-cli", "-m", f("ggml-base-q5_1.bin"), "-f", f(audio), "-l", lang, "-t", T, "-nt"]


WAV = os.path.join(tempfile.gettempdir(), "lithium-tts.wav")
CASES = [
    ("vision SmolVLM 256M", vision("SmolVLM-256M-Instruct-Q8_0.gguf", "test-1.jpeg"), None),
    ("vision SmolVLM2 500M", vision("SmolVLM2-500M-Video-Instruct-Q8_0.gguf", "test-1.jpeg"), None),
    ("speech to text, Whisper base, Turkish", whisper("tr.wav", "tr"), f("tr.wav")),
    ("speech to text, Whisper base, English", whisper("en.wav", "en"), f("en.wav")),
    ("speech to text, Qwen3-ASR 0.6B, Turkish", asr("tr.wav"), f("tr.wav")),
    ("text to speech, tiny-voca, English", [f"{LB}/llama-tts", "-m", f("tiny-voca-F32.gguf"), "-mm", f("mmproj-tiny-voca-F32.gguf"),
                                "-p", TTS_TEXT, "-t", T, "--output", WAV], WAV),
]

rows = []
for i in range(ROUNDS):
    for name, cmd, audio in CASES:
        while PI and temp() > 58:
            time.sleep(3)
        if name.startswith("text") and os.path.exists(WAV):
            os.remove(WAV)
        say(f"round {i + 1}  {name}...")
        start = temp()
        code, out, err, wall, peak, slowed = run(cmd)
        row = {"case": name, "round": i, "exit": code, "wall_s": round(wall, 2), "peak_rss": peak, "threads": int(T),
               "start_temp": start, "end_temp": temp(), "throttled_during_run": slowed,
               "output": out.strip()[-800:],
               "timings": [l.strip() for l in err.splitlines() if re.search(r"time =|encoded in|decoded in|slice|RTF|real", l)][-20:]}
        if code:
            row["error"] = err[-600:]
        if audio and os.path.exists(audio):
            row["audio_s"] = round(seconds(audio), 2)
            row["rtf"] = round(wall / row["audio_s"], 3)
        rows.append(row)
        with open(OUT, "w") as o:
            json.dump(rows, o, indent=1, ensure_ascii=False)
        extra = f"  ({row['audio_s']} s of audio, {1 / row['rtf']:.1f}x real time)" if "rtf" in row else ""
        say(f"   -> {wall:.1f} s, {peak / 2**20:.0f} MiB{extra}" + (f"  FAILED {code}" if code else ""))
        if not name.startswith("text"):
            say("   answer: " + " ".join(out.split())[:300])
say("== done ==")
