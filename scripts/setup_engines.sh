#!/usr/bin/env bash
# Fetch the engines and models for scripts/compare_engines.py (Linux) at pinned versions.
#   scripts/setup_engines.sh DIR dense   Qwen3 0.6B in 4 bits, in the format of each engine (about 2 GB)
#   scripts/setup_engines.sh DIR moe     Granite 3.1 1B and OLMoE, for the engines that read GGUF (about 5 GB)
#   scripts/setup_engines.sh DIR qwen3.6-35b   for the same engines (13 GB)
#   scripts/setup_engines.sh DIR magnitude     Qwen3.5 0.8B; the program magnitude-engine must be in DIR
# Writes DIR/engines.json, DIR/granite.json and DIR/olmoe.json, DIR/qwen3.6-35b.json or DIR/magnitude.json.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1" && cd "$1"
dir=$PWD
hub=https://huggingface.co
case $(uname -m) in
  x86_64) llama=x64 llama_sum=933075d95c12d31442211819f5a253c9f632c3c3e09b6c02cf5f9df551cf4113 ;;
  aarch64) llama=arm64 llama_sum=8b054f334b635107da163d10208d1cd245ead18870b8c0e9ef2b745f13519206 ;;
esac
get() { curl -fL --retry 5 --retry-all-errors -sS -o "$1" "$2"; }

name=lithium-v0.2.0-$(uname -m)-unknown-linux-gnu.tar.gz
get "$name" https://github.com/badirj/lithium/releases/download/v0.2.0/$name
get SHA256SUMS https://github.com/badirj/lithium/releases/download/v0.2.0/SHA256SUMS
grep "$name" SHA256SUMS | sha256sum -c -
mkdir -p lithium && tar xzf "$name" -C lithium
lithium=$(find "$dir/lithium" -name lithium -type f)

name=llama-b13755-bin-ubuntu-$llama.tar.gz
get "$name" https://github.com/ggml-org/llama.cpp/releases/download/b13755/$name
echo "$llama_sum  $name" | sha256sum -c -
mkdir -p llama && tar xzf "$name" -C llama
server=$(find "$dir/llama" -name llama-server)
# The release is compiled for common processors. NATIVE is a build for this one, if there is one.
native=${NATIVE:-}

# Lithium and llama.cpp for one GGUF file. Without repacking, llama.cpp leaves its weights in the file cache.
gguf() {
  python3 - "$lithium" "$server" "$1" "$native" <<'PY'
import json, sys
lithium, server, model, native = sys.argv[1:]
llama = [server, "-m", model, "--port", "{port}", "-t", "{threads}", "-c", "1280", "-np", "1", "--no-webui", "--offline"]
def ours(program):
    return {"kind": "server", "command": [program, "--memory", "{limit}M", "serve", model, "--address",
            "127.0.0.1:{port}", "--threads", "{threads}", "--context", "1280", "--no-tuned"]}
print(json.dumps({"lithium": ours(lithium)} | ({"lithium, native": ours(native)} if native else {}) | {
    "llama.cpp": {"kind": "server", "command": llama},
    "llama.cpp, no repack": {"kind": "server", "command": llama + ["--no-repack"]}}))
PY
}

if [ "$2" = moe ]; then
  "$here/fetch_test_models.sh" "$dir/models" moe
  "$here/fetch_test_models.sh" "$dir/models" olmoe
  gguf "$(ls "$dir"/models/granite*.gguf)" > granite.json
  gguf "$(ls "$dir"/models/olmoe*.gguf)" > olmoe.json
  exit
fi

if [ "$2" = qwen3.6-35b ]; then
  "$here/fetch_test_models.sh" "$dir/models" qwen3.6-35b
  gguf "$(ls "$dir"/models/Qwen3.6*.gguf)" > qwen3.6-35b.json
  exit
fi

if [ "$2" = magnitude ]; then
  chmod +x magnitude-engine
  curl -fL --retry 5 --retry-all-errors -sS -o qwen3.5.gguf \
    $hub/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf
  echo "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517  qwen3.5.gguf" | sha256sum -c -
  gguf "$dir/qwen3.5.gguf" > gguf.json
  python3 - "$dir" <<'PY'
import json, sys
d = sys.argv[1]
engines = {name: e | {"chat": True} for name, e in json.load(open(d + "/gguf.json")).items()}
engines["Magnitude"] = {"kind": "server", "chat": True, "command": [
    d + "/magnitude-engine", "--model", d + "/qwen3.5.gguf", "--no-projector", "--device", "cpu", "--port", "{port}",
    "--context-tokens", "1280", "--cache-dir", d + "/magnitude-cache"]}
json.dump(engines, open(d + "/magnitude.json", "w"), indent=1)
PY
  exit
fi

python3 -m venv python
python/bin/pip -q install MNN==3.6.2 litert-lm==0.21.0 onnxruntime-genai==0.20.0 onnxruntime==1.32.0 huggingface_hub
"$here/fetch_test_models.sh" "$dir/models" dense
mkdir -p mnn mnn-tmp litert onnx
base=$hub/taobao-mnn/Qwen3-0.6B-MNN/resolve/87d3a7dacb6816d300b537db4a6de757acf9cb53
for f in config.json llm_config.json llm.mnn llm.mnn.json llm.mnn.weight tokenizer.mtok; do get mnn/$f $base/$f; done
get litert/qwen3.litertlm $hub/litert-community/Qwen3-0.6B-int4/resolve/677c3daa175e7950962460ef052355a7f92e3049/qwen3_0.6b_q4_block32_ekv1280.litertlm
python/bin/python - "$dir/onnx" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("xiaoyao9184/Qwen3-0.6B-onnx-genai", revision="dfaa6540d16eb3e12eeac660ac80cf69cd5e282d",
                  allow_patterns=["cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4/*"], local_dir=sys.argv[1])
PY
gguf "$(ls "$dir"/models/Qwen3*.gguf)" > gguf.json
python3 - "$dir" <<'PY'
import json, sys
d = sys.argv[1]
python = d + "/python/bin/python"
mnn = {"config": d + "/mnn/config.json", "tmp_path": d + "/mnn-tmp"}
engines = json.load(open(d + "/gguf.json")) | {
    "MNN": {"kind": "mnn", "python": python, "model": json.dumps(mnn)},
    "MNN, mmap": {"kind": "mnn", "python": python, "model": json.dumps(mnn | {"use_mmap": True})},
    "LiteRT-LM": {"kind": "litert", "python": python, "model": d + "/litert/qwen3.litertlm"},
    "ONNX Runtime": {"kind": "onnx", "python": python,
                     "model": d + "/onnx/cpu_and_mobile/cpu-int4-rtn-block-32-acc-level-4"},
    "python": {"kind": "python", "python": python}}
# With little memory, Lithium chooses an 8-bit KV cache. What does that cost?
ours = engines["lithium"]
engines = {"lithium": ours, "lithium, 16-bit KV": ours | {"command": ours["command"] + ["--kv", "f16"]}} | engines
json.dump(engines, open(d + "/engines.json", "w"), indent=1)
PY
