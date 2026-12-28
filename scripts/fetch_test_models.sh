#!/usr/bin/env bash
# Download the models used by the tests and benchmarks, at pinned revisions, and check them.
#   scripts/fetch_test_models.sh DIR [dense|moe|all]      what the tests need (1.2 GB)
#   scripts/fetch_test_models.sh DIR ternary|olmoe|granite-3b|granite-4-tiny|gpt-oss|qwen3-30b|qwen3.6-35b
#                                    for the experiments (3.0, 3.9, 1.9, 4.0, 10.8, 10.5 and 12.6 GB)
set -euo pipefail
dir=${1:?usage: fetch_test_models.sh DIR [dense|moe|all|ternary|olmoe|granite-3b|granite-4-tiny|gpt-oss|qwen3-30b|qwen3.6-35b]}
which=${2:-all}
mkdir -p "$dir"
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
get() {
  local url=$1 file="$dir/${1##*/}" want=$2
  if [ ! -f "$file" ] || [ "$(sha "$file")" != "$want" ]; then
    curl -fL --retry 5 --retry-all-errors -sS -o "$file.part" "$url"
    [ "$(sha "$file.part")" = "$want" ] || { echo "checksum mismatch: $url" >&2; exit 1; }
    mv "$file.part" "$file"
  fi
  echo "$file"
}
hub=https://huggingface.co
case $which in
  ternary)
    get $hub/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/a6032a5089ac27e96be3a80c7b42d1ad0bd89887/Ternary-Bonsai-2-2B-Q2_0.gguf \
      c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650
    small=$hub/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
    get $small/Qwen3.5-0.8B-Q4_K_M.gguf bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517
    large=$hub/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae
    get $large/Qwen3.5-2B-UD-IQ2_XXS.gguf 43aedbd2b03a3c2cc39f49ccf74fcd3c394ed0b2a1ede8a30ee652ee9cfc27ef
    get $large/Qwen3.5-2B-Q4_K_M.gguf aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
    exit ;;
  olmoe)
    get $hub/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/02ab6ea6894a8418eb14f6d8ee1bfb08bd298080/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
      8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f
    exit ;;
  granite-3b)
    get $hub/bartowski/granite-3.1-3b-a800m-instruct-GGUF/resolve/be9a36f042806cb586bc65556c527079782b78e0/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf \
      48e0edcd578fd4462f26127f04c651d0e650741110185297741089aea01a82b3
    exit ;;
  gpt-oss)
    get $hub/unsloth/gpt-oss-20b-GGUF/resolve/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-Q4_K_M.gguf \
      c27536640e410032865dc68781d80a08b98f8db5e93575919af8ccc0568aeb4f
    exit ;;
  granite-4-tiny)
    get $hub/unsloth/granite-4.0-h-tiny-GGUF/resolve/56b37fdc52891304726c4a0a8b140dd1fc1582d5/granite-4.0-h-tiny-Q4_K_M.gguf \
      d9baffe0c4c061e699ddeb8a51271f1e1bab29579a27ad3f213bf621a30b24ee
    exit ;;
  qwen3-30b)
    get $hub/unsloth/Qwen3-30B-A3B-GGUF/resolve/d5b1d57bd0b504ac62ae6c725904e96ef228dc74/Qwen3-30B-A3B-Q2_K.gguf \
      db3ce897ccc9e7d9dbf17fe083cae7880a2092aa473b45eba8b77715aa9ca170
    exit ;;
  qwen3.6-35b)
    get $hub/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf \
      ed7cda7e38985b4fcff76475865135039641d2bfbac3c169df15ca770f37fb0c
    exit ;;
esac
if [ "$which" != moe ]; then
  get $hub/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf \
    ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
fi
if [ "$which" != dense ]; then
  get $hub/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/940d2e1f9f65330615c7c8e980e6c5ac73d3360c/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf \
    3a2ec1c2a78cb29d901e29bbf5162dcd03381e13803d2cbdcff838d4d08142eb
fi
