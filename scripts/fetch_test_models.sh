#!/usr/bin/env bash
# Download the models used by the tests and benchmarks, at pinned revisions, and check them.
#   scripts/fetch_test_models.sh DIR [dense|moe|all]
set -euo pipefail
dir=${1:?usage: fetch_test_models.sh DIR [dense|moe|all]}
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
if [ "$which" != moe ]; then
  get $hub/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf \
    ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
fi
if [ "$which" != dense ]; then
  get $hub/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/940d2e1f9f65330615c7c8e980e6c5ac73d3360c/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf \
    3a2ec1c2a78cb29d901e29bbf5162dcd03381e13803d2cbdcff838d4d08142eb
fi
