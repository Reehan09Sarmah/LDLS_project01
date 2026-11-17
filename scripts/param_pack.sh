#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

dir=param/bundle
mkdir -p "$dir"
git -C third_party/llama.cpp archive --format=tar.gz -o "$(realpath "$dir")/llama-src.tar.gz" HEAD
cp third_party/stream/stream.c "$dir/"
cp models/llama-3.2-1b-Q4_K_M.gguf "$dir/"
cp scripts/param_job.sh "$dir/job.sh"
sha256sum "$dir"/* > param/bundle.sha256
cat param/bundle.sha256
du -sh "$dir"
