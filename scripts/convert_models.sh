#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

py=.venv/bin/python
src=third_party/llama.cpp
bin=$src/build/bin
mkdir -p models results/logs

convert() {
    local name=$1
    if [ ! -f "models/$name-base.gguf" ]; then
        $py "$src/convert_hf_to_gguf.py" "models/hf/$name" --outtype auto --outfile "models/$name-base.gguf"
    fi
}

quant() {
    local name=$1 type=$2
    if [ ! -f "models/$name-$type.gguf" ]; then
        "$bin/llama-quantize" "models/$name-base.gguf" "models/$name-$type.gguf" "$type"
    fi
}

convert mamba2-1.3b
quant mamba2-1.3b Q4_K_M
quant mamba2-1.3b Q8_0

convert llama-3.2-1b
quant llama-3.2-1b Q4_K_M

rm -f models/*-base.gguf
sha256sum models/*.gguf | sed 's#models/##' > models/models.lock
cat models/models.lock
