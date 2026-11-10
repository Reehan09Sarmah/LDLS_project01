#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

get() {
    local repo=$1 rev=$2 name=$3 file=$4 sum=${5:-}
    local dir=models/hf/$name
    mkdir -p "$dir"
    if [ -n "$sum" ]; then
        if [ -f "$dir/$file" ] && echo "$sum  $dir/$file" | sha256sum -c --status -; then
            echo "ok $dir/$file"
            return
        fi
        curl -sS -L -C - -o "$dir/$file" "https://huggingface.co/$repo/resolve/$rev/$file"
        echo "$sum  $dir/$file" | sha256sum -c -
    elif [ ! -f "$dir/$file" ]; then
        curl -sS -L -o "$dir/$file" "https://huggingface.co/$repo/resolve/$rev/$file"
        echo "got $dir/$file"
    fi
}

m2=c5b59d00ec85d313adea86a08cad2a43c962dd3b
get state-spaces/mamba2-1.3b $m2 mamba2-1.3b config.json
get state-spaces/mamba2-1.3b $m2 mamba2-1.3b pytorch_model.bin 4b24104d91f285b881e00fafc3201e8d323e6b48016d7778b68af548d79e2714

l1=9535bd9b1d1dea6acafbdc4813b728796aeb28da
for f in config.json generation_config.json special_tokens_map.json tokenizer_config.json; do
    get unsloth/Llama-3.2-1B $l1 llama-3.2-1b $f
done
get unsloth/Llama-3.2-1B $l1 llama-3.2-1b tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
get unsloth/Llama-3.2-1B $l1 llama-3.2-1b model.safetensors 68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a
