#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

tag=b12286
commit=77e2db8cabdb83f8da59d8584a381b2299d8a171
src=third_party/llama.cpp
out=$src/build

if [ ! -d "$src" ]; then
    git clone --depth 1 --branch "$tag" https://github.com/ggml-org/llama.cpp "$src"
fi
if [ "$(git -C "$src" rev-parse HEAD)" != "$commit" ]; then
    echo "llama.cpp is not at $tag ($commit)" >&2
    exit 1
fi

cmake -S "$src" -B "$out" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS=-g \
    -DCMAKE_CXX_FLAGS=-g \
    -DGGML_NATIVE=ON \
    -DGGML_CUDA=OFF \
    -DGGML_VULKAN=OFF \
    -DGGML_METAL=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_OPENMP=ON \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_EXAMPLES=ON

cmake --build "$out" -j "$(nproc)" --target \
    llama-bench llama-batched-bench llama-perplexity llama-quantize \
    llama-completion llama-cli llama-eval-callback test-backend-ops

mkdir -p results/env
{
    echo "tag: $tag"
    echo "commit: $(git -C "$src" rev-parse HEAD)"
    echo "compiler: $(gcc --version | head -1)"
    echo "cmake: $(cmake --version | head -1)"
    echo "flags:"
    grep -E "^(CMAKE_BUILD_TYPE|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|GGML_NATIVE|GGML_CUDA|GGML_VULKAN|GGML_METAL|GGML_BLAS|GGML_OPENMP|GGML_AVX[A-Z0-9_]*|GGML_FMA|GGML_F16C):" "$out/CMakeCache.txt"
    echo "devices:"
    "$out/bin/llama-bench" --list-devices 2>&1
} > results/env/build_info.txt
cat results/env/build_info.txt
