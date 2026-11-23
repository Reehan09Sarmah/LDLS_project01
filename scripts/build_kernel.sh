#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

src=third_party/llama.cpp
lib=$(realpath "$src/build/bin")
inc="-I$src/ggml/include -Ikernel"
flags="-O3 -g -fopenmp -ffp-contract=off -fPIC"
mkdir -p build

g++ $flags -march=native -shared kernel/ssm.cpp kernel/mamba3.cpp kernel/m3ggml.cpp kernel/gscan.cpp $inc -L"$lib" -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$lib" -o build/libssm.so
g++ $flags -march=native kernel/bench.cpp $inc -Lbuild -lssm -Wl,-rpath,"$(realpath build)" -o build/ssm-bench

g++ $flags -march=native kernel/roof.cpp -o build/roof

g++ -O2 -g tools/capture.cpp -I"$src/include" -I"$src/ggml/include" -L"$lib" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$lib" -o build/capture

g++ $flags -march=x86-64 -mtune=native -shared kernel/ssm.cpp kernel/mamba3.cpp kernel/m3ggml.cpp kernel/gscan.cpp $inc -L"$lib" -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$lib" -o build/libssm-noavx2.so

gcc -O2 -shared -fPIC tools/ftz.c -o build/libftz.so

{
    echo "compiler: $(g++ --version | head -1)"
    echo "flags: $flags -march=native (libssm.so, ssm-bench); $flags -march=x86-64 (libssm-noavx2.so)"
    echo "libftz.so: gcc -O2 -shared -fPIC tools/ftz.c"
} > results/env/kernel_build.txt
cat results/env/kernel_build.txt
