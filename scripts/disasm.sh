#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

stream=third_party/stream/stream
gomp=$(ldd third_party/llama.cpp/build/bin/libggml-cpu.so | awk '/libgomp/{print $3}')
profiled=135f3c8f006d2fe5e68e51281c7974cb991a03de3bfb3593d68d174dfcf854d1
out=results/env

{
    echo "command: objdump -d --no-show-raw-insn $stream (functions main._omp_fn.4 to main._omp_fn.7)"
    echo "binary sha256: $(sha256sum "$stream" | cut -d' ' -f1)"
    echo "glibc: $(ldd --version | head -1)"
    /lib64/ld-linux-x86-64.so.2 --list-tunables | grep -E "non_temporal_threshold|rep_movsb_threshold"
    echo "kernels: Copy = main._omp_fn.4 (c = a, a tail call to memcpy); Scale = main._omp_fn.5 (b = scalar * c);"
    echo "         Add = main._omp_fn.6 (c = a + b); Triad = main._omp_fn.7 (a = b + scalar * c)"
    echo
    objdump -d --no-show-raw-insn "$stream" | awk '/^[0-9a-f]+ </{on = ($0 ~ /<main\._omp_fn\.[4-7]>:/)} on'
} > "$out/stream_kernels.asm.txt"
echo "$out/stream_kernels.asm.txt"

if [ "$(sha256sum "$gomp" | cut -d' ' -f1)" != "$profiled" ]; then
    echo "$gomp is not the libgomp that was profiled; its offsets 0x256a0 to 0x258e0 do not apply, so libgomp_spin.asm.txt is not written" >&2
    exit 0
fi

{
    echo "command: objdump -d --no-show-raw-insn --start-address=0x256a0 --stop-address=0x258e0 $gomp"
    echo "library sha256: $(sha256sum "$gomp" | cut -d' ' -f1)"
    echo "addresses: perf could not name these addresses; the model profiles put their THREAD_SYNC samples at 0x256c0 to 0x258ab"
    echo
    objdump -d --no-show-raw-insn --start-address=0x256a0 --stop-address=0x258e0 "$gomp"
} > "$out/libgomp_spin.asm.txt"
echo "$out/libgomp_spin.asm.txt"
