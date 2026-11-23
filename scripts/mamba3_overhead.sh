#!/usr/bin/env bash
# Where the Mamba-3 SISO step's fixed per-head cost goes: time the kernel with its per-head angle math removed in
# turn (cos/sin, then tanh). The variants are timing probes only (their output is wrong) and are built outside build/.
# One thread on CPU 0, one layer's state in cache, 1.3b shape, 3 repeats. Writes results/raw/mamba3_overhead.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lib=$(realpath third_party/llama.cpp/build/bin)

build() {  # $1 = name, $2 = sed script applied to kernel/mamba3.cpp
    sed "$2" kernel/mamba3.cpp > "$tmp/$1.cpp"
    g++ -O3 -fopenmp -ffp-contract=off -march=native kernel/bench.cpp kernel/ssm.cpp "$tmp/$1.cpp" kernel/gscan.cpp \
        -Ithird_party/llama.cpp/ggml/include -Ikernel -L"$lib" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$lib" -o "$tmp/$1"
}
build full ""
build no_cos_sin 's/cs\[j\] = (float) cos(ang\[j\]);/cs[j] = 1.0f;/; s/sn\[j\] = (float) sin(ang\[j\]);/sn[j] = 0.0f;/'
build no_tanh 's/tanh(raw)/raw/g'
build no_angle_math 's/cs\[j\] = (float) cos(ang\[j\]);/cs[j] = 1.0f;/; s/sn\[j\] = (float) sin(ang\[j\]);/sn[j] = 0.0f;/; s/tanh(raw)/raw/g'
grep -q "cs\[j\] = 1.0f" "$tmp/no_angle_math.cpp" && grep -q "= ang\[j\] + raw" "$tmp/no_angle_math.cpp"  # the edits applied

out=results/raw/mamba3_overhead.csv
echo "variant,kind,rank,rep,us_per_step" > "$out"
for rep in 0 1 2; do
    for v in full no_cos_sin no_tanh no_angle_math; do
        for rank in 1 4; do
            us=$(OMP_PLACES={0} OMP_PROC_BIND=close "$tmp/$v" --kind m3avx2 --rank $rank --n_head 64 --threads 1 \
                 --steps 2000 --warmup 200 | grep -o '"us_per_step": [0-9.]*' | cut -d' ' -f2)
            echo "$v,m3avx2,$rank,$rep,$us" >> "$out"
        done
    done
    us=$(OMP_PLACES={0} OMP_PROC_BIND=close build/ssm-bench --kind fused --n_head 64 --threads 1 --steps 2000 --warmup 200 \
         | grep -o '"us_per_step": [0-9.]*' | cut -d' ' -f2)
    echo "mamba2,fused,,$rep,$us" >> "$out"
done
column -s, -t "$out"
