#!/usr/bin/env bash
# Where the Mamba-3 SISO step's fixed per-head cost goes: time the kernel with its per-head angle math removed in
# turn (cos/sin, then tanh). The variants are timing probes only (their output is wrong) and are built outside build/.
# One thread on CPU 0, one layer's state in cache, 1.3b shape, 3 repeats.
set -euo pipefail

usage() {
    echo "Usage: $0 --build-only | --output NEW_CSV"
}

if [[ $# == 1 && $1 == --help ]]; then
    usage
    exit 0
fi
if [[ $# == 2 && $1 == --output ]]; then
    out=$(realpath -m -- "$2")
    if [[ -e $2 || -L $2 || ! -d $(dirname -- "$out") ]]; then
        echo "Choose a new output file in an existing directory: $2" >&2
        exit 1
    fi
elif [[ $# != 1 || $1 != --build-only ]]; then
    usage >&2
    exit 2
fi

cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
pending=""
trap 'rm -rf -- "$tmp"; if [[ -n $pending ]]; then rm -f -- "$pending"; fi' EXIT
lib=$(realpath third_party/llama.cpp/build/bin)

build() {  # $1 = name, $2 = sed script applied to kernel/mamba3.cpp
    sed "$2" kernel/mamba3.cpp > "$tmp/$1.cpp"
    g++ -O3 -fopenmp -ffp-contract=off -march=native kernel/bench.cpp kernel/ssm.cpp "$tmp/$1.cpp" \
        kernel/m3ggml.cpp kernel/gscan.cpp -Ithird_party/llama.cpp/ggml/include -Ikernel \
        -L"$lib" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$lib" -o "$tmp/$1"
}
build full ""
cos_sin='s/cs\[j\] = (float) cos(ang\[j\]);/cs[j] = 1.0f;/; s/sn\[j\] = (float) sin(ang\[j\]);/sn[j] = 0.0f;/'
tanh='s/tanh(raw)/raw/g'
build no_cos_sin "$cos_sin"
build no_tanh "$tanh"
build no_angle_math "$cos_sin; $tanh"
for variant in no_cos_sin no_angle_math; do
    if ! grep -Fq 'cs[j] = 1.0f;' "$tmp/$variant.cpp" || ! grep -Fq 'sn[j] = 0.0f;' "$tmp/$variant.cpp"; then
        echo "The cos/sin substitutions failed for $variant." >&2
        exit 1
    fi
done
for variant in no_tanh no_angle_math; do
    if ! grep -Fq '= ang[j] + raw' "$tmp/$variant.cpp" || grep -Fq 'tanh(raw)' "$tmp/$variant.cpp"; then
        echo "The tanh substitution failed for $variant." >&2
        exit 1
    fi
done

if [[ $1 == --build-only ]]; then
    echo "Built and linked all four ablation variants."
    exit 0
fi
if [[ ! -x build/ssm-bench ]]; then
    echo "Build the Mamba-2 comparator first with scripts/build_kernel.sh." >&2
    exit 1
fi
if ! grep -Eq '^Cpus_allowed_list:[[:space:]]+0([-,]|$)' /proc/self/status; then
    echo "This probe requires CPU 0 in the process affinity mask." >&2
    exit 1
fi

pending=$(mktemp --tmpdir="$(dirname -- "$out")" .mamba3-overhead.XXXXXX)
echo "variant,kind,rank,rep,us_per_step" > "$pending"
for rep in 0 1 2; do
    for v in full no_cos_sin no_tanh no_angle_math; do
        for rank in 1 4; do
            us=$(OMP_PLACES='{0}' OMP_PROC_BIND=close "$tmp/$v" --kind m3avx2 --rank "$rank" --n_head 64 --threads 1 \
                 --steps 2000 --warmup 200 | grep -o '"us_per_step": [0-9.]*' | cut -d' ' -f2)
            echo "$v,m3avx2,$rank,$rep,$us" >> "$pending"
        done
    done
    us=$(OMP_PLACES='{0}' OMP_PROC_BIND=close build/ssm-bench --kind fused --n_head 64 --threads 1 --steps 2000 --warmup 200 \
         | grep -o '"us_per_step": [0-9.]*' | cut -d' ' -f2)
    echo "mamba2,fused,,$rep,$us" >> "$pending"
done
ln -T -- "$pending" "$out"
echo "Wrote $out"
