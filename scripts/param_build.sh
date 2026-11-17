#!/bin/bash
#SBATCH --job-name=ldls-p1-build
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=build-%j.out
#SBATCH --error=build-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
source /etc/profile.d/modules.sh 2>/dev/null || true
module load compiler/gcc/12.3
export PATH="$PWD/venv/bin:$PATH"

if [ ! -d src ]; then
    mkdir src
    tar -xzf llama-src.tar.gz -C src
fi
if [ ! -f build/CMakeCache.txt ]; then
    cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_OPENMP=ON \
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
fi
cmake --build build -j 4 --target llama-bench
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=20 stream.c -o stream-node
echo "build complete on $(hostname) at $(date --iso-8601=seconds)"
