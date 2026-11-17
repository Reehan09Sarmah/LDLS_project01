#!/bin/bash
#SBATCH --job-name=ldls-p1-ref
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=param-%j.out
#SBATCH --error=param-%j.err
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"
out="results-param-${SLURM_JOB_ID:-local}"
model=llama-3.2-1b-Q4_K_M.gguf
threads=4
mkdir -p "$out"

source /etc/profile.d/modules.sh 2>/dev/null || true
module load compiler/gcc/12.3

{
    echo "host: $(hostname)"
    echo "start: $(date --iso-8601=seconds)"
    echo "job: ${SLURM_JOB_ID:-local}, cpus: ${SLURM_CPUS_PER_TASK:-?}, allowed cpus: $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
    echo "qos limit: 4 cpus, 5 minutes per job"
    lscpu
    free -g
} > "$out/node.txt" 2>&1
sha256sum "$model" stream.c llama-src.tar.gz > "$out/inputs.sha256"

OMP_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close ./stream-node > "$out/stream-t$threads.txt" 2>&1

for fa in on off; do
    OMP_PLACES=cores OMP_PROC_BIND=close ./build/bin/llama-bench -m "$model" -p 512 -n 128 -r 3 -t $threads -fa $fa -o jsonl \
        > "$out/ref-t$threads-fa$fa.jsonl" 2> "$out/ref-t$threads-fa$fa.log"
done

echo "end: $(date --iso-8601=seconds)" >> "$out/node.txt"
echo "done: $out"
