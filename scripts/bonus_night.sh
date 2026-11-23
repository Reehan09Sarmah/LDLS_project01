#!/usr/bin/env bash
# Unattended timing for the Mamba-3 bonus (about 2 h): this machine's roofs and STREAM, the predicted times from them
# (logged before any Mamba-3 timing), then the Mamba-3 sweep and its reruns, then the summary and figure.
# Start it with:  systemd-inhibit --what=sleep:idle --why="LDLS bonus timing" bash scripts/bonus_night.sh
# Everything resumes where it stopped if it is started again.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
exec > >(tee -a results/logs/bonus_night.log) 2>&1
trap 'powerprofilesctl set balanced; echo "power profile back to balanced: $(date)"' EXIT

echo "start: $(date)"
powerprofilesctl set performance
# every run waits for <= 60 C (config/check.json); if the idle laptop never gets there, each run would wait 5 min
for _ in $(seq 120); do
    t=$($py -c "import sys; sys.path.insert(0, 'bench'); import health; print(int(health.temp()))")
    [ "$t" -le 60 ] && break
    sleep 5
done
if [ "$t" -gt 60 ]; then
    echo "CPU still at $t C after 10 min idle: too hot for the 60 C cool-down rule. Stopping before any timing."
    exit 1
fi
echo "CPU at $t C, starting"
$py bench/run.py bonus-roof bonus-stream
$py bench/analyze.py > /dev/null

if ! grep -q "mamba3_time-bonus.csv" results/logs/preregistration.log; then
    {
        date +%Y-%m-%dT%H:%M:%S%:z
        echo "bonus prediction recomputed with the roofs of this machine (AMD Ryzen 7 4800H, results/summary/bonus_*), written by scripts/bonus_night.sh after bonus-roof and bonus-stream and before any Mamba-3 timing (no results/raw/mamba3.csv). The work counts (mamba3_work.csv) are unchanged; only the predicted times use the new roofs. The angle state is kept in float64 in the kernel (16 bytes per angle read and written instead of the 8 counted), which adds 256 bytes per head per step, under 0.4% of the 1.3b layer step."
        $py bench/predict_mamba3.py --prefix bonus_
    } >> results/logs/preregistration.log
fi

$py bench/run.py mamba3 spread-mamba3
$py bench/analyze.py
git checkout -- figures  # the base figures come out pixel-identical but not byte-identical here; keep the committed files
echo "done: $(date)"
