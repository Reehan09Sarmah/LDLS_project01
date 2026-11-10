#!/bin/bash
set -u
cd "$(dirname "$0")/.."
out=results/env/hardware.txt
{
    echo "recorded: $(date -Iseconds)"
    echo "kernel: $(uname -srm)"
    echo "os: $(lsb_release -ds 2>/dev/null)"
    echo "compiler: $(gcc --version | head -1)"
    echo "frequency driver: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver)"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "power preference: $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)"
    echo "transparent huge pages: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    echo
    echo "== lscpu"
    lscpu
    echo
    echo "== caches seen by cpu0"
    for d in /sys/devices/system/cpu/cpu0/cache/index*; do
        echo "L$(cat "$d/level") $(cat "$d/type"): $(cat "$d/size"), shared by CPUs $(cat "$d/shared_cpu_list")"
    done
    echo
    echo "== SMT siblings"
    for c in /sys/devices/system/cpu/cpu[0-9]*; do
        echo "$(basename "$c"): siblings $(cat "$c/topology/thread_siblings_list"), core $(cat "$c/topology/core_id")"
    done
    echo
    echo "== memory"
    grep -E "MemTotal|SwapTotal" /proc/meminfo
    echo "speed and channels: from sudo dmidecode -t memory, run by the user"
} > "$out"
echo "$out"
