import subprocess
import sys
import time

import health
import run

shape = next(s for s in run.sweep["kernel"]["shapes"] if s["name"] == "mamba2-2.7b")
canary_cmd = [run.bench, "--kind", "avx2", "--d_state", 128, "--head_dim", 64, "--n_head", 64, "--n_group", 1,
              "--n_layer", 1, "--threads", 4, "--steps", 1000, "--warmup", 100]
fields = ["cycle", "condition", "run", "since_heavy_s", "us_per_step", "ghz", "cycles", "task_clock_ms", "temp_start_c",
          "load1", "flags", "exit", "time"]
outdir = run.raw / "perf/heat"


def counts(path):
    found = {}
    for line in path.read_text().splitlines():
        parts = line.split(",")
        if len(parts) > 2 and not line.startswith("#"):
            try:
                found[parts[2]] = float(parts[0])
            except ValueError:
                pass
    return found


def canary(cycle, condition, n, heavy_end):
    stat = outdir / f"c{cycle}-{condition}-{n}.csv"
    snap = health.snapshot()
    start = time.time()
    p = subprocess.run(["perf", "stat", "-x", ",", "-o", str(stat), "-e", "cycles,task-clock", "--"] + [str(c) for c in canary_cmd],
                       capture_output=True, text=True, env=run.pin_env(4), cwd=run.root)
    found = counts(stat) if stat.exists() else {}
    us = run.parse_bench(p.stdout)["us_per_step"] if p.returncode == 0 else ""
    ghz = round(found["cycles"] / (found["task-clock"] * 1e6), 3) if found.get("cycles") and found.get("task-clock") else ""
    row = dict(cycle=cycle, condition=condition, run=n, since_heavy_s=round(start - heavy_end, 1), us_per_step=us, ghz=ghz,
               cycles=found.get("cycles", ""), task_clock_ms=found.get("task-clock", ""), temp_start_c=snap["temp_c"],
               load1=snap["load1"], flags="", exit=p.returncode, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    run.append(run.raw / "heatcheck.csv", fields, row)
    print(f"cycle {cycle} {condition} {n}: {us} us/step, {ghz} GHz, {snap['temp_c']} C, {row['since_heavy_s']} s after heavy",
          flush=True)


def background(seconds):
    stat = outdir / "background.csv"
    snap = health.snapshot()
    subprocess.run(["perf", "stat", "-a", "-x", ",", "-o", str(stat), "-e", "uncore_imc/data_reads/,uncore_imc/data_writes/",
                    "--", "sleep", str(seconds)], capture_output=True)
    found = {k.split("/")[1]: v for k, v in counts(stat).items() if "uncore_imc" in k}
    row = dict(seconds=seconds, read_mib=found.get("data_reads", ""), write_mib=found.get("data_writes", ""),
               read_mib_s=round(found["data_reads"] / seconds, 1) if "data_reads" in found else "",
               write_mib_s=round(found["data_writes"] / seconds, 1) if "data_writes" in found else "",
               temp_start_c=snap["temp_c"], load1=snap["load1"], time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    run.append(run.raw / "background_traffic.csv", list(row), row)
    print(f"background: {row['read_mib_s']} MiB/s read, {row['write_mib_s']} MiB/s written", flush=True)


def main():
    settings, cmd, label = run.kernel_job(shape, "dram", "ggml_plus_copy", 8, 0)
    if "--dry" in sys.argv:
        print(" ".join(str(c) for c in cmd))
        print(" ".join(str(c) for c in canary_cmd))
        return
    if open("/proc/sys/kernel/perf_event_paranoid").read().strip() not in ("-1", "0"):
        print("stopped: perf is locked", flush=True)
        sys.exit(1)
    while subprocess.run(["pgrep", "-f", "^.venv/bin/python bench/run.py"], capture_output=True).returncode == 0:
        time.sleep(10)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"start heat: {health.snapshot()}", flush=True)
    for cycle in (1, 2, 3):
        out, meta = run.execute(cmd, 8, run.logs / f"heat-heavy-c{cycle}.log")
        heavy_end = time.time()
        us = run.parse_bench(out)["us_per_step"] if meta["exit"] == 0 else ""
        run.append(run.raw / "heatcheck.csv", fields, dict(cycle=cycle, condition="heavy", run=1, since_heavy_s="",
                   us_per_step=us, ghz="", cycles="", task_clock_ms="", temp_start_c=meta["temp_start_c"],
                   load1=meta["load1"], flags=meta["flags"], exit=meta["exit"], time=meta["time"]))
        print(f"cycle {cycle} heavy: {us} us/step, {meta['wall_s']} s, {meta['flags'] or 'ok'}", flush=True)
        for condition in ("hot", "cooled", "idle"):
            if condition == "cooled":
                run.wait_cool()
            if condition == "idle":
                time.sleep(60)
            for n in (1, 2, 3):
                canary(cycle, condition, n, heavy_end)
                time.sleep(2)
    time.sleep(30)
    background(20)
    print("done heat", flush=True)


if __name__ == "__main__":
    main()
