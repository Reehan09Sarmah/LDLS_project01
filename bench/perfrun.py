import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import health

root = Path(__file__).resolve().parent.parent
sweep = json.loads((root / "config/sweep.json").read_text())
raw = root / "results/raw"
perfdir = raw / "perf"
llama_bin = root / "third_party/llama.cpp/build/bin"
bench = root / "build/ssm-bench"
threads = 4

ops = [
    (r"ssm_scan", "SSM_SCAN"),
    (r"ssm_conv", "SSM_CONV"),
    (r"vec_dot|gemv|gemm|quantize_row|mul_mat|vec_mad", "MUL_MAT"),
    (r"forward_dup|forward_cpy|set_rows|ggml_cpy|memcpy|memmove", "CPY"),
    (r"rms_norm|group_norm|_norm", "NORM"),
    (r"get_rows", "GET_ROWS"),
    (r"silu|swiglu|glu|unary|gelu", "ACTIVATION"),
    (r"forward_(add|mul|sub|div|scale|acc)|vec_add|vec_mul|vec_scale", "ELEMENTWISE"),
    (r"soft_max|softmax", "SOFT_MAX"),
    (r"barrier|graph_compute_thread|gomp|omp_|sched_yield", "THREAD_SYNC"),
]


def env():
    e = dict(os.environ)
    e["OMP_NUM_THREADS"] = str(threads)
    e["OMP_PROC_BIND"] = "close"
    e["OMP_PLACES"] = "{0}:%d:1" % threads
    return e


def classify(symbol, space):
    if space == "k":
        return "OS_KERNEL"
    for pattern, op in ops:
        if re.search(pattern, symbol):
            return op
    return "OTHER"


def model_cmd(quant, phase, n):
    model = root / f"models/{sweep['model']['name']}-{quant}.gguf"
    base = [llama_bin / "llama-bench", "-m", model, "-t", threads, "-C", sweep["masks"][str(threads)], "--cpu-strict", 1,
            "-b", 2048, "-ub", 512, "-ngl", 0, "-lm", "mmap", "-fa", "off", "-r", 1, "-o", "jsonl"]
    if phase == "prefill":
        return base + ["-p", n, "-n", 0, "-d", 0]
    return base + ["-p", 0, "-n", n, "-d", 0]


def kernel_cmd(variant, residency, steps):
    s = next(x for x in sweep["kernel"]["shapes"] if x["name"] == "mamba2-1.3b")
    kind = {"ggml_plus_copy": "ggml_copy"}.get(variant, variant)
    layers = 1 if residency == "cache" else s["n_layer"]
    return [bench, "--kind", kind, "--d_state", s["d_state"], "--head_dim", s["head_dim"], "--n_head", s["n_head"],
            "--n_group", s["n_group"], "--n_layer", layers, "--threads", threads, "--steps", steps, "--warmup", 50]


def run(cmd, log):
    cmd = [str(c) for c in cmd]
    for _ in range(600):
        if health.temp() <= 60:
            break
        time.sleep(0.5)
    before = health.snapshot()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env(), cwd=root)
    after = health.snapshot()
    log.write_text(" ".join(cmd) + "\n" + p.stderr + "\n=== stdout ===\n" + p.stdout)
    return p, {"temp_start_c": before["temp_c"], "throttle": after["throttle"] - before["throttle"],
               "swap": after["pswpin"] - before["pswpin"] + after["pswpout"] - before["pswpout"], "exit": p.returncode}


def append(path, rows):
    if not rows:
        return
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def ops_profile(target, label, cmd):
    data = perfdir / f"{label}.data"
    p, meta = run(["perf", "record", "-F", 2999, "-o", data, "--"] + cmd, perfdir / f"{label}.record.log")
    rep = subprocess.run(["perf", "report", "-i", str(data), "--stdio", "--no-children", "--sort", "symbol",
                          "--percent-limit", "0.01", "-q"], capture_output=True, text=True)
    (perfdir / f"{label}.report.txt").write_text(rep.stdout)
    totals = {}
    symbols = []
    for line in rep.stdout.splitlines():
        m = re.match(r"\s*([\d.]+)%\s+\[(.)\]\s+(.+?)\s*$", line)
        if not m:
            continue
        share, space, symbol = float(m.group(1)), m.group(2), m.group(3)
        op = classify(symbol, space)
        totals[op] = totals.get(op, 0.0) + share
        symbols.append({"target": target, "label": label, "symbol": symbol, "space": space, "op": op, "percent": share})
    rows = [dict(target=target, label=label, op=op, percent=round(v, 3), **meta) for op, v in sorted(totals.items(), key=lambda t: -t[1])]
    append(raw / "profile_ops.csv", rows)
    append(raw / "profile_symbols.csv", symbols[:40])
    data.unlink(missing_ok=True)
    print(f"{label}: " + ", ".join(f"{r['op']} {r['percent']:.1f}%" for r in rows[:5]), flush=True)


def counters(target, label, cmd):
    events = "cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,L1-dcache-load-misses"
    out = perfdir / f"{label}.stat.csv"
    p, meta = run(["perf", "stat", "-x", ",", "-o", out, "-e", events, "--"] + cmd, perfdir / f"{label}.stat.log")
    rows = []
    for line in out.read_text().splitlines():
        parts = line.split(",")
        if len(parts) > 2 and parts[2] and not line.startswith("#"):
            try:
                rows.append(dict(target=target, label=label, event=parts[2], value=float(parts[0]), **meta))
            except ValueError:
                pass
    append(raw / "counters.csv", rows)
    found = {r["event"]: r["value"] for r in rows}
    if found.get("cycles"):
        print(f"{label}: IPC {found.get('instructions', 0) / found['cycles']:.2f}", flush=True)


def dram(target, label, small, large, small_n, large_n, unit):
    values = {}
    for name, cmd in (("small", small), ("large", large)):
        out = perfdir / f"{label}-{name}.imc.csv"
        p, meta = run(["perf", "stat", "-a", "-x", ",", "-o", out, "-e", "uncore_imc/data_reads/,uncore_imc/data_writes/", "--"] + cmd,
                      perfdir / f"{label}-{name}.imc.log")
        got = {}
        for line in out.read_text().splitlines():
            parts = line.split(",")
            if len(parts) > 2 and "uncore_imc" in parts[2]:
                got[parts[2].split("/")[1]] = float(parts[0])
        values[name] = (got, meta)
    rows = [{"target": target, "label": label, "unit": unit, "small_units": small_n, "large_units": large_n,
             "small_read_mib": values["small"][0].get("data_reads"), "large_read_mib": values["large"][0].get("data_reads"),
             "small_write_mib": values["small"][0].get("data_writes"), "large_write_mib": values["large"][0].get("data_writes"),
             "throttle": values["small"][1]["throttle"] + values["large"][1]["throttle"],
             "swap": values["small"][1]["swap"] + values["large"][1]["swap"]}]
    return rows


def main():
    perfdir.mkdir(parents=True, exist_ok=True)
    if open("/proc/sys/kernel/perf_event_paranoid").read().strip() not in ("-1", "0"):
        sys.exit("perf is locked: run  sudo sysctl -w kernel.perf_event_paranoid=-1")
    print(f"start profile: {health.snapshot()}", flush=True)
    for quant in sweep["model"]["quants"]:
        ops_profile(f"model-{quant}", f"ops-{quant}-prefill", model_cmd(quant, "prefill", 512))
        ops_profile(f"model-{quant}", f"ops-{quant}-decode", model_cmd(quant, "decode", 256))
        counters(f"model-{quant}", f"ctr-{quant}-prefill", model_cmd(quant, "prefill", 512))
        counters(f"model-{quant}", f"ctr-{quant}-decode", model_cmd(quant, "decode", 256))
    for variant in ("ggml", "ggml_plus_copy", "avx2", "pair", "fused"):
        for residency, steps in (("cache", 20000), ("dram", 300)):
            ops_profile(f"kernel-{variant}-{residency}", f"ops-kernel-{variant}-{residency}", kernel_cmd(variant, residency, steps))
            counters(f"kernel-{variant}-{residency}", f"ctr-kernel-{variant}-{residency}", kernel_cmd(variant, residency, steps))
    rows = []
    for quant in sweep["model"]["quants"]:
        rows += dram(f"model-{quant}", f"dram-{quant}-decode", model_cmd(quant, "decode", 128), model_cmd(quant, "decode", 384), 128, 384, "tokens")
    for variant in ("ggml", "ggml_plus_copy", "avx2", "pair", "fused"):
        rows += dram(f"kernel-{variant}-dram", f"dram-kernel-{variant}", kernel_cmd(variant, "dram", 200), kernel_cmd(variant, "dram", 600), 200, 600, "steps")
    append(raw / "dram_traffic.csv", rows)
    for r in rows:
        if r["small_read_mib"] is not None and r["large_read_mib"] is not None:
            per = (r["large_read_mib"] - r["small_read_mib"]) / (r["large_units"] - r["small_units"])
            perw = (r["large_write_mib"] - r["small_write_mib"]) / (r["large_units"] - r["small_units"])
            print(f"{r['label']}: {per:.2f} MiB read and {perw:.2f} MiB written per {r['unit'][:-1]}", flush=True)
    print("done profile", flush=True)


if __name__ == "__main__":
    main()
