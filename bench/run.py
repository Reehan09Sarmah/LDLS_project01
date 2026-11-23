import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import health

root = Path(__file__).resolve().parent.parent
check = json.loads((root / "config/check.json").read_text())
sweep = json.loads((root / "config/sweep.json").read_text())
policy = check["policy"]
raw = root / "results/raw"
logs = root / "results/logs/runs"
bench = root / "build/ssm-bench"
stream = root / "third_party/stream/stream"
rerun_flags = {"charger", "epp", "swap", "hot", "exit", "parse"}
kinds = {"ggml": "ggml", "ggml_plus_copy": "ggml_copy", "scalar": "scalar", "avx2": "avx2", "pair": "pair", "fused": "fused",
         "m3_siso": "m3avx2", "m3_mimo": "m3avx2", "m3_siso_ggml": "m3ggml", "m3_mimo_ggml": "m3ggml"}
ranks = {"m3_siso": 1, "m3_mimo": 4, "m3_siso_ggml": 1, "m3_mimo_ggml": 4}
meta_fields = ["wall_s", "rss_gib", "exit", "charger", "epp", "governor", "load1", "mem_avail_gib", "temp_start_c",
               "temp_max_c", "freq_mean_ghz", "freq_min_ghz", "swap_in", "swap_out", "throttle", "flags", "config", "time"]
count = 0
canary_file = "canary.csv"  # the bonus stages write their canaries to bonus-canary.csv
deadline = None


class stop(Exception):
    pass


def expected_seconds(settings):
    size = max(int(settings.get("n_prompt", 0) or 0), int(settings.get("n_depth", 0) or 0))
    if size >= 16384:
        return 2700
    if size >= 4096:
        return 600
    return 120


def config_hash():
    h = hashlib.sha256()
    for name in ("config/check.json", "config/sweep.json"):
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


def cores():
    """The first logical CPU of each physical core: 0-3 on the 4-core Intel laptop, 0,2,4,... on the Ryzen 4800H."""
    first = lambda n: int(health.read(f"/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list", str(n)).replace("-", ",").split(",")[0])
    return sorted({first(n) for n in range(os.cpu_count() or 1)})


def cpus(threads):
    c = cores()
    return c[:threads] if threads <= len(c) else list(range(threads))  # one thread per physical core while they last


def pin_env(threads):
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = ",".join("{%d}" % c for c in cpus(threads))
    return env


def wait_cool():
    for _ in range(600):
        if health.temp() <= policy["start_temp_max_c"]:
            return health.snapshot()
        time.sleep(0.5)
    return health.snapshot()


def gate(s):
    problems = []
    if policy["charger_required"] and s["charger"] != "1":
        problems.append("charger")
    if s["epp"] != policy["epp_required"]:
        problems.append("epp")
    if s["mem_avail_gib"] < policy["start_mem_min_gib"]:
        problems.append("memory")
    if s["load1"] > policy["start_load_max"]:
        problems.append("load")
    if s["temp_c"] > policy["start_temp_max_c"]:
        problems.append("temp")
    return problems


def execute(cmd, threads, log):
    before = wait_cool()
    flags = gate(before)
    probe = health.sampler(cpus(threads))
    probe.start()
    start = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as err:
        err.write(" ".join(str(c) for c in cmd) + "\n")
        err.flush()
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=err, env=pin_env(threads),
                             cwd=root, text=True)
        out = p.stdout.read()
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
    wall = time.time() - start
    with open(log, "a") as f:
        f.write("\n=== stdout ===\n" + out)
    out = log.read_text()
    probe.stop()
    after = health.snapshot()
    if after["pswpin"] - before["pswpin"] > policy["swap_delta_max"] or after["pswpout"] - before["pswpout"] > policy["swap_delta_max"]:
        flags.append("swap")
    if after["throttle"] - before["throttle"] > policy["throttle_delta_max"]:
        flags.append("throttle")
    if probe.temps and max(probe.temps) > policy["run_temp_max_c"]:
        flags.append("hot")
    if p.returncode != 0:
        flags.append("exit")
    return out, {
        "wall_s": round(wall, 3),
        "rss_gib": round(usage.ru_maxrss / 1048576, 4),
        "exit": p.returncode,
        "charger": before["charger"],
        "epp": before["epp"],
        "governor": before["governor"],
        "load1": before["load1"],
        "mem_avail_gib": round(before["mem_avail_gib"], 2),
        "temp_start_c": before["temp_c"],
        "temp_max_c": max(probe.temps) if probe.temps else "",
        "freq_mean_ghz": round(statistics.mean(probe.freqs), 3) if probe.freqs else "",
        "freq_min_ghz": round(min(probe.freqs), 3) if probe.freqs else "",
        "swap_in": after["pswpin"] - before["pswpin"],
        "swap_out": after["pswpout"] - before["pswpout"],
        "throttle": after["throttle"] - before["throttle"],
        "flags": "|".join(flags),
        "config": config_hash(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def needs_rerun(meta):
    return bool(rerun_flags & set(meta["flags"].split("|")))


def existing(path, keys):
    done = {}
    if not path.exists():
        return done
    with open(path) as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            good = not (rerun_flags & set(row["flags"].split("|")))
            attempts = done.get(key, (False, 0))
            done[key] = (attempts[0] or good, attempts[1] + 1)
    return done


def append(path, fields, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def measure(path, fields, keys, settings, cmd, threads, parse, label):
    global count
    done = existing(path, keys)
    key = tuple(str(settings[k]) for k in keys)
    good, attempts = done.get(key, (False, 0))
    while not good and attempts < 1 + policy["max_reruns"]:
        if deadline and time.time() + expected_seconds(settings) > deadline:
            raise stop(label)
        attempts += 1
        out, meta = execute(cmd, threads, logs / f"{label}-a{attempts}.log")
        row = dict(settings, attempt=attempts, **meta)
        try:
            row.update(parse(out) if meta["exit"] == 0 else {})
        except Exception as e:
            meta["flags"] = "|".join(f for f in [meta["flags"], "parse"] if f)
            row["flags"] = meta["flags"]
            print(f"{label}: could not read the result ({e!r})", flush=True)
        append(path, fields, row)
        good = not needs_rerun(meta)
        count += 1
        print(f"{label} attempt {attempts}: {meta['flags'] or 'ok'}", flush=True)
        if count % policy["canary_every"] == 0:
            canary(f"after-{label}")


def parse_bench(out):
    d = json.loads(out.strip().splitlines()[-1])
    return {k: d[k] for k in ("us_per_step", "us_per_layer", "check", "seconds")}


canary_fields = ["tag", "rep", "attempt", "us_per_step", "us_per_layer", "check", "seconds"] + meta_fields


def canary(tag):
    cmd = [bench, "--kind", "avx2", "--d_state", 128, "--head_dim", 64, "--n_head", 64, "--n_group", 1,
           "--n_layer", 1, "--threads", 4, "--steps", 1000, "--warmup", 100]
    out, meta = execute(cmd, 4, logs / f"canary-{tag}.log")
    row = dict(tag=tag, rep=0, attempt=1, **meta)
    row.update(parse_bench(out) if meta["exit"] == 0 else {})
    append(raw / canary_file, canary_fields, row)
    print(f"canary {tag}: {row.get('us_per_step')} us/step {meta['flags'] or 'ok'}", flush=True)


kernel_fields = ["shape", "residency", "variant", "d_state", "head_dim", "n_head", "n_group", "n_layer", "threads", "rep",
                 "attempt", "steps", "warmup", "us_per_step", "us_per_layer", "check", "seconds"] + meta_fields


def kernel_job(shape, residency, variant, threads, rep, block="kernel"):
    k = sweep[block]
    n_layer = 1 if residency == "cache" else shape["n_layer"]
    settings = dict(shape=shape["name"], residency=residency, variant=variant, d_state=shape["d_state"],
                    head_dim=shape["head_dim"], n_head=shape["n_head"], n_group=shape["n_group"], n_layer=n_layer,
                    threads=threads, rep=rep, steps=k["steps"], warmup=k["warmup_steps"])
    cmd = [bench, "--kind", kinds[variant], "--d_state", shape["d_state"], "--head_dim", shape["head_dim"],
           "--n_head", shape["n_head"], "--n_group", shape["n_group"], "--n_layer", n_layer,
           "--threads", threads, "--steps", k["steps"], "--warmup", k["warmup_steps"],
           "--seed", check["seed"] + rep]
    if variant in ranks:
        cmd += ["--rank", ranks[variant]]
    return settings, cmd, f"kernel-{shape['name']}-{residency}-{variant}-t{threads}-r{rep}"


def run_kernel(only, name="kernel", block="kernel"):
    k = sweep[block]
    keys = ["shape", "residency", "variant", "threads", "rep"]
    canary(f"{name}-start")
    for shape in k["shapes"]:
        if only and shape["name"] not in only:
            continue
        for residency in k["residency"]:
            for threads in k["threads"]:
                for rep in range(policy["repeats"]):
                    for variant in k["variants"]:
                        settings, cmd, label = kernel_job(shape, residency, variant, threads, rep, block)
                        measure(raw / f"{name}.csv", kernel_fields, keys, settings, cmd, threads, parse_bench,
                                label.replace("kernel", name, 1))
    canary(f"{name}-end")


def noisy(path, rnd=None):
    last = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if (rnd is not None and r["round"] != str(rnd)) or not r["us_per_step"]:
                continue
            key = (r["shape"], r["residency"], r["variant"], r["threads"], r["rep"])
            if key not in last or int(r["attempt"]) > int(last[key]["attempt"]):
                last[key] = r
    cells = {}
    for key, r in last.items():
        cells.setdefault(key[:4], []).append(float(r["us_per_step"]))
    return {c for c, v in cells.items() if len(v) > 1 and statistics.stdev(v) / statistics.mean(v) > policy["cv_max"]}


def run_spread(dry, name="kernel", block="kernel"):
    k = sweep[block]
    path = raw / f"{name}-rerun.csv"
    fields = kernel_fields[:9] + ["round"] + kernel_fields[9:]
    keys = ["shape", "residency", "variant", "threads", "round", "rep"]
    for rnd in range(1, policy["max_reruns"] + 1):
        cells = noisy(raw / f"{name}.csv") if rnd == 1 else noisy(path, rnd - 1)
        print(f"round {rnd}: {len(cells)} cells over cv {policy['cv_max']}, {len(cells) * policy['repeats']} runs", flush=True)
        if dry:
            groups = {}
            for shape, residency, variant, threads in cells:
                groups[(residency, int(threads))] = groups.get((residency, int(threads)), 0) + 1
            for g in sorted(groups):
                print(f"  {g[0]} t{g[1]}: {groups[g]}", flush=True)
            return
        if not cells:
            return
        canary(f"{name}-spread{rnd}-start")
        for shape in k["shapes"]:
            for residency in k["residency"]:
                for threads in k["threads"]:
                    for rep in range(policy["repeats"]):
                        for variant in k["variants"]:
                            if (shape["name"], residency, variant, str(threads)) in cells:
                                settings, cmd, label = kernel_job(shape, residency, variant, threads, rep, block)
                                settings["round"] = rnd
                                measure(path, fields, keys, settings, cmd, threads, parse_bench,
                                        label.replace("kernel", name, 1) + f"-round{rnd}")
        canary(f"{name}-spread{rnd}-end")


def parse_stream(out):
    row = {}
    for name in ("Copy", "Scale", "Add", "Triad"):
        m = re.search(rf"^{name}:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", out, re.M)
        if m:
            row[f"{name.lower()}_best_mbs"] = float(m.group(1))
            row[f"{name.lower()}_avg_s"] = float(m.group(2))
            row[f"{name.lower()}_min_s"] = float(m.group(3))
            row[f"{name.lower()}_max_s"] = float(m.group(4))
    m = re.search(r"Array size = (\d+)", out)
    if m:
        row["array_size"] = int(m.group(1))
    return row


roof_bin = root / "build/roof"


def parse_roof(out):
    for line in reversed(out.strip().splitlines()):
        if line.startswith("{"):
            d = json.loads(line)
            return {k: d[k] for k in ("gbs", "gflops", "seconds", "passes", "iters") if k in d}
    return {}


def run_roof(name="roof", threads_list=None):
    r = sweep["roof"]
    fields = ["test", "threads", "bytes_per_thread", "rep", "attempt", "gbs", "gflops", "seconds", "passes", "iters"] + meta_fields
    keys = ["test", "threads", "bytes_per_thread", "rep"]
    for threads in threads_list or r["threads"]:
        for rep in range(policy["repeats"]):
            for size in r["read_bytes_per_thread"]:
                cmd = [roof_bin, "--test", "read", "--bytes", size, "--threads", threads, "--total", r["read_total_bytes"]]
                measure(raw / f"{name}.csv", fields, keys, dict(test="read", threads=threads, bytes_per_thread=size, rep=rep),
                        cmd, threads, parse_roof, f"{name}-read-{size}-t{threads}-r{rep}")
            cmd = [roof_bin, "--test", "fma", "--threads", threads, "--iters", r["fma_iters"]]
            measure(raw / f"{name}.csv", fields, keys, dict(test="fma", threads=threads, bytes_per_thread=0, rep=rep),
                    cmd, threads, parse_roof, f"{name}-fma-t{threads}-r{rep}")


def run_stream(name="stream", threads_list=None):
    fields = ["threads", "rep", "attempt", "array_size"]
    for k in ("copy", "scale", "add", "triad"):
        fields += [f"{k}_best_mbs", f"{k}_avg_s", f"{k}_min_s", f"{k}_max_s"]
    fields += meta_fields
    for threads in threads_list or sweep["kernel"]["threads"]:
        for rep in range(policy["repeats"]):
            measure(raw / f"{name}.csv", fields, ["threads", "rep"], dict(threads=threads, rep=rep), [stream], threads,
                    parse_stream, f"{name}-t{threads}-r{rep}")


llama_bin = root / "third_party/llama.cpp/build/bin"
model_fields = ["model", "quant", "test", "n_prompt", "n_gen", "n_depth", "threads", "fa", "rep", "attempt", "reps",
                "avg_ts", "stddev_ts", "samples_ts", "avg_ns", "model_size", "n_params", "build_commit"] + meta_fields
model_keys = ["model", "quant", "test", "n_prompt", "n_gen", "n_depth", "threads", "fa", "rep"]


def parse_llama_bench(out):
    for line in reversed(out.strip().splitlines()):
        if line.startswith("{"):
            d = json.loads(line)
            return {"avg_ts": d["avg_ts"], "stddev_ts": d["stddev_ts"], "avg_ns": d["avg_ns"],
                    "samples_ts": " ".join(f"{v:.4f}" for v in d["samples_ts"]), "model_size": d["model_size"],
                    "n_params": d.get("model_n_params", d.get("n_params", "")), "build_commit": d.get("build_commit", "")}
    return {}


def llama_bench(path, name, quant, test, n_prompt, n_gen, n_depth, threads, flags, fa="off"):
    model = root / f"models/{name}-{quant}.gguf"
    reps = policy["repeats"]
    cmd = [llama_bin / "llama-bench", "-m", model, "-p", n_prompt, "-n", n_gen, "-d", n_depth, "-t", threads,
           "-C", sweep["masks"][str(threads)], "--cpu-strict", 1, "-r", reps, "-b", flags["batch"], "-ub", flags["ubatch"],
           "-ngl", flags["ngl"], "-lm", "mmap" if flags["mmap"] else "none", "-fa", fa, "-o", "jsonl"]
    settings = dict(model=name, quant=quant, test=test, n_prompt=n_prompt, n_gen=n_gen, n_depth=n_depth,
                    threads=threads, fa=fa, rep=0, reps=reps)
    label = f"{name}-{quant}-{test}-p{n_prompt}-n{n_gen}-d{n_depth}-t{threads}-fa{fa}"
    measure(path, model_fields, model_keys, settings, cmd, threads, parse_llama_bench, label)


def run_model(extra):
    m = sweep["model"]
    prefill = sorted(m["prefill"] + (m["prefill_extra"] if extra else []))
    decode = sorted(m["decode_context"] + (m["decode_context_extra"] if extra else []))
    canary("model-start")
    for quant in m["quants"]:
        for t in m["threads"]:
            llama_bench(raw / "model.csv", m["name"], quant, "threads-prefill", m["thread_test"]["prefill"], 0, 0, t, m["flags"])
            llama_bench(raw / "model.csv", m["name"], quant, "threads-decode", 0, m["decode_tokens"],
                        m["thread_test"]["decode_context"], t, m["flags"])
    for quant in m["quants"]:
        for n in [n for n in prefill if n < 16384]:
            llama_bench(raw / "model.csv", m["name"], quant, "prefill", n, 0, 0, 4, m["flags"])
        for d in [d for d in decode if d < 16384]:
            llama_bench(raw / "model.csv", m["name"], quant, "decode", 0, m["decode_tokens"], d, 4, m["flags"])
    for quant in m["quants"]:
        for n in [n for n in prefill if n >= 16384]:
            llama_bench(raw / "model.csv", m["name"], quant, "prefill", n, 0, 0, 4, m["flags"])
        for d in [d for d in decode if d >= 16384]:
            llama_bench(raw / "model.csv", m["name"], quant, "decode", 0, m["decode_tokens"], d, 4, m["flags"])
    canary("model-end")


def run_reference():
    r = sweep["reference"]
    flags = sweep["model"]["flags"]
    for t in r["laptop_threads"]:
        for fa in ("on", "off"):
            llama_bench(raw / "reference.csv", "llama-3.2-1b", r["quant"], "reference-pp", r["prompt"], 0, 0, t, flags, fa)
            llama_bench(raw / "reference.csv", "llama-3.2-1b", r["quant"], "reference-tg", 0, r["decode"], 0, t, flags, fa)


def parse_ppl(out):
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", out)
    return {"ppl": float(m.group(1)), "ppl_err": float(m.group(2))} if m else {}


def run_ppl():
    m = sweep["model"]
    p = m["perplexity"]
    text = root / "data/wikitext-2-raw/wiki.test.raw"
    fields = ["model", "quant", "text_sha256", "ctx", "chunks", "threads", "rep", "attempt", "ppl", "ppl_err"] + meta_fields
    digest = hashlib.sha256(text.read_bytes()).hexdigest()
    for quant in m["quants"]:
        for rep in range(2):
            cmd = [llama_bin / "llama-perplexity", "-m", root / f"models/{m['name']}-{quant}.gguf", "-f", text,
                   "-c", p["ctx"], "-b", p["ctx"], "--chunks", p["chunks"], "-t", 4, "-ngl", 0]
            settings = dict(model=m["name"], quant=quant, text_sha256=digest, ctx=p["ctx"], chunks=p["chunks"], threads=4, rep=rep)
            measure(raw / "perplexity.csv", fields, ["model", "quant", "rep"], settings, cmd, 4,
                    parse_ppl, f"ppl-{m['name']}-{quant}-r{rep}")


def main():
    global deadline, canary_file
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["roof", "stream", "kernel", "spread", "kernel2", "spread2", "canary", "model",
                                                  "reference", "ppl", "bonus-roof", "bonus-stream", "mamba3",
                                                  "spread-mamba3", "m3ggml"])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--until", default="")
    args = ap.parse_args()
    if not bench.exists() or not stream.exists():
        sys.exit("build first: scripts/build_kernel.sh and scripts/stream.sh")
    if args.until:
        hour, minute = (int(v) for v in args.until.split(":"))
        now = time.localtime()
        target = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, hour, minute, 0, 0, 0, -1))
        deadline = target if target > time.time() else target + 86400
        print(f"no new run will start if it could end after {time.ctime(deadline)}", flush=True)
    try:
        for stage in args.stages:
            print(f"start {stage}: {health.snapshot()}", flush=True)
            canary_file = "bonus-canary.csv" if stage in ("bonus-roof", "bonus-stream", "mamba3", "spread-mamba3", "m3ggml") else "canary.csv"
            if stage == "roof":
                run_roof()
            elif stage == "stream":
                run_stream()
            elif stage == "kernel":
                run_kernel(set(args.only))
            elif stage == "spread":
                run_spread(args.dry)
            elif stage == "kernel2":
                run_kernel(set(args.only), "kernel2")
            elif stage == "spread2":
                run_spread(args.dry, "kernel2")
            elif stage == "bonus-roof":
                run_roof("bonus-roof", sweep["bonus"]["threads"])
            elif stage == "bonus-stream":
                run_stream("bonus-stream", sweep["bonus"]["threads"])
            elif stage == "mamba3":
                run_kernel(set(args.only), "mamba3", "bonus")
            elif stage == "spread-mamba3":
                run_spread(args.dry, "mamba3", "bonus")
            elif stage == "m3ggml":
                run_kernel(set(args.only), "m3ggml", "bonus_ggml")
            elif stage == "model":
                run_model(args.extra)
            elif stage == "reference":
                run_reference()
            elif stage == "ppl":
                run_ppl()
            else:
                canary("manual")
            print(f"done {stage}", flush=True)
    except stop as s:
        print(f"stopped before {s} because of the deadline; rerun the same command to resume", flush=True)


if __name__ == "__main__":
    main()
