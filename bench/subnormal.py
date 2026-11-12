import sys

import run

shape = next(s for s in run.sweep["kernel"]["shapes"] if s["name"] == "mamba2-1.3b")
fields = ["kind", "scale", "ftz", "d_state", "head_dim", "n_head", "n_group", "n_layer", "threads", "rep", "attempt", "steps",
          "warmup", "us_per_step", "us_per_layer", "check", "seconds"] + run.meta_fields
keys = ["kind", "scale", "ftz", "rep"]
preload = ["env", f"LD_LIBRARY_PATH={run.root / 'build'}", "LD_PRELOAD=libftz.so"]


def job(kind, scale, ftz, rep):
    settings = dict(kind=kind, scale=scale, ftz=ftz, d_state=shape["d_state"], head_dim=shape["head_dim"],
                    n_head=shape["n_head"], n_group=shape["n_group"], n_layer=1, threads=4, rep=rep, steps=1000, warmup=100)
    cmd = [run.bench, "--kind", kind, "--d_state", shape["d_state"], "--head_dim", shape["head_dim"], "--n_head", shape["n_head"],
           "--n_group", shape["n_group"], "--n_layer", 1, "--threads", 4, "--steps", 1000, "--warmup", 100,
           "--seed", run.check["seed"] + rep, "--scale", scale]
    if kind == "ggml":
        cmd = preload + cmd if ftz else cmd
    else:
        cmd = cmd + ["--ftz", ftz]
    return settings, cmd, f"subnormal-{kind}-s{scale:g}-ftz{ftz}-r{rep}"


def main():
    jobs = [job(kind, scale, ftz, rep) for rep in range(3) for kind in ("ggml", "avx2", "fused") for scale in (1, 1e-39)
            for ftz in (0, 1)]
    if "--dry" in sys.argv:
        for settings, cmd, label in jobs[:12]:
            print(label, "|", " ".join(str(c) for c in cmd))
        print(len(jobs), "runs")
        return
    if not (run.root / "build/libftz.so").exists():
        sys.exit("build/libftz.so is missing: run scripts/build_kernel.sh first")
    print(f"start subnormal: {run.health.snapshot()}", flush=True)
    for settings, cmd, label in jobs:
        run.measure(run.raw / "subnormal.csv", fields, keys, settings, cmd, 4, run.parse_bench, label)
    print("done subnormal", flush=True)


if __name__ == "__main__":
    main()
