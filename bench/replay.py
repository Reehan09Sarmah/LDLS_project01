import csv
import json
import sys
from pathlib import Path

import numpy as np

from check import check, kinds, load, ptr, tracker

root = Path(__file__).resolve().parent.parent


def read_layer(path, steps):
    raw = np.fromfile(path, dtype=np.uint8)
    dims = raw[:16].view(np.int32)
    d_state, head_dim, n_head, n_group = (int(v) for v in dims)
    data = raw[16:].view(np.float32)
    size = d_state * head_dim * n_head
    at = 0

    def take(n):
        nonlocal at
        out = data[at:at + n].copy()
        at += n
        return out

    start = take(size).reshape(1, n_head, head_dim, d_state)
    a = take(n_head)
    rows = []
    for _ in range(steps):
        x = take(head_dim * n_head).reshape(1, n_head, head_dim)
        dt = take(n_head).reshape(1, n_head)
        b = take(d_state * n_group).reshape(1, n_group, d_state)
        c = take(d_state * n_group).reshape(1, n_group, d_state)
        y = take(head_dim * n_head).reshape(1, n_head, head_dim)
        rows.append((x, dt, b, c, y))
    final = take(size).reshape(1, n_head, head_dim, d_state)
    if at != data.size:
        sys.exit(f"{path}: {data.size - at} unread floats; the file layout does not match")
    return (d_state, head_dim, n_head, n_group), start, a, rows, final


def main():
    folder = root / (sys.argv[1] if len(sys.argv) > 1 else "results/raw/capture")
    meta = json.loads((folder / "meta.json").read_text())
    steps = meta["decode_steps"]
    threads = meta["threads"]
    lib = load("libssm.so")
    lib.ssm_set_ftz(0)
    ids = np.zeros(1, dtype=np.int32)
    names = list(kinds)
    out = []
    for layer in meta["layers"]:
        (d_state, head_dim, n_head, n_group), start, a, rows, final = read_layer(folder / f"layer{layer}.bin", steps)
        g = lib.gscan_new(d_state, head_dim, n_head, n_group, 1, 1, 0, threads)
        gstate = start.copy()
        gy = np.zeros((1, n_head, head_dim), dtype=np.float32)
        gout = np.zeros_like(start)
        states = {k: start.copy() for k in names}
        outs = {k: np.zeros_like(start) for k in names}
        ys = {k: np.zeros((1, n_head, head_dim), dtype=np.float32) for k in names}
        vs_model = {k: tracker(check["vs_ggml"]["atol"], check["vs_ggml"]["rtol"]) for k in names + ["ggml"]}
        for step, (x, dt, b, c, y_model) in enumerate(rows):
            lib.gscan_set(g, 0, ptr(gstate), ptr(x), ptr(dt), ptr(a), ptr(b), ptr(c), ptr(ids))
            lib.gscan_run(g)
            lib.gscan_get(g, 0, ptr(gy), ptr(gout))
            gstate = gout.copy()
            vs_model["ggml"].add(step, "y", gy, y_model)
            for k in names:
                kind = kinds[k]
                lib.ssm_step(kind, ptr(states[k]), ptr(None if kind == 3 else outs[k]), ptr(x), ptr(dt), ptr(a), ptr(b),
                             ptr(c), ptr(ys[k]), ptr(ids), d_state, head_dim, n_head, n_group, 1, threads)
                if kind != 3:
                    states[k] = outs[k].copy()
                vs_model[k].add(step, "y", ys[k], y_model)
        vs_model["ggml"].add(steps, "state", gstate, final)
        for k in names:
            vs_model[k].add(steps, "state", states[k], final)
        lib.gscan_free(g)
        for k, t in vs_model.items():
            row = {"layer": layer, "kind": k, "ref": "llama.cpp in-model SSM_SCAN", "steps": steps, "threads": threads,
                   "atol": t.atol, "rtol": t.rtol, "max_ratio_y": f"{t.ratio['y']:.4g}",
                   "max_ratio_final_state": f"{t.ratio['state']:.4g}", "bitwise_y": int(t.same["y"]),
                   "bitwise_final_state": int(t.same["state"]), "passed": int(t.passed())}
            out.append(row)
            print(f"layer {layer} {k}: y bitwise {row['bitwise_y']}, final state bitwise {row['bitwise_final_state']}, "
                  f"passed {row['passed']}", flush=True)
    path = root / "results/raw/replay.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows written to {path.relative_to(root)}")
    sys.exit(0 if all(r["passed"] for r in out) else 1)


if __name__ == "__main__":
    main()
