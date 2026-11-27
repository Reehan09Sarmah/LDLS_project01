"""Bonus stretch goal: the Mamba-3 step as a ggml custom operator (kernel/m3ggml.cpp) against our direct AVX2 kernel.
Both run the same per-head code, so over 1,000 steps with fresh inputs every step, the output and all four states must be
bit-identical at every step. The direct kernel has a separate reference comparison with documented near-zero-decay failures (bench/check_mamba3.py).
Writes a new verification CSV and exits 1 on any difference."""
import argparse
import ctypes
import csv
import math
import sys
from pathlib import Path
from datetime import datetime

import numpy as np

from check import check, fp, ptr, root, sweep
from check_mamba3 import dp, f32, load

M3_AVX2 = 1


def bind(lib):
    lib.m3g_new.argtypes = [ctypes.c_int] * 9 + [fp] * 5
    lib.m3g_new.restype = ctypes.c_void_p
    lib.m3g_set_inputs.argtypes = [ctypes.c_void_p] + [fp] * 7
    lib.m3g_set_state.argtypes = [ctypes.c_void_p, ctypes.c_int, fp, dp, fp, fp]
    lib.m3g_run.argtypes = [ctypes.c_void_p]
    lib.m3g_get.argtypes = [ctypes.c_void_p, ctypes.c_int, fp, fp, dp, fp, fp]
    lib.m3g_free.argtypes = [ctypes.c_void_p]
    return lib


def run(lib, case, steps):
    rng = np.random.default_rng(check["seed"])
    H, P, N, G, R, T = case["n_head"], case["head_dim"], case["d_state"], case["n_group"], case["rank"], case["threads"]
    A = N // 4
    qb, kb, d = f32(rng, -0.5, 0.5, (H, R, N)), f32(rng, -0.5, 0.5, (H, R, N)), f32(rng, -1, 1, H)
    mv, mo, a = f32(rng, -1, 1, (H, R, P)), f32(rng, -1, 1, (H, R, P)), f32(rng, -1.0, -0.5, H)
    direct = {"ssm": f32(rng, -1, 1, (H, P, N)), "ang": f32(rng, 0, 2 * math.pi, (H, A)).astype(np.float64),
              "kst": f32(rng, -1, 1, (H, R, N)), "vst": f32(rng, -1, 1, (H, R, P))}
    g = lib.m3g_new(M3_AVX2, H, P, N, A, G, R, 1, T, ptr(qb), ptr(kb), ptr(d), ptr(mv), ptr(mo))
    assert g, f"m3g_new rejected {case}"
    lib.m3g_set_state(g, 0, ptr(direct["ssm"]), direct["ang"].ctypes.data_as(dp), ptr(direct["kst"]), ptr(direct["vst"]))
    got = {n: np.empty_like(v) for n, v in direct.items()}
    y, gy = np.empty((H, P), np.float32), np.empty((H, P), np.float32)
    pp = ctypes.POINTER(fp)
    first_diff = -1
    for step in range(steps):
        q, k, x = f32(rng, -1, 1, (G, R, N)), f32(rng, -1, 1, (G, R, N)), f32(rng, -1, 1, (H, P))
        dt = f32(rng, 0.001, 0.1, H)
        adt, trap, angles = (a * dt).astype(np.float32), f32(rng, -3, 3, H), f32(rng, -2, 2, (H, A))
        rc = lib.m3_layers(M3_AVX2, 1, pp(ptr(direct["ssm"])), ctypes.pointer(direct["ang"].ctypes.data_as(dp)),
                           pp(ptr(direct["kst"])), pp(ptr(direct["vst"])), ptr(y), ptr(q), ptr(k), ptr(qb), ptr(kb),
                           ptr(x), ptr(adt), ptr(dt), ptr(trap), ptr(angles), ptr(d), ptr(mv), ptr(mo), H, P, N, A, G, R, T)
        assert rc == 0
        lib.m3g_set_inputs(g, ptr(q), ptr(k), ptr(x), ptr(adt), ptr(dt), ptr(trap), ptr(angles))
        lib.m3g_run(g)
        lib.m3g_get(g, 0, ptr(gy), ptr(got["ssm"]), got["ang"].ctypes.data_as(dp), ptr(got["kst"]), ptr(got["vst"]))
        same = np.array_equal(y, gy) and all(np.array_equal(direct[n], got[n]) for n in direct)
        if not same and first_diff < 0:
            first_diff = step
    lib.m3g_free(g)
    return first_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    out = args.output or root / "results/verification" / ("check_m3ggml-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".csv")
    if out.exists():
        ap.error("output already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    lib = bind(load("libssm.so"))
    lib.ssm_set_ftz(0)
    steps = check["steps"]
    shape = next(s for s in sweep["kernel"]["shapes"] if s["name"] == "mamba2-1.3b")
    base = {"n_head": shape["n_head"], "head_dim": shape["head_dim"], "d_state": shape["d_state"], "n_group": 1}
    cases = [dict(base, rank=r, threads=t) for r in (1, 4) for t in (1, 3, 4, 8)]
    cases += [dict(base, rank=r, threads=4, n_head=8, n_group=2) for r in (1, 4)]
    rows = []
    for c in cases:
        first = run(lib, c, steps)
        rows.append(dict(c, steps=steps, first_diff_step=first, passed=int(first < 0)))
        print(f"rank {c['rank']} threads {c['threads']} heads {c['n_head']} groups {c['n_group']}: "
              f"{'bit-identical' if first < 0 else f'differs from step {first}'}", flush=True)
    with open(out, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["passed"]]
    print(f"{len(rows) - len(bad)} of {len(rows)} cases bit-identical over {steps} steps; written to {out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
