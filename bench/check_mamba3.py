"""Compare the C++ paths with the unmodified official and full-float64 references.

The official functions accept float64 inputs but cast the incoming SSM state to
float32 at every step. The diagnostic oracle retains float64 throughout. Both
see the same initially float32 data, and the frozen rule in config/check.json
applies to the output and four states at every one of 1,000 steps.

Failure of any C++ comparison or self-check returns exit status 1. Reference
precision controls are reported separately. Step indices are zero-based.
"""
import argparse
import ctypes
import csv
import hashlib
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from check import check, fp, place, ptr, root, sweep, tracker
from mamba3_f64 import full_f64_step
from ref_mamba3 import mamba3_MIMO_step_ref, mamba3_siso_step_ref

tol = check["bonus_vs_torch_f64"]
names = tol["compare"]  # out, ssm_state, angle_state, k_state, v_state
kinds = {"m3scalar": 0, "m3avx2": 1}
dp = ctypes.POINTER(ctypes.c_double)
order = ("angle_state", "ssm_state", "k_state", "v_state")
official = "official_mixed_f64_inputs"
full_f64 = "full_f64_diagnostic"


class m3_tracker(tracker):
    def __init__(self, atol, rtol):
        super().__init__(atol, rtol)
        self.ratio, self.abs, self.rel = ({n: 0.0 for n in names} for _ in range(3))
        self.same = {n: True for n in names}

def load(name):
    lib = ctypes.CDLL(str(root / "build" / name))
    pp = ctypes.POINTER(fp)
    lib.m3_layers.argtypes = [ctypes.c_int, ctypes.c_int, pp, ctypes.POINTER(dp), pp, pp] + [fp] * 13 + [ctypes.c_int] * 7
    lib.m3_layers.restype = ctypes.c_int
    lib.ssm_set_ftz.argtypes = [ctypes.c_int]
    lib.ssm_has_avx2.restype = ctypes.c_int
    return lib


def f32(rng, lo, hi, shape, scale=1.0):
    return (rng.uniform(lo, hi, shape) * scale).astype(np.float32)


def official_step(R, st, q, k, x, adt, dt, trap, angles, d, qb, kb, mv, mo):
    Q, K = (t.transpose(0, 1).contiguous()[None, None] for t in (q, k))
    st = tuple(t[None] for t in st)
    common = dict(V=x[None, None], ADT=adt[None, :, None], DT=dt[None, :, None], Trap=trap[None, :, None],
                  Angles=angles[None, None], D=d)
    if R == 1:  # SISO keeps k and v states without the rank axis
        out, s = mamba3_siso_step_ref(Q=Q[:, :, 0], K=K[:, :, 0], Q_bias=qb[:, 0], K_bias=kb[:, 0],
                                      Input_States=(st[0], st[1], st[2][:, :, 0], st[3][:, :, 0]), **common)
        s = (s[0], s[1], s[2][:, :, None], s[3][:, :, None])
    else:
        out, s = mamba3_MIMO_step_ref(Q=Q, K=K, Q_bias=qb, K_bias=kb, MIMO_V=mv, MIMO_O=mo,
                                      Input_States=st, **common)
    return out[0, 0], tuple(t[0] for t in s)


def run_case(case, lib, kind_names, with_ref, steps):
    rng = np.random.default_rng(check["seed"])
    H, P, N, G, R = case["n_head"], case["head_dim"], case["d_state"], case["n_group"], case["rank"]
    A, threads, scale, off = N // 4, case["threads"], case.get("scale", 1.0), case.get("offset", 0)
    # fixed per-layer parameters
    a = np.full(H, case["a"], np.float32) if "a" in case else f32(rng, -1.0, -0.5, H)
    qb, kb = f32(rng, -0.5, 0.5, (H, R, N)), f32(rng, -0.5, 0.5, (H, R, N))
    d = f32(rng, -1, 1, H)
    mv, mo = f32(rng, -1, 1, (H, R, P)), f32(rng, -1, 1, (H, R, P))
    zero = case.get("init") == "zero"
    start = {"ssm_state": np.zeros((H, P, N), np.float32) if zero else f32(rng, -1, 1, (H, P, N), scale),
             "angle_state": np.zeros((H, A)) if zero else f32(rng, 0, 2 * math.pi, (H, A)).astype(np.float64),
             "k_state": np.zeros((H, R, N), np.float32) if zero else f32(rng, -1, 1, (H, R, N)),
             "v_state": np.zeros((H, R, P), np.float32) if zero else f32(rng, -1, 1, (H, R, P), scale)}
    ours = {k: {n: place(v.copy(), off) for n, v in start.items()} for k in kind_names}
    ys = {k: place(np.zeros((H, P), np.float32), off) for k in kind_names}
    ref = tuple(torch.from_numpy(start[n]).double() for n in order)
    high = ref
    ref32 = tuple(t.float() for t in ref)
    pairs = [(k, r) for k in kind_names for r in (official, full_f64)]
    pairs += [("torch_f32", official), (official, full_f64)]
    track = {pair: m3_tracker(tol["atol"], tol["rtol"]) for pair in pairs}
    digest = {k: hashlib.sha256() for k in kind_names}
    pp = ctypes.POINTER(fp)

    for step in range(steps):
        q, k = f32(rng, -1, 1, (G, R, N)), f32(rng, -1, 1, (G, R, N))
        x = f32(rng, -1, 1, (H, P), scale)
        dt = np.full(H, case["dt"], np.float32) if "dt" in case else f32(rng, 0.001, 0.1, H)
        adt = (a * dt).astype(np.float32)
        trap, angles = f32(rng, -3, 3, H), f32(rng, -2, 2, (H, A))
        inputs = [place(v, off) for v in (q, k, qb, kb, x, adt, dt, trap, angles, d, mv, mo)]
        for kn in kind_names:
            st = ours[kn]
            arg = [pp(ptr(st["ssm_state"])), ctypes.pointer(st["angle_state"].ctypes.data_as(dp)),
                   pp(ptr(st["k_state"])), pp(ptr(st["v_state"]))]
            rc = lib.m3_layers(kinds[kn], 1, *arg, ptr(ys[kn]), *[ptr(v) for v in inputs], H, P, N, A, G, R, threads)
            if rc != 0:
                raise RuntimeError(f"m3_layers rejected {case['name']}")
            if not with_ref:
                for v in (ys[kn], *st.values()):
                    digest[kn].update(np.ascontiguousarray(v).tobytes())

        if with_ref:
            args32 = tuple(torch.from_numpy(v) for v in (q, k, x, adt, dt, trap, angles, d, qb, kb, mv, mo))
            args64 = tuple(t.double() for t in args32)
            out, ref = official_step(R, ref, *args64)
            out64, high = full_f64_step(R, high, *args64)
            out32, ref32 = official_step(R, ref32, *args32)
            values = {kn: (ys[kn], *(ours[kn][n] for n in order)) for kn in kind_names}
            for label, output, states in ((official, out, ref), (full_f64, out64, high), ("torch_f32", out32, ref32)):
                values[label] = tuple(t.numpy() for t in (output, *states))
            for (kind, reference), t in track.items():
                for n, left, right in zip(("out", *order), values[kind], values[reference]):
                    t.add(step, n, left, right)
    return track, {k: v.hexdigest() for k, v in digest.items()}


def summary(case, lib_name, kind, reference, t, steps):
    role = "implementation" if kind in kinds else "reference_precision_control"
    row = {"case": case["name"], "edge": case.get("edge", ""), "lib": lib_name if kind in kinds else "pytorch",
           "kind": kind, "ref": reference, "role": role, "seed": check["seed"],
           "rank": case["rank"], "d_state": case["d_state"], "head_dim": case["head_dim"], "n_head": case["n_head"],
           "n_group": case["n_group"], "threads": case["threads"], "steps": steps, "atol": t.atol, "rtol": t.rtol}
    for n in names:
        row[f"max_ratio_{n}"] = t.ratio[n]
        row[f"max_abs_{n}"] = t.abs[n]
    row.update({"nan_match": int(t.nan_ok), "nonfinite_match": int(t.nonfinite_ok),
                "first_fail_step": t.first_fail, "passed": int(t.passed())})
    return row


def cases():
    base = {"d_state": 128, "head_dim": 64, "n_group": 1, "threads": 4}
    shapes = {s["name"]: s for s in sweep["kernel"]["shapes"]}
    small = dict(base, n_head=8)
    out = []
    for rank in (1, 4):
        tag = "siso" if rank == 1 else "mimo"
        for name in ("mamba2-1.3b", "mamba2-130m", "mamba2-2.7b"):
            out.append(dict(base, name=f"{tag}-{name}", edge="main" if name == "mamba2-1.3b" else "E19", rank=rank,
                            n_head=shapes[name]["n_head"]))
        out += [dict(small, name=f"{tag}-E01-ds100", edge="E01", rank=rank, d_state=100),
                dict(small, name=f"{tag}-E02-hd63", edge="E02", rank=rank, head_dim=63),
                dict(small, name=f"{tag}-E03-g2", edge="E03", rank=rank, n_group=2),
                dict(small, name=f"{tag}-E05-dt1", edge="E05", rank=rank, dt=1.0),
                dict(small, name=f"{tag}-E05-dt3", edge="E05", rank=rank, dt=3.0),
                dict(small, name=f"{tag}-E06-a-50", edge="E06", rank=rank, a=-50.0),
                dict(small, name=f"{tag}-E06-a-1e-6", edge="E06", rank=rank, a=-1e-6),
                dict(small, name=f"{tag}-E07-subnormal", edge="E07", rank=rank, scale=1e-39),
                dict(small, name=f"{tag}-E09-unaligned", edge="E09", rank=rank, offset=1),
                dict(base, name=f"{tag}-E10-h64-t3", edge="E10", rank=rank, n_head=64, threads=3),
                dict(base, name=f"{tag}-E10-h2-t4", edge="E10", rank=rank, n_head=2, threads=4),
                dict(small, name=f"{tag}-E15-zero-init", edge="E15", rank=rank, init="zero")]
    return out


def numerical_rows(case, lib, lib_name, kn, steps, controls=True):
    print(f"Checking {case['name']} ({steps} steps)", flush=True)
    track, _ = run_case(case, lib, kn, True, steps)
    rows = [summary(case, lib_name, k, r, t, steps) for (k, r), t in track.items() if controls or k in kinds]
    for row in rows:
        status = "PASS" if row["passed"] else f"FAIL from step {row['first_fail_step']}"
        print(f"  {row['role']} {row['kind']} vs {row['ref']}: {status}", flush=True)
    return rows


def additional_build_and_self_checks(all_cases, lib, kn, steps):
    rows = []
    plain = load("libssm-noavx2.so")
    if plain.ssm_has_avx2() != 0:
        raise RuntimeError("Expected a fallback build without AVX2")
    plain.ssm_set_ftz(0)
    for rank in (1, 4):  # E11: identical bytes at every thread count; E12: identical on a repeat
        main_case = next(c for c in all_cases if c["edge"] == "main" and c["rank"] == rank)
        digests = {t: run_case(dict(main_case, threads=t), lib, kn, False, steps)[1] for t in sweep["kernel"]["threads"]}
        again = run_case(main_case, lib, kn, False, steps)[1]
        for k in kn:
            same = len({digests[t][k] for t in digests}) == 1
            rows.append({"case": f"{main_case['name']}-thread-invariance", "edge": "E11", "lib": "libssm.so", "kind": k,
                         "ref": "self", "role": "self_check", "rank": rank, "threads": "/".join(map(str, digests)), "steps": steps, "passed": int(same)})
            rep = again[k] == digests[main_case["threads"]][k]
            rows.append({"case": f"{main_case['name']}-repeat", "edge": "E12", "lib": "libssm.so", "kind": k, "ref": "self",
                         "role": "self_check", "rank": rank, "threads": main_case["threads"], "steps": steps, "passed": int(rep)})
            print(f"rank {rank} {k}: E11 {'ok' if same else 'FAIL'}, E12 {'ok' if rep else 'FAIL'}", flush=True)

        case = dict(main_case, name=f"{main_case['name']}-E17-no-avx2-build", edge="E17")
        rows += numerical_rows(case, plain, "libssm-noavx2.so", kn, steps, controls=False)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("targeted", "full"), default="full",
                        help="targeted runs the normal 1.3B shape and near-zero decay case for each rank")
    parser.add_argument("--output", type=Path, help="new CSV path; default is a dated file in results/raw")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.output or root / f"results/raw/check_mamba3_{args.suite}_{stamp}.csv"
    if out.exists() or out.is_symlink() or out.resolve() == root / "results/raw/check_mamba3.csv":
        parser.error(f"choose a new CSV path: {out}")
    if not out.parent.is_dir():
        parser.error(f"output directory does not exist: {out.parent}")
    torch.set_num_threads(1)
    steps = check["steps"]
    lib = load("libssm.so")
    if lib.ssm_has_avx2() != 1:
        sys.exit("libssm.so was built without AVX2")
    lib.ssm_set_ftz(0)
    kn = list(kinds)
    rows, started = [], time.time()
    selected = cases()
    if args.suite == "targeted":
        selected = [c for c in selected if c["edge"] == "main" or c.get("a") == -1e-6]
    for case in selected:
        rows += numerical_rows(case, lib, "libssm.so", kn, steps)
    if args.suite == "full":
        rows += additional_build_and_self_checks(selected, lib, kn, steps)
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for role in ("implementation", "self_check", "reference_precision_control"):
        group = [r for r in rows if r["role"] == role]
        if group:
            print(f"{role}: {sum(r['passed'] for r in group)}/{len(group)} passed")
    print(f"{len(rows)} rows in {time.time() - started:.0f} s, written to {out}")
    return int(any(r["role"] != "reference_precision_control" and not r["passed"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
