"""Correctness of the Mamba-3 decode step (kernel/mamba3.cpp) against mamba3_siso_step_ref and mamba3_MIMO_step_ref
run in float64, over 1,000 decode steps with fresh inputs each step. Every step compares out, ssm_state, angle_state,
k_state and v_state with the tolerance pre-registered in config/check.json (bonus_vs_torch_f64).
Writes results/raw/check_mamba3.csv and exits 1 if any check fails."""
import ctypes
import csv
import hashlib
import math
import sys
import time

import numpy as np
import torch

from check import check, fp, place, ptr, root, sweep, tracker
from ref_mamba3 import mamba3_MIMO_step_ref, mamba3_siso_step_ref

tol = check["bonus_vs_torch_f64"]
names = tol["compare"]  # out, ssm_state, angle_state, k_state, v_state
kinds = {"m3scalar": 0, "m3avx2": 1}
dp = ctypes.POINTER(ctypes.c_double)


class m3_tracker(tracker):
    def __init__(self, atol, rtol):
        super().__init__(atol, rtol)
        self.ratio, self.abs, self.rel = ({n: 0.0 for n in names} for _ in range(3))
        self.same = {n: True for n in names}

    def passed(self):
        return all(v <= 1.0 for v in self.ratio.values()) and self.nan_ok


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


def t64(a, dtype=np.float64):
    return torch.from_numpy(np.ascontiguousarray(a).astype(dtype))


def call_ref(R, st, q, k, x, adt, dt, trap, angles, d, qb, kb, mv, mo, dtype):
    """One step of the official reference with every input and state in dtype; returns out and the 4 states."""
    c = lambda a: t64(a, dtype)
    Q, K = c(q.transpose(1, 0, 2))[None, None], c(k.transpose(1, 0, 2))[None, None]  # (1, 1, R, G, N)
    common = dict(V=c(x)[None, None], ADT=c(adt)[None, :, None], DT=c(dt)[None, :, None], Trap=c(trap)[None, :, None],
                  Angles=c(angles)[None, None], D=c(d))
    if R == 1:  # SISO keeps k and v states without the rank axis
        out, s = mamba3_siso_step_ref(Q=Q[:, :, 0], K=K[:, :, 0], Q_bias=c(qb[:, 0]), K_bias=c(kb[:, 0]),
                                      Input_States=(st[0], st[1], st[2][:, :, 0], st[3][:, :, 0]), **common)
        s = (s[0], s[1], s[2][:, :, None], s[3][:, :, None])
    else:
        out, s = mamba3_MIMO_step_ref(Q=Q, K=K, Q_bias=c(qb), K_bias=c(kb), MIMO_V=c(mv), MIMO_O=c(mo),
                                      Input_States=st, **common)
    return out, s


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
    ref = {n: t64(v)[None] for n, v in start.items()}
    ref32 = {n: t64(v, np.float32)[None] for n, v in start.items()}  # the official reference itself in fp32
    track = {k: m3_tracker(tol["atol"], tol["rtol"]) for k in kind_names + ["torch_f32"]}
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
            assert rc == 0, f"m3_layers rejected {case['name']}"
            for v in (ys[kn], *st.values()):
                digest[kn].update(np.ascontiguousarray(v).tobytes())

        if with_ref:
            order = ("angle_state", "ssm_state", "k_state", "v_state")
            args = (q, k, x, adt, dt, trap, angles, d, qb, kb, mv, mo)
            out, states = call_ref(R, tuple(ref[n] for n in order), *args, np.float64)
            ref = dict(zip(order, states))
            out32, states32 = call_ref(R, tuple(ref32[n] for n in order), *args, np.float32)
            ref32 = dict(zip(order, states32))
            track["torch_f32"].add(step, "out", out32[0, 0].numpy(), out[0, 0].numpy())
            for n in order:
                track["torch_f32"].add(step, n, ref32[n][0].numpy(), ref[n][0].numpy())
            for kn in kind_names:
                track[kn].add(step, "out", ys[kn], out[0, 0].numpy())
                for n in ("ssm_state", "angle_state", "k_state", "v_state"):
                    track[kn].add(step, n, ours[kn][n], ref[n][0].numpy())
    return track, {k: v.hexdigest() for k, v in digest.items()}


def summary(case, lib_name, kind, t, steps):
    row = {"case": case["name"], "edge": case.get("edge", ""), "lib": lib_name, "kind": kind, "ref": "torch_f64",
           "rank": case["rank"], "d_state": case["d_state"], "head_dim": case["head_dim"], "n_head": case["n_head"],
           "n_group": case["n_group"], "threads": case["threads"], "steps": steps, "atol": t.atol, "rtol": t.rtol}
    for n in names:
        row[f"max_ratio_{n}"] = f"{t.ratio[n]:.4g}"
        row[f"max_abs_{n}"] = f"{t.abs[n]:.4g}"
    row.update({"nan_match": int(t.nan_ok), "first_fail_step": t.first_fail, "passed": int(t.passed())})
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


def main():
    steps = check["steps"]
    lib = load("libssm.so")
    if lib.ssm_has_avx2() != 1:
        sys.exit("libssm.so was built without AVX2")
    lib.ssm_set_ftz(0)
    kn = list(kinds)
    rows, started = [], time.time()
    all_cases = cases()
    for case in all_cases:
        track, _ = run_case(case, lib, kn, True, steps)
        rows += [summary(case, "libssm.so", k, track[k], steps) for k in kn + ["torch_f32"]]
        print(f"{case['name']}: " + ", ".join(f"{k}={'ok' if track[k].passed() else 'FAIL'}" for k in kn + ["torch_f32"]),
              flush=True)

    for rank in (1, 4):  # E11: identical bytes at every thread count; E12: identical on a repeat
        main_case = next(c for c in all_cases if c["edge"] == "main" and c["rank"] == rank)
        digests = {t: run_case(dict(main_case, threads=t), lib, kn, False, steps)[1] for t in sweep["kernel"]["threads"]}
        again = run_case(main_case, lib, kn, False, steps)[1]
        for k in kn:
            same = len({digests[t][k] for t in digests}) == 1
            rows.append({"case": f"{main_case['name']}-thread-invariance", "edge": "E11", "lib": "libssm.so", "kind": k,
                         "ref": "self", "rank": rank, "threads": "/".join(map(str, digests)), "steps": steps, "passed": int(same)})
            rep = again[k] == digests[main_case["threads"]][k]
            rows.append({"case": f"{main_case['name']}-repeat", "edge": "E12", "lib": "libssm.so", "kind": k, "ref": "self",
                         "rank": rank, "threads": main_case["threads"], "steps": steps, "passed": int(rep)})
            print(f"rank {rank} {k}: E11 {'ok' if same else 'FAIL'}, E12 {'ok' if rep else 'FAIL'}", flush=True)

        plain = load("libssm-noavx2.so")
        plain.ssm_set_ftz(0)
        case = dict(main_case, name=f"{main_case['name']}-E17-no-avx2-build", edge="E17")
        track, _ = run_case(case, plain, kn, True, steps)
        rows += [summary(case, "libssm-noavx2.so", k, track[k], steps) for k in kn]
        print(f"{case['name']}: " + ", ".join(f"{k}={'ok' if track[k].passed() else 'FAIL'}" for k in kn), flush=True)

    out = root / "results/raw/check_mamba3.csv"
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    failed = [r for r in rows if r["passed"] != 1]
    for kind in kn + ["torch_f32"]:
        bad = sorted(r["case"] for r in rows if r["kind"] == kind and r["passed"] != 1)
        print(f"{kind}: {sum(r['kind'] == kind for r in rows) - len(bad)} of {sum(r['kind'] == kind for r in rows)} rows pass; "
              f"failing: {', '.join(bad) or 'none'}")
    print(f"{len(rows)} rows, {len(failed)} failed, {time.time() - started:.0f} s, written to {out.relative_to(root)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
