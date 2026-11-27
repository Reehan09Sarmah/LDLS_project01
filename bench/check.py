import ctypes
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ref_mamba2 import selective_state_update_ref

root = Path(__file__).resolve().parent.parent
check = json.loads((root / "config/check.json").read_text())
sweep = json.loads((root / "config/sweep.json").read_text())

fp = ctypes.POINTER(ctypes.c_float)
ip = ctypes.POINTER(ctypes.c_int)
kinds = {"scalar": 0, "avx2": 1, "pair": 2, "fused": 3}


def load(name):
    lib = ctypes.CDLL(str(root / "build" / name))
    lib.ssm_step.argtypes = [ctypes.c_int, fp, fp, fp, fp, fp, fp, fp, fp, ip] + [ctypes.c_int] * 6
    lib.ssm_step.restype = None
    lib.ssm_set_ftz.argtypes = [ctypes.c_int]
    lib.ssm_has_avx2.restype = ctypes.c_int
    lib.gscan_new.argtypes = [ctypes.c_int] * 8
    lib.gscan_new.restype = ctypes.c_void_p
    lib.gscan_set.argtypes = [ctypes.c_void_p, ctypes.c_int, fp, fp, fp, fp, fp, fp, ip]
    lib.gscan_run.argtypes = [ctypes.c_void_p]
    lib.gscan_get.argtypes = [ctypes.c_void_p, ctypes.c_int, fp, fp]
    lib.gscan_free.argtypes = [ctypes.c_void_p]
    return lib


def ptr(a):
    if a is None:
        return None
    return a.ctypes.data_as(ip if a.dtype == np.int32 else fp)


def place(a, offset):
    if offset == 0:
        return np.ascontiguousarray(a)
    raw = np.empty(a.size + 1, dtype=a.dtype)
    view = raw[1:].reshape(a.shape)
    view[...] = a
    return view


class tracker:
    def __init__(self, atol, rtol):
        self.atol = atol
        self.rtol = rtol
        self.ratio = {"y": 0.0, "state": 0.0}
        self.abs = {"y": 0.0, "state": 0.0}
        self.rel = {"y": 0.0, "state": 0.0}
        self.same = {"y": True, "state": True}
        self.nan_ok = True
        self.nonfinite_ok = True
        self.first_fail = -1

    def add(self, step, name, ours, ref):
        ours = np.asarray(ours, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        if ours.shape != ref.shape:
            raise ValueError(f"{name}: shape {ours.shape} differs from {ref.shape}")
        finite = np.isfinite(ours) & np.isfinite(ref)
        if self.same[name]:
            self.same[name] = bool(np.array_equal(ours, ref, equal_nan=True))
        if not finite.all():
            nonfinite_ours = ours[~finite]
            nonfinite_ref = ref[~finite]
            if not np.array_equal(np.isnan(nonfinite_ours), np.isnan(nonfinite_ref)):
                self.nan_ok = False
            if not np.array_equal(nonfinite_ours, nonfinite_ref, equal_nan=True):
                self.nonfinite_ok = False
            ours = ours[finite]
            ref = ref[finite]
        diff = np.abs(ours - ref)
        size = np.abs(ref)
        ratio = float(np.max(diff / (self.atol + self.rtol * size))) if diff.size else 0.0
        self.ratio[name] = max(self.ratio[name], ratio)
        self.abs[name] = max(self.abs[name], float(diff.max()) if diff.size else 0.0)
        nz = size > 0
        if np.any(nz):
            self.rel[name] = max(self.rel[name], float(np.max(diff[nz] / size[nz])))
        if (ratio > 1.0 or not self.nonfinite_ok) and self.first_fail < 0:
            self.first_fail = step

    def passed(self):
        return all(v <= 1.0 for v in self.ratio.values()) and self.nonfinite_ok


def make_inputs(rng, case, step):
    n_seq, n_head, head_dim = case["n_seq"], case["n_head"], case["head_dim"]
    n_group, d_state = case["n_group"], case["d_state"]
    x = rng.uniform(-1, 1, (n_seq, n_head, head_dim)).astype(np.float32) * np.float32(case.get("scale", 1.0))
    if case.get("dt") is None:
        dt = rng.uniform(-1, 1, (n_seq, n_head)).astype(np.float32)
    else:
        dt = np.full((n_seq, n_head), case["dt"], dtype=np.float32)
    b = rng.uniform(-1, 1, (n_seq, n_group, d_state)).astype(np.float32)
    c = rng.uniform(-1, 1, (n_seq, n_group, d_state)).astype(np.float32)
    if case.get("nan_step") == step:
        x[0, 0, 0] = np.nan
    return x, dt, b, c


def run_case(case, lib, names, with_ref, steps):
    rng = np.random.default_rng(check["seed"])
    n_seq, n_head, head_dim = case["n_seq"], case["n_head"], case["head_dim"]
    n_group, d_state, threads = case["n_group"], case["d_state"], case["threads"]
    ids = np.array(case.get("ids", list(range(n_seq))), dtype=np.int32)
    offset = case.get("offset", 0)
    shape = (n_seq, n_head, head_dim, d_state)
    if case.get("a") is None:
        a = rng.uniform(-1.0, -0.5, n_head).astype(np.float32)
    else:
        a = np.full(n_head, case["a"], dtype=np.float32)
    if case.get("init") == "zero":
        start = np.zeros(shape, dtype=np.float32)
    else:
        start = rng.uniform(-1, 1, shape).astype(np.float32) * np.float32(case.get("scale", 1.0))

    states = {k: place(start.copy(), offset) for k in names}
    outs = {k: place(np.zeros(shape, dtype=np.float32), offset) for k in names}
    ys = {k: place(np.zeros((n_seq, n_head, head_dim), dtype=np.float32), offset) for k in names}
    gstate = start.copy()
    gy = np.zeros((n_seq, n_head, head_dim), dtype=np.float32)
    gout = np.zeros(shape, dtype=np.float32)
    rstate = torch.from_numpy(start.astype(np.float64))
    ra = torch.from_numpy(a.astype(np.float64))[:, None, None].expand(n_head, head_dim, d_state).contiguous()

    g = lib.gscan_new(d_state, head_dim, n_head, n_group, n_seq, 1, 0, threads)
    vs_ggml = {k: tracker(check["vs_ggml"]["atol"], check["vs_ggml"]["rtol"]) for k in names}
    vs_ref = {k: tracker(check["vs_torch_f64"]["atol"], check["vs_torch_f64"]["rtol"]) for k in names + ["ggml"]}
    digest = {k: hashlib.sha256() for k in names + ["ggml"]}

    for step in range(steps):
        x, dt, b, c = make_inputs(rng, case, step)
        lib.gscan_set(g, 0, ptr(gstate), ptr(x), ptr(dt), ptr(a), ptr(b), ptr(c), ptr(ids))
        lib.gscan_run(g)
        lib.gscan_get(g, 0, ptr(gy), ptr(gout))
        gstate[ids] = gout
        digest["ggml"].update(gy.tobytes())
        digest["ggml"].update(gstate.tobytes())

        px, pdt, pb, pc, pa = place(x, offset), place(dt, offset), place(b, offset), place(c, offset), place(a, offset)
        for k in names:
            kind = kinds[k]
            out = None if kind == 3 else outs[k]
            lib.ssm_step(kind, ptr(states[k]), ptr(out), ptr(px), ptr(pdt), ptr(pa), ptr(pb), ptr(pc), ptr(ys[k]),
                         ptr(ids), d_state, head_dim, n_head, n_group, n_seq, threads)
            if kind != 3:
                states[k][ids] = outs[k]
            vs_ggml[k].add(step, "y", ys[k], gy)
            vs_ggml[k].add(step, "state", states[k], gstate)
            digest[k].update(np.ascontiguousarray(ys[k]).tobytes())
            digest[k].update(np.ascontiguousarray(states[k]).tobytes())

        if with_ref:
            st = rstate[torch.from_numpy(ids.astype(np.int64))].clone()
            xt = torch.from_numpy(x.astype(np.float64))
            dtt = torch.from_numpy(dt.astype(np.float64))[:, :, None].expand(n_seq, n_head, head_dim).contiguous()
            ry = selective_state_update_ref(st, xt, dtt, ra, torch.from_numpy(b.astype(np.float64)),
                                            torch.from_numpy(c.astype(np.float64)), dt_softplus=True)
            rstate[torch.from_numpy(ids.astype(np.int64))] = st
            ref_y = ry.numpy()
            ref_state = rstate.numpy()
            vs_ref["ggml"].add(step, "y", gy, ref_y)
            vs_ref["ggml"].add(step, "state", gstate, ref_state)
            for k in names:
                vs_ref[k].add(step, "y", ys[k], ref_y)
                vs_ref[k].add(step, "state", states[k], ref_state)

    lib.gscan_free(g)
    return vs_ggml, vs_ref, {k: d.hexdigest() for k, d in digest.items()}


def rows_for(case, lib_name, names, vs_ggml, vs_ref, with_ref, steps):
    rows = []
    for k in names:
        rows.append(summary(case, lib_name, k, "ggml", vs_ggml[k], steps))
    if with_ref:
        for k in ["ggml"] + names:
            rows.append(summary(case, lib_name, k, "torch_f64", vs_ref[k], steps))
    return rows


def summary(case, lib_name, kind, ref, t, steps):
    return {
        "case": case["name"], "edge": case.get("edge", ""), "lib": lib_name, "kind": kind, "ref": ref,
        "d_state": case["d_state"], "head_dim": case["head_dim"], "n_head": case["n_head"],
        "n_group": case["n_group"], "n_seq": case["n_seq"], "threads": case["threads"], "steps": steps,
        "atol": t.atol, "rtol": t.rtol,
        "max_ratio_y": f"{t.ratio['y']:.4g}", "max_ratio_state": f"{t.ratio['state']:.4g}",
        "max_abs_y": f"{t.abs['y']:.4g}", "max_abs_state": f"{t.abs['state']:.4g}",
        "max_rel_y": f"{t.rel['y']:.4g}", "max_rel_state": f"{t.rel['state']:.4g}",
        "bitwise_y": int(t.same["y"]), "bitwise_state": int(t.same["state"]), "nan_match": int(t.nan_ok),
        "nonfinite_match": int(t.nonfinite_ok), "first_fail_step": t.first_fail, "passed": int(t.passed()),
    }


def main():
    steps = check["steps"]
    names = list(kinds)
    base = {"d_state": 128, "head_dim": 64, "n_group": 1, "n_seq": 1, "threads": 4}
    shapes = {s["name"]: s for s in sweep["kernel"]["shapes"]}
    cases = []
    for name in ["mamba2-1.3b", "mamba2-130m", "mamba2-2.7b"]:
        s = shapes[name]
        cases.append(dict(base, name=name, edge="main" if name == "mamba2-1.3b" else "E19",
                          d_state=s["d_state"], head_dim=s["head_dim"], n_head=s["n_head"], n_group=s["n_group"]))
    for e in sweep["edge"]["shapes"]:
        cases.append(dict(base, name=f"{e['id']}-ds{e['d_state']}-hd{e['head_dim']}-g{e['n_group']}-q{e['n_seqs']}",
                          edge=e["id"], d_state=e["d_state"], head_dim=e["head_dim"], n_head=e["n_head"],
                          n_group=e["n_group"], n_seq=e["n_seqs"], ids=e.get("ids", list(range(e["n_seqs"])))))
    small = dict(base, n_head=8)
    for v in sweep["edge"]["dt"]:
        cases.append(dict(small, name=f"E05-dt{v}", edge="E05", dt=v))
    for v in sweep["edge"]["a"]:
        cases.append(dict(small, name=f"E06-a{v}", edge="E06", a=v))
    cases.append(dict(small, name="E07-subnormal", edge="E07", scale=1e-39))
    cases.append(dict(small, name="E08-nan", edge="E08", nan_step=10))
    cases.append(dict(small, name="E09-unaligned", edge="E09", offset=sweep["edge"]["unaligned_offset_bytes"] // 4))
    for n_head, threads in sweep["edge"]["threads"]:
        cases.append(dict(base, name=f"E10-h{n_head}-t{threads}", edge="E10", n_head=n_head, threads=threads))
    cases.append(dict(small, name="E15-zero-init", edge="E15", init="zero"))

    lib = load("libssm.so")
    if lib.ssm_has_avx2() != 1:
        sys.exit("libssm.so was built without AVX2")
    lib.ssm_set_ftz(0)
    rows = []
    started = time.time()
    for case in cases:
        vs_ggml, vs_ref, _ = run_case(case, lib, names, True, steps)
        rows += rows_for(case, "libssm.so", names, vs_ggml, vs_ref, True, steps)
        print(f"{case['name']}: " + ", ".join(f"{k}={'ok' if vs_ggml[k].passed() else 'FAIL'}" for k in names), flush=True)

    main_case = cases[0]
    digests = {}
    for threads in sweep["kernel"]["threads"]:
        _, _, d = run_case(dict(main_case, threads=threads), lib, names, False, steps)
        digests[threads] = d
    for k in names + ["ggml"]:
        same = len({digests[t][k] for t in digests}) == 1
        rows.append({"case": "thread-invariance", "edge": "E11", "lib": "libssm.so", "kind": k, "ref": "self",
                     "threads": "/".join(str(t) for t in digests), "steps": steps, "bitwise_y": int(same),
                     "bitwise_state": int(same), "passed": int(same)})
        print(f"E11 thread invariance {k}: {'ok' if same else 'FAIL'}", flush=True)

    _, _, again = run_case(main_case, lib, names, False, steps)
    for k in names + ["ggml"]:
        same = again[k] == digests[main_case["threads"]][k]
        rows.append({"case": "repeat-determinism", "edge": "E12", "lib": "libssm.so", "kind": k, "ref": "self",
                     "threads": main_case["threads"], "steps": steps, "bitwise_y": int(same),
                     "bitwise_state": int(same), "passed": int(same)})
        print(f"E12 determinism {k}: {'ok' if same else 'FAIL'}", flush=True)

    plain = load("libssm-noavx2.so")
    plain.ssm_set_ftz(0)
    vs_ggml, vs_ref, _ = run_case(dict(main_case, name="E17-no-avx2-build", edge="E17"), plain, names, True, steps)
    rows += rows_for(dict(main_case, name="E17-no-avx2-build", edge="E17"), "libssm-noavx2.so", names, vs_ggml, vs_ref, True, steps)
    print("E17 no-AVX2 build: " + ", ".join(f"{k}={'ok' if vs_ggml[k].passed() else 'FAIL'}" for k in names), flush=True)

    out = root / "results/raw/check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for r in rows for key in r}, key=lambda f: list(rows[0]).index(f) if f in rows[0] else 99)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    failed = [r for r in rows if str(r.get("passed")) != "1"]
    for ref in ("ggml", "torch_f64", "self"):
        part = [r for r in rows if r.get("ref") == ref]
        bad = sorted({f"{r['case']}:{r['kind']}" for r in part if str(r.get("passed")) != "1"})
        print(f"vs {ref}: {len(part) - len(bad)} of {len(part)} rows pass; failing: {', '.join(bad) or 'none'}")
    print(f"{len(rows)} rows, {len(failed)} failed, {time.time() - started:.0f} s, written to {out.relative_to(root)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
