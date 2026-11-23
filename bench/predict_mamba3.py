"""Pre-registered work per decode step for the Mamba-3 bonus: FLOPs, FMA-unit slots and bytes for the Mamba-2
fused step, the Mamba-3 SISO step (rank 1) and the Mamba-3 MIMO step (rank 4), at the same state size, and a
roofline time per step from the bandwidths and FMA peak we already measured. Written before any Mamba-3 timing.

The counts follow mamba3_siso_step_ref and mamba3_MIMO_step_ref (state-spaces/mamba e9594ce1, tests/ops/triton/
test_mamba3_siso.py:34 and tests/ops/tilelang/test_mamba3_mimo.py:326) with D, without the Z gate, all in fp32.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sweep = json.loads((root / "config/sweep.json").read_text())
out = root / "results/predictions"
summary = root / "results/summary"

# variant -> MIMO rank (None = the Mamba-2 fused step, our in-place kernel from the base project)
variants = {"fused": None, "m3_siso": 1, "m3_mimo": 4}


def per_head(P, N, R):
    """(flops, fma_slots, transcendentals, bytes) for one head; an FMA is 2 FLOPs and 1 slot."""
    if R is None:  # h = da*h + (dt*x_p)*B_n ; y_p += h*C_n
        return 5 * P * N + P, 3 * P * N + P, 2, 8 * P * N + 4 * (2 * P + 2)
    A = N // 4  # rotated angle pairs: rope_fraction 0.5 of d_state, 2 dims per angle (modules/mamba3.py:100-103)
    # state element: alpha*h (mul) + prev k(x)v over R (FMA) + current k(x)v over R (FMA) + output over R (FMA)
    flops, slots = (1 + 6 * R) * P * N, (1 + 3 * R) * P * N
    flops += 2 * R * N + 12 * R * A + 2 * R * P + 3 * A + 4  # q,k bias; rotate q,k; beta*v_prev, gamma*v; angles; coefs
    slots += 2 * R * N + 8 * R * A + 2 * R * P + 3 * A + 4
    flops += 2 * R * P  # D skip term
    slots += R * P
    if R > 1:  # MIMO up-projection of x, and the rank sum of the output
        flops += 3 * R * P
        slots += 2 * R * P
    trans = 3 * A + 2  # tanh, cos, sin per angle; exp(adt), sigmoid(trap)
    state = 8 * P * N  # read and write the state once (in place)
    small = 8 * R * (N + P) + 8 * A  # k, v and angle states: read the old, write the new
    small += 4 * (2 * R * N + 1 + (2 * R * P if R > 1 else 0))  # per-head weights: q/k bias, D, MIMO_V/MIMO_O
    small += 4 * (2 * P + 3)  # x in, y out, adt, dt, trap
    return flops, slots, trans, state + small


def work(s, R):
    P, N, H = s["head_dim"], s["d_state"], s["n_head"]
    f, sl, tr, b = (H * v for v in per_head(P, N, R))
    shared = 2 * N * s["n_group"] * 4 if R is None else (2 * R * N * s["n_group"] + N // 4) * 4  # B,C or Q,K,angles
    return {"flops": f, "fma_slots": sl, "transcendentals": tr, "bytes": b + shared}


def table(name, keys):
    with open(summary / name) as f:
        return {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}


def bandwidth(read, threads, bytes_per_thread):
    """Mean read bandwidth (GB/s) at the closest working-set size, on a log scale (as bench/analyze.py does)."""
    import math
    rows = [r for (t, _), r in read.items() if int(t) == threads]
    if not rows:
        return None
    r = min(rows, key=lambda r: abs(math.log2(int(r["bytes_per_thread"])) - math.log2(max(bytes_per_thread, 1))))
    return float(r["mean"])


def rows(prefix=""):
    read = table(f"{prefix}roof_read.csv", ["threads", "bytes_per_thread"])
    fma = {int(t): float(r["mean"]) for (t,), r in table(f"{prefix}roof_fma.csv", ["threads"]).items()}
    triad = {int(t): float(r["gbs_mean"]) for (k, t), r in table(f"{prefix}stream.csv", ["kernel", "threads"]).items() if k == "triad"}
    work_rows, time_rows = [], []
    for s in sweep["kernel"]["shapes"]:
        state_bytes = s["n_head"] * s["head_dim"] * s["d_state"] * 4
        for v, R in variants.items():
            w = work(s, R)
            work_rows.append({"shape": s["name"], "variant": v, "rank": R or "", "n_head": s["n_head"],
                              "head_dim": s["head_dim"], "d_state": s["d_state"], "n_layer": s["n_layer"],
                              "state_bytes": state_bytes, "bytes_per_layer_step": w["bytes"],
                              "flops_per_layer_step": w["flops"], "fma_slots_per_layer_step": w["fma_slots"],
                              "transcendentals_per_layer_step": w["transcendentals"],
                              "intensity_flop_per_byte": round(w["flops"] / w["bytes"], 4)})
            for t in sweep["kernel"]["threads"]:
                if t not in fma:
                    continue
                compute_us = w["fma_slots"] / (fma[t] * 1e9 / 2) * 1e6  # an FMA slot does 2 FLOPs at peak
                for residency in ("cache", "dram"):
                    if residency == "dram":  # same rule as the base prediction: STREAM Triad, read-only roof as upper line
                        bw, top = triad.get(t), bandwidth(read, t, 134217728)
                    else:
                        bw = top = bandwidth(read, t, state_bytes / t)
                    if not bw or not top:
                        continue
                    mem_us = w["bytes"] / (bw * 1e9) * 1e6
                    mem_top_us = w["bytes"] / (top * 1e9) * 1e6
                    time_rows.append({"shape": s["name"], "variant": v, "residency": residency, "threads": t,
                                      "memory_us": round(mem_us, 3), "memory_us_read_roof": round(mem_top_us, 3),
                                      "compute_us": round(compute_us, 3), "predicted_us": round(max(mem_us, compute_us), 3),
                                      "bound": "compute" if compute_us > mem_us else "memory"})
    return work_rows, time_rows


def check():
    # per state element: Mamba-2 5 FLOPs, Mamba-3 rank R 1 + 6R (7 for SISO, 25 for MIMO-4); same 8 state bytes
    for R, per_elem in ((None, 5), (1, 7), (4, 25)):
        f, _, _, b = per_head(64, 128, R)
        assert f // (64 * 128) == per_elem, (R, f)
        assert b >= 8 * 64 * 128
    m2, siso, mimo = (work(sweep["kernel"]["shapes"][3], R) for R in (None, 1, 4))
    assert m2["bytes"] < siso["bytes"] < mimo["bytes"] < 1.2 * m2["bytes"]  # MIMO adds compute, not state


def write(name, data):
    path = out / name
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="", help="summary prefix of the machine's roofs, e.g. bonus_ for the Ryzen 4800H")
    a = ap.parse_args()
    check()
    work_rows, time_rows = rows(a.prefix)
    if a.prefix:  # the work counts do not depend on the machine; only the predicted times do
        paths = [write(f"mamba3_time-{a.prefix.strip('_')}.csv", time_rows)]
    else:
        paths = [write("mamba3_work.csv", work_rows), write("mamba3_time.csv", time_rows)]
    for p in paths:
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(root))
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
