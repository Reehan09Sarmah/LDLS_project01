import csv
import hashlib
import json
import time
from pathlib import Path

import gguf

root = Path(__file__).resolve().parent.parent
sweep = json.loads((root / "config/sweep.json").read_text())
out = root / "results/predictions"

kernel_rules = {
    "fused": ("in-place: read the state once, write it back once", 2, 0),
    "avx2": ("out of place into a reused scratch buffer: read the state, write the scratch", 2, 0),
    "pair": ("same traffic as avx2; fewer loads of B and C from L1", 2, 0),
    "scalar": ("same traffic as avx2", 2, 0),
    "ggml": ("out of place into a separate output per layer: read, write-allocate, write back", 3, 0),
    "ggml_plus_copy": ("as ggml, then a copy pass that reads the output and writes the cache", 2, 2),
}


def state_bytes(s):
    return s["n_head"] * s["head_dim"] * s["d_state"] * 4


def kernel_rows():
    rows = []
    for s in sweep["kernel"]["shapes"]:
        size = state_bytes(s)
        for variant, (why, dram_passes, cache_passes) in kernel_rules.items():
            rows.append({"shape": s["name"], "variant": variant, "n_layer": s["n_layer"], "state_bytes": size,
                         "dram_bytes_per_layer_step": dram_passes * size, "cache_bytes_per_layer_step": cache_passes * size,
                         "dram_passes": dram_passes, "cache_passes": cache_passes, "rule": why})
    return rows


def model_rows():
    rows = []
    m = sweep["model"]
    for quant in m["quants"]:
        path = root / f"models/{m['name']}-{quant}.gguf"
        r = gguf.GGUFReader(str(path))
        weights = sum(int(t.n_bytes) for t in r.tensors)
        field = lambda k: int(r.fields[k].parts[r.fields[k].data[0]][0])
        n_layer = field("mamba2.block_count")
        inner = field("mamba2.ssm.inner_size")
        d_state = field("mamba2.ssm.state_size")
        groups = field("mamba2.ssm.group_count")
        conv = field("mamba2.ssm.conv_kernel")
        ssm = inner * d_state * 4
        conv_state = (conv - 1) * (inner + 2 * groups * d_state) * 4
        low = weights + n_layer * (2 * ssm + 2 * conv_state)
        high = weights + n_layer * (4 * ssm + 2 * conv_state)
        rows.append({"model": m["name"], "quant": quant, "weight_bytes": weights, "n_layer": n_layer,
                     "ssm_state_bytes_per_layer": ssm, "conv_state_bytes_per_layer": conv_state,
                     "bytes_per_token_low": low, "bytes_per_token_high": high,
                     "rule": "every weight read once per token (tied output reads the whole embedding); "
                             "state read and written once (low) or plus the copy-back pass (high)"})
    return rows


def write(name, rows):
    path = out / name
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def main():
    out.mkdir(parents=True, exist_ok=True)
    paths = [write("kernel_bytes.csv", kernel_rows()), write("model_bytes.csv", model_rows())]
    note = (root / "results/predictions/README.md")
    note.write_text("Bytes moved per decode step, fixed before any kernel or model timing existed.\n"
                    "Predicted time = bytes / measured bandwidth at the same thread count: DRAM passes use STREAM "
                    "(and the read-only roof figure as an upper line); cache passes use the roof bandwidth at the "
                    "working-set size of one layer state.\n")
    for p in paths + [note]:
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(root))
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
