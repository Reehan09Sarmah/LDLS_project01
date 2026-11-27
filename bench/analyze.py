import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent
raw = root / "results/raw"
summary = root / "results/summary"
figures = root / "figures"
check = json.loads((root / "config/check.json").read_text())
policy = check["policy"]
rerun_flags = {"charger", "epp", "swap", "hot", "exit", "parse"}
cell_keys = ["shape", "residency", "variant", "threads"]
shape_keys = ["n_layer", "n_head", "head_dim", "d_state"]
shapes = ["mamba2-130m", "mamba2-370m", "mamba2-780m", "mamba2-1.3b", "mamba2-2.7b"]
variants = ["ggml", "ggml_plus_copy", "scalar", "avx2", "pair", "fused"]
names = {"ggml": "ggml scan", "ggml_plus_copy": "ggml scan + copy", "scalar": "plain C++ (gcc auto-vectorised)",
         "avx2": "avx2", "pair": "pair", "fused": "fused"}
partial = {"scalar", "avx2", "pair"}
pairs = [("fused_vs_ggml_plus_copy", "ggml_plus_copy", "fused", None),
         ("avx2_vs_ggml", "ggml", "avx2", "cache"),
         ("avx2_vs_scalar", "scalar", "avx2", None),
         ("pair_vs_avx2", "avx2", "pair", None),
         ("fused_vs_pair", "pair", "fused", "cache")]
ops = [
    (r"rows_avx2|rows_pair|rows_scalar|ssm_layers|ssm_step|ssm_scan", "SSM_SCAN"),
    (r"ssm_conv", "SSM_CONV"),
    (r"vec_dot|gemv|gemm|quantize_row|quantize_mat|mul_mat|vec_mad|repack::", "MUL_MAT"),
    (r"forward_dup|forward_cpy|set_rows|ggml_cpy|memcpy|memmove", "CPY"),
    (r"rms_norm|group_norm|_norm", "NORM"),
    (r"get_rows", "GET_ROWS"),
    (r"silu|swiglu|glu|unary|gelu", "ACTIVATION"),
    (r"forward_(add|mul|sub|div|scale|acc)|vec_add|vec_mul|vec_scale", "ELEMENTWISE"),
    (r"soft_max|softmax", "SOFT_MAX"),
    (r"concat", "CONCAT"),
    (r"repack_", "LOAD_REPACK"),
    (r"barrier|graph_compute_thread|gomp|GOMP|omp_|sched_yield|^0x0", "THREAD_SYNC"),
]
moved = {"copy": (16, 16), "scale": (16, 24), "add": (24, 32), "triad": (24, 32)}

palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
ink = "#0b0b0b"
ink2 = "#52514e"
grid = "#e4e3df"
surface = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": surface, "axes.facecolor": surface, "savefig.facecolor": surface,
    "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
    "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
})


def load(name):
    path = raw / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "flags" in df:
        flags = df["flags"].fillna("").astype(str)
        df["healthy"] = ~flags.apply(lambda f: bool(rerun_flags & set(f.split("|")))) & (df["exit"] == 0)
    return df


def spread(df, keys, col):
    g = df.groupby(keys)[col]
    out = g.agg(["mean", "std", "count", "min", "max"]).reset_index()
    out["cv"] = out["std"] / out["mean"]
    return out.rename(columns={"count": "n"})


def save(df, name):
    summary.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary / name, index=False)
    return df


def figure(fig, name):
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(figures / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def classify(symbol, space):
    if space == "k":
        return "OS_KERNEL"
    for pattern, op in ops:
        if re.search(pattern, symbol):
            return op
    return "OTHER"


def operator(symbol, op):
    if op in ("THREAD_SYNC", "OS_KERNEL", "OTHER", "LOAD_REPACK"):
        return None
    m = re.search(r"forward_(add|mul|sub|div|scale|acc)|vec_(add|mul|scale)|(swiglu|silu|gelu)|(rms_norm|group_norm)", symbol)
    if op in ("ELEMENTWISE", "ACTIVATION", "NORM") and m:
        return next(g for g in m.groups() if g).upper()
    return op


def stream_table(name="stream", prefix=""):
    df = load(f"{name}.csv")
    if df is None:
        return None
    df = df[df["healthy"]]
    df = df[df["attempt"] == df.groupby(["threads", "rep"])["attempt"].transform("max")]
    rows = []
    for name in ("copy", "scale", "add", "triad"):
        s = spread(df, ["threads"], f"{name}_best_mbs")
        s["kernel"] = name
        rows.append(s)
    out = pd.concat(rows)
    for c in ("mean", "std", "min", "max"):
        out[c] = out[c] / 1000.0
    out = out.rename(columns={"mean": "gbs_mean", "std": "gbs_std", "min": "gbs_min", "max": "gbs_max"})
    out["counted_bytes"] = out["kernel"].map(lambda k: moved[k][0])
    out["moved_bytes"] = out["kernel"].map(lambda k: moved[k][1])
    out["moved_gbs_mean"] = out["gbs_mean"] * out["moved_bytes"] / out["counted_bytes"]
    return save(out[["kernel", "threads", "gbs_mean", "gbs_std", "gbs_min", "gbs_max", "n", "cv", "counted_bytes", "moved_bytes",
                     "moved_gbs_mean"]], f"{prefix}stream.csv")


def roof_table(name="roof", prefix=""):
    df = load(f"{name}.csv")
    if df is None:
        return None, None
    df = df[df["healthy"]]
    read = spread(df[df["test"] == "read"], ["threads", "bytes_per_thread"], "gbs")
    fma = spread(df[df["test"] == "fma"], ["threads"], "gflops")
    save(read, f"{prefix}roof_read.csv")
    save(fma, f"{prefix}roof_fma.csv")
    return read, fma


def bandwidth(read, threads, bytes_per_thread):
    sub = read[read["threads"] == threads]
    if sub.empty:
        return np.nan
    i = (np.log2(sub["bytes_per_thread"]) - np.log2(max(bytes_per_thread, 1))).abs().idxmin()
    return sub.loc[i, "mean"]


def last_attempts(df, keys):
    df = df[df["us_per_step"].notna()]
    return df.sort_values("attempt").groupby(keys).tail(1)


def kernel_runs(name):
    base = load(f"{name}.csv")
    if base is None:
        return None
    base = last_attempts(base, cell_keys + ["rep"]).assign(round=0)
    rer = load(f"{name}-rerun.csv")
    if rer is not None:
        base = pd.concat([base, last_attempts(rer, cell_keys + ["round", "rep"])], ignore_index=True)
    return base


def reported(runs):
    return runs[runs["round"] == runs.groupby(cell_keys)["round"].transform("max")]


def cell_table(rows):
    g = rows.groupby(cell_keys + shape_keys)
    t = g["us_per_layer"].agg(["mean", "std", "count", "min", "max"]).reset_index().rename(columns={"count": "n"})
    t["cv"] = t["std"] / t["mean"]
    t["round"] = g["round"].max().values
    t["flag_cv"] = t["cv"] > policy["cv_max"]
    t["healthy"] = g["healthy"].all().values
    return t


def kernel_table(stream, read, t, name):
    pred = pd.read_csv(root / "results/predictions/kernel_bytes.csv")
    t = t.merge(pred[["shape", "variant", "state_bytes", "dram_bytes_per_layer_step", "cache_bytes_per_layer_step"]],
                on=["shape", "variant"], how="left")
    t["bytes_per_layer_step"] = t["dram_bytes_per_layer_step"] + t["cache_bytes_per_layer_step"]
    t["implied_gbs"] = t["bytes_per_layer_step"] / (t["mean"] * 1e-6) / 1e9
    flops = 5.0 * t["state_bytes"] / 4.0
    t["gflops"] = flops / (t["mean"] * 1e-6) / 1e9
    t["intensity_flop_per_byte"] = flops / t["bytes_per_layer_step"]
    pred_us = []
    roof_us = []
    for _, r in t.iterrows():
        if r["residency"] == "dram" and stream is not None:
            triad = stream[(stream["kernel"] == "triad") & (stream["threads"] == r["threads"])]["gbs_mean"]
            bw = triad.iloc[0] if len(triad) else np.nan
            top = bandwidth(read, r["threads"], 134217728) if read is not None else np.nan
            cache_bw = bandwidth(read, r["threads"], r["state_bytes"] / r["threads"]) if read is not None else np.nan
            cache_us = r["cache_bytes_per_layer_step"] / (cache_bw * 1e9) * 1e6
            pred_us.append(r["dram_bytes_per_layer_step"] / (bw * 1e9) * 1e6 + cache_us)
            roof_us.append(r["dram_bytes_per_layer_step"] / (top * 1e9) * 1e6 + cache_us)
        elif read is not None:
            bw = bandwidth(read, r["threads"], r["state_bytes"] / r["threads"])
            pred_us.append(r["bytes_per_layer_step"] / (bw * 1e9) * 1e6)
            roof_us.append(pred_us[-1])
        else:
            pred_us.append(np.nan)
            roof_us.append(np.nan)
    t["predicted_us"] = pred_us
    t["predicted_us_read_roof"] = roof_us
    t["measured_over_predicted"] = t["mean"] / t["predicted_us"]
    t["measured_over_read_roof"] = t["mean"] / t["predicted_us_read_roof"]
    return save(t, name)


def kernel_versions(stream, read):
    out = {}
    runs = kernel_runs("kernel2")
    if runs is not None:
        out["reported"] = kernel_table(stream, read, cell_table(reported(runs)), "kernel.csv")
        out["sweep 2 alone"] = kernel_table(stream, read, cell_table(runs[runs["round"] == 0]), "kernel_sweep2_alone.csv")
        fastest = cell_table(runs)
        fastest["mean"] = fastest["min"]
        fastest["std"] = np.nan
        fastest["cv"] = np.nan
        fastest["flag_cv"] = False
        out["fastest run"] = kernel_table(stream, read, fastest, "kernel_fastest.csv")
    first = kernel_runs("kernel")
    if first is not None:
        out["sweep 1"] = kernel_table(stream, read, cell_table(reported(first)), "kernel_sweep1.csv")
    return out


def speedup_table(versions):
    if not versions:
        return None, None
    rows = []
    for version, t in versions.items():
        p = t.pivot_table(index=["shape", "residency", "threads"], columns="variant", values="mean")
        for name, slow, fast, only in pairs:
            s = (p[slow] / p[fast]).rename("speedup").reset_index()
            if only:
                s = s[s["residency"] == only]
            s["version"] = version
            s["comparison"] = name
            rows.append(s)
    full = save(pd.concat(rows, ignore_index=True), "kernel_speedup.csv")
    brief = full.groupby(["comparison", "residency", "version"])["speedup"].agg(["count", "min", "median", "max"]).reset_index()
    t = versions.get("reported")
    if t is not None:
        lo = t.pivot_table(index=["shape", "residency", "threads"], columns="variant", values="min")
        hi = t.pivot_table(index=["shape", "residency", "threads"], columns="variant", values="max")
        gap = (lo["ggml_plus_copy"] / hi["fused"]).rename("fastest_copy_over_slowest_fused").reset_index()
        gap["every_fused_repeat_faster"] = gap["fastest_copy_over_slowest_fused"] > 1.0
        save(gap, "fused_separation.csv")
    return full, save(brief, "kernel_speedup_summary.csv")


def model_table():
    df = load("model.csv")
    if df is None:
        return None
    df = df[df["healthy"]].copy()
    df["n"] = df["samples_ts"].astype(str).str.split().str.len()
    df["cv"] = df["stddev_ts"] / df["avg_ts"]
    cols = ["model", "quant", "test", "n_prompt", "n_gen", "n_depth", "threads", "fa", "avg_ts", "stddev_ts", "n", "cv",
            "samples_ts", "rss_gib", "temp_start_c", "temp_max_c", "freq_mean_ghz", "throttle", "swap_in", "swap_out", "flags"]
    return save(df[cols], "model.csv")


def weights_table():
    path = root / "results/env/model_tensors.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path)
    rows = []
    for quant, g in t.groupby("quant"):
        emb = g[g["name"] == "token_embd.weight"].iloc[0]
        vocab = int(str(emb["shape"]).split("x")[1])
        mats = g[(g["type"] != "F32") & (g["name"] != "token_embd.weight")]
        rows.append({"quant": quant, "file_bytes": int(g["n_bytes"].sum()), "token_embd_bytes": int(emb["n_bytes"]),
                     "token_row_bytes": emb["n_bytes"] / vocab,
                     "weight_bytes_per_token": g["n_bytes"].sum() - emb["n_bytes"] + emb["n_bytes"] / vocab,
                     "matrices": len(mats), "matrix_params": int(mats["n_elements"].sum())})
    return save(pd.DataFrame(rows), "weights.csv")


def model_prediction(model, stream, read, weights):
    if model is None or stream is None or read is None:
        return None
    pred = pd.read_csv(root / "results/predictions/model_bytes.csv")
    dec = model[model["test"].isin(["decode", "threads-decode"])]
    rows = []
    for _, r in dec.iterrows():
        p = pred[pred["quant"] == r["quant"]].iloc[0]
        triad = stream[(stream["kernel"] == "triad") & (stream["threads"] == r["threads"])]["gbs_mean"].iloc[0]
        top = bandwidth(read, r["threads"], 134217728)
        w = weights[weights["quant"] == r["quant"]]["weight_bytes_per_token"].iloc[0] if weights is not None else np.nan
        low = w + p["bytes_per_token_low"] - p["weight_bytes"]
        high = w + p["bytes_per_token_high"] - p["weight_bytes"]
        rows.append({"quant": r["quant"], "test": r["test"], "threads": r["threads"], "n_depth": r["n_depth"],
                     "measured_ts": r["avg_ts"], "measured_sd": r["stddev_ts"], "n": r["n"],
                     "predicted_ts_low_traffic": triad * 1e9 / p["bytes_per_token_low"],
                     "predicted_ts_high_traffic": triad * 1e9 / p["bytes_per_token_high"],
                     "read_roof_ts_low_traffic": top * 1e9 / p["bytes_per_token_low"],
                     "read_roof_ts_high_traffic": top * 1e9 / p["bytes_per_token_high"],
                     "corrected_bytes_low": low, "corrected_bytes_high": high,
                     "corrected_ts_low_traffic": triad * 1e9 / low, "corrected_ts_high_traffic": triad * 1e9 / high,
                     "corrected_read_roof_ts_low_traffic": top * 1e9 / low,
                     "corrected_read_roof_ts_high_traffic": top * 1e9 / high,
                     "stream_triad_gbs": triad, "triad_with_write_allocate_gbs": triad * 4.0 / 3.0, "read_roof_gbs": top})
    out = pd.DataFrame(rows)
    out["percent_of_stream_prediction"] = 100.0 * out["measured_ts"] / out["predicted_ts_low_traffic"]
    out["percent_of_read_roof_prediction"] = 100.0 * out["measured_ts"] / out["read_roof_ts_low_traffic"]
    out["percent_of_corrected_stream_prediction"] = 100.0 * out["measured_ts"] / out["corrected_ts_low_traffic"]
    out["percent_of_corrected_read_roof_prediction"] = 100.0 * out["measured_ts"] / out["corrected_read_roof_ts_low_traffic"]
    out["in_preregistered_read_roof_range"] = ((out["measured_ts"] >= out["read_roof_ts_high_traffic"])
                                               & (out["measured_ts"] <= out["read_roof_ts_low_traffic"]))
    out["in_corrected_read_roof_range"] = ((out["measured_ts"] >= out["corrected_read_roof_ts_high_traffic"])
                                           & (out["measured_ts"] <= out["corrected_read_roof_ts_low_traffic"]))
    out["in_corrected_band"] = ((out["measured_ts"] >= out["corrected_ts_high_traffic"])
                                & (out["measured_ts"] <= out["corrected_read_roof_ts_low_traffic"]))
    return save(out, "model_prediction.csv")


def llama_perf_table():
    rows = []
    for path in sorted((root / "results/logs").glob("llamaperf-*.log")):
        quant = path.stem.split("-", 1)[1]
        text = path.read_text()
        for kind, stage in (("prompt eval", "prompt"), ("eval", "decode")):
            m = re.search(rf"common_perf_print:\s+{kind} time =\s+([\d.]+) ms /\s+(\d+) \w+\s+\(\s*([\d.]+) ms per token,\s+([\d.]+) tokens per second\)", text)
            if m:
                rows.append({"quant": quant, "phase": stage, "ms": float(m.group(1)), "count": int(m.group(2)),
                             "ms_per_token": float(m.group(3)), "ts": float(m.group(4))})
    return save(pd.DataFrame(rows), "llama_perf.csv") if rows else None


def sample_table():
    df = load("samples.csv")
    if df is None:
        return None
    df["generated"] = df["generated_tokens"].fillna("").astype(str).str.split().str.len()
    first = {}
    for prompt_id, g in df.groupby("prompt_id"):
        a = str(g[g["quant"] == "Q4_K_M"]["generated_tokens"].iloc[0]).split() if (g["quant"] == "Q4_K_M").any() else []
        b = str(g[g["quant"] == "Q8_0"]["generated_tokens"].iloc[0]).split() if (g["quant"] == "Q8_0").any() else []
        same = 0
        while same < min(len(a), len(b)) and a[same] == b[same]:
            same += 1
        first[prompt_id] = same
    df["tokens_equal_across_quants"] = df["prompt_id"].map(first)
    return save(df[["quant", "prompt_id", "prompt", "generated", "tokens_equal_across_quants", "exit", "text"]], "samples.csv")


def repeat_table(model):
    if model is None:
        return None
    rows = []
    for quant in sorted(model["quant"].unique()):
        for first, second, key, value in (("threads-prefill", "prefill", "n_prompt", 512),
                                           ("threads-decode", "decode", "n_depth", 1024)):
            a = model[(model["quant"] == quant) & (model["test"] == first) & (model["threads"] == 4)]
            b = model[(model["quant"] == quant) & (model["test"] == second) & (model["threads"] == 4) & (model[key] == value)]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            rows.append({"quant": quant, "point": f"{second} {value}, 4 threads", "process_a_ts": a["avg_ts"],
                         "process_a_sd": a["stddev_ts"], "process_b_ts": b["avg_ts"], "process_b_sd": b["stddev_ts"],
                         "difference_percent": 100.0 * (a["avg_ts"] / b["avg_ts"] - 1.0),
                         "largest_in_process_cv_percent": 100.0 * max(a["stddev_ts"] / a["avg_ts"], b["stddev_ts"] / b["avg_ts"])})
    return save(pd.DataFrame(rows), "model_repeat_check.csv") if rows else None


def context_table(model):
    if model is None:
        return None
    rows = []
    for (quant, test), g in model[model["test"].isin(["decode", "prefill"])].groupby(["quant", "test"]):
        x = "n_depth" if test == "decode" else "n_prompt"
        g = g.sort_values(x)
        first, last = g.iloc[0], g.iloc[-1]
        rows.append({"quant": quant, "test": test, "from_tokens": first[x], "to_tokens": last[x],
                     "from_ts": first["avg_ts"], "to_ts": last["avg_ts"],
                     "change_percent": 100.0 * (last["avg_ts"] / first["avg_ts"] - 1.0),
                     "rss_min_gib": g["rss_gib"].min(), "rss_max_gib": g["rss_gib"].max(),
                     "rss_by_context_gib": " ".join(f"{int(a)}:{b:.4f}" for a, b in zip(g[x], g["rss_gib"]))})
    return save(pd.DataFrame(rows), "context.csv")


def phase(tag):
    if "kernel2" in tag:
        return "sweep 2 reruns" if "round" in tag or "spread" in tag else "sweep 2"
    if "kernel" in tag:
        return "sweep 1 reruns" if "round" in tag or "spread" in tag else "sweep 1"
    if tag.startswith("spread"):
        return "sweep 1 reruns"
    if "model" in tag:
        return "model"
    return "setup"


def canary_table():
    df = load("canary.csv")
    if df is None:
        return None, None
    df = df[df["healthy"]].copy()
    df["phase"] = df["tag"].apply(phase)
    med = df["us_per_step"].median()
    df["drift_vs_median"] = df["us_per_step"] / med - 1.0
    df["beyond_limit"] = df["drift_vs_median"].abs() > policy["canary_drift_max"]
    save(df[["tag", "phase", "time", "us_per_step", "drift_vs_median", "beyond_limit", "temp_start_c", "load1", "throttle"]],
         "canary.csv")
    order = ["setup", "sweep 1", "sweep 1 reruns", "model", "sweep 2", "sweep 2 reruns"]
    brief = df.groupby("phase").agg(n=("us_per_step", "size"), median_us=("us_per_step", "median"),
                                    min_us=("us_per_step", "min"), max_us=("us_per_step", "max"),
                                    share_beyond_limit=("beyond_limit", "mean")).reindex(order).reset_index()
    return df, save(brief, "canary_phases.csv")


def heat_table():
    df = load("heatcheck.csv")
    if df is None:
        return None, None
    runs = df[df["condition"] != "heavy"]
    t = runs.groupby("condition").agg(n=("us_per_step", "size"), median_us=("us_per_step", "median"),
                                      min_us=("us_per_step", "min"), max_us=("us_per_step", "max"),
                                      fast_share=("us_per_step", lambda v: float((v < 34).mean())),
                                      median_ghz=("ghz", "median"), min_ghz=("ghz", "min"), max_ghz=("ghz", "max"),
                                      median_temp_c=("temp_start_c", "median")).reindex(["hot", "cooled", "idle"]).reset_index()
    ratio = t.set_index("condition").loc["cooled", "median_us"] / t.set_index("condition").loc["idle", "median_us"]
    t["cooled_over_idle"] = ratio
    t["supported"] = ratio >= 1.05
    return runs, save(t, "heatcheck.csv")


def run_seconds(label, name):
    path = raw / "perf" / f"{label}-{name}.imc.log"
    if not path.exists():
        return np.nan
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("{"):
            d = json.loads(line)
            if "avg_ts" in d:
                return d["n_gen"] / d["avg_ts"]
            if "seconds" in d:
                return d["seconds"]
    return np.nan


def op_table():
    path = root / "results/logs/op_test.log"
    if not path.exists():
        return None
    rows = []
    for line in path.read_text().splitlines():
        m = re.search(r"SSM_SCAN\((.+?)\):\s+(\d+) runs -\s+([\d.]+) us/run -\s+(\d+) kB/run -\s+([\d.]+) GB/s", line)
        if m:
            rows.append({"params": m.group(1), "runs": int(m.group(2)), "us_per_run": float(m.group(3)),
                         "kb_per_run": int(m.group(4)), "gbs": float(m.group(5))})
    return save(pd.DataFrame(rows), "op_test.csv") if rows else None


def buffer_table():
    df = load("buffers.csv")
    if df is None:
        return None
    t = df.groupby(["quant", "buffer"]).agg(mib=("mib", "sum"), rss_gib=("rss_gib", "first")).reset_index()
    return save(t[t["mib"] > 0], "buffers.csv")


def reference_table():
    lap = load("reference.csv")
    par = load("param.csv")
    if lap is None or par is None:
        return None
    rows = []
    for test, name in (("reference-pp", "pp512"), ("reference-tg", "tg128")):
        for fa in ("on", "off"):
            g = lap[(lap["test"] == test) & (lap["fa"] == fa) & lap["healthy"]].sort_values("attempt")
            last = g.iloc[-1]
            pooled = np.array([float(v) for s in g["samples_ts"] for v in str(s).split()])
            p = par[(par["kind"] == "llama-bench") & (par["test"] == name) & (par["fa"] == fa)].iloc[0]
            cv = last["stddev_ts"] / last["avg_ts"]
            rows.append({"test": name, "fa": fa, "threads": int(last["threads"]),
                         "laptop_last_ts": last["avg_ts"], "laptop_last_sd": last["stddev_ts"], "laptop_last_n": 3,
                         "laptop_last_cv": cv, "flag_cv": cv > policy["cv_max"], "laptop_last_flags": last["flags"],
                         "laptop_all_ts": pooled.mean(), "laptop_all_sd": pooled.std(ddof=1), "laptop_all_n": len(pooled),
                         "laptop_all_cv": pooled.std(ddof=1) / pooled.mean(),
                         "flag_cv_all": pooled.std(ddof=1) / pooled.mean() > policy["cv_max"],
                         "laptop_attempts": len(g), "param_ts": p["value"], "param_sd": p["stddev"],
                         "param_n": len(str(p["samples"]).split()), "param_over_laptop_last": p["value"] / last["avg_ts"],
                         "param_over_laptop_all": p["value"] / pooled.mean()})
    out = pd.DataFrame(rows)
    triad = par[(par["kind"] == "stream") & (par["test"] == "triad")]["value"].iloc[0] / 1000.0
    out["param_stream_triad_gbs"] = triad
    return save(out, "reference.csv")


def subnormal_table():
    df = load("subnormal.csv")
    if df is None:
        return None
    df = last_attempts(df[df["healthy"]], ["kind", "scale", "ftz", "rep"])
    t = spread(df, ["kind", "scale", "ftz"], "us_per_step")
    base = t[t["scale"] == 1.0].set_index(["kind", "ftz"])["mean"]
    t["over_normal_same_mode"] = [r["mean"] / base[(r["kind"], r["ftz"])] for _, r in t.iterrows()]
    return save(t, "subnormal.csv")


def traffic_table(kernel, model, weights):
    d = load("dram_traffic.csv")
    if d is None or kernel is None or model is None:
        return None
    bg = load("background_traffic.csv")
    kpred = pd.read_csv(root / "results/predictions/kernel_bytes.csv")
    mpred = pd.read_csv(root / "results/predictions/model_bytes.csv")
    rows = []
    for _, r in d.iterrows():
        span = r["large_units"] - r["small_units"]
        read_mib = (r["large_read_mib"] - r["small_read_mib"]) / span
        write_mib = (r["large_write_mib"] - r["small_write_mib"]) / span
        seconds = (run_seconds(r["label"], "large") - run_seconds(r["label"], "small")) / span
        weight_mib = 0.0
        corrected_high = np.nan
        if r["target"].startswith("kernel"):
            variant = r["target"].split("-")[1]
            p = kpred[(kpred["shape"] == "mamba2-1.3b") & (kpred["variant"] == variant)].iloc[0]
            state = p["state_bytes"] * p["n_layer"] / 2**20
            low = high = p["dram_bytes_per_layer_step"] * p["n_layer"] / 2**20
            k = kernel[(kernel["shape"] == "mamba2-1.3b") & (kernel["residency"] == "dram") & (kernel["variant"] == variant)
                       & (kernel["threads"] == 4)]
            sweep_seconds = k["mean"].iloc[0] * p["n_layer"] * 1e-6
        else:
            quant = r["target"].split("-", 1)[1]
            p = mpred[mpred["quant"] == quant].iloc[0]
            state = p["ssm_state_bytes_per_layer"] * p["n_layer"] / 2**20
            low, high = p["bytes_per_token_low"] / 2**20, p["bytes_per_token_high"] / 2**20
            m = model[(model["test"] == "decode") & (model["quant"] == quant)].sort_values("n_depth")
            sweep_seconds = 1.0 / m["avg_ts"].iloc[0]
            if weights is not None:
                weight_mib = weights[weights["quant"] == quant]["weight_bytes_per_token"].iloc[0] / 2**20
                corrected_high = weight_mib + (p["bytes_per_token_high"] - p["weight_bytes"]) / 2**20
        background = (bg["read_mib_s"].iloc[0] + bg["write_mib_s"].iloc[0]) * seconds if bg is not None else np.nan
        total = read_mib + write_mib
        rows.append({"label": r["label"], "unit": r["unit"][:-1], "read_mib": read_mib, "write_mib": write_mib,
                     "total_mib": total, "state_mib": state, "total_over_state": total / state,
                     "predicted_low_mib": low, "predicted_high_mib": high, "total_over_high": total / high,
                     "corrected_high_mib": corrected_high, "total_over_corrected_high": total / corrected_high,
                     "read_beyond_weights_in_state_units": (read_mib - weight_mib) / state,
                     "write_in_state_units": write_mib / state,
                     "seconds_per_unit": seconds, "main_run_seconds_per_unit": sweep_seconds,
                     "traffic_gbs": total * 2**20 / seconds / 1e9, "background_mib": background,
                     "total_minus_background_over_high": (total - background) / high,
                     "traffic_run_over_main_run_time": seconds / sweep_seconds,
                     "main_run_gbs_same_bytes": total * 2**20 / sweep_seconds / 1e9})
    return save(pd.DataFrame(rows), "dram_traffic.csv")


def profile_table():
    rows = []
    tops = []
    best = []
    for path in sorted((raw / "perf").glob("ops-*.report.txt")):
        label = path.name[: -len(".report.txt")]
        totals = {}
        per = {}
        found = []
        for line in path.read_text().splitlines():
            m = re.match(r"\s*([\d.]+)%\s+\[(.)\]\s+(.+?)\s*$", line)
            if not m:
                continue
            share, space, symbol = float(m.group(1)), m.group(2), re.sub(r"(\s+-)+$", "", m.group(3))
            op = classify(symbol, space)
            totals[op] = totals.get(op, 0.0) + share
            name = operator(symbol, op)
            if name:
                per[name] = per.get(name, 0.0) + share
            found.append({"label": label, "symbol": symbol[:90], "op": op, "percent": share})
        rows += [{"label": label, "op": op, "percent": round(v, 2)} for op, v in sorted(totals.items(), key=lambda t: -t[1])]
        tops += found[:8]
        if not label.startswith("ops-kernel"):
            ranked = sorted(per.items(), key=lambda t: -t[1])[:3]
            best += [{"label": label, "rank": i + 1, "operator": name, "percent": round(v, 2)} for i, (name, v) in enumerate(ranked)]
    if not rows:
        return None
    save(pd.DataFrame(tops), "profile_symbols.csv")
    save(pd.DataFrame(best), "top_ops.csv")
    return save(pd.DataFrame(rows), "profile_ops.csv")


def decode_table(mpred, traffic, own):
    if mpred is None or traffic is None:
        return None
    kern = traffic[traffic["label"].str.startswith("dram-kernel")]["traffic_gbs"]
    rows = []
    for quant in ("Q4_K_M", "Q8_0"):
        m = mpred[(mpred["quant"] == quant) & (mpred["test"] == "decode") & (mpred["n_depth"] == 1024)]
        t = traffic[traffic["label"] == f"dram-{quant}-decode"]
        if m.empty or t.empty:
            continue
        m, t = m.iloc[0], t.iloc[0]
        slow = 1.0 / t["seconds_per_unit"]
        row = {"quant": quant, "main_ts": m["measured_ts"], "traffic_run_ts": slow, "main_over_traffic_run": m["measured_ts"] / slow,
               "corrected_low_mib": m["corrected_bytes_low"] / 2**20, "corrected_high_mib": m["corrected_bytes_high"] / 2**20,
               "traffic_run_mib": t["total_mib"], "traffic_over_corrected_high": t["total_over_corrected_high"],
               "traffic_run_gbs": t["traffic_gbs"], "kernel_traffic_gbs_min": kern.min(), "kernel_traffic_gbs_max": kern.max(),
               "main_gbs_with_corrected_high": m["measured_ts"] * m["corrected_bytes_high"] / 1e9,
               "main_gbs_with_traffic_bytes": m["measured_ts"] * t["total_mib"] * 2**20 / 1e9,
               "read_roof_gbs": m["read_roof_gbs"], "read_roof_high_prediction_ts": m["corrected_read_roof_ts_high_traffic"],
               "percent_of_read_roof_high_prediction": 100.0 * m["measured_ts"] / m["corrected_read_roof_ts_high_traffic"]}
        if own is not None:
            o = own[(own["quant"] == quant) & (own["phase"] == "decode")]
            if len(o):
                row["llama_own_ts"] = o["ts"].iloc[0]
                row["main_over_llama_own"] = m["measured_ts"] / o["ts"].iloc[0]
        rows.append(row)
    return save(pd.DataFrame(rows), "decode_bandwidth.csv") if rows else None


def experiment_table(versions, traffic, profile):
    if not versions or "reported" not in versions:
        return None
    parts = []
    for version, t in versions.items():
        mean = t.pivot_table(index=["shape", "residency", "threads"], columns="variant", values="mean")
        pred = t.pivot_table(index=["shape", "residency", "threads"], columns="variant", values="predicted_us")
        s = pd.DataFrame({"predicted_speedup": pred["ggml_plus_copy"] / pred["fused"],
                          "measured_speedup": mean["ggml_plus_copy"] / mean["fused"]}).reset_index()
        s["version"] = version
        parts.append(s)
    cells = pd.concat(parts, ignore_index=True)
    cells["measured_over_predicted"] = cells["measured_speedup"] / cells["predicted_speedup"]
    save(cells, "experiment.csv")
    brief = cells.groupby(["version", "residency"]).agg(n_cells=("measured_speedup", "size"),
                                                         predicted_median=("predicted_speedup", "median"),
                                                         measured_median=("measured_speedup", "median"),
                                                         measured_min=("measured_speedup", "min"),
                                                         measured_max=("measured_speedup", "max")).reset_index()
    save(brief, "experiment_summary.csv")
    if traffic is None or profile is None:
        return brief
    k = cells[(cells["version"] == "reported") & (cells["residency"] == "dram") & (cells["shape"] == "mamba2-1.3b")
              & (cells["threads"] == 4)].iloc[0]
    speed = k["measured_speedup"]
    saved = (traffic[traffic["label"] == "dram-kernel-ggml_plus_copy"]["total_mib"].iloc[0]
             - traffic[traffic["label"] == "dram-kernel-fused"]["total_mib"].iloc[0])
    rows = []
    for quant in ("Q4_K_M", "Q8_0"):
        g = profile[profile["label"] == f"ops-{quant}-decode"]
        share = g[g["op"].isin(["SSM_SCAN", "CPY"])]["percent"].sum() / 100.0
        t = traffic[traffic["label"] == f"dram-{quant}-decode"].iloc[0]
        rows.append({"quant": quant, "scan_copy_share": share, "kernel_speedup_dram_1.3b_4t": speed,
                     "projected_speedup_from_time": 1.0 / (1.0 - share * (1.0 - 1.0 / speed)),
                     "saved_mib_per_token": saved, "corrected_high_mib": t["corrected_high_mib"],
                     "projected_speedup_from_bytes": t["corrected_high_mib"] / (t["corrected_high_mib"] - saved),
                     "traffic_run_mib": t["total_mib"],
                     "projected_speedup_from_traffic_bytes": t["total_mib"] / (t["total_mib"] - saved)})
    save(pd.DataFrame(rows), "experiment_projection.csv")
    return brief


def counters_table():
    df = load("counters.csv")
    if df is None:
        return None
    p = df.pivot_table(index=["target", "label"], columns="event", values="value").reset_index()
    p["ipc"] = p["instructions"] / p["cycles"]
    p["llc_load_miss_rate"] = p["LLC-load-misses"] / p["LLC-loads"]
    p["cache_miss_rate"] = p["cache-misses"] / p["cache-references"]
    steps = []
    for label in p["label"]:
        path = raw / "perf" / f"{label}.stat.log"
        text = path.read_text() if path.exists() else ""
        s = re.search(r"--steps (\d+)", text)
        w = re.search(r"--warmup (\d+)", text)
        steps.append(int(s.group(1)) + int(w.group(1)) if s and w else np.nan)
    p["steps"] = steps
    p["llc_load_misses_per_step"] = p["LLC-load-misses"] / p["steps"]
    p["cache_misses_per_step"] = p["cache-misses"] / p["steps"]
    p["miss_mib_per_step"] = p["cache_misses_per_step"] * 64 / 2**20
    return save(p, "counters.csv")


def profiler_table(model):
    if model is None:
        return None
    modes = {"ops": "perf record -F 2999", "ctr": "perf stat, core counters", "dram": "perf stat -a, memory controller"}
    rows = []
    for path in sorted((raw / "perf").glob("*.log")):
        name = path.name.split(".")[0]
        parts = name.split("-")
        if parts[0] not in modes or parts[1] not in ("Q4_K_M", "Q8_0"):
            continue
        for line in reversed(path.read_text().splitlines()):
            if line.startswith("{"):
                d = json.loads(line)
                stage = "decode" if d["n_gen"] > 0 else "prefill"
                ref = model[(model["quant"] == parts[1]) & (model["threads"] == 4) & (model["test"] == f"threads-{stage}")]
                main = ref["avg_ts"].iloc[0] if len(ref) else np.nan
                rows.append({"run": name, "mode": modes[parts[0]], "quant": parts[1], "phase": stage,
                             "tokens": d["n_gen"] or d["n_prompt"], "depth": d["n_depth"], "ts": d["avg_ts"],
                             "main_run_ts": main, "ratio_to_main_run": d["avg_ts"] / main})
                break
    return save(pd.DataFrame(rows), "profiler_runs.csv") if rows else None


def plot_series(ax, x, y, err, i, label, style="-"):
    ax.errorbar(x, y, yerr=err, color=palette[i], marker=markers[i], label=label, capsize=3, elinewidth=1,
                markeredgecolor=surface, markeredgewidth=1, linestyle=style)


def fig_model(model):
    if model is None:
        return
    for test, xcol, xlabel, name, title in (
            ("decode", "n_depth", "Context length before decoding (tokens)", "decode_vs_context",
             "Decode speed vs context length (mamba2-1.3b, 4 threads)"),
            ("prefill", "n_prompt", "Prompt length (tokens)", "prefill_vs_prompt",
             "Prefill speed vs prompt length (mamba2-1.3b, 4 threads)")):
        sub = model[(model["test"] == test) & (model["threads"] == 4)]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for i, (quant, g) in enumerate(sub.groupby("quant")):
            g = g.sort_values(xcol)
            plot_series(ax, g[xcol], g["avg_ts"], g["stddev_ts"], i, f"{quant} (n = 3 per point, in one process)")
            last = g.iloc[-1]
            ax.annotate(quant, (last[xcol], last["avg_ts"]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=ink2, fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Tokens per second")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower left")
        figure(fig, name)


def fig_threads(model, kernel):
    panels = []
    if model is not None:
        panels.append("model")
    if kernel is not None:
        panels.append("kernel")
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.2), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        if panel == "model":
            i = 0
            for test in ("threads-prefill", "threads-decode"):
                for quant, g in model[model["test"] == test].groupby("quant"):
                    g = g.sort_values("threads")
                    base = g[g["threads"] == 1]["avg_ts"]
                    if base.empty:
                        continue
                    speed = g["avg_ts"] / base.iloc[0]
                    err = g["stddev_ts"] / base.iloc[0]
                    plot_series(ax, g["threads"], speed, err, i, f"{test.split('-')[1]}, {quant}")
                    i += 1
            ax.plot([1, 4], [1, 4], color=ink2, linestyle="--", linewidth=1, label="ideal (linear)")
            ax.set_ylabel("Speed-up over 1 thread (×)")
            ax.set_title("Model: speed-up over 1 thread (mamba2-1.3b)", loc="left")
        else:
            sub = kernel[(kernel["shape"] == "mamba2-1.3b") & (kernel["residency"] == "dram") & (kernel["threads"] <= 4)]
            for i, variant in enumerate(variants):
                g = sub[sub["variant"] == variant].sort_values("threads")
                label = names[variant] + (" (state not saved)" if variant in partial else "")
                plot_series(ax, g["threads"], g["mean"] * g["n_layer"] / 1000.0, g["std"] * g["n_layer"] / 1000.0, i, label,
                            "--" if variant in partial else "-")
            ax.set_ylim(bottom=0)
            ax.set_ylabel("Time per step, 48 layers (ms)")
            ax.set_title("Kernel: time per step (1.3b layer shape, state in DRAM)", loc="left")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Threads (one per physical core)")
        if panel == "model":
            ax.legend(fontsize=7)
        else:
            ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    figure(fig, "thread_scaling")


def fig_kernel_variants(kernel):
    if kernel is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), squeeze=False)
    for ax, residency in zip(axes[0], ["cache", "dram"]):
        sub = kernel[(kernel["residency"] == residency) & (kernel["threads"] == 4)]
        found = [s for s in shapes if s in set(sub["shape"])]
        width = 0.8 / len(variants)
        for i, variant in enumerate(variants):
            g = sub[sub["variant"] == variant].set_index("shape").reindex(found)
            x = np.arange(len(found)) + (i - len(variants) / 2 + 0.5) * width
            hatch = "//" if residency == "dram" and variant in partial else None
            ax.bar(x, g["mean"], width * 0.9, yerr=g["std"], color=palette[i], label=names[variant], capsize=2, hatch=hatch,
                   edgecolor=surface, error_kw={"elinewidth": 1, "ecolor": ink2})
        ax.set_xticks(np.arange(len(found)))
        ax.set_xticklabels([s.replace("mamba2-", "") for s in found])
        ax.set_xlabel("Layer shape (Mamba-2 model size)")
        ax.set_ylabel("Time per layer step (µs)")
        title = "One layer's state, 4 threads" if residency == "cache" else "All layers' states cycled (DRAM), 4 threads; hatched: state not saved"
        ax.set_title(title, loc="left", fontsize=9)
    axes[0][0].legend(fontsize=7, ncol=2)
    figure(fig, "kernel_variants")


def fig_speedup(full):
    if full is None:
        return
    sub = full[(full["comparison"] == "fused_vs_ggml_plus_copy") & (full["threads"] == 4)]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.2), squeeze=False, sharey=True)
    x = np.arange(len(shapes))
    for ax, residency in zip(axes[0], ["cache", "dram"]):
        r = sub[sub["residency"] == residency]
        main = r[r["version"] == "reported"].set_index("shape").reindex(shapes)["speedup"]
        ax.bar(x, main, 0.55, color=palette[0], label="reported (sweep 2 with its reruns)")
        for i, (version, marker) in enumerate((("sweep 2 alone", "o"), ("fastest run", "D")), start=1):
            v = r[r["version"] == version].set_index("shape").reindex(shapes)["speedup"]
            ax.scatter(x + (i - 1.5) * 0.2, v, color=palette[i], marker=marker, s=42, edgecolor=surface, linewidth=1.5,
                       zorder=3, label=f"check: {version}")
        ax.axhline(1.0, color=ink2, linewidth=1, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("mamba2-", "") for s in shapes])
        ax.set_xlabel("Layer shape (Mamba-2 model size)")
        ax.set_title(f"State in {'cache (one layer)' if residency == 'cache' else 'DRAM (all layers cycled)'}, 4 threads", loc="left")
    axes[0][0].set_ylabel("Speed-up of fused over\nggml scan + copy (×)")
    handles, names = axes[0][0].get_legend_handles_labels()
    first = names.index("reported (sweep 2 with its reruns)")
    order = [first] + [i for i in range(len(names)) if i != first]
    axes[0][0].legend([handles[i] for i in order], [names[i] for i in order], fontsize=7, loc="upper left")
    figure(fig, "fused_speedup")


def fig_heat(runs):
    if runs is None:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    order = ["hot", "cooled", "idle"]
    labels = {"hot": "right after\na heavy run", "cooled": "after cooling\nto 60 °C", "idle": "after 60 s\nidle"}
    rng = np.random.default_rng(1)
    ticks = []
    for i, condition in enumerate(order):
        v = runs[runs["condition"] == condition]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v["us_per_step"], color=palette[0], s=36, edgecolor=surface,
                   linewidth=1.5, zorder=3)
        ax.plot([i - 0.22, i + 0.22], [v["us_per_step"].median()] * 2, color=ink, linewidth=2)
        ticks.append(f"{labels[condition]}\nclock {v['ghz'].median():.2f} GHz")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(ticks)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Canary time per step (µs)")
    ax.set_title("Heat check: 9 canary runs each, line = median", loc="left")
    figure(fig, "heat_check")


def fig_pred_vs_meas(kernel, mpred):
    panels = [p for p, d in (("model", mpred), ("kernel", kernel)) if d is not None and len(d)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.2), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        if panel == "model":
            sub = mpred[mpred["test"] == "threads-decode"]
            for i, (quant, g) in enumerate(sub.groupby("quant")):
                g = g.sort_values("threads")
                plot_series(ax, g["threads"], g["measured_ts"], g["measured_sd"], i, f"{quant} measured (n = 3, one process)")
                ax.fill_between(g["threads"], g["corrected_ts_high_traffic"], g["corrected_read_roof_ts_low_traffic"],
                                color=palette[i], alpha=0.15, label=f"{quant} predicted, corrected bytes")
                ax.plot(g["threads"], g["predicted_ts_high_traffic"], color=palette[i], linestyle=":", linewidth=1)
                ax.plot(g["threads"], g["read_roof_ts_low_traffic"], color=palette[i], linestyle=":", linewidth=1,
                        label=f"{quant} pre-registered range (edges)")
            ax.set_xticks(sorted(sub["threads"].unique()))
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Threads (one per physical core)")
            ax.set_ylabel("Decode speed (tokens/s)")
            ax.set_title("Model decode at 1k context: predicted vs measured", loc="left")
            ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        else:
            sub = kernel[(kernel["residency"] == "dram") & (kernel["shape"] == "mamba2-1.3b")]
            for i, variant in enumerate(variants):
                g = sub[sub["variant"] == variant].sort_values("threads")
                speed = 100.0 * g["predicted_us"] / g["mean"]
                err = speed * g["std"] / g["mean"]
                label = names[variant] + (" (state not saved)" if variant in partial else "")
                plot_series(ax, g["threads"], speed, err, i, label, "--" if variant in partial else "-")
            ax.axhline(100.0, color=ink2, linestyle="--", linewidth=1, label="speed = STREAM Triad prediction")
            ax.set_xticks(sorted(sub["threads"].unique()))
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Threads (8 = two per core, SMT)")
            ax.set_ylabel("Measured speed as % of predicted")
            ax.set_title("Kernel step, 1.3b shape, state in DRAM", loc="left")
            ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    figure(fig, "predicted_vs_measured")


def fig_roofline(read, fma, kernel, traffic, model, stream, weights):
    if read is None or fma is None:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    peak = fma[fma["threads"] == 4]["mean"]
    if peak.empty:
        return
    peak = peak.iloc[0]
    x = np.logspace(-2, 4, 300)
    levels = [("L1", 16384), ("L2", 131072), ("L3", 1048576), ("DRAM read-only", 134217728)]
    for name, size in levels:
        bw = bandwidth(read, 4, size)
        dram = name.startswith("DRAM")
        ax.plot(x, np.minimum(peak, bw * x), color=ink2, linewidth=1.5 if dram else 1, linestyle="-" if dram else ":")
        ax.annotate(f"{name} {bw:.0f} GB/s", (x[20], bw * x[20]), xytext=(0, 4), textcoords="offset points",
                    color=ink2, fontsize=7, rotation=20)
    lines = []
    if stream is not None:
        triad = stream[(stream["kernel"] == "triad") & (stream["threads"] == 4)]["gbs_mean"]
        if len(triad):
            triad = triad.iloc[0]
            for bw, label, color in ((triad, f"STREAM Triad {triad:.1f} GB/s (the PDF's bandwidth)", palette[6]),
                                     (triad * 4.0 / 3.0, f"Triad counting write-allocate {triad * 4.0 / 3.0:.1f} GB/s", palette[7])):
                ax.plot(x, np.minimum(peak, bw * x), color=color, linewidth=1, linestyle="-.")
                lines.append(Line2D([], [], color=color, linestyle="-.", label=label))
    ax.axhline(peak, color=ink2, linewidth=1, linestyle="--")
    ax.annotate(f"AVX2 FMA peak {peak:.0f} GFLOP/s (4 threads)", (x[5], peak), xytext=(0, 4),
                textcoords="offset points", color=ink2, fontsize=7)
    if kernel is not None:
        sub = kernel[(kernel["threads"] == 4) & (kernel["shape"] == "mamba2-1.3b")]
        measured = {} if traffic is None else dict(zip(traffic["label"], traffic["total_mib"] * 2**20))
        for _, r in sub.iterrows():
            intensity = r["intensity_flop_per_byte"]
            label = f"dram-kernel-{r['variant']}"
            if r["residency"] == "dram" and label in measured:
                intensity = 5.0 * r["state_bytes"] / 4.0 * r["n_layer"] / measured[label]
            hollow = r["residency"] == "dram" and r["variant"] in partial
            color = palette[variants.index(r["variant"])]
            ax.scatter(intensity, r["gflops"], facecolor=surface if hollow else color, edgecolor=color if hollow else surface,
                       marker="o" if r["residency"] == "cache" else "s", linewidth=1.2, s=40, zorder=3)
        handles = [Line2D([], [], color=palette[i], marker="s", linestyle="", label=names[v]) for i, v in enumerate(variants)]
        handles += [Line2D([], [], color=ink2, marker="o", linestyle="", label="one layer's state (cache)"),
                    Line2D([], [], color=ink2, marker="s", linestyle="", label="all states (DRAM), measured bytes"),
                    Line2D([], [], color=ink2, marker="s", markerfacecolor=surface, linestyle="", label="DRAM, state not saved")]
        if traffic is not None and model is not None and weights is not None:
            for quant in ("Q4_K_M", "Q8_0"):
                w = weights[weights["quant"] == quant].iloc[0]
                flops = 2.0 * w["matrix_params"]
                t = traffic[traffic["label"] == f"dram-{quant}-decode"]
                pre = model[(model["test"] == "prefill") & (model["quant"] == quant) & (model["n_prompt"] == 512)]
                dec = model[(model["test"] == "decode") & (model["quant"] == quant) & (model["n_depth"] == 1024)]
                if len(t):
                    xi = flops / (t["total_mib"].iloc[0] * 2**20)
                    traffic_y = flops / t["seconds_per_unit"].iloc[0] / 1e9
                    ax.scatter(xi, traffic_y, color=ink, marker="*", s=80, edgecolor=surface, linewidth=1, zorder=4)
                    ax.annotate(f"{quant} decode", (xi, traffic_y), xytext=(6, -8 if quant == "Q8_0" else -2),
                                textcoords="offset points", fontsize=6.5, color=ink)
                    if len(dec):
                        main_y = flops * dec["avg_ts"].iloc[0] / 1e9
                        ax.scatter(xi, main_y, facecolor=surface, edgecolor=ink, marker="*", s=80, linewidth=1, zorder=4)
                if len(pre):
                    xi = flops * 512 / w["weight_bytes_per_token"]
                    yi = flops * pre["avg_ts"].iloc[0] / 1e9
                    ax.scatter(xi, yi, color=ink, marker="P", s=70, edgecolor=surface, linewidth=1, zorder=4)
                    ax.annotate(f"{quant} prefill", (xi, yi), xytext=(6, -3 if quant == "Q8_0" else 4),
                                textcoords="offset points", fontsize=6.5, color=ink)
            handles += [Line2D([], [], color=ink, marker="*", linestyle="", markersize=8,
                               label="decode, traffic runs (bytes and time)"),
                        Line2D([], [], color=ink, marker="*", markerfacecolor=surface, linestyle="", markersize=8,
                               label="decode, main-run speed, same bytes"),
                        Line2D([], [], color=ink, marker="P", linestyle="", label="prefill (predicted bytes)")]
        ax.legend(handles=handles + lines, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP per byte moved)")
    ax.set_ylabel("Performance (GFLOP/s)")
    ax.set_title("Roofline of this laptop (measured bandwidths and FMA peak, 4 threads)", loc="left")
    figure(fig, "roofline")


def fig_ops(profile):
    if profile is None:
        return
    groups = ["MUL_MAT", "SSM_SCAN", "CPY", "THREAD_SYNC", "SSM_CONV", "other"]
    colors = palette[:5] + ["#b9b7b0"]
    model_rows = [(f"ops-{q}-{p}", f"{q} {p}") for q in ("Q4_K_M", "Q8_0") for p in ("prefill", "decode")]
    kernel_rows = [(f"ops-kernel-{v}-{r}", f"{v.replace('_plus_', ' + ')}, {r}") for r in ("cache", "dram")
                   for v in ("ggml", "ggml_plus_copy", "avx2", "pair", "fused")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), squeeze=False, gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.42})
    for ax, rows, title in ((axes[0][0], model_rows, "Model mamba2-1.3b (prefill 512, decode 256 tokens)"),
                            (axes[0][1], kernel_rows, "Kernel step, 1.3b layer shape")):
        y = np.arange(len(rows))
        left = np.zeros(len(rows))
        for i, op in enumerate(groups):
            vals = []
            for label, _ in rows:
                g = profile[profile["label"] == label]
                vals.append(g[~g["op"].isin(groups[:-1])]["percent"].sum() if op == "other" else g[g["op"] == op]["percent"].sum())
            vals = np.array(vals)
            ax.barh(y, vals, left=left, color=colors[i], label=op, edgecolor=surface, linewidth=1, height=0.7)
            for yi, start, v in zip(y, left, vals):
                if v >= 8:
                    ax.text(start + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=6.5, color=ink)
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels([name for _, name in rows], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of perf samples (%)")
        ax.set_title(title, loc="left", fontsize=9)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    figure(fig, "op_breakdown")


def checksum_table():
    parts = []
    for name in ("kernel", "kernel-rerun", "kernel2", "kernel2-rerun"):
        df = load(f"{name}.csv")
        if df is not None:
            parts.append(df[df["us_per_step"].notna()].assign(source=name))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df["saves_state"] = df["variant"].isin(["fused", "ggml_plus_copy"])
    t = df.groupby(["shape", "residency", "rep", "saves_state"]).agg(runs=("check", "size"), distinct_checksums=("check", "nunique"),
                                                                      variants=("variant", "nunique"), thread_counts=("threads", "nunique"),
                                                                      sources=("source", "nunique")).reset_index()
    return save(t, "checksums.csv")


def health_table():
    rows = []
    for name in ("roof.csv", "stream.csv", "kernel.csv", "kernel-rerun.csv", "kernel2.csv", "kernel2-rerun.csv", "model.csv",
                 "reference.csv", "perplexity.csv", "canary.csv"):
        df = load(name)
        if df is None:
            continue
        flags = df["flags"].fillna("").astype(str)
        rows.append({"file": name, "attempts": len(df), "healthy": int(df["healthy"].sum()),
                     "flag_load": int(flags.str.contains("load").sum()), "flag_temp": int(flags.str.contains("temp").sum()),
                     "flag_swap": int(flags.str.contains("swap").sum()), "flag_throttle": int(flags.str.contains("throttle").sum()),
                     "flag_hot": int(flags.str.contains("hot").sum()), "max_rss_gib": float(df["rss_gib"].max()),
                     "max_temp_c": float(pd.to_numeric(df["temp_max_c"], errors="coerce").max())})
    return save(pd.DataFrame(rows), "health.csv")


bonus_variants = ["fused", "m3_siso", "m3_mimo"]
bonus_names = {"fused": "Mamba-2 step (ours, fused)", "m3_siso": "Mamba-3 SISO", "m3_mimo": "Mamba-3 MIMO, rank 4"}


def mamba3_table():
    """Bonus: the Mamba-3 decode step against our Mamba-2 step at the same state size (results/raw/mamba3.csv)."""
    runs = kernel_runs("mamba3")
    if runs is None:
        return None
    selected = reported(runs)
    save(selected[~selected["healthy"]], "mamba3_excluded.csv")
    t = cell_table(selected)
    counts = selected.groupby(cell_keys)["healthy"].sum().reset_index(name="healthy_n")
    t = t.merge(counts, on=cell_keys, how="left")
    t["complete"] = t["healthy"] & (t["healthy_n"] >= 3)
    t.loc[~t["complete"], ["mean", "std", "min", "max", "cv"]] = np.nan
    work = pd.read_csv(root / "results/predictions/mamba3_work.csv")
    t = t.merge(work[["shape", "variant", "bytes_per_layer_step", "flops_per_layer_step"]], on=["shape", "variant"], how="left")
    t["gflops"] = t["flops_per_layer_step"] / (t["mean"] * 1e-6) / 1e9
    t["implied_gbs"] = t["bytes_per_layer_step"] / (t["mean"] * 1e-6) / 1e9
    t["intensity_flop_per_byte"] = t["flops_per_layer_step"] / t["bytes_per_layer_step"]
    path = root / "results/predictions/mamba3_time-bonus.csv"
    if path.exists():
        pred = pd.read_csv(path)[["shape", "variant", "residency", "threads", "predicted_us", "bound"]]
        t = t.merge(pred, on=["shape", "variant", "residency", "threads"], how="left")
        t["measured_over_predicted"] = t["mean"] / t["predicted_us"]
    keys = ["shape", "residency", "threads"]
    for base in ("m3_siso", "fused"):
        ref = t[t["variant"] == base].set_index(keys)["mean"]
        t[f"over_{base}"] = t["mean"].values / ref.reindex(pd.MultiIndex.from_frame(t[keys])).values
    return save(t, "mamba3.csv")


def m3ggml_table():
    """Bonus stretch goal: the Mamba-3 step called directly against the same step as a ggml custom operator."""
    runs = kernel_runs("m3ggml")
    if runs is None:
        return None
    t = cell_table(reported(runs))
    t["rank"] = t["variant"].map(lambda v: 4 if "mimo" in v else 1)
    t["path"] = t["variant"].map(lambda v: "ggml" if v.endswith("_ggml") else "direct")
    keys = ["residency", "threads", "rank"]
    direct = t[t["path"] == "direct"].set_index(keys)["mean"]
    t["over_direct"] = t["mean"].values / direct.reindex(pd.MultiIndex.from_frame(t[keys])).values
    return save(t, "m3ggml.csv")


def fig_mamba3(t, read, fma):
    if t is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), squeeze=False)
    sub = t[t["shape"] == "mamba2-1.3b"]
    for ax, residency in zip(axes[0][:2], ["cache", "dram"]):
        for i, v in enumerate(bonus_variants):
            g = sub[(sub["residency"] == residency) & (sub["variant"] == v)].sort_values("threads")
            ax.errorbar(g["threads"], g["mean"], yerr=g["std"], color=palette[i], marker=markers[i], label=bonus_names[v],
                        capsize=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(set(sub["threads"])))
        ax.set_xticklabels([str(v) for v in sorted(set(sub["threads"]))])
        ax.set_xlabel("Threads (one per physical core)")
        ax.set_ylabel("Time per layer step (µs)")
        where = "One layer's state (cache)" if residency == "cache" else "All layers' states cycled (DRAM)"
        ax.set_title(f"{where}, 1.3b shape", loc="left", fontsize=9)
    axes[0][0].legend(fontsize=7)
    ax = axes[0][2]
    if read is not None and fma is not None:
        peak = float(fma[fma["threads"] == 4]["mean"].iloc[0])
        x = np.logspace(-1, 2, 200)
        state = float(sub["n_head"].iloc[0] * sub["head_dim"].iloc[0] * sub["d_state"].iloc[0] * 4)
        for bw, label, style in ((bandwidth(read, 4, state / 4), "read roof, one layer state", "--"),
                                 (bandwidth(read, 4, 134217728), "read roof, DRAM", "-")):
            ax.plot(x, np.minimum(peak, bw * x), style, color=ink2, linewidth=1, label=f"{label}: {bw:.0f} GB/s")
        ax.axhline(peak, color=ink2, linewidth=0.6, linestyle=":", label=f"AVX2 FMA peak: {peak:.0f} GFLOP/s")
        for i, v in enumerate(bonus_variants):
            for residency, face in (("cache", palette[i]), ("dram", "none")):
                g = sub[(sub["variant"] == v) & (sub["residency"] == residency) & (sub["threads"] == 4)]
                ax.scatter(g["intensity_flop_per_byte"], g["gflops"], s=36, marker=markers[i], facecolors=face,
                           edgecolors=palette[i], zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
        ax.set_ylabel("GFLOP/s")
        ax.set_title("Roofline, 4 threads (filled: cache, open: DRAM)", loc="left", fontsize=9)
        ax.legend(fontsize=6.5, loc="lower right")
    figure(fig, "mamba3")


def main():
    stream = stream_table()
    read, fma = roof_table()
    versions = kernel_versions(stream, read)
    kernel = versions.get("reported")
    full, brief = speedup_table(versions)
    model = model_table()
    weights = weights_table()
    mpred = model_prediction(model, stream, read, weights)
    repeats = repeat_table(model)
    profiler = profiler_table(model)
    own = llama_perf_table()
    samples = sample_table()
    context = context_table(model)
    canary, phases = canary_table()
    runs, heat = heat_table()
    subnormal = subnormal_table()
    reference = reference_table()
    ops_test = op_table()
    buffers = buffer_table()
    traffic = traffic_table(kernel, model, weights)
    profile = profile_table()
    decode = decode_table(mpred, traffic, own)
    experiment = experiment_table(versions, traffic, profile)
    counters = counters_table()
    checksums = checksum_table()
    health = health_table()
    fig_model(model)
    fig_threads(model, kernel)
    fig_kernel_variants(kernel)
    fig_speedup(full)
    fig_heat(runs)
    fig_pred_vs_meas(kernel, mpred)
    fig_roofline(read, fma, kernel, traffic, model, stream, weights)
    fig_ops(profile)
    stream_table("bonus-stream", "bonus_")  # bonus: roofs of the Ryzen 4800H and the Mamba-3 step
    bonus_read, bonus_fma = roof_table("bonus-roof", "bonus_")
    m3 = mamba3_table()
    fig_mamba3(m3, bonus_read, bonus_fma)
    print(f"mamba3: {0 if m3 is None else len(m3)} rows")
    g3 = m3ggml_table()
    print(f"m3ggml: {0 if g3 is None else len(g3)} rows")
    for name, df in (("stream", stream), ("kernel", kernel), ("speedup", full), ("model", model), ("model_prediction", mpred),
                     ("context", context), ("subnormal", subnormal), ("reference", reference), ("op_test", ops_test),
                     ("buffers", buffers), ("weights", weights), ("repeats", repeats), ("profiler", profiler),
                     ("llama_perf", own), ("samples", samples),
                     ("canary", canary), ("heat", heat), ("traffic", traffic), ("profile", profile), ("decode", decode),
                     ("experiment", experiment), ("counters", counters), ("checksums", checksums), ("health", health)):
        print(f"{name}: {0 if df is None else len(df)} rows")
    if health is not None:
        print(health.to_string(index=False))


if __name__ == "__main__":
    main()
