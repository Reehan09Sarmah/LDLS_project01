import csv
import json
import re
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent.parent
raw = root / "results/raw"
summary = root / "results/summary"
rerun_flags = {"charger", "epp", "swap", "hot", "exit", "parse"}


def healthy(df):
    flags = df["flags"].fillna("").astype(str)
    return df[~flags.apply(lambda f: bool(rerun_flags & set(f.split("|")))) & (df["exit"] == 0)]


def fmt(v, digits=1):
    return f"{v:,.{digits}f}"


def hardware(n):
    text = (root / "results/env/hardware.txt").read_text()
    n["cpu_model"] = re.search(r"Model name:\s+(.+)", text).group(1).strip()
    cores = len(set(re.findall(r"core (\d+)", text)))
    n["cores"] = str(cores)
    n["threads"] = str(cores * int(re.search(r"Thread\(s\) per core:\s+(\d+)", text).group(1)))
    n["max_core"] = str(cores - 1)
    for level, key in (("L1 Data", "l1d"), ("L2 Unified", "l2"), ("L3 Unified", "l3")):
        size = int(re.search(rf"{level}: (\d+)K", text).group(1))
        n[key] = f"{size // 1024} MiB" if size >= 1024 else f"{size} KiB"
    flags = set(re.search(r"Flags:\s+(.+)", text).group(1).split())
    n["simd"] = ", ".join(f.upper() for f in ("avx2", "fma", "f16c") if f in flags)
    n["avx512"] = "yes" if any(f.startswith("avx512") for f in flags) else "no"
    n["ram_gib"] = fmt(int(re.search(r"MemTotal:\s+(\d+) kB", text).group(1)) / 2**20)
    dmi = root / "results/env/dmidecode-memory.txt"
    n["ram_speed"] = "not recorded"
    n["dram_peak_gbs"] = ""
    if dmi.exists():
        sizes, kinds, speeds, channels = [], set(), set(), set()
        for block in dmi.read_text().split("Memory Device")[1:]:
            size = re.search(r"^\s*Size: (.+)$", block, re.M)
            if not size or "No Module" in size.group(1):
                continue
            sizes.append(size.group(1).strip())
            kind = re.search(r"^\s*Type: (.+)$", block, re.M)
            speed = re.search(r"^\s*Configured Memory Speed: (\d+) MT/s", block, re.M)
            slot = re.search(r"^\s*Locator: (.+?)-", block, re.M)
            if kind:
                kinds.add(kind.group(1).strip())
            if speed:
                speeds.add(int(speed.group(1)))
            if slot:
                channels.add(slot.group(1).strip())
        rate = min(speeds) if speeds else 0
        n["ram_speed"] = (f"{len(sizes)} × {sizes[0] if sizes else '?'} {'/'.join(sorted(kinds))} at {rate} MT/s "
                          f"in {len(channels)} channels")
        n["dram_peak_gbs"] = fmt(len(channels) * 8 * rate / 1000.0)
    n["compiler"] = re.search(r"compiler: (.+)", text).group(1).strip()
    n["kernel"] = re.search(r"kernel: (.+)", text).group(1).strip()
    n["os"] = re.search(r"os: (.+)", text).group(1).strip()
    s = healthy(pd.read_csv(raw / "stream.csv"))
    triad = s.groupby("threads")["triad_best_mbs"].mean() / 1000.0
    n["stream_triad_t1"] = fmt(triad[1])
    n["stream_triad_t4"] = fmt(triad[4])
    r = healthy(pd.read_csv(raw / "roof.csv"))
    read = r[r["test"] == "read"].groupby(["threads", "bytes_per_thread"])["gbs"].mean()
    n["roof_l1_t4"] = fmt(read[(4, 16384)], 0)
    n["roof_l3_t4"] = fmt(read[(4, 1048576)], 0)
    n["roof_dram_t4"] = fmt(read[(4, 134217728)], 1)
    fma = r[r["test"] == "fma"].groupby("threads")["gflops"].mean()
    n["fma_peak_t4"] = fmt(fma[4], 0)


def correctness(n):
    rows = list(csv.DictReader(open(raw / "check.csv")))
    g = [r for r in rows if r["ref"] == "ggml"]
    f = [r for r in rows if r["ref"] == "torch_f64"]
    n["check_ggml_rows"] = str(len(g))
    n["check_ggml_pass"] = str(sum(r["passed"] == "1" for r in g))
    n["check_f64_rows"] = str(len(f))
    n["check_f64_pass"] = str(sum(r["passed"] == "1" for r in f))
    n["edge_cases"] = str(len({r["case"] for r in g if r["edge"] not in ("main", "E19")}))
    run1 = list(csv.DictReader(open(raw / "check-run1.csv")))
    n["run1_worst_ratio"] = f"{max(float(r['max_ratio_y']) for r in run1 if r['ref'] == 'ggml' and r['kind'] == 'scalar'):.1f}"
    rep = list(csv.DictReader(open(raw / "replay.csv")))
    n["replay_rows"] = str(len(rep))
    n["replay_pass"] = str(sum(r["passed"] == "1" and r["bitwise_y"] == "1" and r["bitwise_final_state"] == "1" for r in rep))


def models(n):
    w = pd.read_csv(summary / "weights.csv")
    for quant, key in (("Q4_K_M", "q4_size"), ("Q8_0", "q8_size")):
        n[key] = f"{w[w['quant'] == quant]['file_bytes'].iloc[0] / 2**20:,.0f} MiB of weights"
    m = pd.read_csv(raw / "model.csv")
    n["n_params"] = f"{m['n_params'].iloc[0] / 1e9:.2f}B"
    p = raw / "perplexity.csv"
    if p.exists():
        d = healthy(pd.read_csv(p))
        for quant, key in (("Q4_K_M", "ppl_q4"), ("Q8_0", "ppl_q8")):
            sub = d[d["quant"] == quant]
            if len(sub):
                n[key] = f"{sub['ppl'].iloc[0]:.3f} ± {sub['ppl_err'].iloc[0]:.3f}"
                n[key + "_repeat_identical"] = str(sub["ppl"].nunique() == 1)
        n["ppl_chunks"] = str(int(d["chunks"].iloc[0])) if len(d) else "40"


def param(n):
    p = raw / "param.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    lap = pd.read_csv(summary / "reference.csv")
    n["param_job"] = d["source"].iloc[0].replace("results-param-", "")
    rows = ["", "| Test (4 threads) | PARAM, FA on | PARAM, FA off | Laptop, FA on | Laptop, FA off |", "|---|---|---|---|---|"]
    for test in ("pp512", "tg128"):
        cells = []
        for fa in ("on", "off"):
            r = d[(d["test"] == test) & (d["fa"] == fa)].iloc[0]
            cells.append(f"{r['value']:.1f} ± {r['stddev']:.2f}")
        for fa in ("on", "off"):
            r = lap[(lap["test"] == test) & (lap["fa"] == fa)].iloc[0]
            cells.append(f"{r['laptop_all_ts']:.1f} ± {r['laptop_all_sd']:.2f}" + (" (cv)" if r["flag_cv_all"] else ""))
        rows.append(f"| {test} (tokens/s) | " + " | ".join(cells) + " |")
    triad = d[(d["kind"] == "stream") & (d["test"] == "triad")]["value"].iloc[0] / 1000.0
    s = pd.read_csv(summary / "stream.csv")
    local = s[(s["kernel"] == "triad") & (s["threads"] == 4)]["gbs_mean"].iloc[0]
    rows.append(f"| STREAM Triad (GB/s) | {triad:.1f} | | {local:.1f} | |")
    n["param_table"] = "\n".join(rows) + "\n"
    n["param_note"] = ("FA is flash attention. PARAM values are the mean and SD of 3 repetitions. Laptop values pool all "
                       "9 repetitions of its 3 attempts; (cv) marks a CV above 5%. Every laptop attempt was throttled "
                       "(deviation 1).")


def hygiene(n):
    k = pd.concat([pd.read_csv(raw / "kernel2.csv").assign(round=0), pd.read_csv(raw / "kernel2-rerun.csv")])
    k = k[k["us_per_step"].notna()].sort_values("attempt")
    k = k.groupby(["shape", "residency", "variant", "threads", "round", "rep"]).tail(1)
    k = k[k["round"] == k.groupby(["shape", "residency", "variant", "threads"])["round"].transform("max")]
    flags = k["flags"].fillna("").astype(str)
    hot = k[flags.str.contains("temp")]
    n["reported_runs"] = str(len(k))
    n["temp_count"] = str(len(hot))
    n["temp_share"] = f"{100.0 * len(hot) / len(k):.1f}%"
    n["temp_range"] = f"{hot['temp_start_c'].min():.0f}–{hot['temp_start_c'].max():.0f} °C"
    n["load_share"] = f"{100.0 * flags.str.contains('load').mean():.0f}%"
    n["max_kernel_rss"] = f"{k['rss_gib'].max():.3f} GiB"
    m = pd.read_csv(raw / "model.csv")
    n["max_model_rss"] = f"{m['rss_gib'].max():.2f} GiB"
    p = pd.read_csv(summary / "profile_ops.csv")
    d = p[(p["label"] == "ops-Q4_K_M-decode") & (p["op"].isin(["SSM_SCAN", "CPY"]))]
    n["scan_copy_share"] = f"{d['percent'].sum():.0f}%"


def results(n):
    e = pd.read_csv(summary / "experiment_summary.csv")
    e = e[e["version"] == "reported"].set_index("residency")
    for res in ("dram", "cache"):
        n[f"{res}_speedup_median"] = f"{e.loc[res, 'measured_median']:.2f}"
        n[f"{res}_speedup_min"] = f"{e.loc[res, 'measured_min']:.2f}"
        n[f"{res}_speedup_max"] = f"{e.loc[res, 'measured_max']:.2f}"
        n[f"{res}_predicted"] = f"{e.loc[res, 'predicted_median']:.2f}"
    s = pd.read_csv(summary / "kernel_speedup_summary.csv")
    a = s[(s["comparison"] == "avx2_vs_ggml") & (s["version"] == "reported")]
    n["avx2_vs_ggml"] = f"{a['median'].iloc[0]:.2f}"
    f = pd.read_csv(summary / "fused_separation.csv")
    n["separation_min"] = f"{f['fastest_copy_over_slowest_fused'].min():.2f}"
    t = pd.read_csv(summary / "dram_traffic.csv").set_index("label")
    n["traffic_fused_s"] = f"{t.loc['dram-kernel-fused', 'total_over_state']:.2f}"
    n["traffic_copy_s"] = f"{t.loc['dram-kernel-ggml_plus_copy', 'total_over_state']:.2f}"
    p = pd.read_csv(summary / "experiment_projection.csv")
    cols = ["projected_speedup_from_time", "projected_speedup_from_bytes", "projected_speedup_from_traffic_bytes"]
    n["projection_low"] = f"{100 * (p[cols].min().min() - 1):.0f}"
    n["projection_high"] = f"{100 * (p[cols].max().max() - 1):.0f}"
    m = pd.read_csv(summary / "model.csv")
    c = pd.read_csv(summary / "context.csv")
    d = pd.read_csv(summary / "decode_bandwidth.csv").set_index("quant")
    for quant, q in (("Q4_K_M", "q4"), ("Q8_0", "q8")):
        g = m[(m["quant"] == quant) & (m["threads"] == 4)]
        for depth, name in ((1024, "1k"), (8192, "8k"), (32640, "32k")):
            n[f"{q}_decode_{name}"] = f"{g[(g['test'] == 'decode') & (g['n_depth'] == depth)]['avg_ts'].iloc[0]:.1f}"
        for size, name in ((512, "512"), (4096, "4k"), (32768, "32k")):
            n[f"{q}_prefill_{name}"] = f"{g[(g['test'] == 'prefill') & (g['n_prompt'] == size)]['avg_ts'].iloc[0]:.1f}"
        for test in ("decode", "prefill"):
            h = m[(m["quant"] == quant) & (m["test"] == f"threads-{test}")].set_index("threads")["avg_ts"]
            n[f"{q}_threads_{test}"] = f"{h[4] / h[1]:.2f}"
        r = c[(c["quant"] == quant) & (c["test"] == "decode")].iloc[0]
        n[f"{q}_decode_drop"] = f"{-r['change_percent']:.1f}"
        n[f"{q}_traffic_mib"] = f"{t.loc[f'dram-{quant}-decode', 'total_mib']:,.0f}"
        n[f"{q}_traffic_over_high"] = f"{t.loc[f'dram-{quant}-decode', 'total_over_corrected_high']:.2f}"
        n[f"{q}_roof_percent"] = f"{d.loc[quant, 'percent_of_read_roof_high_prediction']:.0f}"
        n[f"{q}_gbs_high"] = f"{d.loc[quant, 'main_gbs_with_corrected_high']:.1f}"
        n[f"{q}_high_mib"] = f"{d.loc[quant, 'corrected_high_mib']:,.0f}"
        n[f"{q}_llama_own"] = f"{d.loc[quant, 'llama_own_ts']:.1f}"
    n["q8_over_q4_bytes"] = f"{d.loc['Q8_0', 'corrected_high_mib'] / d.loc['Q4_K_M', 'corrected_high_mib']:.2f}"
    n["q4_over_q8_speed"] = f"{d.loc['Q4_K_M', 'main_ts'] / d.loc['Q8_0', 'main_ts']:.2f}"
    st = pd.read_csv(summary / "stream.csv")
    n["stream_moved_t4"] = f"{st[(st['kernel'] == 'triad') & (st['threads'] == 4)]['moved_gbs_mean'].iloc[0]:.1f}"
    o = pd.read_csv(summary / "profile_ops.csv")
    o = o[o["label"] == "ops-Q4_K_M-decode"].set_index("op")["percent"]
    for op, key in (("MUL_MAT", "share_mulmat"), ("SSM_SCAN", "share_scan"), ("CPY", "share_cpy"), ("THREAD_SYNC", "share_sync")):
        n[key] = f"{o[op]:.0f}"
    k = pd.read_csv(summary / "checksums.csv")
    n["checksum_groups"] = str(len(k))
    n["checksum_runs"] = f"{k['runs'].sum():,}"
    kt = pd.read_csv(summary / "kernel.csv")
    n["kernel_cells"] = str(len(kt))
    n["cv_cells"] = str(int(kt["flag_cv"].sum()))
    n["cv_cache_cells"] = str(int(kt[kt["residency"] == "cache"]["flag_cv"].sum()))
    raw_model = pd.read_csv(raw / "model.csv")
    w = raw_model[(raw_model["test"] == "prefill") & (raw_model["n_prompt"] == 32768)]["wall_s"] / 60.0
    n["prefill_32k_minutes"] = f"{w.min():.0f}–{w.max():.0f}"
    rows = list(csv.DictReader(open(raw / "check.csv")))
    n["f64_fail_cases"] = str(len({r["case"] for r in rows if r["ref"] == "torch_f64" and r["passed"] != "1"}))
    h = pd.read_csv(summary / "heatcheck.csv")
    n["cache_noise_ratio"] = f"{h['max_us'].max() / h['min_us'].min():.1f}"


def tex(s):
    return str(s).replace("_", "\\_").replace("%", "\\%")


def cell(r):
    return f"{r.avg_ts:.1f} $\\pm$ {r.stddev_ts:.2f}"


def latex(n):
    m = pd.read_csv(summary / "model.csv")
    m = m[m.model.str.startswith("mamba2")]
    rows = []
    for q in ("Q4_K_M", "Q8_0"):
        d = m[(m.quant == q) & (m.threads == 4)]
        runs = [d[(d.test == "prefill") & (d.n_prompt == v)].iloc[0] for v in (512, 4096, 32768)]
        runs += [d[(d.test == "decode") & (d.n_depth == v)].iloc[0] for v in (1024, 8192, 32640)]
        rows.append(f"{tex(q)} & tokens/s & " + " & ".join(cell(r) for r in runs) + " \\\\")
        rows.append(" & peak RSS (GiB) & " + " & ".join(f"{r.rss_gib:.2f}" for r in runs) + " \\\\")
    n["tex_model"] = "\n".join(rows)
    rows = []
    for q in ("Q4_K_M", "Q8_0"):
        for phase in ("decode", "prefill"):
            d = m[(m.quant == q) & (m.test == f"threads-{phase}")].sort_values("threads")
            gain = d.avg_ts.iloc[-1] / d.avg_ts.iloc[0]
            rows.append(f"{tex(q)} & {phase} & " + " & ".join(cell(r) for r in d.itertuples()) + f" & {gain:.2f} & {d.rss_gib.max():.2f} \\\\")
    n["tex_threads"] = "\n".join(rows)
    t = pd.read_csv(summary / "top_ops.csv")
    rows = []
    for label, d in t.groupby("label", sort=False):
        _, q, phase = label.split("-")
        ops = " & ".join(f"{tex(r.operator)} {r.percent:.1f}\\%" for r in d.sort_values("rank").itertuples())
        rows.append(f"{tex(q)} & {phase} & {ops} \\\\")
    n["tex_ops"] = "\n".join(rows)
    p = pd.read_csv(summary / "model_prediction.csv")
    p = p[(p.test == "decode") & (p.n_depth == 1024)].set_index("quant")
    mib = 1024 ** 2
    for q, pre in (("Q4_K_M", "q4"), ("Q8_0", "q8")):
        r = p.loc[q]
        n[f"{pre}_prereg"] = f"{r.predicted_ts_high_traffic:.1f}\u2013{r.predicted_ts_low_traffic:.1f}"
        n[f"{pre}_bytes"] = f"{r.corrected_bytes_low / mib:,.0f}\u2013{r.corrected_bytes_high / mib:,.0f}"
        n[f"{pre}_readonly"] = f"{r.corrected_read_roof_ts_high_traffic:.1f}\u2013{r.corrected_read_roof_ts_low_traffic:.1f}"
    cols = {}
    for q in ("Q4_K_M", "Q8_0"):
        r = p.loc[q]
        cols[q] = [
            f"{r.corrected_bytes_low / mib:,.0f}--{r.corrected_bytes_high / mib:,.0f}",
            f"{r.predicted_ts_high_traffic:.1f}--{r.predicted_ts_low_traffic:.1f}",
            f"{r.corrected_ts_high_traffic:.1f}--{r.corrected_ts_low_traffic:.1f}",
            f"{r.corrected_read_roof_ts_high_traffic:.1f}--{r.corrected_read_roof_ts_low_traffic:.1f}",
            f"{r.measured_ts:.2f} $\\pm$ {r.measured_sd:.2f}",
        ]
    names = ["Bytes read per token, corrected (MiB)",
             "Pre-registered prediction: Triad, whole embedding counted",
             "Prediction: Triad, corrected bytes",
             "Prediction: read-only bandwidth, corrected bytes",
             "Measured decode, 1k context"]
    n["tex_roof"] = "\n".join(f"{name} & {cols['Q4_K_M'][i]} & {cols['Q8_0'][i]} \\\\" for i, name in enumerate(names))
    k = pd.read_csv(summary / "kernel_speedup_summary.csv")
    k = k[k.version == "reported"]
    names = [("avx2_vs_scalar", "AVX2 over plain C++"), ("avx2_vs_ggml", "AVX2 over ggml scan"),
             ("pair_vs_avx2", "pair over AVX2"), ("fused_vs_pair", "fused over pair"),
             ("fused_vs_ggml_plus_copy", "fused over ggml scan + copy")]
    rows = []
    for key, name in names:
        cells = []
        for res in ("cache", "dram"):
            d = k[(k.comparison == key) & (k.residency == res)]
            cells.append(f"{d['median'].iloc[0]:.2f} ({d['min'].iloc[0]:.2f}--{d['max'].iloc[0]:.2f})" if len(d) else "--")
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    n["tex_kernel"] = "\n".join(rows)
    for res in ("cache", "dram"):
        d = k[(k.comparison == "avx2_vs_scalar") & (k.residency == res)]
        n[f"avx2_vs_scalar_{res}"] = f"{d['median'].iloc[0]:.2f}"
    lines = [x for x in n["param_table"].splitlines() if x.startswith("|") and not x.startswith("|---")]
    for x in lines[1:3]:
        cells = [c.strip() for c in x.strip("|").split("|")]
        for key, c in zip(("param_on", "param_off", "laptop_on", "laptop_off"), cells[1:]):
            n[f"{cells[0].split()[0]}_{key}"] = c.split(" \u00b1")[0]
    n["param_stream"] = [c.strip() for c in lines[3].strip("|").split("|")][1]
    n["tex_param"] = "\n".join(" & ".join(c.strip() for c in x.strip("|").split("|")) + " \\\\" for x in lines[1:])


def collect():
    n = {}
    for step in (hardware, correctness, models, hygiene, param, results, latex):
        try:
            step(n)
        except FileNotFoundError as e:
            n.setdefault("missing", []).append(str(e))
    return n


if __name__ == "__main__":
    print(json.dumps(collect(), indent=1, ensure_ascii=False))
