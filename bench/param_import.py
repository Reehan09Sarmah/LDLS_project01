import csv
import json
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def stream_rows(folder):
    rows = []
    for path in sorted(folder.glob("stream-t*.txt")):
        text = path.read_text()
        threads = int(re.search(r"stream-t(\d+)", path.name).group(1))
        for name in ("Copy", "Scale", "Add", "Triad"):
            m = re.search(rf"^{name}:\s+([\d.]+)", text, re.M)
            if m:
                rows.append({"source": folder.name, "kind": "stream", "test": name.lower(), "threads": threads,
                             "value": float(m.group(1)), "unit": "MB/s"})
    return rows


def bench_rows(folder):
    rows = []
    for path in sorted(folder.glob("ref-t*-fa*.jsonl")):
        fa = re.search(r"-fa(on|off)", path.name).group(1)
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            test = f"pp{d['n_prompt']}" if d["n_prompt"] else f"tg{d['n_gen']}"
            rows.append({"source": folder.name, "kind": "llama-bench", "test": test, "threads": d["n_threads"],
                         "fa": fa, "value": d["avg_ts"], "stddev": d["stddev_ts"],
                         "samples": " ".join(f"{v:.4f}" for v in d["samples_ts"]), "unit": "tokens/s",
                         "cpu_info": d.get("cpu_info", ""), "build_commit": d.get("build_commit", "")})
    return rows


def main():
    folders = [Path(p) for p in sys.argv[1:]] or sorted((root / "param").glob("results-param-*"))
    if not folders:
        sys.exit("no results-param-* folder found; copy it from PARAM Rudra into param/")
    rows = []
    for folder in folders:
        rows += stream_rows(folder) + bench_rows(folder)
    fields = ["source", "kind", "test", "threads", "fa", "value", "stddev", "samples", "unit", "cpu_info", "build_commit"]
    out = root / "results/raw/param.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"{len(rows)} rows written to {out.relative_to(root)}")


if __name__ == "__main__":
    main()
