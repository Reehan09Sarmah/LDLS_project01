import csv
from pathlib import Path

import gguf

root = Path(__file__).resolve().parent.parent
out = root / "results/env/model_tensors.csv"


def main():
    rows = []
    for path in sorted((root / "models").glob("mamba2-1.3b-*.gguf")):
        quant = path.stem.split("-")[-1]
        for t in gguf.GGUFReader(str(path)).tensors:
            rows.append({"quant": quant, "name": t.name, "type": t.tensor_type.name,
                         "shape": "x".join(str(int(v)) for v in t.shape), "n_elements": int(t.n_elements),
                         "n_bytes": int(t.n_bytes)})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out.relative_to(root), len(rows), "tensors")


if __name__ == "__main__":
    main()
