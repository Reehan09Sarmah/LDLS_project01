import re
import sys
from pathlib import Path

from facts import collect

root = Path(__file__).resolve().parent.parent
pages = [(root / "report/readme.template.md", root / "README.md"),
         (root / "report/report.template.tex", root / "report/report.tex"),
         (root / "talk/slides.template.tex", root / "talk/slides.tex"),
         (root / "talk/script.template.md", root / "talk/script.md")]


def fill(template, out, n):
    text = template.read_text()
    keys = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)))
    missing = [k for k in keys if k not in n]
    if missing:
        sys.exit(f"{template.relative_to(root)}: no value for {', '.join(missing)}")
    for k in keys:
        text = text.replace("{{" + k + "}}", str(n[k]))
    out.write_text(text)
    print(f"wrote {out.relative_to(root)} from {template.relative_to(root)} ({len(keys)} values)")


def main():
    n = collect()
    if n.get("missing"):
        sys.exit(f"missing inputs: {n['missing']}")
    for template, out in pages:
        if template.exists():
            fill(template, out, n)


if __name__ == "__main__":
    main()
