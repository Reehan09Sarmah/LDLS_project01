import filecmp
import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
home = Path.home()
user = home.name
swaps = [(str(root), "<project>"), (str(root.parent), "<project>/.."), (str(home), "<home>"), (user, "<user>")]


def rules():
    lines = (root / ".gitignore").read_text().splitlines()
    extra = root / ".exportignore"
    if extra.exists():
        lines += extra.read_text().splitlines()
    return [p.strip() for p in lines if p.strip() and not p.strip().startswith("#")]


def ignored(rel, is_dir, patterns):
    name = rel.rsplit("/", 1)[-1]
    for p in patterns:
        if p.endswith("/") and not is_dir:
            continue
        q = p.rstrip("/")
        if fnmatch.fnmatch(rel if "/" in q else name, q):
            return True
    return False


def clean(text):
    for old, new in swaps:
        text = text.replace(old, new)
    return re.sub(r"(?m)^(\s*Serial Number:).*$", r"\1 <removed>", text)


def copy(dest):
    patterns = rules()
    count = 0
    changed = []
    for top, dirs, files in os.walk(root):
        base = Path(top).relative_to(root).as_posix()
        base = "" if base == "." else base + "/"
        dirs[:] = sorted(d for d in dirs if d != ".git" and not ignored(base + d, True, patterns))
        for f in sorted(files):
            rel = base + f
            if ignored(rel, False, patterns):
                continue
            data = (Path(top) / f).read_bytes()
            if b"\0" not in data:
                try:
                    text = data.decode("utf-8")
                    new = clean(text)
                    if new != text:
                        changed.append(rel)
                        data = new.encode("utf-8")
                except UnicodeDecodeError:
                    pass
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            count += 1
    return count, changed


def verify(dest):
    env = dict(os.environ, MPLCONFIGDIR=tempfile.mkdtemp())
    subprocess.run([sys.executable, "bench/analyze.py"], cwd=dest, env=env, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    summaries = [p.name for p in sorted((root / "results/summary").glob("*.csv"))
                 if not filecmp.cmp(p, dest / "results/summary" / p.name, shallow=False)]
    figures = [p.name for p in sorted((root / "figures").iterdir())
               if p.suffix in (".png", ".pdf") and not filecmp.cmp(p, dest / "figures" / p.name, shallow=False)]
    a = subprocess.run([sys.executable, str(root / "bench/facts.py")], capture_output=True, text=True, check=True).stdout
    b = subprocess.run([sys.executable, str(dest / "bench/facts.py")], capture_output=True, text=True, check=True).stdout
    left = [str(p.relative_to(dest)) for p in sorted(dest.rglob("*"))
            if p.is_file() and ".git" not in p.relative_to(dest).parts and user.encode() in p.read_bytes()]
    serial = re.search(r"(?m)^\s*Serial Number: (?!<removed>)", (dest / "results/env/dmidecode-memory.txt").read_text())
    return summaries, figures, a == b, left, serial is not None


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: export.py <destination folder>")
    dest = Path(sys.argv[1]).resolve()
    if dest == root or root in dest.parents or dest in root.parents:
        sys.exit("the destination must be a separate folder outside the project")
    if dest.exists() and any(p.name != ".git" for p in dest.iterdir()):
        if not (dest / "config/check.json").exists() or (dest / "PLAN.md").exists():
            sys.exit(f"{dest} is not empty and is not an earlier export")
        for p in dest.iterdir():
            if p.name == ".git":
                continue
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    count, changed = copy(dest)
    summaries, figures, same, left, serial = verify(dest)
    print(f"copied {count} files to {dest}; paths or serial numbers replaced in {len(changed)} of them")
    print(f"summaries that differ after regeneration: {summaries or 'none'}")
    print(f"figures that differ after regeneration: {figures or 'none'}")
    print(f"facts identical: {same}")
    print(f"files still containing the user name: {left or 'none'}")
    print(f"serial numbers left: {serial}")
    if summaries or figures or not same or left or serial:
        sys.exit(1)


if __name__ == "__main__":
    main()
