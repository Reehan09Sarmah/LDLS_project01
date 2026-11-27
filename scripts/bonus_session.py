import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import fcntl

root = Path(__file__).resolve().parent.parent


def fingerprint(base=root):
    paths = [p for folder in ('bench', 'config', 'kernel', 'scripts') for p in (base / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts]
    paths += [base / 'build' / n for n in ('ssm-bench', 'libssm.so', 'roof')]
    paths += [base / 'third_party/stream/stream']
    paths += list((base / 'third_party/llama.cpp/build/bin').glob('libggml*.so'))
    files = {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    cpu = [line for line in Path('/proc/cpuinfo').read_text().splitlines()
           if line.startswith(('model name', 'flags', 'cpu cores', 'physical id'))]
    return {'machine': Path('/etc/machine-id').read_text().strip(), 'cpu': cpu, 'files': files}


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fresh', type=Path)
    mode.add_argument('--resume', type=Path)
    ap.add_argument('--prepare-only', action='store_true')
    args = ap.parse_args()
    dest = (args.fresh or args.resume).resolve()
    if dest == root or root in dest.parents:
        ap.error('choose a run directory outside the source folder')
    identity = fingerprint()
    if args.fresh:
        dest.mkdir(parents=True, exist_ok=False)
        for folder in ('bench', 'config', 'kernel', 'scripts'):
            shutil.copytree(root / folder, dest / folder, ignore=shutil.ignore_patterns('__pycache__'))
        for folder in ('.venv', 'build', 'third_party'):
            (dest / folder).symlink_to((root / folder).resolve(), target_is_directory=True)
        for folder in ('raw', 'summary', 'logs/runs', 'predictions'):
            (dest / 'results' / folder).mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / 'results/predictions/mamba3_work.csv', dest / 'results/predictions/mamba3_work.csv')
        (dest / 'session.json').write_text(json.dumps(identity, indent=2))
    elif json.loads((dest / 'session.json').read_text()) != identity:
        ap.error('machine, source, configuration or executable changed; start a fresh run')
    if fingerprint(dest) != identity:
        ap.error('run-directory sources or dependencies changed; start a fresh run')
    with (dest / 'session.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare_only:
            print(f'Validated isolated run directory: {dest}')
            return
        py = str(dest / '.venv/bin/python')
        def run(*cmd):
            subprocess.run(cmd, cwd=dest, check=True)
        def analysis(code):
            run(py, '-c', 'import sys; sys.path.insert(0,"bench"); import analyze; ' + code)
        profile = subprocess.check_output(['powerprofilesctl', 'get'], text=True).strip()
        try:
            run('powerprofilesctl', 'set', 'performance')
            run(py, 'bench/run.py', 'bonus-roof', 'bonus-stream')
            analysis('analyze.stream_table("bonus-stream", "bonus_"); analyze.roof_table("bonus-roof", "bonus_")')
            prediction = dest / 'results/predictions/mamba3_time-bonus.csv'
            roof_files = [dest / 'results/summary' / name for name in ('bonus_roof_read.csv', 'bonus_roof_fma.csv', 'bonus_stream.csv')]
            roof_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in roof_files}
            binding = dest / 'prediction-inputs.json'
            if prediction.exists():
                if json.loads(binding.read_text()) != roof_hashes:
                    raise RuntimeError('Roof measurements changed after prediction; start a fresh session')
            else:
                run(py, 'bench/predict_mamba3.py', '--prefix', 'bonus_')
                binding.write_text(json.dumps(roof_hashes, indent=2))
            run(py, 'bench/run.py', 'mamba3', 'spread-mamba3')
            analysis('r,f=analyze.roof_table("bonus-roof","bonus_"); t=analyze.mamba3_table(); analyze.fig_mamba3(t,r,f)')
        finally:
            run('powerprofilesctl', 'set', profile)


if __name__ == '__main__':
    main()
