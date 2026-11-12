import os
import re
import subprocess
import time

import run

fields = ["quant", "buffer", "mib", "rss_gib", "exit", "time"]
tool = run.root / "third_party/llama.cpp/build/bin/llama-completion"


def main():
    for quant in run.sweep["model"]["quants"]:
        model = run.root / f"models/{run.sweep['model']['name']}-{quant}.gguf"
        cmd = [str(tool), "-m", str(model), "-p", "The history of the city", "-n", "8", "-t", "4", "-c", "1024", "-lm", "mmap",
               "-no-cnv", "--no-warmup", "-v"]
        log = run.root / f"results/logs/buffers-{quant}.log"
        with open(log, "w") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=run.pin_env(4),
                                 cwd=run.root)
            _, status, usage = os.wait4(p.pid, 0)
        rss = round(usage.ru_maxrss / 1048576, 4)
        code = os.waitstatus_to_exitcode(status)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        found = re.findall(r"(\S+) (model|compute|RS|KV|output) buffer size =\s*([\d.]+) MiB", log.read_text())
        for name, kind, mib in found:
            run.append(run.raw / "buffers.csv", fields,
                       dict(quant=quant, buffer=f"{name} {kind}", mib=mib, rss_gib=rss, exit=code, time=stamp))
        print(quant, "exit", code, "rss", rss, "GiB:", ", ".join(f"{n} {k} {m} MiB" for n, k, m in found), flush=True)


if __name__ == "__main__":
    main()
