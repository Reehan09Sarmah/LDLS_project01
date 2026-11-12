import json
import os
import subprocess
import time

import run

prompts = ["The history of the city", "Photosynthesis is the process by which", "To make a cup of tea, first"]
fields = ["quant", "prompt_id", "prompt", "prompt_tokens", "generated_tokens", "text", "exit", "rss_gib", "time"]
capture = run.root / "build/capture"
completion = run.root / "third_party/llama.cpp/build/bin/llama-completion"


def launch(cmd, log):
    with open(log, "w") as out:
        p = subprocess.Popen([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=run.pin_env(4), cwd=run.root)
        _, status, usage = os.wait4(p.pid, 0)
    return os.waitstatus_to_exitcode(status), round(usage.ru_maxrss / 1048576, 4)


def main():
    for quant in run.sweep["model"]["quants"]:
        model = run.root / f"models/{run.sweep['model']['name']}-{quant}.gguf"
        for i, prompt in enumerate(prompts):
            out = run.root / f"results/raw/samples/{quant}-{i}"
            out.mkdir(parents=True, exist_ok=True)
            code, rss = launch([capture, "-m", model, "-p", prompt, "-n", 64, "-t", 4, "--layers", "", "--out", out],
                               run.root / f"results/logs/samples-{quant}-{i}.log")
            meta = json.loads((out / "meta.json").read_text()) if code == 0 else {}
            text = (out / "generated.txt").read_text().strip() if code == 0 else ""
            run.append(run.raw / "samples.csv", fields,
                       dict(quant=quant, prompt_id=i, prompt=prompt,
                            prompt_tokens=" ".join(str(t) for t in meta.get("prompt_tokens", [])),
                            generated_tokens=" ".join(str(t) for t in meta.get("generated_tokens", [])),
                            text=text, exit=code, rss_gib=rss, time=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            print(quant, i, "exit", code, text[:90].replace("\n", " "), flush=True)
        code, rss = launch([completion, "-m", model, "-p", prompts[0], "-n", 64, "-t", 4, "--temp", 0, "--perf", "-no-cnv"],
                           run.root / f"results/logs/llamaperf-{quant}.log")
        print(quant, "llama-completion exit", code, flush=True)


if __name__ == "__main__":
    main()
