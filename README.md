# CSE 589 Project 1 bonus: Mamba-3 decode step on CPU

Team: Pinaksh Kumar (MT25075), Reehan Sarmah (MT25036), Ishan Kumar (MT25069).

This branch holds only the files the bonus added or changed. The base project (Option 10, the Mamba-2 decode step) is on `main`: <https://github.com/Reehan09Sarmah/LDLS_project01>.

## Summary

The bonus asks for one Mamba-3 decode step on CPU, SISO and MIMO, checked against the reference, and a measured answer to: *does MIMO's extra compute come at little cost on our CPU, or does it slow decode?* The bonus ran on an AMD Ryzen 7 4800H (8 cores, AVX2), not the base project's laptop, so its roofs were measured again. Details, with every correction and deviation, are in F21–F24 of [`results/FINDINGS.md`](results/FINDINGS.md); the short version is in [`report/bonus.pdf`](report/bonus.pdf) and [`talk/bonus_slides.pdf`](talk/bonus_slides.pdf).

**Answer.** MIMO's extra compute comes at little cost in decode, where every layer's state comes from DRAM: with 4–8 cores, MIMO rank 4 costs **7–11% more than SISO**, close to the 14% we predicted from the roofline before measuring, although it does 3.6x the FLOPs. The step waits on memory either way. It is not free on 1–2 cores (20–39% more) or when the state sits in cache (about 2x), where the step is compute-bound (F22).

| State (1.3b shape) | Threads | Mamba-2 step (µs) | Mamba-3 SISO (µs) | Mamba-3 MIMO-4 (µs) | MIMO ÷ SISO |
|---|---|---|---|---|---|
| DRAM (as in decode) | 4 | 221 | 242 | 261 | 1.08 |
| DRAM | 1 | 315 | 367 | 502 | 1.37 |
| cache | 4 | 13.9 | 54.8 | 106 | 1.92 |

- **Correctness (F21):** our plain C++ and AVX2 kernels, at SISO and MIMO rank 4, match the official references (`mamba3_siso_step_ref`, `mamba3_MIMO_step_ref`, run in float64) at every step of 1,000, for all five compared tensors, in 34 of 36 checks each. The two failures are the no-decay edge case, where the official reference run in fp32 fails by the same amount: an fp32 limit, as in the base project's F3. The kernel keeps the running angle state in float64; in fp32 it drifts past the tolerance after ~650 steps.
- **Stretch goal (F25):** the step also runs as a ggml custom operator (`kernel/m3ggml.cpp`) in a small ggml graph, one node per layer on llama.cpp's CPU backend. It is bit-identical to the direct kernel at every step of 1,000, and within ±4% of its time in cache (5–9% faster from DRAM).
- **Where the time goes (F23):** the data-dependent rotation needs tanh, cos and sin for 32 angles per head per step. In cache this fixed cost is about half of SISO's time, which is why SISO is ~4x slower than our Mamba-2 step there; from DRAM it hides behind the state reads.
- **Files:** `kernel/mamba3.cpp` (the kernel), `bench/ref_mamba3.py` (the references, copied unchanged, Apache-2.0), `bench/check_mamba3.py` (correctness), `kernel/m3ggml.cpp` and `bench/check_m3ggml.py` (the ggml operator and its check), `bench/predict_mamba3.py` (pre-registered work and roofline time), `bench/run.py` stages `bonus-roof`, `bonus-stream`, `mamba3`, `spread-mamba3`, `scripts/bonus_night.sh` (all timing in order), `scripts/mamba3_overhead.sh` (F23), `figures/mamba3.png`.
- **Rerun:** on top of `main` (below), after steps 1–4 of section 8.2 of `main`'s README, `.venv/bin/python bench/check_mamba3.py` (about 25 minutes), then `systemd-inhibit --what=sleep:idle bash scripts/bonus_night.sh` (about 35 minutes; it switches the power profile with `powerprofilesctl`). Move `results/raw/mamba3.csv`, `bonus-roof.csv` and `bonus-stream.csv` aside first, because the runner skips points it already has.

## Contributions

The bonus was divided in the same roles as the base project. Each member's work is in their own commits on this branch.

- **Pinaksh Kumar (MT25075): the kernels and their correctness.** The Mamba-3 SISO and MIMO decode step in plain C++ and AVX2 (`kernel/mamba3.cpp`, `kernel/ssm.h`); the check against the official references in float64 (`bench/check_mamba3.py`); the ggml operator and its bit-identity check (`kernel/m3ggml.cpp`, `bench/check_m3ggml.py`); findings F21 and F25.
- **Reehan Sarmah (MT25036): setup, the reference and the timed runs.** The official reference steps (`bench/ref_mamba3.py`); the benchmark kinds and build (`kernel/bench.cpp`, `scripts/build_kernel.sh`); the runner stages, pinning and AMD health readings (`bench/run.py`, `bench/health.py`, `config/sweep.json`); all bonus timing runs (`scripts/bonus_night.sh`); finding F24 and deviations B2, B6, B7.
- **Ishan Kumar (MT25069): prediction, analysis and write-up.** The pre-registered prediction (`bench/predict_mamba3.py`); the analysis and figure (`bench/analyze.py`); the overhead breakdown (`scripts/mamba3_overhead.sh`); findings F22 and F23, the bonus report, slides and this README.

The first commit holds the `main` versions of the base-project files the bonus changes, so each later commit shows only its bonus changes.

## Running it on top of `main`

The bonus code uses files that are only on `main` (for example `bench/check.py` and the llama.cpp build), so lay this branch over a clone of `main`:

```
git clone https://github.com/Reehan09Sarmah/LDLS_project01
cd LDLS_project01
git checkout origin/bonus-mamba3 -- .
```

This replaces `README.md` and `results/FINDINGS.md` with the bonus versions; the base-project versions stay on `main`. Then follow the Rerun line above.
