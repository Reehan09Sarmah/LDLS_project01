# CSE 589 Project 1 bonus: Mamba-3 decode step on CPU

Team: Pinaksh Kumar (MT25075), Reehan Sarmah (MT25036), Ishan Kumar (MT25069).

This branch holds only the files the bonus added or changed. The base project (Option 10, the Mamba-2 decode step) is on `main`: <https://github.com/Reehan09Sarmah/LDLS_project01>.

## Summary

The bonus asks whether MIMO's extra compute slows a Mamba-3 decode step on CPU. The bonus ran on an AMD Ryzen 7 4800H (8 cores, AVX2), with bandwidth and compute ceilings measured on that laptop. Details are in F21–F25 of [`results/FINDINGS.md`](results/FINDINGS.md). The short version is in [`report/bonus.pdf`](report/bonus.pdf) and [`talk/bonus_slides.pdf`](talk/bonus_slides.pdf).

**Answer.** When the benchmark cycled through a large working set of layer states, MIMO rank 4 took **7–11% longer than SISO** with 4–8 physical cores. The roofline predicted 14% more time, and the work count estimates 3.6× the FLOPs. The timings are consistent with a bandwidth limit in these configurations. The same large-working-set runs took 20–39% longer on 1–2 cores, and MIMO took about twice as long when the benchmark reused one layer's state (F22).

| State (1.3b shape) | Threads | Mamba-2 step (µs) | Mamba-3 SISO (µs) | Mamba-3 MIMO-4 (µs) | MIMO ÷ SISO |
|---|---|---|---|---|---|
| DRAM | 4 | 221 | 242 | 261 | 1.08 |
| DRAM | 1 | 315 | 367 | 502 | 1.37 |
| cache | 4 | 13.9 | 54.8 | 106 | 1.92 |

- **Correctness (F21).** Plain C++ and AVX2 each passed 28 of 30 independent SISO and MIMO cases against the official references, checking all five tensors at each of 1,000 steps. The references received float64 inputs and cast the incoming SSM state to float32 at every step. Each implementation also passed two no-AVX2 fallback checks and four self-checks for thread invariance and repeat determinism, giving 34 passes across 36 checks. The near-zero-decay case failed for both ranks. The fp32-input diagnostic exceeded the tolerance in the same cases, consistent with accumulated rounding. The kernel keeps the running angle state in float64 because the fp32 version exceeded the tolerance after about 650 steps.
- **Stretch goal (F25):** the step also runs as a ggml custom operator (`kernel/m3ggml.cpp`) in a small ggml graph, one node per layer on llama.cpp's CPU backend. It is bit-identical to the direct kernel at every step of 1,000, and within ±4% of its time in cache (5–9% faster from DRAM).
- **Where the time goes (F23).** The data-dependent rotation needs tanh, cos and sin for 32 angles per head per step. The single-core timing probes attribute about half of SISO's cache-mode time to this work. SISO took about four times as long as our Mamba-2 step with one layer's state reused.
- **Files:** `kernel/mamba3.cpp` (the kernel), `bench/ref_mamba3.py` (the references, copied unchanged, Apache-2.0), `bench/check_mamba3.py` (correctness), `kernel/m3ggml.cpp` and `bench/check_m3ggml.py` (the ggml operator and its check), `bench/predict_mamba3.py` (pre-registered work and roofline time), `bench/run.py` stages `bonus-roof`, `bonus-stream`, `mamba3`, `spread-mamba3`, `scripts/bonus_night.sh` (all timing in order), `scripts/mamba3_overhead.sh` (F23), `figures/mamba3.png`.
- **Verify correctness.** After the build (section 8.2 of `main`'s README, then the overlay below), run `.venv/bin/python bench/check_mamba3.py --suite full`. It writes a new dated CSV, compares the official mixed-precision reference and a separately identified float64 diagnostic, and returns failure when a kernel exceeds the fixed tolerance. The near-zero-decay failures remain open. Run `.venv/bin/python bench/check_m3ggml.py` for graph agreement.
- **Fresh timing session.** Run `scripts/bonus_night.sh --fresh /absolute/path/to/new-run`. It creates an isolated run folder, records source/configuration/executable and machine identity, measures new roofs, generates predictions and then times the kernels. Use `--resume /absolute/path/to/new-run` only for that same session. `--prepare-only` validates setup without timing. Source or executable changes require a fresh session. Run on a quiet, plugged-in machine.
- **Overhead probes.** `scripts/mamba3_overhead.sh --build-only` verifies all four builds. `scripts/mamba3_overhead.sh --output /absolute/path/to/new.csv` runs the probes without overwriting existing results. Historical timings describe the Ryzen machine; a new machine requires separately labelled results.

Verification of the replay and comparison fixes is available through `.venv/bin/python scripts/test_bonus_fixes.py` and `.venv/bin/python scripts/test_bonus_pipeline.py`. The second test uses archived measurement fixtures and exercises real analysis, prediction and plotting.

## Contributions

The bonus was divided in the same roles as the base project. Each member's work is in their own commits on this branch.

- **Pinaksh Kumar (MT25075): the kernels and their correctness.** The Mamba-3 SISO and MIMO decode step in plain C++ and AVX2 (`kernel/mamba3.cpp`, `kernel/ssm.h`); the check against the official references (`bench/check_mamba3.py`); the ggml operator and its bit-identity check (`kernel/m3ggml.cpp`, `bench/check_m3ggml.py`); findings F21 and F25; after the review, the full-float64 diagnostic reference (`bench/mamba3_f64.py`), the non-finite fix in the comparison, the masked incomplete cell, isolated timing sessions and regression tests, and the verification rerun (F26).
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

This replaces `README.md` and `results/FINDINGS.md` with the bonus versions; the base-project versions stay on `main`. Then follow the Verify and timing lines above.
