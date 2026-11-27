# CSE 589 Project 1 bonus: Mamba-3 decode step on CPU

Team: Pinaksh Kumar (MT25075), Reehan Sarmah (MT25036), Ishan Kumar (MT25069).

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
