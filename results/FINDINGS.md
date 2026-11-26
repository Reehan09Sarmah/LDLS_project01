Findings of the Mamba-3 bonus. The base project's findings F1–F20 are on the `main` branch.

# Bonus: Mamba-3 decode step on CPU (23 Nov 2026)

The bonus asks for one Mamba-3 decode step on CPU, SISO and MIMO, checked against the reference, and a measured answer to: *does MIMO's extra compute come at little cost on our CPU, or does it slow decode?* Everything below ran on a different laptop from the base project, an **AMD Ryzen 7 4800H** (8 cores, 16 threads, AVX2 and FMA, no AVX-512, two 4 MiB L3 caches, CachyOS, gcc 16.2.1), so its roofs were measured again (F24). References B1–B9 point to the bonus deviations at the end.

## F21. Correctness: both kernels match the official reference except where fp32 itself cannot (23 Nov)

- **What was checked** (`bench/check_mamba3.py`, `results/raw/check_mamba3.csv`):
  - our plain C++ and AVX2 kernels (`kernel/mamba3.cpp`), each at SISO (rank 1) and MIMO (rank 4), against `mamba3_siso_step_ref` and `mamba3_MIMO_step_ref` from state-spaces/mamba e9594ce1, copied unchanged into `bench/ref_mamba3.py` and run in float64;
  - 1,000 decode steps per case with fresh random inputs each step; every step compares `out`, `ssm_state`, `angle_state`, `k_state` and `v_state` with the tolerance pre-registered on 11 Nov in `config/check.json` (`bonus_vs_torch_f64`: atol 1e-5, rtol 1e-4);
  - cases: the 130m, 1.3b and 2.7b layer shapes and 12 edge cases per rank (d_state 100, head_dim 63, 2 groups, dt 1 and 3, decay a = −50 and −1e-6, subnormal inputs, unaligned buffers, 64 heads on 3 threads, 2 heads on 4 threads, zero initial state), plus identical bytes at 1, 2, 4 and 8 threads (E11), on a repeat (E12) and in the no-AVX2 build (E17).
- **Result: 34 of 36 checks pass for each kernel.** The two failures are the no-decay case (a = −1e-6) at rank 1 and rank 4: with no decay the state sums 1,000 updates and fp32 rounding piles up (output ratio 8.5 and 11.1, state 2.0 and 2.2).
- **The failures are an fp32 limit, not a kernel error.** The check also runs the official reference itself in float32 (`torch_f32` rows) and measures it against float64 the same way. In the no-decay case it fails by the same amount as our kernels (output 8.9 and 10.6, state 2.2 and 2.8). This is the base project's F3 again, where ggml's operator failed these cases against float64 like our kernels.
- **The angle state must be float64.** The angle state is a running sum of rotation angles over the whole sequence. During development, with it in fp32, the SISO main case failed at step 649 (`k_state` ratio 1.03): each step re-rounds the sum, and the error random-walks past the tolerance. The MIMO reference does not even wrap the angle into [0, 2π), so it grows to hundreds of radians, where one fp32 rounding is already ~1.5e-5 rad. Our kernel keeps it in float64 (32 numbers per head); its `angle_state` ratio is now ~1e-10 and `k_state` 0.015 (B3).
  - The official reference run in fp32 fails **every** case through the same drift (`k_state` ratio 1.7–3.6; its SISO `angle_state` ratio of 6e5 is an angle that fp32 and float64 wrap to opposite ends of [0, 2π)). So a straight fp32 port of the reference would not pass the pre-registered tolerance.
- **Run 1** (kept as `results/raw/check_mamba3-run1.csv` and `results/logs/check_mamba3-run1.log`) also failed one more row: the plain C++ kernel at MIMO, dt = 3 (output ratio 1.09; AVX2 passed at 0.42). Its output dot product added 128 products in one serial sum. It now uses `fmaf` and 8 partial sums, like the AVX2 lanes and the base project's plain C++ row, and passes at 0.42 (B4).

## F25. Stretch goal: the step as a ggml operator costs nothing (23 Nov)

- **What we built** (`kernel/m3ggml.cpp`): the Mamba-3 step as a ggml custom operator (`ggml_custom_4d`, `GGML_OP_CUSTOM`), one node per layer in a ggml graph on the CPU backend of llama.cpp b12286. ggml calls the node once per thread with the thread's index; the node splits the heads and calls the same per-head code as the direct kernel (`m3_range` in `kernel/mamba3.cpp`). The 4 states are tensors updated in place (the angle state as `GGML_TYPE_F64`); q, k, x, the per-head scalars and the angles are the other 5 sources. ggml allows 10 sources per node, so the fixed per-layer weights travel as the node's user data.
- **Correctness** (`bench/check_m3ggml.py`, `results/raw/check_m3ggml.csv`): over 1,000 steps with fresh inputs every step, the operator's output and all 4 states are **bit-identical** to the direct AVX2 kernel at every step, in 10 of 10 cases (rank 1 and 4; 1, 3, 4 and 8 threads at the 1.3b shape; and 8 heads in 2 groups). So it inherits the direct kernel's match with the float64 reference (F21).
- **Timing** (`results/raw/m3ggml.csv`, `results/summary/m3ggml.csv`; 1.3b shape, 1 and 4 threads, cache and DRAM, 3 repeats, 48 runs, every cell's CV at most 2.5%, no reruns):

| State | Threads | SISO: ggml ÷ direct | MIMO-4: ggml ÷ direct |
|---|---|---|---|
| cache | 1 | 0.97 | 1.04 |
| cache | 4 | 1.02 | 0.96 |
| DRAM | 1 | 0.95 | 0.94 |
| DRAM | 4 | 0.91 | 0.94 |

- **Reading:** running inside ggml's graph adds no measurable cost: within ±4% in cache, where the per-step graph and thread start-up would show most. From DRAM the operator is 5–9% *faster* than the direct call. We did not test why. One candidate is memory layout: ggml allocates every layer's state in one large, aligned backend buffer, while `ssm-bench` allocates each layer's state separately (the base project noted the 16-byte alignment of `ssm-bench`'s buffers as a possible bias, R-08). The F22 comparisons all use the direct call, so they are unaffected.

