Findings of the Mamba-3 bonus. The base project's findings F1–F20 are on the `main` branch.

# Bonus: Mamba-3 decode step on CPU (23 Nov 2026)

The bonus asks whether MIMO's extra compute slows a Mamba-3 decode step on CPU. These checks ran on an **AMD Ryzen 7 4800H** (8 cores, 16 threads, AVX2 and FMA, no AVX-512, two 4 MiB L3 caches, CachyOS, gcc 16.2.1). We measured bandwidth and compute ceilings on this laptop (F24). References B1–B9 point to the bonus deviations at the end.

## F21. Correctness against the official reference (23 Nov)

- **What was checked** (`bench/check_mamba3.py`, `results/raw/check_mamba3.csv`):
  - our plain C++ and AVX2 kernels (`kernel/mamba3.cpp`), each at SISO (rank 1) and MIMO (rank 4), against `mamba3_siso_step_ref` and `mamba3_MIMO_step_ref` from state-spaces/mamba e9594ce1, copied unchanged into `bench/ref_mamba3.py`. The checker supplies float64 inputs and passes the returned state into the next step. Both reference functions cast the incoming SSM state to float32 on every call, so `torch_f64` denotes a mixed-precision baseline;
  - 1,000 decode steps per case with fresh random inputs each step; every step compares `out`, `ssm_state`, `angle_state`, `k_state` and `v_state` with the tolerance pre-registered on 11 Nov in `config/check.json` (`bonus_vs_torch_f64`: atol 1e-5, rtol 1e-4);
  - cases: the 130m, 1.3b and 2.7b layer shapes and 12 edge cases per rank (d_state 100, head_dim 63, 2 groups, dt 1 and 3, decay a = −50 and −1e-6, subnormal inputs, unaligned buffers, 64 heads on 3 threads, 2 heads on 4 threads, zero initial state), plus identical bytes at 1, 2, 4 and 8 threads (E11), on a repeat (E12) and in the no-AVX2 build (E17).
- **Result.** Plain C++ and AVX2 each passed 28 of 30 independent reference cases. Each implementation also passed both no-AVX2 fallback checks and all four self-checks for thread invariance and repeat determinism, for a total of 34 of 36 checks. The two failures were the near-zero-decay case (a = −1e-6) at rank 1 and rank 4. Maximum error-to-tolerance ratios were 8.5 and 11.1 for the output and 2.0 and 2.2 for the SSM state.
- **Fp32-input diagnostic.** The checker also supplies float32 inputs to the same references (`torch_f32` rows) and compares the results with the mixed-precision baseline. The near-zero-decay cases showed similar error-to-tolerance ratios (output 8.9 and 10.6, state 2.2 and 2.8). Near-zero decay allows rounding differences to persist across updates, which is consistent with these results for the tested arithmetic.
- **Angle-state precision.** The angle state is a running sum of rotation angles over the whole sequence. During development, with it in fp32, the SISO main case failed at step 649 (`k_state` ratio 1.03) as repeated rounding accumulated. The unwrapped angle in the MIMO reference grows to hundreds of radians, where one fp32 rounding is about 1.5e-5 rad. Our kernel keeps the angle state in float64 (32 numbers per head). Its `angle_state` ratio is about 1e-10 and its `k_state` ratio is 0.015 (B3).
  - The fp32-input reference exceeded the tolerance in every case. Its `k_state` ratios are 1.7–3.6. The SISO `angle_state` ratio of 6e5 comes from an angle that the two input precisions wrap to opposite ends of [0, 2π).
- **Run 1** (kept as `results/raw/check_mamba3-run1.csv` and `results/logs/check_mamba3-run1.log`) also failed one more row: the plain C++ kernel at MIMO, dt = 3 (output ratio 1.09; AVX2 passed at 0.42). Its output dot product added 128 products in one serial sum. It now uses `fmaf` and 8 partial sums, like the AVX2 lanes and the base project's plain C++ row, and passes at 0.42 (B4).

## F22. MIMO costs 7–11% more at 4–8 cores with a large working set (23 Nov)

- **Setup** (`results/raw/mamba3.csv`, summary `results/summary/mamba3.csv`, figure `figures/mamba3.png`). We measured our Mamba-2 fused step, Mamba-3 SISO and Mamba-3 MIMO rank 4, all AVX2 and in place, at the 130m, 1.3b and 2.7b layer shapes (d_state 128, head_dim 64). The main SSM state is the same size for all three (2 MiB per layer at 1.3b). We used 1, 2, 4 and 8 threads, one per physical core. The benchmark either reused one layer's state (cache) or cycled through a large working set of layer states (DRAM). Each run used 100 warm-up and 1,000 timed steps, with 3 repeats planned per cell. The raw file contains 220 runs, including retries. All complete cells have a CV below 5%. One Mamba-2 cell lacks a third eligible repeat after all attempts for that repeat were swap-flagged (B6).
- **Work per step** (pre-registered, `results/predictions/mamba3_work.csv`): per state element Mamba-2 does 5 FLOPs, SISO 7 and MIMO rank 4 25, and all three read and write the same 8 bytes. MIMO's arithmetic intensity is 2.7 FLOP/byte against SISO's 0.85.

| State | Threads | Mamba-2 (µs) | SISO (µs) | MIMO-4 (µs) | MIMO ÷ SISO (130m / 1.3b / 2.7b) | Predicted MIMO ÷ SISO |
|---|---|---|---|---|---|---|
| DRAM | 1 | 315 | 367 | 502 | 1.37 / 1.37 / 1.39 | 1.14 |
| DRAM | 2 | 233 | 234 | 282 | 1.22 / 1.20 / 1.20 | 1.14 |
| DRAM | 4 | 221 | 242 | 261 | **1.07 / 1.08 / 1.11** | 1.14 |
| DRAM | 8 | 246 | 258 | 282 | 1.10 / 1.09 / 1.09 | 1.14 |
| cache | 4 | 13.9 | 54.8 | 106 | 1.97 / 1.92 / 1.93 | 2.5–2.9 |

(Times are per layer step at the 1.3b shape.)

- **DRAM, 4–8 cores.** MIMO takes 7–11% longer than SISO. The roofline prediction before Mamba-3 timing was 14% (`results/predictions/mamba3_time-bonus.csv`). Measured MIMO time is 0.98–1.00× its predicted time at 4 threads. Dividing the estimated bytes per step by measured time gives 18.3–19.7 GB/s at 4 threads, near STREAM Triad's 19.3 GB/s. These results are consistent with a bandwidth limit despite MIMO's 3.6× higher FLOP count. The traffic estimate includes MIMO's larger k and v states and its MIMO weights.
- **DRAM, 1–2 cores.** MIMO takes 20–39% longer than SISO. On one core, MIMO delivers about 27 GFLOP/s based on its modeled FLOP count, below the core's 125 GFLOP/s FMA peak. It takes 1.83× the bandwidth-based predicted time. Together with the angle timing probes (F23), these results suggest that computation matters more at this core count.
- **Cache: MIMO is about 2x slower than SISO** (1.82–2.03x over all thread counts and shapes). With the state in cache, the step is limited by compute, so MIMO's extra FLOPs cost time. The measured ratio is below the predicted 2.5x because SISO also pays a fixed per-head cost that the prediction gave no time (F23).

## F23. Where SISO's time goes in cache: the per-head angle math (23 Nov, after the data were seen)

- **The puzzle:** in cache, SISO is 3.6–4.0x slower than our Mamba-2 step at 1–4 threads (54.8 against 13.9 µs at 4 threads, 1.3b), though it does only 7 FLOPs per element against 5, and it ran 4.4–7.8x its predicted time (all shapes and thread counts).
- **Fixed cost per head:** timing SISO at head_dim 32, 64 and 128 (1 thread, 64 heads) gives about 120 µs per step that does not grow with head_dim, about 1.9 µs per head; the Mamba-2 step has none.
- **Breakdown** (`scripts/mamba3_overhead.sh`, `results/raw/mamba3_overhead.csv`; the kernel rebuilt with parts of the per-head angle math removed, as timing probes only; 1 thread, 1.3b, cache, mean of 3, spread ≤ 5 µs):

| Variant | SISO (µs) | MIMO-4 (µs) |
|---|---|---|
| full kernel | 219.2 | 422.7 |
| without cos/sin | 135.8 | 343.5 |
| without tanh | 160.2 | 362.7 |
| without any angle math | 99.8 | 312.4 |
| Mamba-2 fused step | 56.4 | |

- **Reading:** the data-dependent rotation needs tanh, cos and sin for 32 angles per head per step, about 6,000 float64 transcendental calls per 1.3b step. They take ~120 µs of SISO's 219 and ~110 of MIMO's 423. Without them MIMO costs 3.1x SISO (312 against 100 µs), close to its 3.6x FLOPs, and SISO costs 1.8x the Mamba-2 step.
- **Can they be made fp32?** We tried keeping the angle sum in float64 and computing tanh, cos and sin in fp32 after a float64 range reduction. It was 1.5x faster (145 against 219 µs) but failed the dt = 3 cases (SISO `angle_state` ratio 1.02 and `k_state` 1.77; MIMO state 6.3): at dt = 3 each step adds up to 9 rad, and fp32 tanh's relative error on that increment accumulates over 1,000 steps. So we kept the measured kernel, which passes. A faster version would need cos and sin in fp32 but tanh in float64 (about 40 µs saved), or a vectorised float64 tanh; we did not measure either.
- **Effect on the cache ratio.** The angle costs are similar for SISO and MIMO. In the single-core cache timing probe, removing this work raised the MIMO-to-SISO time ratio from about 2× to 3.1×.

## F24. The roofs of the Ryzen 7 4800H (23 Nov)

- `results/raw/bonus-roof.csv`, `bonus-stream.csv`; summaries `results/summary/bonus_roof_read.csv`, `bonus_roof_fma.csv`, `bonus_stream.csv`. Same benchmarks and rules as the base project's `roof` and `stream` stages, at 1, 2, 4 and 8 threads, one per physical core.
- **4 threads:** read-only bandwidth 32.0 GB/s from DRAM, 52.8 GB/s with 2 MiB per thread (an 8 MiB working set spills the 4 MiB L3 of the core complex the 4 threads share), 432 GB/s with 512 KiB per thread (one 1.3b layer state split over 4 cores, in L2); STREAM Triad 19.3 GB/s as STREAM counts it; AVX2 FMA peak 542 GFLOP/s (125 per core).
- The 4-thread roofline's crossover is about 17 FLOP/byte with the STREAM roof and 1.3 FLOP/byte with the L2 roof. The modeled intensities of all three steps (0.6–2.7 FLOP/byte) fall below the STREAM crossover. Only MIMO falls above the L2 crossover.

## F25. Stretch goal: the step as a ggml operator costs nothing (23 Nov)

- **What we built** (`kernel/m3ggml.cpp`): the Mamba-3 step as a ggml custom operator (`ggml_custom_4d`, `GGML_OP_CUSTOM`), one node per layer in a ggml graph on the CPU backend of llama.cpp b12286. ggml calls the node once per thread with the thread's index; the node splits the heads and calls the same per-head code as the direct kernel (`m3_range` in `kernel/mamba3.cpp`). The 4 states are tensors updated in place (the angle state as `GGML_TYPE_F64`); q, k, x, the per-head scalars and the angles are the other 5 sources. ggml allows 10 sources per node, so the fixed per-layer weights travel as the node's user data.
- **Correctness** (`bench/check_m3ggml.py`, `results/raw/check_m3ggml.csv`). Over 1,000 steps with fresh inputs every step, the operator's output and all 4 states are **bit-identical** to the direct AVX2 kernel at every step, in 10 of 10 cases (rank 1 and 4, 1, 3, 4 and 8 threads at the 1.3b shape, and 8 heads in 2 groups). F21 reports the direct kernel's results against the official references.
- **Timing** (`results/raw/m3ggml.csv`, `results/summary/m3ggml.csv`; 1.3b shape, 1 and 4 threads, cache and DRAM, 3 repeats, 48 runs, every cell's CV at most 2.5%, no reruns):

| State | Threads | SISO: ggml ÷ direct | MIMO-4: ggml ÷ direct |
|---|---|---|---|
| cache | 1 | 0.97 | 1.04 |
| cache | 4 | 1.02 | 0.96 |
| DRAM | 1 | 0.95 | 0.94 |
| DRAM | 4 | 0.91 | 0.94 |

- **Reading:** running inside ggml's graph adds no measurable cost: within ±4% in cache, where the per-step graph and thread start-up would show most. From DRAM the operator is 5–9% *faster* than the direct call. We did not test why. One candidate is memory layout: ggml allocates every layer's state in one large, aligned backend buffer, while `ssm-bench` allocates each layer's state separately (the base project noted the 16-byte alignment of `ssm-bench`'s buffers as a possible bias, R-08). The F22 comparisons all use the direct call, so they are unaffected.

## Bonus deviations

Logged in `results/logs/preregistration.log` before the runs they affect: B1, B2, B7 and the ggml-operator timing (F25). Found or changed after data were seen: B3–B6, B8 and B9; none changes raw data.

- **B1. A different machine.** The bonus ran on an AMD Ryzen 7 4800H, not the base project's i7-7700HQ. Its roofs were measured again (F24). The prediction's work counts were pre-registered on 23 Nov 14:14 from the base project's roofs (`mamba3_time.csv`, kept); its times were recomputed with this machine's roofs and logged at 16:41:31, after the roof and STREAM runs and before any Mamba-3 timing (`mamba3_time-bonus.csv`).
- **B2. Pinning and health on AMD.** On this CPU, logical CPUs 0 and 1 are the two threads of one core, so `bench/run.py` now pins one thread per physical core from the CPU topology (the Intel laptop's pinning is unchanged). `bench/health.py` reads the k10temp sensor and the `ADP0` adapter. AMD has no thermal-throttle counters, so the `throttle` column is 0 by construction here. 8 threads means 8 physical cores here, not SMT.
- **B3. The angle state is float64** (F21), changed during development after the fp32 version failed. It adds 256 bytes per head per step that the pre-registered work count does not include (under 0.4% at 1.3b).
- **B4. The plain C++ row uses `fmaf` and 8 partial sums** after correctness run 1 (F21).
- **B5. The `torch_f32` rows** (the official reference with float32 inputs) were added after run 1 as a diagnostic.
- **B6. Hygiene.** Steam, Discord, the browser, a phone-link agent and a download manager were closed, and `avahi-daemon` (about half a core of network discovery) was stopped for the timing runs. Every run carries the `load` flag, which reflects the 1-minute load average including the previous run and the measurement session. Three Mamba-3 runs and one roof run were repeated for swap activity. All three attempts for repeat 0 of the 130m, DRAM, 8-thread Mamba-2 cell were swap-flagged. The archived raw row retains the flag. The cell has two eligible repeats, so the three-repeat Mamba-2 comparison is incomplete there. The MIMO-to-SISO ratios use their own eligible repeats.
- **B7. A bug in our runner** wrote the bonus STREAM rows to `results/raw/triad.csv`; the file and its run logs were renamed to `bonus-stream` and the bonus canary rows were moved from `canary.csv` to `bonus-canary.csv`, all before any Mamba-3 timing (logged at 16:40). No measurement changed.
- **B8. The overhead breakdown (F23)** was added after the data were seen. It uses throwaway rebuilds of the kernel and replaces no data.
- **B9. Not done:**
  - The bonus used synthetic layer-step timings. Bandwidth estimates divide a modeled byte count by measured time, and we did not collect memory-controller counts or a perf profile on this laptop.
  - The stretch goal is done (F25); the operator is not wired into a Mamba-3 model, since llama.cpp has no Mamba-3 architecture.


## F26. Verification after the bonus review, 27 Nov 2026

The Project 1 PDF bonus steps 3 and 4 require 1,000-step comparisons under a stated tolerance. The complete rerun is saved in `results/verification/check_mamba3_full.csv`, with its log alongside it. Each C++ implementation passes 28 of 30 independent cases against both the unchanged official mixed-precision reference and the separately identified full-float64 diagnostic. Both near-zero-decay cases still exceed the frozen tolerance. All fallback-build comparisons and all eight self-check rows pass. The checker exits with status 1 for the remaining implementation failures. Its 120/128 implementation-row result counts both references and the fallback comparisons.

The official float32-input precision control fails all 30 cases against the official float64-input path. The official mixed-precision path passes 28/30 comparisons against the full-float64 diagnostic. These controls are reported separately from kernel pass counts. The float64 diagnostic was cross-checked against a minimally adapted official recurrence for both ranks and grouped heads over 20 steps.

The graph wrapper passes all ten 1,000-step checks, saved in `results/verification/check_m3ggml-20261127-051550-781604.csv`. Native and fallback libraries build successfully. All four overhead variants build and link after adding the missing graph-wrapper source. Historical overhead timing numbers remain measurements from the Ryzen laptop; this review verified the builds without collecting replacement timings.

The analysis masks the incomplete 130m, eight-thread, DRAM Mamba-2 cell and writes the excluded selected attempt to `results/summary/mamba3_excluded.csv`. The other 71 cell timings and every MIMO/SISO ratio match the archived summary. Raw measurements remain preserved.

Fresh timing sessions use isolated folders. Resume checks the source snapshot, configuration, executables, linked ggml libraries and machine identity. Prediction inputs are bound to the generated roof summaries. The regression tests check fresh/resume behavior, overwrite refusal, changed identity, and nonfinite comparisons. The fixture pipeline exercises actual prediction, analysis and plotting with archived measurements; it is a workflow test. A new hardware timing session has not been performed.

The report and slides were rebuilt and visually inspected at two pages and five slides. Their wording now identifies the mixed-precision baseline, separates independent reference cases from self-checks, states the unresolved tolerance failures, and limits the performance conclusion to the measured working sets.
