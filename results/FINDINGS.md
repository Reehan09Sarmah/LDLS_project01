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

## F22. The answer: MIMO is nearly free when decode streams the state from DRAM, and about 2x slower in cache (23 Nov)

- **Setup** (`results/raw/mamba3.csv`, summary `results/summary/mamba3.csv`, figure `figures/mamba3.png`): our Mamba-2 fused step, Mamba-3 SISO and Mamba-3 MIMO rank 4, all AVX2 and in place, at the 130m, 1.3b and 2.7b layer shapes (d_state 128, head_dim 64), so all three hold **the same state** (2 MiB per layer at 1.3b). Threads 1, 2, 4 and 8, one per physical core; one layer's state reused (cache) or all layers' states cycled (DRAM, as in decode); 100 warm-up and 1,000 timed steps; 3 repeats. 220 runs: every one of the 72 cells has a CV under 5% (largest 4.7%), so no spread reruns were needed. Three cells had a repeat run again for swap activity; one of them was flagged in all 3 attempts (B6).
- **Work per step** (pre-registered, `results/predictions/mamba3_work.csv`): per state element Mamba-2 does 5 FLOPs, SISO 7 and MIMO rank 4 25, and all three read and write the same 8 bytes. MIMO's arithmetic intensity is 2.7 FLOP/byte against SISO's 0.85.

| State | Threads | Mamba-2 (µs) | SISO (µs) | MIMO-4 (µs) | MIMO ÷ SISO (130m / 1.3b / 2.7b) | Predicted MIMO ÷ SISO |
|---|---|---|---|---|---|---|
| DRAM | 1 | 315 | 367 | 502 | 1.37 / 1.37 / 1.39 | 1.14 |
| DRAM | 2 | 233 | 234 | 282 | 1.22 / 1.20 / 1.20 | 1.14 |
| DRAM | 4 | 221 | 242 | 261 | **1.07 / 1.08 / 1.11** | 1.14 |
| DRAM | 8 | 246 | 258 | 282 | 1.10 / 1.09 / 1.09 | 1.14 |
| cache | 4 | 13.9 | 54.8 | 106 | 1.97 / 1.92 / 1.93 | 2.5–2.9 |

(Times are per layer step at the 1.3b shape.)

- **DRAM, 4 or more cores: MIMO costs 7–11% more than SISO.** The prediction, logged before any Mamba-3 timing (`results/predictions/mamba3_time-bonus.csv`), was 14%. Measured MIMO time is 0.98–1.00x its predicted time at 4 threads, and all three variants move 18.3–19.7 GB/s, the same as STREAM Triad here (19.3 GB/s). The step waits on memory, so MIMO's 3.6x FLOPs hide behind the state reads; what it adds is mostly its larger k and v states (rank 4) and its MIMO weights.
- **DRAM, 1–2 cores: the extra compute starts to show** (1.37x on one core, 1.20x on two). On one core MIMO runs at 27 GFLOP/s, far below the 125 GFLOP/s FMA peak of a core, because of its per-head angle math and scalar work (F23); it takes 1.83x its memory-bound predicted time, so even from DRAM one core is compute-bound.
- **Cache: MIMO is about 2x slower than SISO** (1.82–2.03x over all thread counts and shapes). With the state in cache, the step is limited by compute, so MIMO's extra FLOPs cost time. The measured ratio is below the predicted 2.5x because SISO also pays a fixed per-head cost that the prediction gave no time (F23).
- **Answer to the bonus question:** on this laptop CPU, MIMO's extra compute comes at little cost in decode, where every layer's state comes from DRAM: 7–11% over SISO at 4–8 cores, close to the 14% we predicted from the roofline. It is not free on 1–2 cores (20–39%) or when the state fits in cache (about 2x), where the step is compute-bound.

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
- **What this means for the answer:** the fixed angle cost is the same for SISO and MIMO, so it dilutes the cache ratio (2x measured, 3.1x without it). It hides in DRAM, where both are memory-bound.

## F24. The roofs of the Ryzen 7 4800H (23 Nov)

- `results/raw/bonus-roof.csv`, `bonus-stream.csv`; summaries `results/summary/bonus_roof_read.csv`, `bonus_roof_fma.csv`, `bonus_stream.csv`. Same benchmarks and rules as the base project's `roof` and `stream` stages, at 1, 2, 4 and 8 threads, one per physical core.
- **4 threads:** read-only bandwidth 32.0 GB/s from DRAM, 52.8 GB/s with 2 MiB per thread (an 8 MiB working set spills the 4 MiB L3 of the core complex the 4 threads share), 432 GB/s with 512 KiB per thread (one 1.3b layer state split over 4 cores, in L2); STREAM Triad 19.3 GB/s as STREAM counts it; AVX2 FMA peak 542 GFLOP/s (125 per core).
- The intensity ridge is ~17 FLOP/byte from DRAM and ~1.3 FLOP/byte from L2, so all three steps (0.6–2.7 FLOP/byte) are memory-bound from DRAM, and MIMO is the only one past the ridge in cache.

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

## Bonus deviations

Logged in `results/logs/preregistration.log` before the runs they affect: B1, B2, B7 and the ggml-operator timing (F25). Found or changed after data were seen: B3–B6, B8 and B9; none changes raw data.

- **B1. A different machine.** The bonus ran on an AMD Ryzen 7 4800H, not the base project's i7-7700HQ. Its roofs were measured again (F24). The prediction's work counts were pre-registered on 23 Nov 14:14 from the base project's roofs (`mamba3_time.csv`, kept); its times were recomputed with this machine's roofs and logged at 16:41:31, after the roof and STREAM runs and before any Mamba-3 timing (`mamba3_time-bonus.csv`).
- **B2. Pinning and health on AMD.** On this CPU, logical CPUs 0 and 1 are the two threads of one core, so `bench/run.py` now pins one thread per physical core from the CPU topology (the Intel laptop's pinning is unchanged). `bench/health.py` reads the k10temp sensor and the `ADP0` adapter. AMD has no thermal-throttle counters, so the `throttle` column is 0 by construction here. 8 threads means 8 physical cores here, not SMT.
- **B3. The angle state is float64** (F21), changed during development after the fp32 version failed. It adds 256 bytes per head per step that the pre-registered work count does not include (under 0.4% at 1.3b).
- **B4. The plain C++ row uses `fmaf` and 8 partial sums** after correctness run 1 (F21).
- **B5. The `torch_f32` rows** (the official reference run in fp32) were added to the check after run 1, as a diagnostic. They replace no data.
- **B6. Hygiene.** Steam, Discord, the browser, a phone-link agent and a download manager were closed, and `avahi-daemon` (about half a core of network discovery) was stopped for the timing runs. Every run carries the `load` flag (the 1-minute load average includes the previous run and the session that ran the measurements), which is recorded but never rerun, as in the base project. Three Mamba-3 runs and one roof run were repeated for swap activity. One cell (130m, DRAM, Mamba-2 step, 8 threads, repeat 0) was swap-flagged in all 3 attempts, so its last attempt is reported with the flag, as the base rules say.
- **B7. A bug in our runner** wrote the bonus STREAM rows to `results/raw/triad.csv`; the file and its run logs were renamed to `bonus-stream` and the bonus canary rows were moved from `canary.csv` to `bonus-canary.csv`, all before any Mamba-3 timing (logged at 16:40). No measurement changed.
- **B8. The overhead breakdown (F23)** was added after the data were seen. It uses throwaway rebuilds of the kernel and replaces no data.
- **B9. Not done:**
  - the perf profile and memory-controller counts of the base project (`bench/perfrun.py`): `perf` is not installed on this machine and the Ryzen has no `uncore_imc` counters, so the bonus DRAM traffic is inferred from the measured time and the counted bytes, not measured.
  - The stretch goal is done (F25); the operator is not wired into a Mamba-3 model, since llama.cpp has no Mamba-3 architecture.
