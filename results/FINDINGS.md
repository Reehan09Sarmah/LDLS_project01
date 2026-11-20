# Findings log

Dated notes, written as results arrive. Each entry names the files that support it. Numbers here are copied from those files; the report regenerates them from the CSVs.

IDs such as R-01, N-01, P-01 and V-01 refer to the team's internal review notes, which are not part of this repository. Each corrected sentence states its correction in full.

## F1. ggml's compiled arithmetic differs from its source (12 Nov 2026, 00:00)

- **Source:** `ggml_compute_forward_ssm_scan_f32` writes the Mamba-2 state update as two multiplies and an add: `s*dA` and `B*x_dt` as separate `GGML_F32_VEC_MUL` calls, then `GGML_F32_VEC_ADD`.
- **Compiled code:** `libggml-cpu.so` is built with `-O3 -march=native` and no `-ffp-contract` flag, so GCC's default contraction applies. The disassembly shows one `vmulps` (for `B*x_dt`, with `ymm5` = broadcast `x_dt`) followed by `vfmadd231ps` with `ymm3` = broadcast `dA`. The state is therefore computed as `fma(s, dA, round(B*x_dt))`. The scalar tail of the loop does the same (`vmulss`, then `vfmadd231ss`).
- **Consequence:** a kernel written from the source (two multiplies and an add) differs from ggml in the last bit. Our kernels mirror the compiled arithmetic, and they are compiled with `-ffp-contract=off`, so the order is set explicitly by the code.
- **Evidence:**
  - The disassembly of `ggml_compute_forward_ssm_scan` is saved in `results/env/ggml_ssm_scan.asm.txt`. The multiply-add sequence starts at address `0xd74b0`, line 440 of that file.
  - llama.cpp's build flags are in `results/env/build_info.txt`, and our kernels' flags are in `results/env/kernel_build.txt`.
  - Corrected on 13 Nov (review finding R-22): this entry used to point only to `kernel_build.txt`, which holds no disassembly.

## F2. Correctness run 1: the sequential scalar sum failed the pre-registered ggml tolerance (12 Nov, 00:45)

- **Run 1 kernels:** our plain C++ kernel summed `y` sequentially over the 128 state elements. The SIMD kernels used ggml's 4 × 8-lane order.
- **Result against ggml** (atol 1e-6, rtol 1e-5, every element, every step, 1,000 steps):
  - The state was bit-identical for every kernel in all 22 cases, the scalar one included.
  - The output `y` of the AVX2, two-row and fused kernels in `libssm.so` was bit-identical in all cases.
  - The scalar kernel's `y` failed in 21 of 22 cases, with a worst ratio of 28.6 (case E06, A ≈ 0). The cause is summation order: where `y` is near zero because terms cancel, a different order of the same 128 products exceeds the strict tolerance.
  - In the build without AVX2 (E17), all four variants fall back to the scalar code, so all four failed there in run 1, in the same way. This line was added on 13 Nov (review finding R-22).
- **Action:** the tolerance was not changed. The scalar kernel was rewritten to add the products in ggml's lane order (32 accumulators, then the same pairwise reduction). The run 1 files are kept.
- **Evidence:** `results/raw/check-run1.csv`, `results/logs/check-run1.log`, `results/logs/ssm-run1.cpp` (run 1 kernel source).

## F3. Against float64, ggml itself exceeds the pre-registered tolerance in 3 hard cases (run 1)

- **Tolerance:** atol 1e-5, rtol 1e-4 against the official PyTorch reference run in float64.
- **Passing cases:** ggml passes in 19 of 22 cases. In the real model shapes its worst ratio is about 0.11, roughly a 9× margin.
- **Failing cases** (ggml, and our bit-identical kernels with it):

| Case | Worst ratio on y | Worst ratio on the state | First failing step |
|---|---|---|---|
| E05, dt = 19.99 | 1.15 | — | 64 |
| E05, dt = 30 | 1.05 | — | 64 |
| E06, A = −1e-6 (no decay) | 8.07 | 1.94 | 149 |

- **Reading:**
  - Very large step sizes and no decay are the regimes where fp32 rounding builds up.
  - Near the softplus switch the verdict is borderline (added 13 Nov; `results/raw/check.csv`, run 2): dt = 19.99, 20.0 and 20.01 give similar largest errors on y (3.4–4.2 × 10⁻⁵), yet 19.99 fails (ratio 1.15) while 20.0 and 20.01 pass (0.89 and 0.88). A case fails when its largest error falls where y is near zero, so that the absolute tolerance of 10⁻⁵ dominates.
  - Our kernels match ggml bit-for-bit, so this error belongs to the fp32 operator, not to our code.
  - The verdict stands as a failure of the pre-registered accuracy criterion in these cases.
- **Evidence:** `results/raw/check-run1.csv` (rows with ref = `torch_f64`).

## F4. Platform behaviour seen during setup (not measurements)

- **Throttle counters:** they climb quickly under heavy all-core load. By about 2.6 h of uptime there were about 60,000 package throttle events per CPU; `*_total_time_ms` stays at 0 on this kernel. Whether they also climb under light 4-thread runs is to be tested before the sweeps.
- **Temperature:** the package reached 84–86 °C while the correctness check and the model conversion ran together.
- **Swap:** 3.9 GiB was in use after the model conversion and the browser.
- **perf:** with `perf_event_paranoid` = −1, the `uncore_imc` data-read and data-write counters and the core counters work. A 1 s system-wide test read 10.6 GiB and wrote 5.2 GiB while background jobs ran.

## F5. Correctness run 2: every kernel matches ggml (12 Nov, 01:05)

After the scalar kernel was rewritten to add the products in ggml's lane order:
- **Against ggml:** 92 of 92 rows pass, covering all four kernels and the no-AVX2 build.
- **Against float64:** 100 of 115 rows pass. The only failures are the 3 hard cases of F3, and they hit ggml and every one of our kernels identically.
- **Thread invariance and repeat determinism:** 10 of 10 pass.

Evidence: `results/raw/check.csv`, `results/logs/check.log`.

## F6. Real inputs: bit-identical to llama.cpp inside the model (E16; 12 Nov, 17:42)

- **Capture:** `tools/capture.cpp` ran mamba2-1.3b Q4_K_M in llama.cpp at 4 threads. The prompt was "The history of the city", followed by 64 greedy decode steps. Through llama.cpp's evaluation callback, it recorded the real `SSM_SCAN` inputs and outputs of layers 0, 24 and 47 at every decode step.
- **Replay** (`bench/replay.py`): starting from the recorded state, the inputs were fed to our standalone ggml harness and to all four of our kernels.
- **Result:** all 15 rows (3 layers × 5 implementations) reproduce llama.cpp's in-model output `y` at every step, and the final state, bit-for-bit.
- **Sample output:** the generated text is coherent ("…the city of St. Louis, Missouri, is a fascinating one…"). The token IDs are saved.

Evidence: `results/raw/replay.csv`, `results/raw/capture/meta.json`, `results/raw/capture/generated.txt`. The `layer*.bin` files are regenerated by `build/capture` and are not committed.

## F7. Platform and tooling facts found on 12 Nov

- **Clock and power mode:** a reboot resets the power mode to `balance_performance` and `perf_event_paranoid` to its default. Both must be set again after every restart.
- **llama-bench flag:** in llama.cpp b12286, the memory-mapping flag is `-lm/--load-mode`; the old `-mmp` no longer exists. The six failed laptop reference attempts are kept in `results/raw/reference-failed-mmp-flag.csv`.
- **Course account QOS on PARAM Rudra** (`aicte_qip`): 5 minutes, 4 CPUs, 1 node and 2 jobs per user. The compute nodes have no C headers.
- **GGUF availability** (added 13 Nov):
  - The PDF asks teams to check on the first day whether a GGUF file exists for their model. That check was not recorded.
  - On 13 Nov a web search found no GGUF file of `state-spaces/mamba2-1.3b` on Hugging Face, only GGUF files of Mamba-1 models and a 4-bit MLX build of mamba2-1.3b.
  - So we converted the official weights with llama.cpp's converter, as the PDF's step 2 allows ("download or convert").

## F8. Sustained load throttles this laptop in every run (12 Nov, 17:45–18:08)

- **Evidence:** all 12 laptop reference attempts (Llama-3.2-1B Q4_K_M, 4 threads; pp512 and tg128, flash attention on and off; 17:45–17:48) recorded throttle events and carry the `throttle` flag (`results/raw/reference.csv`).
  - Events per run: 460 to 18,476, or 29 to 983 per second. 11 of the 12 runs had at least 6,550.
  - Mean sampled core frequency per run: 2.97–3.41 GHz. The lowest single samples were 1.48–3.40 GHz.
  - Peak sampled package temperature: 83–87 °C. The core-level peaks are faster than the 0.5 s sampling.
  - pp512 with flash attention on fell from 131.2 to 127.5 to 113.8 tokens/s over three consecutive attempts as the laptop heated.
  - Corrected on 13 Nov: this entry, and the reason logged for deviation 1 at 18:08 in `results/logs/preregistration.log`, said "all 9 completed attempts", "more than 10,000 per run, about 800 per second", "the lowest sample was 2.86 GHz" and "86 °C". All 12 attempts had finished by 17:48, and the figures above are read from `results/raw/reference.csv`. The pre-registration log is append-only, so it keeps the old wording. The decision does not change: every attempt was throttle-flagged.
- **Contrast:** the light 4-thread probe at 04:39 (a kernel in cache, 4.5 s) did not throttle. The throttling comes from sustained AVX2 compute, not from any load at all.
- **Consequence:** reruns cannot produce unthrottled results on this hardware. See deviation 1 below.

## F9. First kernel sweep: the spread rule and its reruns (12 Nov, 21:30–22:30)

- **Spread:** in the first sweep, 137 of 300 cells had a CV above 5% over their 3 repeats: 90 of 150 in cache and 47 of 150 in DRAM.
- **Rule:** the spread rule was logged at 21:33:54, before any rerun. Round 1 reruns every cell above 5% as a whole cell; round 2 reruns the cells still above 5%. The last round is reported, nothing is dropped, and a cell still above 5% gets the flag `cv`.
- **Result:** round 1 reran 137 cells and round 2 reran 42. Afterwards 10 cells remained above 5%: 6 in cache and 4 in DRAM at 8 threads.
- **A shift we noticed:** the rerun cells came out at 0.80× (cache) and 0.85× (DRAM) of their first-sweep means. The canary median was 41.5 µs/step during the first sweep and 33.2 µs/step during the reruns. This led to sweep 2 (F11).
- **Evidence:** `results/raw/kernel.csv`, `results/raw/kernel-rerun.csv`, `results/logs/day6.log`, `results/logs/preregistration.log`.

## F10. The ggml scan alone is slower than scan plus copy in DRAM, as predicted

- **Observation:** in the reported data, the ggml scan alone is slower than the same scan followed by the copy in 12 of 25 DRAM cells, by 1.10–1.27×. All are at the 130m, 370m and 780m shapes, with the largest gap at mamba2-370m on 4 threads. Every one of these cells has a CV below 5% (at most 3.6% for the scan and 4.8% for scan plus copy), so this is not noise.
- **Explanation (pre-registered):** with nothing consuming it, each layer's scan output gets its own buffer. That costs three passes through DRAM: read, write-allocate and write-back. With the copy, one output buffer is reused across layers. So the scan's output pass stays in cache, and only two passes go through DRAM.
- **Measured traffic at the 1.3b shape:** 3.86 S per step for the scan alone and 3.35 S for scan plus copy (F13).
- **Consequence:** the fair baseline for our fused kernel is the scan plus copy, which is what llama.cpp runs. A comparison with the scan alone would compare unequal work.
- **Evidence:** `results/summary/kernel.csv`, `results/summary/dram_traffic.csv`.

## F11. Sweep 2 reproduces sweep 1, so the reason given for it did not hold (12 Nov 22:39 – 13 Nov 00:21)

- **Design:** logged at 22:38:12, before any sweep-2 data existed. Sweep 2 used the same grid, commands, seeds, order and health rules as sweep 1. Sweep 2 with its spread reruns is the reported kernel data.
- **The stated reason:** the canary and the reruns suggested that the first sweep was about 20% slow, possibly because a desktop app ran in the background until 19:46.
- **Result, sweep 2 without its reruns** (900 runs, no rerun flags):
  - **Same speeds as sweep 1:** over all 300 cells, the median ratio of cell means (sweep 2 ÷ sweep 1) is 0.97 in cache and 0.97 in DRAM. The background app did not slow sweep 1 in any way we can see.
  - **DRAM is steadier:** 27 of 150 DRAM cells are above 5%, against 47 in sweep 1.
  - **Cache is not steadier:** 111 of 150 cache cells are above 5%, against 90 in sweep 1.
- **Reruns:** round 1 reran 138 cells and round 2 reran 74. In the reported data, 51 of 300 cells keep the `cv` flag: 50 in cache (8 at 1 thread, 4 at 2, 9 at 3, 11 at 4 and 18 at 8) and 1 in DRAM at 8 threads.
- **Why the first-sweep reruns were faster:** not established. They ran right after the model stage, at a lower load average and temperature. But the heat check (F12) shows that heat and recent load do not explain slow cache runs.
- **Checks added after seeing these data:** the fastest run per cell, and sweep 2 without its reruns. In sweep 2 without reruns, all variants of a cell group were measured side by side under the same conditions.
- **The headline holds in the reported data and in both checks, but not in every cell of sweep 1.** The table gives the speed-up of fused over ggml scan plus copy, over the 25 (shape, threads) cells per residency.
  - Corrected on 13 Nov (review finding R-04): this line used to say the headline holds in every version.

| Residency | Reported | Sweep 2 alone | Fastest run | Sweep 1 (with its reruns) |
|---|---|---|---|---|
| Cache | 2.02–4.91× (median 2.53) | 2.13–4.24× (2.53) | 2.06–4.19× (2.45) | 1.83–6.30× (2.51) |
| DRAM | 1.14–1.95× (median 1.48) | 1.17–1.95× (1.48) | 1.17–1.95× (1.46) | 0.73–2.09× (1.53) |

- **Where it does not hold:** in sweep 1 with its reruns, fused was slower than scan plus copy in 3 of 25 DRAM cells:

  | Shape | Threads | Speed-up |
  |---|---|---|
  | mamba2-370m | 3 | 0.97× |
  | mamba2-370m | 8 | 0.73× |
  | mamba2-780m | 4 | 0.95× |

- **Which figure applies to the model** (added 13 Nov):
  - In the model, every layer's state comes from DRAM, so the DRAM row is the relevant one: 1.14–1.95×, median 1.48×. At the 1.3b shape on 4 threads it is 1.48× in the reported data and in sweep 2 alone, and 1.46× in the fastest runs.
  - The cache figures are less certain. At the 1.3b shape on 4 threads, the reported 3.52× falls to 2.41× in the fastest-run check; at 2.7b, 4.78× falls to 3.17× (`results/summary/kernel_speedup.csv`). The scan-plus-copy cell at 1.3b has a CV of 26%.
- **In the reported data:**
  - fused is faster in all 50 cells;
  - every fused repeat is faster than every scan-plus-copy repeat;
  - even the fastest scan-plus-copy repeat takes at least 1.04× as long as the slowest fused repeat (`results/summary/fused_separation.csv`). The wording was corrected on 13 Nov (check finding V-04).
- **What fused changes:**
  - Fused runs the same two-row loop as pair (`pick()` in `kernel/ssm.cpp`), but in place. So against ggml scan plus copy it changes two things: it writes in place without a copy pass, and it uses pair's inner loop.
  - Alone, that loop runs at 0.76× of avx2 with one layer's state, but at 0.96× with the states in DRAM. So an in-place kernel built on the avx2 loop would probably gain more in cache and about the same in DRAM. We did not measure it. (Corrected on 13 Nov: this used to call the measured gain a lower bound.)
  - The one-change comparison is fused against pair, below (review finding R-07).
- **Scope of the fused kernel** (added 13 Nov):
  - It writes each sequence's new state back to the slot it read from (`ids[q]`). llama.cpp writes it to the slot `kv_head + q`, and in b12286 it can also keep rollback snapshots (`n_rs_seq`).
  - So fused can replace the scan plus copy only when every sequence reads and writes its own slot, as in single-sequence decode, the case measured here.
  - Edge case E04 (three sequences with permuted slots) cannot show this difference, because our harness also writes ggml's result back to `ids[q]`.
- **"State in cache" holds only for fused at the larger shapes:**
  - With one layer's state at the 1.3b shape, the out-of-place variants miss the L3 cache on 4,500–7,800 lines per step (0.28–0.48 MiB from DRAM per step). Fused misses on 19 lines per step (`results/summary/counters.csv`, cache-mode rows).
  - Their working set is about twice the state: 4 MiB at 1.3b and 5 MiB at 2.7b, against a 6 MiB L3.
  - That is why the fused speed-up with one layer's state grows with shape: 2.20–2.31× at 130m, 2.27–3.70× at 1.3b, and 3.09–4.91× at 2.7b.
  - The comparison still does equal work. But the label "in cache" does not hold for the baselines (review finding R-09).
- **Other comparisons in the reported data** (medians over cells):
  - **avx2 against ggml, one layer's state: 0.97×.** Our AVX2 kernel is about as fast as ggml's, as expected, since it mirrors ggml's arithmetic.
    - One difference works against our kernels. In `ssm-bench`, our state buffers start 16 bytes past a 64-byte boundary (large `std::vector` allocations from glibc), so half of our 32-byte loads cross a cache line. ggml's tensors are aligned.
    - We did not measure the size of this effect (review finding R-08).
  - **avx2 against the plain C++ version: 1.70× with one layer's state.**
    - The plain C++ version is not scalar code. gcc vectorised it to AVX2 at `-O3 -march=native`, and it keeps its 32 accumulators on the stack (`rows_scalar` in `build/libssm.so`).
    - So this compares hand-written intrinsics with compiler auto-vectorisation, not SIMD with scalar code. The build without AVX2 is truly scalar.
    - Corrected on 13 Nov (review finding R-03): this line used to call the version "scalar" and read the DRAM figure as the gain from SIMD.
  - **pair against avx2: 0.76× with one layer's state.** Processing two rows per pass made the kernel slower. We report this as a negative result.
  - **fused against pair, one layer's state: 1.99×.** This is the one-change comparison: the same loop, in place against out of place.
    - The cause is measured. At the 1.3b shape, fused has 1.9 LLC load misses per step and pair 423, because pair's working set is a state plus a scratch copy.
  - **In DRAM mode,** avx2, pair and the plain C++ version write to one reused scratch buffer that stays in L3, and they never save the state (F13). Their DRAM comparisons (avx2 against plain C++ 1.11×, pair against avx2 0.96×) are therefore between steps that are not complete decode steps (review finding R-19).
- **Evidence:**
  - data: `results/raw/kernel2.csv`, `results/raw/kernel2-rerun.csv`, `results/logs/day7.log`;
  - summaries: `results/summary/kernel.csv`, `kernel_sweep2_alone.csv`, `kernel_fastest.csv`, `kernel_sweep1.csv`, `kernel_speedup_summary.csv`;
  - figure: `figures/fused_speedup.png`.

## F12. Heat check: heat, recent load and the core clock do not explain the slow cache runs (13 Nov, 00:10–00:28)

- **Design:** logged at 23:59:08 with a decision rule, before the check ran.
  - There were 3 cycles. Each cycle was one heavy sweep run (mamba2-2.7b, DRAM, ggml plus copy, 8 threads, 26–36 s), followed by three groups of 3 canary runs:
    - hot: right after the heavy run;
    - cooled: after the usual cool-down to 60 °C;
    - idle: after a further 60 s with nothing running.
  - Each canary was wrapped in `perf stat`, which gives its mean clock.
- **Rule:** the explanation is supported if the cooled median is at least 5% slower than the idle median.
- **Result:**
  - **Medians** (µs/step): hot 32.4, cooled 33.3, idle 36.6. The cooled-over-idle ratio is 0.91, so the explanation is **not supported**.
  - **Clock:** the median was 3.39 GHz in all three conditions (lowest single run 3.24 GHz). That is the all-core turbo of this i7-7700HQ.
  - **Spread:** every condition shows the same pattern. Fast runs take 31.4–33.7 µs, and slow runs take up to 57 µs. 56% of the hot and cooled runs were fast, but only 22% of the idle runs.
- **What this means:**
  - During sweep 2, slow cache runs seemed more frequent after high load and at higher start temperatures. That link does not hold in this controlled test. The cause of the slow cache runs is not established.
  - The clock does not change, so the cause lies in the memory system or in scheduling. One untested candidate: transparent huge pages are set to `madvise`, so the state buffers use 4 KiB pages. Their physical placement, and so their cache-set conflicts, changes in every new process.
- **Consequence for the report:**
  - Short cache-resident runs (10–50 ms) carry run-to-run noise of up to about 1.8× that we could not remove.
  - The cache conclusions hold in every check (F11).
  - DRAM results are steady: 1 of 150 reported DRAM cells is above 5%.
  - The canary is itself a short cache run. That is why it drifted by more than 5% in most phases (`results/summary/canary_phases.csv`), so it cannot track conditions at the 5% level.
- **Background memory traffic at idle:** 438 MiB/s read and 103 MiB/s written.
- **Evidence:**
  - data: `results/raw/heatcheck.csv`, `results/raw/background_traffic.csv`, `results/logs/heat.log`;
  - summary and figure: `results/summary/heatcheck.csv`, `figures/heat_check.png`.

## F13. Profiling: where the time goes and how many bytes move (12 Nov, 22:33–22:39)

- **Op shares** (`perf record`):
  - **Relabelled after the run:** our kernels' functions (`rows_avx2`, `rows_pair`) count as SSM_SCAN. Unresolved addresses count as THREAD_SYNC.
    - In the model runs they lie at offsets 0x256c0 to 0x258ab of libgomp, which hold its `pause` spin loops (`results/env/libgomp_spin.asm.txt`, written by `scripts/disasm.sh`).
    - The kernel runs also have unresolved addresses elsewhere in libgomp, in its thread start and join code.
    - So THREAD_SYNC means time in the OpenMP runtime: barrier waits plus fork and join. (Clarified on 13 Nov.)
  - **Relabelled on 13 Nov:**
    - activation quantization for the repacked matrix product (`ggml_quantize_mat_q8_K_4x8`) and the repacked matrix dispatch now count as MUL_MAT;
    - `concat` counts as CONCAT, and the weight repacking at model load (`repack_q4_K_to_q4_K_8_bl`) counts as LOAD_REPACK;
    - MUL_MAT rose by at most 0.64 points (Q4_K_M prefill), and OTHER fell to at most 0.3% in the model runs. In the kernel runs, OTHER stays at 0.7–2.4%, mostly the harness's own setup code.
  - **Model decode, Q4_K_M:** MUL_MAT 63.2%, SSM_SCAN 13.8%, THREAD_SYNC 9.4%, CPY (the state copy-back) 8.3%.
  - **Model decode, Q8_0:** 77.2%, 8.1%, 4.3% and 7.5%.
  - **Prefill:** MUL_MAT 72–79%, SSM_SCAN 7.5–9.0%, SSM_CONV 2.0–2.5%.
  - **Top three ggml operators** (`results/summary/top_ops.csv`; THREAD_SYNC, OS_KERNEL, LOAD_REPACK and OTHER are not operators and are left out):
    - decode: MUL_MAT, SSM_SCAN and CPY, for both quantizations;
    - prefill: MUL_MAT, SSM_SCAN and SSM_CONV, for both quantizations.
  - **ggml scan plus copy, state in cache:** scan 44.4%, copy 39.9%.
  - **Effect of the profiler** (added 13 Nov, review finding R-13):
    - Each profiled run's own llama-bench speed, as a ratio of the main run (`results/summary/profiler_runs.csv`):
      - `perf record` at 2,999 Hz: 0.74 for Q4_K_M decode, and 0.95–1.02 for the other three runs;
      - `perf stat` with core counters: 0.99–1.04;
      - `perf stat -a` with the memory-controller counters: 0.76–0.79.
    - So the Q4_K_M decode shares above come from a run 26% slower than the reported decode, and may not represent it exactly.
- **IPC:**
  - prefill 2.44 (Q4_K_M) and 2.57 (Q8_0); decode 1.00 and 0.84;
  - kernels with the state in cache: 0.63–1.52, with fused the highest;
  - kernels with the state in DRAM: 0.20–0.47.
- **DRAM traffic per step at the mamba2-1.3b shape:**
  - **Method:** `uncore_imc` read and write counters, taking the difference between 200 and 600 steps. S is the total state, 96 MiB.
  - **Results:**
    - fused 2.44 S (predicted 2 S);
    - ggml scan plus copy 3.35 S (predicted 2 S through DRAM plus 2 S through cache);
    - ggml scan alone 3.86 S (predicted 3 S);
    - avx2 1.30 S and pair 1.52 S (predicted 2 S).
  - **Why avx2 and pair moved less:** their reused scratch output stays in L3 and is never written back. So when the state is in DRAM, they do not save it, and they are not a like-for-like decode step.
- **Model decode traffic per token:**
  - Q4_K_M: 1,485 MiB, against a predicted 1,003–1,195 MiB (1.24× the high end);
  - Q8_0: 2,428 MiB, against 1,667–1,859 MiB (1.31×);
  - idle background traffic explains only about 2% of this.
- **DRAM-bound workloads moved 24.9–27.4 GB/s.** This holds during the traffic runs, for every kernel and both decodes.
  - Corrected on 13 Nov (review finding R-02). This bullet used to say they run "at the DRAM limit", about "our read-only DRAM ceiling of 25.0 GB/s". But 25.0 GB/s is what our read-only benchmark measured, not a ceiling: mixed read and write traffic exceeded it by up to 10%.
  - **Against the hardware:** these rates are 65–71% of the theoretical 38.4 GB/s of this dual-channel DDR4-2400 memory (F16). Our read-only benchmark reaches 65%.
  - In DRAM, time per step roughly follows the bytes moved. That is why fused, at 2.44 S, beats scan plus copy, at 3.35 S; the traffic ratio, 1.37, explains most of the 1.48× speed-up (F19, F20).
- **Against the PDF's prediction** (STREAM Triad bandwidth ÷ bytes):
  - Measured time ÷ predicted time at 4 threads is 0.73–0.86 (the median over shapes, for fused, ggml scan, and scan plus copy). So these steps run faster than the prediction.
  - The main reason is that STREAM's reported bandwidth leaves out write-allocate reads: a store to a line that is not in cache first reads that line.
    - STREAM's Scale, Add and Triad loops use plain stores (`vmovupd`). Copy calls glibc's `memcpy`, which uses non-temporal stores for copies above 3 MiB, so Copy has no write-allocate (`results/env/stream_kernels.asm.txt`).
    - Counting the bytes each kernel really moves, Scale, Add and Triad all give 22.5–22.6 GB/s on 4 threads, and Copy 21.2 GB/s (`results/summary/stream.csv`, column `moved_gbs_mean`).
    - Corrected on 13 Nov: this used to say the binary uses no non-temporal stores because `objdump` finds no `movnt` instruction. That missed the call to `memcpy`.
    - So Triad moves 4/3 of the bytes it counts: its 16.9 GB/s means about 22.5 GB/s of DRAM traffic.
    - The memory-controller counters count every byte.
  - With our read-only benchmark (25.0 GB/s), the ratio is 1.08–1.22.
- **Model decode against the prediction** (with the corrected byte count, F17):
  - With STREAM Triad, decode reaches 106–136% of the prediction at 2–4 threads.
  - With the read-only figure:
    - Q8_0 lies inside its range (14.0 tokens/s, against 13.6–15.3);
    - Q4_K_M lies just below it (20.8 tokens/s, against 20.95–25.2).
  - Corrected on 13 Nov (review finding R-01). This used to say both lie inside the range. That used the pre-registered byte count, which counted the whole embedding matrix as read on every token.
- **Open points:**
  - **Traffic runs were slower.** During the traffic runs, decode was 21–24% slower than in the main runs: 16.1–16.3 against 20.8 tokens/s for Q4_K_M, and 10.6–11.1 against 14.0 for Q8_0.
    - **Not the depth:** a `perf stat` run with core counters at the same depth 0 was not slower (20.6 and 13.9 tokens/s).
    - **A profiler is not needed to produce it** (F18):
      - `llama-completion`, with no profiler at all, decoded at 16.1 and 10.8 tokens/s, the same as the slow runs.
      - But it is a different program from `llama-bench`, so it is not a clean control. The profiler may still play a part in some runs.
      - Corrected on 13 Nov (check finding V-03). An earlier version of this entry blamed the memory-controller counting alone, and a later one said the profiler was not the cause; neither is shown.
    - **What the data show** (`results/summary/profiler_runs.csv`, `llama_perf.csv`): decode on this laptop ran either at about 20.7 or at about 16.1 tokens/s (Q4_K_M) in different processes. The cause is not established. F20 discusses two readings of this; neither is proven.
  - **The bytes may not transfer.** If the main runs moved as many bytes per token as the traffic runs, they would need 32.4 GB/s (Q4_K_M) and 35.7 GB/s (Q8_0). That is above every bandwidth we measured, so the per-token bytes of the traffic runs may not transfer to the main runs. The report must say so (see F20).
  - **The model's extra bytes are only partly explained** (`results/summary/dram_traffic.csv`):
    - Beyond the weights it reads, Q4_K_M reads 4.5 S and writes 3.1 S per token, and Q8_0 reads 6.9 S and writes 4.1 S.
    - With write-allocate, the scan and the copy-back predict about 4 S read and 2 S written.
    - That covers most of the Q4_K_M reads, but not the writes or the Q8_0 excess, which stay unexplained.
- **Evidence:**
  - data: `results/raw/profile_ops.csv`, `results/raw/counters.csv`, `results/raw/dram_traffic.csv`, `results/raw/perf/`, `results/logs/perf1.log`;
  - summaries: `results/summary/profile_ops.csv`, `counters.csv`, `dram_traffic.csv`;
  - figures: `figures/roofline.png`, `figures/predicted_vs_measured.png`.

## F14. Model: decode against context and threads, and the roofline (model stage, 12 Nov)

- **Decode against context** (4 threads, n = 3 per point):
  - Q4_K_M: 20.79, 20.78 and 17.15 tokens/s at contexts of 1k, 8k and 32k, which is −17.5% from 1k to 32k.
  - Q8_0: 14.01, 14.01 and 11.92 tokens/s, which is −14.9%.
  - Decode is flat from 1k to 8k (within 0.1%) but **slower at 32k**. The cause is not established. Three candidates:
    - subnormal numbers in the long-context state (see E07);
    - heat from the 32k prefill that runs just before the decode (about 6.6 minutes for Q4_K_M and 9.1 for Q8_0);
    - a slow process (added 13 Nov): each point is one `llama-bench` process, and separate processes decoded at two speeds elsewhere (F18, F20). The 32k speeds lie between the two (17.15 tokens/s against 20.8 and 16.1–16.3 for Q4_K_M; 11.92 against 14.0 and 10.4–11.1 for Q8_0), and the other three plain `llama-bench` decode processes at 4 threads ran at the fast speed for each quantization. So this is possible but not shown.
  - So the 32k drop rests on one process per quantization. A second process at 32k would be needed to confirm it. (Added 13 Nov; this used to say decode is "not flat at 32k" without that caveat.)
  - **The health fields cannot separate the first two candidates** (added 13 Nov, review finding R-12):
    - They cover the whole process, including model loading and the long depth prefill, not only the timed decode.
    - But decode at 1k and at 8k ran at the same speed, with mean sampled clocks of 3.20 and 3.00 GHz (`results/raw/model.csv`). So decode does not follow the clock here, and a heat effect acting through the clock is an unlikely cause.
- **Peak memory (RSS) stays constant:** 1.714–1.715 GiB for the Q4_K_M decode and 1.717–1.718 GiB for Q8_0, at every context. The recurrent state does not grow.
- **Prefill against prompt length:** Q4_K_M goes from 82.3 to 82.7 tokens/s from 512 to 32k tokens (+0.4%); Q8_0 goes from 62.9 to 59.5 (−5.4%).
- **Threads** (1k context; speed-up at 4 threads, with parallel efficiency in brackets):
  - Q4_K_M decode: 11.1, 17.1, 19.6 and 20.8 tokens/s at 1–4 threads, so 1.87× (47%).
  - Q8_0 decode: 8.2, 12.1, 13.3 and 14.0 tokens/s, so 1.72× (43%).
  - Prefill: 3.21× (80%) for Q4_K_M and 3.16× (79%) for Q8_0.
- **Measured decode as a percentage of the predicted speed:**
  - The prediction is bytes per token ÷ bandwidth at the same thread count, with low traffic.
  - **At 1–4 threads, 1k context:**

    | Byte count | % of the STREAM Triad prediction | % of the read-only prediction |
    |---|---|---|
    | Pre-registered | 81–145% | 72–98% |
    | Corrected (F17) | 76–136% | 68–92% |

  - **At one thread** (corrected on 13 Nov, review finding R-14):
    - Q8_0 decode moves 13.4–15.0 GB/s with the corrected bytes. That is 83–93% of one core's read-only bandwidth (16.1 GB/s) and close to STREAM Triad's counted 14.5 GB/s, so it is limited by bandwidth.
    - Q4_K_M moves only 11.0–13.3 GB/s (68–83% of the read-only figure), so one core does not saturate memory there. Per-core compute (Q4_K dequantisation and dot products) is the likely cause, but we did not measure it.
    - This used to say "a single core cannot use the full DRAM bandwidth". The one-thread prediction already accounts for that.
- **Roofline:**
  - **How FLOPs are counted:** 2 FLOPs per weight of the 97 matrices used for each token (1.342 B weights). The embedding table is only looked up, so it is not counted.
  - Corrected on 13 Nov (review finding R-01): this used to count all 1.447 B parameters.
  - **Decode:**
    - The measured intensity is 1.72 FLOP/byte (Q4_K_M) and 1.05 (Q8_0).
    - At the traffic runs' own speed, both points sit near the 25 GB/s read-only line (43.8 and 27.9 GFLOP/s).
    - At the main runs' speed with the same bytes, they sit about 30% higher (55.8 and 37.6 GFLOP/s). This is the open point in F13.
  - **Prefill:**
    - It sits at about 960–1,750 FLOP/byte. These bytes are predicted, not measured: all weights read once per 512-token batch.
    - It runs at 169–221 GFLOP/s, 42–55% of the AVX2 FMA peak (405 GFLOP/s), so prefill is compute-bound.
  - The quantized matrix products use integer dot products, so the FP32 FMA peak is only an approximate ceiling for them.
- **Evidence:**
  - data: `results/raw/model.csv`;
  - summaries: `results/summary/context.csv`, `model_prediction.csv`;
  - figures: `figures/decode_vs_context.png`, `prefill_vs_prompt.png`, `thread_scaling.png`, `predicted_vs_measured.png`, `roofline.png`, `op_breakdown.png`.

## F15. Subnormal states: about 60–90× slower without flush-to-zero (edge case E07; 13 Nov, 00:54)

- **Design:** approved by the team and logged at 00:53:41, before any run.
  - Settings: the mamba2-1.3b layer shape, one layer in cache, 4 threads, 1,000 steps.
  - Inputs: normal (scale 1) or subnormal (state and x scaled by 1e-39).
  - Flush-to-zero (FTZ and DAZ together): off or on. Each combination was run 3 times.
  - **How flush-to-zero was switched:**
    - Our kernels set it in each worker thread (`--ftz`).
    - ggml has no switch, so a preloaded library (`tools/ftz.c`) set the bits at process start, and every OpenMP thread inherits them. We checked this: MXCSR was 0x9fc0 in all threads.
    - The benchmark binary is unchanged.
- **Result:** all 36 runs were healthy. Times are in µs per step, the mean of 3 runs:

| Kernel | Normal, FTZ off | Subnormal, FTZ off | Subnormal, FTZ on | Slowdown without FTZ | Subnormal ÷ normal with FTZ |
|---|---|---|---|---|---|
| ggml | 36.6 | 2,242 | 40.3 | 61× | 1.06× |
| avx2 | 40.2 | 2,303 | 38.8 | 57× | 0.94× |
| fused | 24.9 | 2,246 | 25.6 | 90× | 1.04× |

- **The prediction held:**
  - Without flush-to-zero, subnormal inputs were at least 2× slower, as predicted; the measured slowdown was 57–90×.
  - With flush-to-zero, subnormal runs were within 10% of normal runs (0.94–1.06×).
  - Flush-to-zero costs nothing on normal inputs (0.99–1.04×).
- **With subnormal inputs, all three kernels take about the same time,** 2.2–2.3 ms per step. The slow hardware path for subnormal arithmetic dominates, and the fused kernel's advantage disappears.
- **Side check:** with flush-to-zero off, ggml and avx2 give the same output checksum for each seed, which matches the correctness results. With it on, the printed checksum is 0 for every kernel, so the check says nothing there (see the next point). (Corrected on 13 Nov: this used to say "in each mode".)
- **The rows with flush-to-zero on** (a tool limitation found on 13 Nov; the timings are unaffected):
  - In all 9 subnormal rows with flush-to-zero on, `ssm-bench` printed `"scale": 0` and `"check": 0` (`results/logs/runs/subnormal-*-ftz1-*.log`). The raw `scale` column holds the requested value, 1e-39.
  - For ggml, the preloaded library had already set FTZ when the program converted 1e-39 to a float, so its inputs were exact zeros, not subnormal numbers. With DAZ on, subnormal inputs would have been treated as zero anyway, so the timing still stands for "subnormal inputs with flush-to-zero".
  - For avx2 and fused, the inputs were subnormal, because they were made before the kernel first ran and set flush-to-zero. But the main thread also runs one of the kernel's OpenMP threads, so it still had FTZ and DAZ set when it printed the scale and the checksum, and both read as 0.
  - We did not change `kernel/bench.cpp`, so the source still matches the binary that produced every timing.
- **Link to the 32k slowdown:** llama.cpp never sets FTZ or DAZ; there is no MXCSR call in ggml-cpu. So a real state that drifts into the subnormal range would hit this slow path. That makes it one candidate for the 32k decode slowdown (F14): at a 60–90× cost, even a small share of subnormal state values could slow decode by 15%. We have not inspected the real 32k state, so this stays a hypothesis.
- **Evidence:**
  - data and log: `results/raw/subnormal.csv`, `results/logs/subnormal.log`;
  - summary: `results/summary/subnormal.csv`;
  - code: `bench/subnormal.py`, `tools/ftz.c`.

## F16. Hardware record, ggml's operator test, and where the model's memory goes (13 Nov, 01:59–02:01)

- **Context:** approved by the team and logged at 01:59:45, before the runs. These were review findings R-05 and R-16.
- **Hardware record** (`scripts/hardware.sh`, written to `results/env/hardware.txt`):
  - CPU: i7-7700HQ, 1 socket, 4 cores and 8 threads. The SMT pairs are (0,4), (1,5), (2,6) and (3,7).
  - Caches: L1d 32 KiB and L2 256 KiB per core; L3 6 MiB shared by all 8 threads.
  - SIMD: AVX2, FMA and F16C; no AVX-512.
  - Memory: 15.5 GiB RAM (MemTotal 16,253,896 kB) and 8.3 GiB swap.
  - Software: Linux 7.0.0-42, Ubuntu 24.04.5, gcc 13.3.0.
  - Frequency settings: the `intel_pstate` driver, with governor `powersave` and power preference `performance`. Under `intel_pstate` this is the performance setting.
  - Transparent huge pages: `madvise`.
  - **RAM** (recorded at 08:37 with `sudo dmidecode -t memory`, in `results/env/dmidecode-memory.txt`): 2 × 8 GB DDR4 SODIMMs at 2400 MT/s, one in each of 2 channels. The theoretical peak is 2 × 8 bytes × 2400 MT/s = 38.4 GB/s.
  - `bench/facts.py` now reads the CPU model and core count from this file instead of the live system.
  - **AVX2 in the llama.cpp build** (added 13 Nov): `results/env/build_info.txt` lists `GGML_AVX2:BOOL=OFF`, because `GGML_NATIVE=ON` compiles with `-march=native` instead of the per-feature switches. llama.cpp's own `system_info` line confirms `AVX2 = 1 | F16C = 1 | FMA = 1` (`results/logs/llamaperf-Q4_K_M.log`).
- **ggml's operator test** (`test-backend-ops`, from our llama.cpp build):
  - **Test mode** skips the CPU backend, because in a CPU-only build there is no other backend to compare it with (`results/logs/op_test.log`).
  - **Perf mode** runs only with `-b CPU`; without it, the CPU backend is skipped too. It ran its 4 built-in SSM_SCAN cases on 4 threads, half the hardware threads, which is the tool's default. Results: `results/raw/op_test.csv` (the supported cases), with timings parsed into `results/summary/op_test.csv`.
  - **Its single-token case matches our harness.** The case with d_state 128, head_dim 64, 48 heads and 1 group is the mamba2-780m layer shape. It took 27.09 µs per run; our ggml harness measured 26.96 ± 0.87 µs (n = 3) for the same shape with the state in cache at 4 threads.
    - The two means differ by 0.5%, well inside our run-to-run spread (CV 3.2%).
    - `test-backend-ops` reports no spread, and its thread placement was not recorded.
    - So they agree within the spread. A precision of 0.5% is not shown. (Corrected on 13 Nov, review finding N-02.)
- **Model memory** (`bench/buffers.py`; one verbose `llama-completion` load per quant with mmap, 4 threads and context 1,024):

| Buffer (MiB) | Q4_K_M | Q8_0 |
|---|---|---|
| Weights mapped from the file (`CPU_Mapped`) | 141.1 | 1,469.7 |
| Weights repacked into a separate copy (`CPU_REPACK`) | 664.9 | none |
| Recurrent state (`CPU RS`: SSM state 96 MiB plus convolution state) | 98.4 | 98.4 |
| Compute buffer | 118.2 | 118.2 |
| Peak RSS of this run (GiB) | 1.566 | 1.569 |

- **The prediction held.**
  - Q4_K_M repacks most of its weights into a 665 MiB copy; Q8_0 is not repacked here.
  - Peak RSS counts the file pages read during loading as well as the repacked copy. That is why the two quantizations reach almost the same peak.
- **What the table explains:**
  - The recurrent state is one fixed buffer of 98.4 MiB, which matches 48 layers × (2 MiB SSM state + 51 KiB convolution state). That is why RSS does not change with context (F14).
  - The `llama-bench` runs peaked higher (1.714–1.718 GiB) than these loads, by about 0.15 GiB.
    - Part of the gap may be the extra copy of the state that `llama-bench` keeps for its context-depth tests: after the first depth run it saves the state with `llama_state_seq_get_data` and restores it before each later repetition (98 MiB; llama.cpp's own `tools/llama-bench/llama-bench.cpp` at b12286, not a file of this repository).
    - The rest is not measured.
- **Evidence:**
  - hardware: `results/env/hardware.txt`;
  - operator test: `results/raw/op_test.csv`, `results/logs/op_test.log`;
  - buffers: `results/raw/buffers.csv`, `results/logs/buffers-*.log`, `results/summary/buffers.csv`.
- **A lost attempt** (added 13 Nov, review finding N-01):
  - The first `buffers.py` attempt printed no buffer lines at the default verbosity, so it wrote no row.
  - The rerun with `-v` then overwrote its log.
  - It left no file, so this note is its only record.
- **Where the operator-test timings live** (review finding N-03): `test-backend-ops` writes no times to its CSV in perf mode. So the raw record of the timings is `results/logs/op_test.log`, and `analyze.py` parses it into `results/summary/op_test.csv`.

## F17. Corrections after the strict reviews (13 Nov, 07:35–07:55)

Two internal strict reviews (13 Nov, 01:40 and 03:35; not part of this repository) found errors in this log. They are corrected in place above, each marked with its finding ID. This entry collects the new numbers. Every one comes from committed files through `bench/analyze.py`.

- **Bytes per decoded token** (R-01): a post-hoc correction; the pre-registered prediction in `results/predictions/` is unchanged.
  - **The error:** the converted GGUF files are not tied. They hold `token_embd.weight` (Q4_K, 57.9 MB; Q8_0, 109.4 MB) and a separate `output.weight` (Q6_K, 84.5 MB; Q8_0, 109.4 MB). Decode reads one row of the embedding per token, but the prediction counted the whole matrix.
  - **The tensor table** is recorded from the model files by `bench/tensors.py` in `results/env/model_tensors.csv`. Weight bytes per token are 787.1 MB (Q4_K_M) and 1,431.7 MB (Q8_0), against 845.0 and 1,541.1 MB pre-registered (`results/summary/weights.csv`).
  - **Prediction:** the corrected read-only range at 4 threads is 20.95–25.19 tokens/s for Q4_K_M and 13.61–15.28 for Q8_0, against 19.98–23.81 and 12.84–14.32 pre-registered (`results/summary/model_prediction.csv`).
  - **Measured traffic** is 1.30× (Q4_K_M) and 1.38× (Q8_0) the corrected high prediction, against 1.24× and 1.31× before (`results/summary/dram_traffic.csv`).
  - **FLOPs per token:** 2 × 1.342 B matrix weights, not 2 × 1.447 B parameters. The decode intensity is 1.72 and 1.05 FLOP/byte.
- **The PDF's bandwidth and write-allocate** (R-02):
  - STREAM's Triad loop uses plain stores, so its figure leaves out the write-allocate reads (×4/3: 16.9 counted, about 22.5 GB/s moved). Copy is the exception, because it calls glibc's `memcpy`, which uses non-temporal stores (corrected on 13 Nov; see F13).
  - The roofline now shows the Triad line and the Triad × 4/3 line next to our 25.0 GB/s read-only benchmark.
  - It marks the decode points from the traffic runs and, with the same bytes, at the main-run speed (`figures/roofline.png`).
- **"Scalar" relabelled** (R-03): the variant is gcc-vectorised AVX2 code. Figures now call it "plain C++ (gcc auto-vectorised)". No data changed.
- **Model repeats** (R-10):
  - Each model point is three repetitions inside one `llama-bench` process (`-r 3`), not three launches.
  - Two points were measured in separate processes, all at 4 threads (`results/summary/model_repeat_check.csv`):
    - **Prefill 512:** the two processes differ by 2.7% (Q4_K_M) and 3.1% (Q8_0). The in-process CVs are at most 0.8% and 0.3%, so the differences are 3.5× and 11× the in-process spread.
    - **Decode 1k:** they differ by 0.2%, within the in-process spread (CV up to 0.25%).
  - So the in-process SD understates the run-to-run spread for prefill. For decode, the one pair we have agrees within the in-process spread, but other decode processes differed far more (F14, F20). (Corrected on 13 Nov: this used to say "but not for decode".)
  - Corrected on 13 Nov (check finding V-02): this used to say "up to about 4×".
- **Laptop reference points flagged** (R-20):
  - pp512 and tg128 with flash attention on have CVs of 11.2% and 9.9% (last attempt), above the 5% limit.
  - They now carry the `cv` flag in `results/summary/reference.csv`.
  - Every attempt was throttled (F8), which is a likely reason, but not a shown one: the last tg128 attempt with flash attention off was throttled too (10,104 events) and has a CV of 0.1%. (Corrected on 13 Nov: this used to name throttling as the reason.)
  - From 13 Nov, the PARAM table pools all 9 laptop repetitions (3 attempts of 3) instead of showing the last attempt. The last tg128 attempt with flash attention on (29.5 tokens/s) was the fastest of the three (25.95, 26.40 and 29.54); pooled, it is 27.3 ± 2.5 tokens/s. The laptop's apparent gain from flash attention in tg128 is within this spread (`results/summary/reference.csv`, columns `laptop_all_*`).
- **STREAM summary** (13 Nov): it now uses the last attempt of each repeat, as the kernel summaries do.
  - One 8-thread attempt was rerun on 12 Nov under the throttle rule of that time, and both attempts had been counted, which gave 4 runs instead of 3.
  - The 8-thread Triad mean moves from 16.57 to 16.63 GB/s. The 1- to 4-thread values do not change, so no prediction at 1–4 threads changes.
- **Limits of the pre-registered kernel byte model** (13 Nov; the file in `results/predictions/` stays unchanged):
  - The ggml rule of 3 passes (a separate output buffer for every layer) holds only with all layers' states in DRAM. With one layer's state in cache, ggml writes into one reused output buffer, as avx2 does, so the two move the same bytes although the model counts 3 and 2 passes.
  - The cache-mode counts leave out write-allocate reads for out-of-place writes, the same omission as STREAM's (F13).
  - The cache-mode predictions in `results/summary/kernel.csv` and the cache points on the roofline use the model as written.
- **Units** (R-21): peak memory is reported in GiB (2^30 bytes). The largest kernel run is 0.478 GiB = 0.513 GB (mamba2-2.7b, DRAM, ggml scan alone). That is under 0.5 GiB, but above the PDF's approximate 0.5 GB for Option 10.
- **Not corrected; stated as limitations:**
  - **R-15, correctness evidence:**
    - The 1,000-step check stores the largest error per case, not the error at every step. Against ggml every step is bitwise equal, but there is no float64 error-growth curve.
    - The check calls `ssm_step`, while every timing run calls `ssm_layers`.
      - Checked on 13 Nov over all timed kernel runs, 3,052 rows from both sweeps and their reruns (`results/summary/checksums.csv`). The runs fall into 60 groups by shape, residency, repeat, and whether the variant saves the state. Within every group, all variants (2 or 4) and all 5 thread counts printed the same checksum.
      - So the timed path gave the same output as ggml's operator in every timed run, as far as a checksum of the last layer's output can show.
    - The check ran on a build that was replaced at 04:36 on 12 Nov from the same source.
  - **R-08:** the 16-byte misalignment of our buffers in `ssm-bench`, a bias against our kernels whose size is unmeasured.
  - **Fixed run order** (added 13 Nov): within each repeat, the variants always ran in the same order (ggml, scan plus copy, plain C++, avx2, pair, fused), each after the cool-down to 60 °C. A slow drift could favour one position. The cool-down and the size of the speed-ups make this unlikely, but the order was not randomised.

## F18. Sample outputs and llama.cpp's own timings (13 Nov, 07:48–07:51)

- **Context:** approved by the team and logged at 07:48:17, before the run. These were second-review findings P-04 and P-02.
- **Sample outputs:**
  - **Method:** our capture tool with greedy decoding: 3 fixed prompts × 2 quantizations, 64 tokens each, 4 threads, no tensor capture. Each run stores the prompt and generated token IDs (`results/raw/samples/<quant>-<i>/meta.json`), the text, and one row in `results/raw/samples.csv`.
  - **Result:**
    - All 6 runs finished.
    - The text is coherent English for every prompt, for example: "Photosynthesis is the process by which plants convert light energy into chemical energy…" (Q4_K_M).
    - The two quantizations agree on the first 2–4 tokens and then diverge, as expected (`results/summary/samples.csv`).
    - The Q4_K_M output for "The history of the city" repeats the E16 capture token for token.
- **Perplexity** (measured in the model stage on 12 Nov; entry added on 13 Nov; `results/raw/perplexity.csv`):
  - WikiText-2 test text, first 40 chunks of 512 tokens, 4 threads: 11.546 ± 0.306 for Q4_K_M and 11.102 ± 0.292 for Q8_0.
  - Each quantization ran twice, not 3 times. The computation is deterministic, and both runs gave identical values.
- **llama.cpp's own timings** (`llama-completion --perf`, greedy, 5-token prompt, 63 decoded tokens, 4 threads, no profiler; `results/summary/llama_perf.csv`):

  | Quant | Prompt (tokens/s) | Decode (tokens/s) | Decode (ms per token) |
  |---|---|---|---|
  | Q4_K_M | 43.0 | 16.12 | 62.0 |
  | Q8_0 | 27.4 | 10.76 | 92.9 |

- **What this shows:**
  - llama.cpp's own decode timing is 23% below the `llama-bench` decode we report (20.8 and 14.0 tokens/s).
  - It matches the slow profiled runs (F13).
  - So the slower speed also occurs without any profiler; a profiler is not needed to produce it.
  - Because `llama-completion` is a different program, this does not show that the profiler plays no part (corrected on 13 Nov, check finding V-03).
  - On this laptop, decode ran at one of two speeds in different processes, and we did not find what selects them.
  - The report must give both numbers and say which one each figure uses.

## F19. Our experiment: predicted against measured speed-up, and what it could give the model (13 Nov, analysis only)

- **Context:** added on 13 Nov, after the data were seen. It uses no new measurement. `bench/analyze.py` writes `results/summary/experiment.csv` (every cell), `experiment_summary.csv` and `experiment_projection.csv`.
- **The pre-registered prediction** comes from the byte counts in `results/predictions/kernel_bytes.csv`, written before any timing, and the measured bandwidths:
  - In DRAM, fused moves 2 S through DRAM, and scan plus copy moves 2 S through DRAM plus 2 S through cache. Cache passes are cheap, so the predicted gain was small: 1.09× at the 1.3b shape on 4 threads, and a median of 1.11× over the 25 cells.
  - With one layer's state in cache, every pass runs at cache speed, so the prediction was 2.00×.
- **Prediction against measurement** (reported data; median over 25 cells, with the measured range):

| State | Predicted | Measured | Measured range |
|---|---|---|---|
| DRAM | 1.11× | 1.48× | 1.14–1.95× |
| Cache | 2.00× | 2.53× | 2.02–4.91× |

- **Why the gain is larger than predicted:**
  - In DRAM, the copy's two passes do not stay in cache. Scan plus copy moved 3.35 S per step instead of 2 S, and fused 2.44 S (F13). The traffic ratio, 1.37, explains most of the measured speed-up at this shape, 1.48×, but not all of it; both traffic runs were also slower than the timed runs (F20).
  - In cache, the out-of-place baselines need about twice the state, which spills out of the 6 MiB L3 at the larger shapes (F11). Their writes into a second buffer also cost write-allocate reads, which the byte model left out.
- **What it could give the model** (a projection; llama.cpp was not changed and nothing was measured in the model):
  - Time view: the scan and the copy take 22% of the Q4_K_M decode samples and 15.5% of the Q8_0 ones (F13). Making them 1.48× faster gives 1.08× (Q4_K_M) and 1.05× (Q8_0) faster decode.
  - Byte view: fused saves 87.6 MiB per token (3.35 S − 2.44 S). Against the corrected high byte count (1,139 and 1,754 MiB per token) that gives 1.08× and 1.05× if decode is limited by DRAM bandwidth (the first reading in F20); against the bytes of the traffic runs, 1.06× and 1.04×.
  - So the views agree on about 4–8% faster decode. This is an estimate: the profile shares come from a slower profiled run (F13), and the harness has no weight traffic between layers.

## F20. Model decode against the DRAM bandwidth, and the two decode speeds (13 Nov, analysis only)

- **Context:** added on 13 Nov, after the data were seen, from existing files only. `bench/analyze.py` writes `results/summary/decode_bandwidth.csv` and two columns of `results/summary/dram_traffic.csv`. The entry was rewritten the same day: its first version treated 24.9–27.4 GB/s as an established DRAM limit, which the last point under "Main runs" shows it is not.
- **Main runs** (`llama-bench`, 1k context, 4 threads):
  - Q4_K_M decodes at 20.8 tokens/s. At the corrected high byte count (1,139 MiB per token: the weights, the state read and written, and the copy-back pass), that is 24.8 GB/s.
  - Q8_0 decodes at 14.0 tokens/s, which is 25.8 GB/s at 1,754 MiB per token.
  - "Read-only bandwidth (25.0 GB/s) ÷ corrected high bytes" predicts decode to within 1–3%: the measured speed is 99% (Q4_K_M) and 103% (Q8_0) of it.
  - With the low byte count (947 MiB per token for Q4_K_M, without the copy-back pass), the same speed means 20.7 GB/s.
  - **The DRAM limit itself is not pinned down.** The 24.9–27.4 GB/s that the kernel steps moved (F13) comes from the memory-controller runs, and those kernel runs were 1.02–1.19× slower than the same steps in the timed sweeps (`dram_traffic.csv`, column `traffic_run_over_main_run_time`). If the timed steps moved the same bytes, they ran at 25.5–32.5 GB/s (column `main_run_gbs_same_bytes`), above our 25.0 GB/s read-only benchmark.
- **The slow runs:**
  - The memory-controller runs decoded at 16.3 and 10.4 tokens/s (from the difference between their 384-token and 128-token runs), and llama.cpp's own timing gave 16.1 and 10.8 tokens/s (F18).
  - The memory-controller runs moved 25.4 and 26.5 GB/s, with 1.30× and 1.38× the corrected high bytes per token.
  - The main runs are 1.27× and 1.35× faster than these runs, close to those byte ratios.
- **Reading:** two explanations fit the data, and we cannot separate them, because the main runs' traffic was not measured.
  - Decode is limited by DRAM bandwidth at about 25 GB/s, and the slow processes moved 30–38% more bytes per token. Under this reading the high byte count fits, so the copy-back pass costs real DRAM traffic.
  - Or the usable DRAM bandwidth is above 25 GB/s, and the main runs do not reach it. The kernel steps' timed rates of up to 32.5 GB/s point this way, if their bytes were the same as in the counted runs.
  - In both readings, the slow speed of some processes is not explained. One untested candidate is cache-set conflicts that change with the physical placement of 4 KiB pages (F12).

## Deviations from the pre-registered plan

The README lists all of them at the top. The report's top list needs only the items that touch the PDF's rules or wording: items 2, 4, 9, 14 and 16, plus the throttling in item 1, which affects every model run. The other items change only our own pre-registered plan. (Added on 13 Nov.)

- **Items 1, 3, 5–7, 10, 11 and 17** were logged in `results/logs/preregistration.log` before the runs they affect.
- **Items 2 and 4** have no entry in that log:
  - item 2 is a limit of the cluster account, found when the job was submitted; the job record states it (`param/results-param-186668/node.txt`);
  - item 4 is our reading of the brief, explained under item 4 below.
- **Items 8, 9 and 12–16** were noted after the data were seen. They change no raw data.
- Corrected on 13 Nov (check finding V-01): this header used to say items 1–11 were all logged before their runs.

1. **Throttle-only runs are not rerun** (from 12 Nov 18:08, approved by the team). Every row keeps its throttle flag, count and frequency. Reason: F8.
2. **The PARAM Rudra reference ran at 4 threads**, not 24 or 48. The course account's QOS (`aicte_qip`) allows at most 4 CPUs and 5 minutes per job. It was built on the login node, because the compute nodes lack C headers.
3. **Grid additions before measurement** (not deviations from results, listed for completeness): the `pair` kernel variant and the `roof` benchmark (cache and DRAM read bandwidth, and the FMA peak).
4. **Option 10 reading:** our SIMD kernel targets the operator the PDF names ("the ggml operator", `SSM_SCAN`). The full Mamba-2 layer is covered by profiling the real model.
   - The operators our kernel replaces, ggml's `SSM_SCAN` and the state copy, take 13.8% and 8.3% of the Q4_K_M decode samples (F13).
   - The rest of the layer is mostly matrix-vector work on the weights, which carries most of the bytes per token. Decode as a whole runs at 99–103% of the read-only-bandwidth prediction with the corrected high byte count (F20). (Corrected on 13 Nov: this used to say ggml runs that work "at the memory limit", which F20 cannot confirm.)
   - (Added 13 Nov, review finding R-18.)
5. **Spread rule** (logged 12 Nov 21:33:54, before any rerun):
   - Cells with a CV above 5% are rerun as whole cells, for at most 2 rounds.
   - The last round is reported, nothing is dropped, and cells still above 5% get the flag `cv` (F9).
6. **Sweep 2** (logged 22:38:12, before any sweep-2 data):
   - The whole kernel grid was measured a second time, and sweep 2 with its reruns is the reported kernel data.
   - The reason given at the time, that the first sweep was slowed by a background app, did not hold: sweep 2 reproduced sweep 1 (F11).
7. **Heat check** (logged 23:59:08): an added diagnostic that replaces no data. Its pre-registered rule found the heat explanation not supported (F12).
8. **Analysis additions made after seeing the data:**
   - the two kernel checks, the fastest run per cell and sweep 2 without its reruns (F11);
   - in the profile, our kernels' functions counted as SSM_SCAN and libgomp's unresolved spin-loop addresses counted as THREAD_SYNC (F13);
   - the read-only DRAM bandwidth drawn as the upper prediction line, which the prediction notes already named. (It was called a "ceiling" until 13 Nov; it is not one, see F13.)
   - on 13 Nov: the experiment's predicted and measured speed-ups and its projection for the model (F19); the decode bandwidth summary (F20); the top three operators and the finer relabelling of profile symbols (F13); the bytes each STREAM kernel really moves (F13); and the last-attempt rule for the STREAM summary (F17). Later the same day: the checksum summary of all timed kernel runs (F17), the traffic runs' speed against the timed runs (F20), and pooled laptop values in the PARAM table (F17).
9. **Hygiene lapses:**
   - A desktop app ran in the background during the first kernel sweep, until 12 Nov 19:46, when it was quit with the team's approval. Sweep 2 ran without it and gave the same results (F11).
   - A second desktop app stayed open, minimised, during every run, because the session that ran the measurements lives in it. It averaged about 21% of one CPU over its lifetime, read once from the process table at 19:46 on 12 Nov; no file stores this reading.
10. **Subnormal timing test** (logged 13 Nov 00:53:41): the timing half of edge case E07. It is an added measurement that replaces no data (F15).
11. **Hardware record, operator test and buffer sizes** (logged 13 Nov 01:59:45): checks added after the review (R-05, R-16). They replace no data (F16).
12. **Byte and FLOP counts corrected after the data were seen** (R-01, F17):
    - The pre-registered byte count counts the whole embedding matrix per token. It stays unchanged, and it is shown next to a labelled correction.
    - FLOPs are now counted from the matrix weights only.
13. **Health flags that never trigger a rerun** (R-11):
    - Our written plan said that flagged runs are rerun, but three gate flags were implemented as flags only, before the first timed run:
      - **load:** every run starts above 0.5, because the 1-minute load average includes our own previous run;
      - **start temperature:** 99 of the 900 reported sweep-2 runs (11.0%) started at 61–63 °C; over all 1,536 sweep-2 attempts, reruns included, it is 143 (9.3%). The reason is that the reading is taken just after the 60 °C check passes. (The scope was corrected on 13 Nov, check finding V-05.)
      - **free memory:** at least 4 GiB was available before every run, so this flag never fired.
    - Every row keeps these flags.
14. **Model repeats** (R-10, F17): each model point is three repetitions inside one `llama-bench` process, not three separate launches. Their spread is within one process.
15. **The "scalar" variant relabelled** (R-03, F11): it is plain C++ that gcc vectorised to AVX2. It is now called "plain C++ (gcc auto-vectorised)". No data changed.
16. **The model sweep design** (second review, P-05):
    - The PDF asks for prompt length × context length × threads × quantization.
    - We varied one factor at a time around 4 threads: prompt and context lengths at 4 threads, and threads 1–4 at prompt 512 and context 1k, for both quantizations.
    - Reason: one 32k prefill point (a warm-up and 3 repetitions) takes 26–38 minutes at 4 threads, and much longer at fewer threads.
17. **Sample outputs and llama.cpp's own timings** (logged 13 Nov 07:48:17): checks added after the second review (P-04, P-02). They replace no data (F18).
