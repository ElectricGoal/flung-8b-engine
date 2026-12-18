# OrbitQuant on the FLUNG 8B engine (agent b)

## Verdict

Yes. `orbit_mix` (rotated W4, int4 activations except int8 on mlp.2) runs 18 % faster per forward than SVDQ with 820 MB less VRAM, no calibration data, and accuracy at or above SVDQ's (agreement, GSM8K, HumanEval, long-prompt recall; within noise except recall).
`orbit_m8w` (int8 also on mlp.0) matches GPTQ v1's agreement and HumanEval at 6 % less time than SVDQ.
Cost: departures from the paper (uniform int4 grid, int8 where FLUNG's rotated inputs are heavy-tailed); the paper's own W4A4 form scores 0.935 agreement here, far below SVDQ's 0.975.

## What I built

An integer-tensor-core form of OrbitQuant (arXiv 2607.02461), end to end: converter, engine file format, runtime and
kernels. All four trunk linears of the 34 blocks (qkv, proj, mlp.0, mlp.2) use it; everything else is as in the
GPTQ/SVDQ engines (int8 output head, fp16 KV or fp8 KV, the same sampler).

**Rotation (paper eq. 9).** Pi_d = blkdiag(H_h D_1 .. H_h D_{d/h}) P_pi with h the largest power of two dividing d
(3584 = 7 x 512, 9600 = 75 x 128), one uniform random permutation and one sign vector per input size, drawn from a
fixed seed (`tools/orbit.py`). Offline the converter rotates each weight row (W' = W Pi^T); online one CUDA kernel per
linear (`orbit_prep_reg_kernel` in `src/gemm_orbit.cu`, one CTA per token) gathers the token through the permutation
and signs, runs the fast Walsh-Hadamard transform per block, picks the token scale and writes the integer codes
directly in the tensor-core fragment order. The rotation cancels in W' x' = W x; no inverse is ever applied.
- qkv and mlp.0 read the residual stream through the modulated LayerNorm inside the same kernel (the modulation is a
  per-step elementwise affine; it is applied before the rotation, so it does not need to commute with it).
- mlp.2's permutation is folded into mlp.0's output rows by the converter (gate and up rows reordered together), so
  the SwiGLU output comes out already permuted and mlp.2's kernel only applies signs and Hadamard.

**Grids the integer kernels can run.** The paper quantizes with a non-uniform Lloyd-Max codebook and computes in bf16
(fake quant; its section on limitations says no kernel runs on the codebook). Here:
- int4 x int4 linears (`mma m16n8k64 s4.u4`): weights and activations on the uniform midrise grid
  (j + 1/2) * step, j in [-8, 7], with step = 0.3352 * rms, the MSE-optimal uniform step for N(0, 1) (MSE 0.01154 vs
  0.00950 for Lloyd-Max). One scale per weight row (rms of the row) and one per token (rms of the token, the paper's
  norm; no max search, no clipping search). The +1/2 offsets become two per-row / per-token sums added once in the
  epilogue. int32 accumulation over all of K, one multiply per output.
- int8-activation linears (`mma m16n8k32 s8.s8`): the weight keeps the paper's 4-bit Lloyd-Max codebook; the kernel
  expands each 4-bit code to the codebook value scaled to int8 (`-127 .. 127`) with byte permutes (`prmt`, 4 per 8
  codes), so the GEMM runs on the non-uniform codebook at int8 tensor-core speed. Activations: int8, absmax per token.
- No per-group scales, no zero points, no low-rank branch, no smoothing, no calibration data. The engine file is
  4.46 GB (packed 4-bit codes plus two floats per row).

**Differences from the paper, and why.**
1. Uniform grid instead of Lloyd-Max for int4 x int4 linears: integer tensor cores need uniform codes. Costs
   0.1074 vs 0.0975 relative weight error (measured on FLUNG's rotated rows, which do follow N(0, 1/d): kurtosis 0.00).
2. Absmax token scale for int8 activations instead of the fixed grid: at 8 bits the fixed grid clips (see What failed).
3. A second RPBH round (own permutation and signs) on some inputs (`--orbit-twice`), not in the paper: on mlp.2's
   input (the SwiGLU output) one round leaves heavy tails (excess kurtosis 6.5, 1.7 % of coordinates beyond the outer
   codebook level vs 0.6 % for a Gaussian), because a few huge channels are spread over only the 128 coordinates of
   their Hadamard block. A second permutation sends those 128 coordinates to different blocks, and the second
   Hadamard spreads them over all 9600 (kurtosis 0.08). Cost: one more shared-memory gather and transform in the
   prep kernel.
4. int4 and int8 activations are chosen per linear type (`--orbit attn.qkv:4,...`): mlp.0 and mlp.2 are the inputs
   where 4-bit activations cost the most (fake quant, from all int8 at 0.9636: int4 with its uniform weight grid on
   mlp.0 alone costs 1.1 points of agreement, on qkv alone 0.7, on qkv + proj + mlp.0 2.3).
5. Optional per-row weight scale by least squared error on the row (`--orbit-wmse`, 33 multipliers of the rms scale,
   still data-free). No measurable effect in the engine (What failed).
6. The modulation (adaLN) projections stay as they are in the other engines (precomputed per step), like the paper.

**Kernels.** `src/gemm_orbit.cu`, about 400 lines, replaces gemm_a4.cu's per-group scales and low-rank branch:
- `orbit_prep_reg_kernel`: one CTA (256 threads) per token. Gather through the permutation with signs (and LN +
  modulation for qkv / mlp.0), then the Hadamard butterflies in registers: each warp owns whole 512- or 128-wide blocks,
  strides below 16 (or 4) in registers and the rest by warp shuffles, so there is no barrier per stage. The second
  round gathers through shared memory. Then the token scale and the codes, written in the A-fragment order.
  It replaced a first version that ran every butterfly stage through shared memory: 3 us faster per 3584-wide input,
  14 us (one round) and 21 us (two rounds) per 9600-wide input (`test_orbit`, both checked against the Python reference).
- `orbit_gemm_kernel<AB, GLU>`: the register-direct structure of gemm_a4.cu (weights from global memory straight to
  registers, 2 warps x 64 rows x 32 columns per CTA, split-K), int32 accumulators over the whole K, epilogue
  `y = sx * sw * (acc + cx + cw)`. With GLU (mlp.0) the converter interleaves gate and up rows per 32 so the epilogue
  writes silu(gate) * up in fp16 directly.
- Time per op in a forward (`FLUNG_PROFILE`, ungraphed, ms, job 8), `orbit_mix` vs SVDQ: qkv 4.32 vs 5.57, proj 1.94
  vs 2.30, mlp.0 7.45 vs 9.82, mlp.2 (int8) 4.78 vs 5.04; total 24.1 vs 28.4. `orbit_m8w`'s int8 mlp.0 takes 9.69.
- Speed of the GEMM alone vs SVDQ's (`test_orbit` / `test_gemm_a4`, RTX 4060, ms): qkv 0.103 vs 0.145, proj 0.049 vs
  0.058, mlp.0 with GLU 0.216 vs 0.252, mlp.2 0.124 vs 0.168 (int8 activations: 0.207).

**Variants** (all data-free, 4.46 GB engine files; activation bits per linear qkv / proj / mlp.0 / mlp.2):

| Engine | Activations | Rounds | Weight scale | Agreement, 4 golden runs | natalia_s64 | ms / forward (bench) |
|---|---|---|---|---|---|---|
| `orbit_a4t2` | 4 / 4 / 4 / 4 | 2 on mlp.2 | rms | 0.9454 | 0.9723 | 23.2 |
| `orbit_a4t2w` | 4 / 4 / 4 / 4 | 2 on mlp.2 | MSE | 0.9431 | 0.9734 | 23.1 |
| `orbit_mix` | 4 / 4 / 4 / 8 | 1 | rms | **0.9485** | 0.9723 | 24.1 |
| `orbit_mixw` | 4 / 4 / 4 / 8 | 1 | MSE | 0.9454 | 0.9695 | 24.5 |
| `orbit_m8` | 4 / 4 / 8 / 8 | 1 | rms | **0.9561** | 0.9799 | as m8w |
| `orbit_m8w` | 4 / 4 / 8 / 8 | 1 | MSE | 0.9555 | 0.9808 | 25.9 / 27.5 |
| `orbit_a8` | 8 / 8 / 8 / 8 | 1 | rms | | 0.9826 (earlier binary) | 30.6 vs SVDQ 29.0 (job 2b) |
| SVDQ | | | | 0.9450 | 0.9746 | 28.7 |
| GPTQ v1 | | | | 0.9556 | 0.9858 | 33.3 |

Agreement over four golden runs: teacher-forced, mean of natalia_s64, natalia_s32, chat0_s64, chat0_s32 (no exam
problems; `eval/orbit/agree.sh`, final binary). Bench: one GSM8K prompt, 64 steps, no early stop, fp8 KV,
`tests/bench.sh`, engines alternated in one GPU slot (the earlier prep kernel; the final one is about 1 ms faster).
The full runs were meant to go to the best of each pair. A locale bug in the pick (printf with a comma decimal) made the
job take `m8w` and `mixw`. `m8` and `m8w` tie (0.9561 vs 0.9555), so `m8w` stayed the accurate variant; the fast one
was corrected to `mix` before its full run.

## Scorecard

RTX 4060 Laptop, 64 steps, all four columns measured in my GPU slots with the final binary. `orbit_m8w` ran back to
back with SVDQ (job 6), `orbit_mix` back to back with GPTQ v1 (job 7). My SVDQ and GPTQ runs reproduce `fast_svdq` and
`fast_gptq` seed 1973 exactly (same answers on every problem).

| Row | SVDQ | GPTQ v1 | **orbit_mix** (fast) | **orbit_m8w** (accurate) |
|---|---|---|---|---|
| Activations qkv / proj / mlp.0 / mlp.2 | int4 + rank-128 fp16 | int8 g128 | 4 / 4 / 4 / 8 | 4 / 4 / 8 / 8 |
| Agreement with bf16, natalia_s64 | 0.9746 | 0.9858 | 0.9723 | 0.9808 |
| Agreement, mean of 4 golden runs | 0.9450 | 0.9556 | 0.9485 | 0.9555 |
| GSM8K, first 200, seed 1973 | 88.5 | 87.5 | 89.0 | 88.0 |
| HumanEval, all 164, seed 1973 | 64.6 | 67.7 | 70.1 | 67.1 |
| GSM8K, seeds 1973 / 1974 / 1975 (mean) | 88.5 / 90.0 / 86.0 (88.2) * | 87.5 / 89.5 / 90.5 (89.2) * | 89.0 / 87.5 / 88.5 (88.3) | 88.0 / 88.0 / 86.5 (87.5) |
| HumanEval, seeds 1973 / 1974 / 1975 (mean) | 64.6 / 68.3 / 63.4 (65.4) * | 67.7 / 67.7 / 71.3 (68.9) * | 70.1 / 66.5 / 67.7 (68.1) | 67.1 / 68.3 / 70.7 (68.7) |
| Paired vs SVDQ (`compare.py`, 3 seeds) GSM8K / HumanEval | | | +0.2 [-3.2, 3.5] p 0.86 / +2.6 [-1.4, 6.7] p 0.86 | -0.7 [-4.0, 2.5] p 1.00 / +3.3 [-1.0, 7.5] p 0.72 |
| Paired vs GPTQ v1 (3 seeds) GSM8K / HumanEval | | | -0.8 [-3.7, 2.0] p 0.84 / -0.8 [-4.7, 2.9] p 0.71 | -1.7 [-4.3, 0.8] p 0.31 / -0.2 [-4.3, 3.9] p 0.47 |
| Paired, seed 1973 only, vs SVDQ GSM8K / HumanEval | | | +0.5 (9 better, 8 worse) / +5.5 (13 / 4, p 0.05) | -0.5 / +2.4 |
| Paired, seed 1973 only, vs GPTQ v1 GSM8K / HumanEval | | | +1.5 (10 / 7) / +2.4 (13 / 9) | +0.5 / -0.6 |
| Time per forward, ms (eval runs, GSM8K / HumanEval) | 30.67 / 30.90 | 35.15 / 35.03 | **25.20 / 25.43** | 28.75 / 28.88 |
| vs SVDQ | | +14 % | **-18 %** | -6 % |
| tok/s (eval runs, GSM8K / HumanEval) | 141.6 / 188.4 | 131.9 / 181.8 | 153.7 / 225.4 | 151.5 / 220.5 |
| Peak VRAM at `--ctx 4096` (fp16 KV), MB | 7643 | 6976 | 6823 | 6823 |
| Weights in VRAM, MB | 5233 | 4565 | 4411 | 4411 |
| Engine file, bytes | 5 279 433 984 | 4 612 122 880 | 4 458 028 800 | 4 458 032 896 |
| Recall 4000 / start, exact of 20 (fp8 KV; bf16: 9) | 1 | 2 | **11** | 6 |
| Recall 6000 / middle, exact of 20 (fp8 KV) | 7 | 7 | **18** | 14 |
| Peak VRAM in the recall runs, 4000 / 6000 tokens, MB | 6632 / 7106 | 5966 / 6440 | 5812 / 6286 | 5812 / 6286 |
| Time per forward, bench (one prompt, fp8 KV, 3 rounds alternated, job 8) | 28.75 | 33.06 | 23.60 | 26.15 |
| Calibration data needed | yes | yes | **no** | **no** |

\* `fast_svdq` / `fast_gptq` from `eval/results` (same GPU, earlier binary); seed 1973 equals my runs.
Brackets: 95 % bootstrap interval of the mean per-problem difference, in points; p: two-sided sign test.

## What failed

Fake-quant numbers are from `ref/study.py` (teacher-forced argmax agreement with bf16 over 4 golden runs, 110 denoise
steps; bf16 floor 0.9956; GPTQ v1 as the engine runs it, W4 g128 + A8 g128: 0.9568). Engine numbers are
`tests/replay_golden.sh natalia_s64`.

| What | Agreement | Why it failed |
|---|---|---|
| The paper as written: Lloyd-Max W4A4, norm scales, RPBH (fake quant) | 0.9035 | rotated mlp.2 inputs are not Gaussian (below) |
| The same with integer grids, all int4 (engine `orbit_a4`) | 0.9350 (natalia) | same |
| Paper form without the permutation (fake quant) | 0.8830 | the permutation matters (+2 points) |
| Per-row W4 without any rotation, A8 (fake quant) | 0.3329 | the rotation is what makes per-row scales work |
| Fixed-grid (norm) int8 activations (fake quant, `ob_uni_w4a8`) | 0.9353 vs 0.9560 absmax | clipping at 3.94 rms hurts at 8 bits on heavy-tailed mlp.2 |
| Absmax instead of the fixed grid for int4 (fake quant, mix) | 0.9330 vs 0.9408 | on Gaussian inputs the fixed grid is the better int4 scale |
| Per-128 groups for mlp.2 int4 instead of a second round (fake quant) | 0.9394 / 0.9438 (norm / absmax) | less than int8 or a second round |
| Second round on all four inputs (engine `orbit_a4t`) | 0.9705 vs 0.9727 (only mlp.2) | no gain, +1.7 ms per forward |
| Per-row MSE weight scale `--orbit-wmse` (engine, mean of 4 golden runs) | mix 0.9454 vs 0.9485, a4t2 0.9431 vs 0.9454, m8 0.9555 vs 0.9561 | fake quant promised +0.5 points (0.9457 vs 0.9408); rows are Gaussian, so the rms scale is already near optimal |
| Second round on mlp.2 instead of int8 there (all int4, `orbit_a4t2`) | 0.9454 vs 0.9485 (`mix`), 1 ms faster | int4 on a Gaussian-ized mlp.2 still loses to int8 |
| All int8 activations (`orbit_a8`) | 0.9826 natalia, 30.6 ms vs SVDQ 29.0 | not faster than SVDQ; `m8w` gets the same agreement faster |

Rotated marginals (`ref/orbit_marginals.py`, natalia_s64, 9 blocks, prefill + denoise tokens; for N(0, 1): excess
kurtosis 0, 0.63 % of coordinates beyond the outer 4-bit Lloyd-Max level 2.73):

| Input | Kurtosis, 1 round | Beyond 2.73 | int4 error (fixed grid) | Kurtosis, 2 rounds | int4 error |
|---|---|---|---|---|---|
| qkv (LN + modulation) | 0.18 | 0.80 % | 0.111 | 0.00 | 0.107 |
| proj (attention output) | 0.04 | 0.66 % | 0.109 | -0.01 | 0.107 |
| mlp.0 (LN + modulation) | 0.06 | 0.69 % | 0.108 | 0.01 | 0.108 |
| mlp.2 (SwiGLU output) | 6.46 | 1.72 % | 0.316 | 0.06 | 0.111 |
| weight rows (all four) | 0.00 to 0.01 | 0.63 % | 0.107 | | |

Without the permutation, proj inputs get kurtosis 0.81 (attention heads with large outputs stay in one block).

## How to reproduce

On the laptop, in `repo/` (branch `exp/orbitquant-b`), inside a GPU slot for everything but the build:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build -j6
python tools/orbit.py                                   # self-test of the rotation and grids (CPU)
# engine files (about 1 minute each on the GPU, no calibration data):
python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_mix.eng --orbit attn.qkv:4,attn.proj:4,mlp.0:4,mlp.2:8
python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_m8w.eng --orbit attn.qkv:4,attn.proj:4,mlp.0:8,mlp.2:8 --orbit-wmse
python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_a4t2.eng --orbit 4 --orbit-twice mlp.2   # all int4
# kernel checks against a Python reference (tests/make_orbit_case.py OUT N K ABITS NORM ROUNDS):
python tests/make_orbit_case.py out/t/o.bin 3584 9600 4 1 2 && build/test_orbit out/t/o.bin 2
# scorecard rows
tests/replay_golden.sh natalia_s64 out/flung8b_orbit_mix.eng
bash eval/orbit/agree.sh out/flung8b_orbit_mix.eng natalia_s64 natalia_s32 chat0_s64 chat0_s32
bash eval/orbit/evals.sh orbit_mix_f out/flung8b_orbit_mix.eng 0    # GSM8K 200 + HumanEval 164, seed 1973, 64 steps
SEEDS=1974,1975 bash eval/orbit/evals.sh orbit_mix_f out/flung8b_orbit_mix.eng 0
python eval/orbit/scorecard.py orbit_b_svdq orbit_b_gptq orbit_mix_f orbit_m8w_f
python eval/compare.py --task humaneval --steps 64 fast_svdq orbit_mix_f
python eval/recall.py --engine out/flung8b_orbit_mix.eng --tag orbit_mix_f --kv-fp8 --sizes 4000 --places start
# rotated marginals (CPU) and the fake-quant sweeps (GPU)
python ref/orbit_marginals.py golden/natalia_s64 0,4,8,12,16,20,24,28,33
bash eval/orbit/study3.sh
```

The GPU job scripts that produced every number here are `eval/orbit/job*.sh` and `eval/orbit/study*.sh`; their logs
are in `eval/orbit/logs/`.

## Not done and risks

- All GSM8K / HumanEval differences to SVDQ and GPTQ v1 are within noise (three seeds, 95 % intervals contain 0, sign
  tests p > 0.3). The claim is "not worse than SVDQ", not "better". The recall cells are the only clear accuracy gain
  (11 vs 1 and 18 vs 7 of 20), on 20 prompts per cell and one seed.
- Agreement differences between variants are small (0.3 to 1 point); natalia_s64 alone ranked them differently from
  the four-run mean (for example `mix` 0.9771 with the earlier binary, 0.9723 with the final one). I picked by the
  four-run mean.
- Not run: MBPP, SVAMP, the NVIDIA L4, fp8 KV in the accuracy runs (the speed bench uses it), recall cells other than
  4000/start and 6000/middle.
- The rotation seeds are fixed (`tools/orbit.py`: `rpbh(d, 0)` and `rpbh(d, 1)`); other seeds were not tried.
- Kernel limits: the register transform handles Hadamard blocks of 512 (K <= 4096) and 128 (K <= 10240); other shapes
  fall back to the shared-memory transform. The second round needs K <= 9728. All trunk linears must be OrbitQuant or
  none; per linear type the activations may be int4 or int8.
- int4-activation linears use the uniform grid for the weights too: in fake quant that costs 0.9 points of agreement
  against the Lloyd-Max codebook (`ob_unimse_w4a8abs` 0.9546 vs `ob_lloyd_w4a8abs` 0.9636), which is the main price of
  running on int4 tensor cores.
- Engine files of the variants not kept (to stay under 40 GB) are rebuilt in about a minute with `tools/convert.py`.
