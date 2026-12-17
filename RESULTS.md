# Measured results

Unless a section says NVIDIA L4, numbers were measured on the owner's laptop: NVIDIA RTX 4060, 8 GB VRAM (sm_89), 16 GB RAM, nvcc 13.5, driver 620.85.02.
Settings: seed 1973, temperature 0.3, top-p 0.9, stable-stop 4.
Defaults unless stated: engine `out/flung8b.eng` (W4 g128 GPTQ v1 trunk, W8 head and input projection), fp16 KV, `--ctx 4096`, and fp16-accumulate GEMMs.
The engine default is now W4A8 (int8 activations, see "Task eval" below). Sections measured before that
change used fp16 activations: there "default" means what is now `--no-a8`, and `--a8` means the per-token W4A8 of that time, since replaced by the per-group version below.
The GPU was shared with the reference jobs, and runs were serialized with `flock /tmp/flung-gpu.lock`.

## Converter (step 1)
- The engine file is 4.61 GB. The lossless parts check exact: schedule, modulation tables (to fp16), and embed (`tools/check_convert.py`).
- Block 0 through the precomputed table matches the reference to rel 3e-4.
- Peak RAM (RSS, `ru_maxrss`) of the default GPTQ conversion: 7445 MB, CPU only. It took 52 s with the model files already in the page cache. The rebuilt file matched the published one byte for byte (sha256 `3c33ad8b...492f`).
- RTN W4 weight relative error is 0.10-0.12.

## Kernel parity (same quantized weights, fp32 CPU reference)
- Per-layer hidden-state relative error is 3e-5 to 2.4e-4 (`tests/parity_layers.py`).

## Parity vs the bf16 golden dumps (`tests/replay_golden.sh natalia_s64`)
Golden free run: 44 forwards per block.

| engine | teacher-forced argmax agreement | free replay forwards/block |
|---|---|---|
| W4 RTN | 97.8% (s64), 96.5% (s32) | 18-20 |
| W4 GPTQ, fp16 activations (`--no-a8`) | 98.6% (s64), 97.6% (s32) | 39 |
| W4A8 GPTQ, per-group (default) | 98.54% (s64), 97.49% (s32) | 31 (s64) |
| W8 trunk (control, needs `--ctx 256`) | 99.75% (s64) | 44, block ids 128/128 identical to golden |
| W8 trunk + `--kv-fp8` | 99.54% | 44 |

- W8 control per-layer cosine is ≥ 0.9997 at block 0 step 0 and ≥ 0.99996 on the clean pass.
- W8 control at steps 32: 12 forwards/block vs the golden's 14, with 98.7% trajectory agreement.
- fp16 accumulation does not change parity (97.83% either way, RTN).
- Conclusion: the runtime is correct, and the remaining gap to bf16 is W4 weight quantization.
- The study puts teacher-forced agreement at 99.56% for the bf16 floor and 95.4-95.8% for W4 RTN/AWQ/GPTQ.

## Speed (step 5)
Per-op time per forward, from `FLUNG_PROFILE=1` (ungraphed, GPTQ, fp16 accumulate):

| op | ms |
|---|---|
| mlp0 GEMM | 21.1 |
| qkv GEMM | 10.9 |
| mlp2 GEMM | 10.0 |
| head GEMM | 4.8 |
| proj GEMM | 4.1 |
| sampler | 3.1 |
| attention | 1.1 |
| elementwise | ~3.5 |
| total | ~59 |

The same profile is ~72 ms with `--acc32`.

GEMM microbenchmark: W4 runs at 18-22 TFLOPS with fp32 accumulation and 31-38 TFLOPS with fp16 accumulation; W8 runs at 22.7 TFLOPS.

Prompt benchmark (`tests/bench_prompts.sh`, CUDA graphs, seed 1973):

| prompt | steps | tokens | blocks | fwd/block | tok/s | ms/forward | peak VRAM MB |
|---|---|---|---|---|---|---|---|
| gsm8k0 | 64 | 106 | 1 | 14 | 126.6 | 55.8 | 6976 |
| humaneval0 | 64 | 164 | 2 | 13.5 | 86.3 | 65.6 | 6976 |
| chat0 | 64 | 65 | 1 | 18 | 53.9 | 63.5 | 6976 |
| natalia | 64 | 65 | 1 | 50 | 19.2 | 66.4 | 6976 |
| gsm8k0 | 32 | 106 | 1 | 16 | 107.1 | 58.2 | 6930 |
| humaneval0 | 32 | 164 | 2 | 11.5 | 100.8 | 65.1 | 6930 |
| chat0 | 32 | 65 | 1 | 20 | 51.1 | 60.6 | 6930 |
| natalia | 32 | 69 | 1 | 19 | 55.6 | 62.0 | 6930 |

- Weights take 4565 MB in VRAM.
- A 52-token prompt prefills in ~76 ms.
- tok/s is dominated by forwards per block, which varies a lot with near-tie flicker in the stop rule (see SAMPLER_NOTES.md).

## Task eval: per-group W4A8 (current default)
Int8 activations now use one scale per token and per group of 128 inputs (before: one per token), and mlp2 runs int8
too. Binary c35beb4b, 64 steps, 3 seeds, HumanEval-164 and GSM8K-200, same engine file. Both HumanEval columns use the
current scorer.

| activations | HumanEval | tok/s | fwd/blk | GSM8K | tok/s | fwd/blk | peak VRAM |
|---|---|---|---|---|---|---|---|
| per-group int8, all 4 linears (default) | 68.70 | 159.6 | 16.88 | 88.33 | 115.0 | 21.50 | 6978 MB |
| per-token int8, mlp2 fp16 (previous default) | 69.72 | 147.8 | 17.43 | 88.67 | 103.7 | 22.60 | 6978 MB |

- Paired, new minus previous: HumanEval -1.02 pt, 95% CI [-3.46, 1.22], p = 0.50; GSM8K -0.33 [-2.33, 1.5], p = 1.0.
  No measurable change in quality.
- HumanEval, new minus original bf16: -0.20 pt [-3.86, 3.25], p = 0.54.
- Replies: `eval/results/engine_fix_g128_{gsm8k,humaneval}_s64.jsonl`.

## Weight versions: GPTQ v1 (default), GPTQ v2 and SVDQ
Three sets of 4-bit trunk weights for the same model. All three are on [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine);
the [README](README.md#weight-versions) has the download and convert commands. The head and input projection are the same W8.

| | GPTQ v1 (default) | GPTQ v2 | SVDQ |
|---|---|---|---|
| engine file on Hugging Face | `flung8b_gptq.eng` | `flung8b_gptq_v2.eng` | `flung8b_svdq.eng` |
| weights only | `gptq/` | `gptq_v2/` | `svdq/` |
| weights | 4-bit, groups of 128 | 4-bit, groups of 128 | 4-bit, groups of 64, plus a rank-128 fp16 branch |
| activations | int8, groups of 128 | int8, groups of 128 | int4, groups of 64 |
| calibration prompts | 6, written by hand: 2 chat, 2 code, 2 math | 256: 128 general, 64 math, 64 code | same 256 as v2 |
| GSM8K questions among them | 2, from the training set | none | none |
| rounding fitted to | the layer inputs in bf16 | the inputs after int8 rounding | the inputs after int4 rounding |
| damping | 0.01 | 0.001 | 0.001 |
| layer error on 16 held-out prompts, v1 = 1 | 1 | 0.72 | 1.00 |

**What differs between the two GPTQ versions:** only the calibration. The file format, size, speed and memory are the same.
v2 uses more prompts, none from GSM8K, MBPP, HumanEval or SVAMP, and fits the rounding to the int8 inputs the engine really
uses. That makes v2 the cleaner comparison, but its scores are not measurably better (below), so v1 stays the default.

The 256 prompts are in `golden/quant/refit/calib_mixed_prompts.jsonl` (240 fitted, 16 held out). They are a fixed random pick from
[Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
[MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) (training set) and
[CodeAlpaca 20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k).

### Scores
NVIDIA L4 (24 GB, sm_89, Google Colab), CUDA 13.0, 64 steps, 3 seeds. HumanEval has 164 problems, the others 200. MBPP and
SVAMP were added here as a second code and a second math test. On HumanEval and GSM8K, v1 gives the same replies on the L4 as
on the laptop (1092 of 1092).

| | HumanEval | GSM8K | MBPP | SVAMP |
|---|---|---|---|---|
| GPTQ v1 (default) | 68.70 (67.68/67.68/70.73) | 88.33 (88.0/88.5/88.5) | 68.33 (68.5/68.0/68.5) | 86.00 (86.5/85.5/86.0) |
| GPTQ v2 | 65.85 (65.24/66.46/65.85) | 89.33 (88.0/91.0/89.0) | 67.00 (68.0/67.5/65.5) | 86.17 (87.5/85.5/85.5) |
| SVDQ | 65.24 (65.85/64.63/65.24) | 89.50 (90.0/88.0/90.5) | 67.17 (65.0/67.5/69.0) | 88.83 (90.5/87.5/88.5) |

Paired per problem, minus v1, in points with 95% CI and sign test p:

| | HumanEval | GSM8K | MBPP | SVAMP | all 764 problems |
|---|---|---|---|---|---|
| GPTQ v2 | -2.85 [-6.71, 1.02] p=0.28 | +1.00 [-1.5, 3.5] p=0.21 | -1.33 [-5.0, 2.33] p=0.74 | +0.17 [-1.33, 1.83] p=0.77 | -0.65 [-2.18, 0.83] p=0.69 |
| SVDQ | -3.46 [-7.93, 0.81] p=0.30 | +1.17 [-1.33, 3.67] p=0.21 | -1.17 [-4.83, 2.5] p=0.54 | +2.83 [0.17, 5.83] p=0.54 | 0.00 [-1.66, 1.66] p=1.0 |

- No version is measurably better or worse than v1 overall. SVDQ on SVAMP is the only range without 0, and one such result
  among this many comparisons can be luck.
- A lower layer error did not give higher scores.

### Speed and memory
MBPP and SVAMP, run on the same L4. v1's HumanEval and GSM8K runs were on another L4, so they are left out.

| | ms/forward MBPP / SVAMP | tok/s MBPP / SVAMP | fwd/blk MBPP / SVAMP | VRAM at ctx 4096 | engine file |
|---|---|---|---|---|---|
| GPTQ v1 | 30.1 / 30.1 | 127.7 / 129.3 | 20.01 / 21.49 | 7038 MB | 4.61 GB |
| GPTQ v2 | 29.8 / 30.1 | 126.5 / 131.5 | 18.99 / 21.59 | 7038 MB | 4.61 GB |
| SVDQ | 36.6 / 37.5 | 80.4 / 104.5 | 18.14 / 22.54 | 7724 MB | 5.28 GB |

- SVDQ was slower in this engine because reading the 4-bit weights takes most of the time, so int4 activations saved little, while the
  fp16 branch added work. The next section fixes that. The new engine was not timed on the L4.
- SVDQ needs about 0.7 GB more than v1, so on an 8 GB card use `--kv-fp8` or a smaller `--ctx` if other programs need VRAM.

### Faster engine
The speed table above is the engine before this change. Graphed ms/forward, gsm8k0, stop rule off, fp8 KV, median of 7 runs alternating old
and new (old = 26bbea0):

| | RTX 4060 old | new | | L4 old | new | |
|---|---|---|---|---|---|---|
| SVDQ | 40.7 | 27.9 | -32% | 34.0 | 24.5 | -28% |
| GPTQ v1 | 36.9 | 33.3 | -10% | 28.1 | 25.0 | -11% |
| GPTQ v2 | not run | not run | | 28.8 | 25.5 | -11% |

v2 ran after the others on an already warm GPU; its format is the same as v1's. On the L4 with humaneval0: SVDQ 34.5 -> 24.7, v1 28.5 -> 25.3, v2
29.0 -> 25.6. Under the steady load of the exams the L4 reaches its 72 W limit and lowers its clock. MBPP / SVAMP, seed 1973, old -> new tok/s:

| | MBPP | SVAMP | ms/forward MBPP / SVAMP |
|---|---|---|---|
| SVDQ | 79 -> 114 | 106 -> 139 | 36.4 -> 26.3 / 37.3 -> 26.9 |
| GPTQ v1 | 127 -> 147 | 130 -> 146 | 30.0 -> 26.5 / 29.8 -> 26.6 |
| GPTQ v2 | 124 -> 137 | 134 -> 150 | 29.7 -> 26.4 / 29.9 -> 26.8 |

Same engine files. Per forward SVDQ is now clearly the fastest on the RTX 4060 and about level with GPTQ on the L4. Tokens per second also depend on
how long the replies are and how many forwards they take, so SVDQ can still be lower there, as on MBPP. VRAM is unchanged: SVDQ needs 7650 MB at ctx 4096 with fp16 KV.

Scores of the new engine against the runs above, 64 steps, same 3 seeds. SVDQ and v1 ran on the RTX 4060 (tags `fast_svdq`, `fast_gptq`), v2 on the
L4 (`l4_fast_gptq_v2`). The two GPUs give the same replies: 800 of 800 for SVDQ and v1 on MBPP and SVAMP, seed 1973 (`l4_fast_svdq`, `l4_fast_gptq`).

| | HumanEval | GSM8K | MBPP | SVAMP | all 764 problems, new minus old |
|---|---|---|---|---|---|
| SVDQ | 65.44 (64.63/68.29/63.41) | 88.17 (88.5/90.0/86.0) | 65.83 (65.0/66.5/66.0) | 88.00 (89.5/87.5/87.0) | -0.87 [-2.01, 0.22] p=0.35 |
| GPTQ v1 | 68.90 (67.68/67.68/71.34) | 89.17 (87.5/89.5/90.5) | 67.67 (67.0/67.5/68.5) | 84.83 (85.5/84.5/84.5) | -0.22 [-1.0, 0.52] p=1.0 |
| GPTQ v2 | 66.66 (63.41/66.46/70.12) | 88.67 (88.5/89.5/88.0) | 66.17 (67.5/68.0/63.0) | 85.50 (86.0/85.5/85.0) | -0.39 [-1.31, 0.52] p=0.21 |

- No set shows a measurable loss, but all three moved down, together -0.49 [-1.08, 0.07]. So I ran all three again, old and new engine, on 5 fresh
  seeds (1976-1980) on an L4. Tags: v1 `l4_head_old`, `l4_head_new`; v2 `l4_5s_gptq_v2_*`; SVDQ `l4_5s_svdq_*`.

  | | engine | HumanEval | GSM8K | MBPP | SVAMP | all 764 problems, new minus old |
  |---|---|---|---|---|---|---|
  | GPTQ v1 | old | 68.66 | 88.70 | 67.70 | 85.40 | |
  | | new | 69.39 | 89.20 | 67.70 | 85.70 | +0.37 [-0.18, 0.94] p=0.32 |
  | GPTQ v2 | old | 67.44 | 89.40 | 66.80 | 86.70 | |
  | | new | 66.34 | 89.00 | 67.30 | 86.00 | -0.39 [-1.02, 0.21] p=0.35 |
  | SVDQ | old | 64.87 | 88.10 | 66.10 | 88.10 | |
  | | new | 65.36 | 88.90 | 67.00 | 87.60 | +0.42 [-0.52, 1.36] p=0.14 |

  The drop did not repeat for v1 and SVDQ. The rule for v1, set before its run, was to go back to the fp16 head if the range is below 0, so the int8
  head stays. v2 runs the same code as v1, so its -0.39 is probably noise too. Old and new seeds together (8): v1 +0.15 [-0.33, 0.64],
  v2 -0.39 [-0.87, 0.07], SVDQ -0.07 [-0.83, 0.72].
- The three sets on the new engine, all 8 seeds (1973-1980), 6,112 answers each. tok/s: seeds 1976-1980 on the L4.

  | | HumanEval | GSM8K | MBPP | SVAMP | all 764 | minus v1 | tok/s HE / GSM8K / MBPP / SVAMP | peak VRAM |
  |---|---|---|---|---|---|---|---|---|
  | GPTQ v1 | 69.21 | 89.19 | 67.69 | 85.38 | 78.27 | | 231 / 170 / 147 / 144 | 7040 MB |
  | GPTQ v2 | 66.46 | 88.88 | 66.88 | 85.81 | 77.50 | -0.77 [-2.01, 0.49] p=0.42 | 233 / 176 / 146 / 143 | 7040 MB |
  | SVDQ | 65.40 | 88.62 | 66.56 | 87.75 | 77.63 | -0.64 [-2.18, 0.90] p=0.35 | 216 / 169 / 117 / 142 | 7709 MB |

  No set is measurably better overall. The largest single gaps are SVDQ minus v1 on HumanEval, -3.81 [-7.77, 0.23], and on SVAMP, +2.38 [-0.06, 5.06].
  An answer takes about the same time with all three on the L4 (0.77-0.79 s on average): SVDQ's lower tok/s on MBPP comes from shorter replies.
- I also compared SVDQ per step on the bf16 reference's own inputs (8 golden runs of 4 prompts, 187 steps). Argmax agreement with bf16: old
  93.18%, new 93.15%, difference -0.03 [-0.33, 0.26]. Relative x0 error: 0.217 old, 0.210 new. The int8 head alone changes agreement by -0.02 [-0.06, 0.03].

What [Nunchaku](https://github.com/nunchaku-ai/nunchaku) does that carried over: data stored in tensor-core register order, the low-rank
branch merged into the quantize and GEMM kernels. What is different here: a block is only 128 tokens, so reading the weights from DRAM
limits the speed, and most changes are about touching memory less.

| change | effect |
|---|---|
| Weights, scales and int4 activations go straight to registers: no shared memory, no barriers | SVDQ 41.9 -> 33.0 ms, all of the first four rows |
| `V x` is summed while x is quantized, `U (V x)` at the end of the GEMM | no extra passes over the activations |
| Zero points packed to 4 bits at load (lossless) and applied as extra ranks | 4 -> 2.5 bytes read per weight group |
| LN + modulation computed inside the quantize kernel | two kernels per layer less |
| SwiGLU at the end of the mlp0 GEMM, gate and value columns paired at load | 2.5 MB written instead of 9.8 MB, which did not fit in the L2 next to the weights |
| Output head on int8 tensor cores (`head.cu`), for both formats | 4.1 -> 2.8 ms |
| Sampler reads only the vocabulary chunks that can hold a kept token | 3.4 -> 0.1 ms, same output on the same logits |

Tried, no gain: prefetching weights one step ahead, other tile shapes and register counts, more K splits, `prefetch` instructions (they do
not bring data into the L2 on this GPU), and a second kernel that loads weights ahead of the GEMM (it hung).

The laptop GPU reaches about 80 C and lowers its clock, so single runs vary by 5-10%: compare alternating runs only.
Engine files with a low-rank branch on int8-activation linears are no longer supported; none was published.

### Other calibration data I tried
Same two methods, other prompts. Not recommended, listed so the choice above is visible.

| | calibration prompts | HumanEval | GSM8K | weights |
|---|---|---|---|---|
| GPTQ refit | v1's six + GSM8K and MBPP training questions | 68.70 | 90.17 | [earlier `gptq_v2/`](https://huggingface.co/ElectricGoal/flung-8b-engine/tree/ad683b93400f77567f9a508986527a0aaae316ac/gptq_v2) |
| GPTQ refit | general + code, no math | 64.63 | 89.00 | not published |
| SVDQ | v1's six + GSM8K and MBPP training questions | 65.45 | 88.00 | not published |

The first one looks best on GSM8K, but it was calibrated on GSM8K training questions, so that gain may come from matching the test's
style. That is why it was replaced.

### Files and how to repeat it
- Replies: `eval/results/engine_l4_<version>_<task>_s64.jsonl`, with `<version>` one of `gptq`, `gptq_v2`, `svdq`, `gptq_bench`,
  `gptq_general`, `svdq_bench` (the last three are the other calibration data). Table: `python eval/compare.py --task mbpp l4_gptq l4_gptq_v2 l4_svdq`.
- The published `flung8b_gptq_v2.eng` and `flung8b_svdq.eng` were converted again after the benchmark, on another CPU. The 4-bit layers are
  identical to the benchmarked ones; in the embedding and modulation tables up to 0.2% of the fp16 values differ in the last digit.
  These two files themselves were not benchmarked.
- Layer errors: `golden/quant/refit/layer_error_<version>.jsonl`.
- Make the weights (a GPU with about 20 GB of VRAM and about 110 GB of disk):

```sh
python ref/svdq_run.py collect  --model models/flung-8b --data out/calib --source mixed --prompts 256 --rows-per-pass 5
python ref/svdq_run.py quantize --model models/flung-8b --data out/calib --abits 8 --rank 0   --out out/gptq_v2   # GPTQ v2
python ref/svdq_run.py quantize --model models/flung-8b --data out/calib --abits 4 --rank 128 --out out/svdq      # SVDQ
```

  Both outputs load with `tools/convert.py --svdq <dir>`. The published `gptq_v2/` holds the same numbers under the key names of
  `gptq/`, so it loads with `--gptq`.

## Task eval: per-token W4A8 vs fp16 activations (earlier build)
The eval, binary d875be46, 64 steps, 3 seeds; HumanEval 164 and GSM8K 200 problems per seed, GPTQ engine.

| activations | HumanEval | tok/s | GSM8K | tok/s | peak VRAM |
|---|---|---|---|---|---|
| per-token int8 (`--a8`, default at the time) | 69.5 | 148 | 88.7 | 104 | 6978 MB |
| fp16 (`--no-a8`) | 68.1 | 104 | 89.5 | 73 | - |

Quality is within noise either way (+1.4 HumanEval, -0.8 GSM8K); throughput is ~1.4x. So W4A8 is the default.

## HumanEval: engine vs the original bf16 model
HumanEval-164, seeds 1973/1974/1975, 64 steps, stable-stop 4, same prompts and scorer. The bf16 model ran with its official,
unmodified code on an NVIDIA L4 (`eval/bf16_humaneval.py`).

| | seed 1973 | seed 1974 | seed 1975 | mean |
|---|---|---|---|---|
| original bf16 | 68.90 | 69.51 | 68.29 | 68.90 |
| engine, per-group W4A8 (default) | 67.68 | 67.68 | 70.73 | 68.70 |
| engine, per-token W4A8 (earlier build) | 68.90 | 69.51 | 70.73 | 69.72 |

- Default engine minus bf16: -0.20 pt, 95% CI [-3.86, 3.25], sign test p = 0.54 (10 problems better, 14 worse).
  Earlier build minus bf16: +0.81 [-2.24, 3.86], p = 1.0. So there is no measurable loss from W4A8.
- Over 492 samples (default engine): both right 316, only the engine right 22, only bf16 right 23, both wrong 131.
- Replies that are not valid Python: 8 of 492 for bf16, 5 of 492 for the default engine. The original model garbles code
  too, and there is no sign that W4A8 adds more.
- bf16 is 1.8 pt under the lab's 70.7 in this setup, so quantization does not explain the gap to the lab number.
- The earlier build shows 69.72 here and 69.51 above because the current scorer handles a stray code fence (one more pass).
- This run replaces an earlier one that scored 66.67 (65.24 / 66.46 / 68.29). That one streamed the model block by block
  (`ref/stream_model.py`) on a rented RTX 5060 Ti. The two runs differ by 2.24 pt [-0.41, 5.08], p = 0.50, which is
  within noise: expect a 3-seed mean to move by about 2 pt.
- Replies: `eval/results/ref_bf16_l4_humaneval_s64.jsonl` (this run), `eval/results/ref_bf16_humaneval_s64.jsonl` (the
  earlier one), `eval/results/engine_fix_g128_humaneval_s64.jsonl` and `eval/results/engine_gptq_a8_humaneval_s64.jsonl`.

## W4A8, per-group activations (current default)
All four trunk linears run int8 activations on int8 tensor cores (`mma.m16n8k32.s8.u8`), one scale per token and group
of 128 (`FLUNG_A8_MASK`, default 15). The head stays W8.

- GEMM unit check (`tests/a8_gemm_check.sh`): rel 6.5e-3 vs fp64 on every shape (per-token: 8.6e-3..9.1e-3).
- Error added by int8 activations, against the same build with `--no-a8 --acc32`:

  | pass | prompt | per-token, mlp2 fp16: last-layer rel. err / argmax agreement | per-group, all four |
  |---|---|---|---|
  | last prefill chunk | gsm8k0 | 0.136 / 92.1% | 0.015 / 97.7% |
  | last prefill chunk | humaneval0 | 0.493 / 94.5% | 0.023 / 97.7% |
  | block 0, step 0 | gsm8k0 | 0.075 / 91.4% | 0.029 / 96.1% |
  | block 0, step 0 | humaneval0 | 0.094 / 82.0% | 0.047 / 95.3% |

- ms/forward, graphed, gsm8k0, stop rule off, median of 5 alternating runs: 39.2 (previous build 45.7, `--no-a8` 60.4).
- Profile per forward (ungraphed): 35.0 ms (previous build 39.0, `--no-a8` 56.7).
  mlp0 10.3, qkv 5.6, mlp2 5.0, head 3.8, sampler 3.1, proj 2.6.
- Teacher-forced argmax agreement with the bf16 goldens, old and new build run on the same engine file:

  | golden run | steps | per-token (earlier) | per-group (default) | `--no-a8` |
  |---|---|---|---|---|
  | natalia_s64 | 44 | 98.47% | 98.54% | 98.62% |
  | natalia_s32 | 14 | 96.82% | 97.49% | 97.66% |
  | gsm8k0_s64 | 17 | 92.97% | 93.20% | 93.48% |
  | gsm8k0_s32 | 18 | 93.32% | 93.75% | 94.01% |
  | chat0_s64 | 27 | 92.36% | 92.65% | 92.33% |
  | chat0_s32 | 23 | 93.55% | 93.61% | 93.61% |
  | humaneval0_s64 | 23 | 95.25% | 95.11% | 95.14% |
  | humaneval0_s32 | 21 | 95.42% | 95.31% | 95.61% |
  | all steps | 187 | 95.13% | 95.28% | 95.35% |

  Per-group is higher than per-token in 6 of 8 runs. Int8 activations now cost 0.07 pt over all steps, against 0.22 pt
  before. Most of the remaining gap to bf16 comes from the W4 weights.
- The noise generator now clamps its uniforms below 1. This changes the noise slightly for some seeds (seen with 7 and
  1974, not 1973), so replies for those seeds can differ from older builds.
- The input projection now follows the fp16-accumulate default like the other GEMMs (before: always fp32). Its unit-check
  error goes from 6.4e-4 to 7.8e-4 and its time from 0.37 to 0.24 ms per forward. This can change replies with `--no-a8`
  too (2 of 4 test prompts, seed 1973); `--acc32` restores fp32. `--no-a8` has no task eval on this build.
- When more than 2048 tokens fall in the histogram bin at the top-p cutoff, the sampler now keeps that whole bin. Before,
  it kept a subset that depended on thread order. This changes replies at very high temperature (seen at 20). At the
  default 0.3 the overflow fallback was never used in the 1092 eval replies.

## W4A8, per-token activations (earlier build)
Everything in this section was measured with one activation scale per token. Trunk qkv, proj and mlp0 ran int8; mlp2
stayed fp16-dequant (`FLUNG_A8_MASK` was 7).

- GEMM unit check (`tests/a8_gemm_check.sh`): rel 8.6e-3..9.1e-3 vs fp64. Fastest split, int8 conversion included:

  | shape | default | `--a8` |
  |---|---|---|
  | qkv 10752x3584 | 0.315 ms | 0.173 ms |
  | mlp0 19200x3584 | 0.493 ms | 0.331 ms |
  | proj 3584x3584 | 0.142 ms | 0.071 ms |
  | mlp2 3584x9600 | 0.371 ms | 0.170 ms |

- Why mlp2 was excluded: last-prefill-chunk cosine vs golden at layer 5 is 0.9997 with no int8 activations,
  0.9933 with int8 on mlp2 alone, and 0.9848 with all four. The SwiGLU output has outlier channels.
- Teacher-forced argmax agreement, natalia: s64 98.47% (default 98.6%), s32 96.82% (default 97.6%).
  All four ops: 98.40% / 97.15%. qkv+proj only: 98.54% at s64.
- Profile per forward (ungraphed): 43.4 ms, against ~59 ms for the default path.
  mlp0 11.8, mlp2 9.4, qkv 6.6, head 4.3, sampler 3.7, proj 3.0.

Prompt benchmark, same prompts and seed, run back to back on an otherwise idle GPU:

| prompt | steps | default fwd/block | default tok/s | default ms/fwd | `--a8` fwd/block | `--a8` tok/s | `--a8` ms/fwd |
|---|---|---|---|---|---|---|---|
| gsm8k0 | 64 | 14 | 128.0 | 55.2 | 17 | 134.2 | 45.1 |
| humaneval0 | 64 | 13.5 | 86.5 | 65.4 | 24.5 | 69.7 | 46.1 |
| chat0 | 64 | 18 | 57.4 | 59.6 | 41 | 30.0 | 46.1 |
| natalia | 64 | 50 | 20.2 | 63.1 | 19 | 74.7 | 44.2 |
| gsm8k0 | 32 | 16 | 115.2 | 54.1 | 25 | 96.8 | 43.7 |
| humaneval0 | 32 | 11.5 | 109.9 | 59.7 | 12 | 140.9 | 43.1 |
| chat0 | 32 | 20 | 48.4 | 64.0 | 29 | 44.7 | 43.3 |
| natalia | 32 | 19 | 54.1 | 63.8 | 26 | 55.1 | 43.7 |

ms/forward drops 25-30%. tok/s per prompt is dominated by when the stable-argmax stop fires, which moves with
any numeric change (one seed here). Judge tok/s over many prompts and seeds, not this table.

## Context and VRAM
Measured on builds before per-group W4A8 and not repeated since. Peak VRAM in the task evals is unchanged (6978 MB).

"VRAM used" is device-wide (`cudaMemGetInfo`), measured with no other GPU process running.

| KV | ctx 4096 | ctx 8192 | ctx 12288 |
|---|---|---|---|
| fp16 | 6966 MB | does not fit (8 GB) | - |
| fp8 (`--kv-fp8`) | 5905 MB | 6903 MB | 7901 MB |

- KV costs ~0.49 MB per token with fp16 and ~0.24 MB per token with fp8.
- Largest context under the 7.3 GB budget, interpolated rather than measured: ~4.7k with fp16 KV and ~9.8k with fp8 KV.
- `tests/long_context.sh 150`: a code word placed in 3791 prompt tokens is recalled correctly with the default
  path, with `--a8` and with `--kv-fp8`.
  - Default (fp16 KV, `--ctx 4608`): prefill 1800 ms, peak 7228 MB.
  - `--a8`: prefill 1125 ms, peak 7230 MB.
  - `--kv-fp8`: prefill 1851 ms, peak 6041 MB.

### Recall quality past 4k tokens
Default W4A8 engine with `--kv-fp8`, 64 steps, seed 1973. A passphrase ("MAGNOLIA-nn") is hidden at 10%, 50% or 90%
of unrelated filler (GSM8K test questions), then asked for. "Multi" hides four similar passphrases and asks for one.

| Prompt | Start (10%) | Middle (50%) | End (90%) | Multi | Peak VRAM |
|---|---|---|---|---|---|
| ~2k | exact | exact | exact | exact | 5523 MB |
| ~4k | misspelled | exact | exact | exact | 6031 MB |
| ~6k | missed | misspelled | exact | misspelled | 6538 MB |
| ~8k | missed | missed | exact | missed | 7012 MB |
| ~9.5k | missed | missed | exact | missed | 7394 MB |
| ~11k | missed | missed | exact | wrong one | 7771 MB |

- "Misspelled" means the right number with a garbled word (for example "AGNOLIA-15"). "Missed" means the model
  replied that the passphrase is not in the text.
- GSM8K, first 20 problems: 16/20 with no filler, 13/20 with ~8k tokens of filler before the question
  (3 lost, none gained; a small sample).
- bf16 reference (`ref/stream_model.py`) on six of these prompts: it misses the same 8k start, middle and multi
  prompts, finds the 8k end one, and gives the same near-misses at 4k start and 6k middle ("MAGOLIA-15",
  "MAGOLIA-62"). The loss comes from the model, not from W4 weights or the fp8 KV cache.
- In practice: dependable to ~4k tokens, usable with slips to ~6k, and past that only the most recent few
  thousand tokens are really used. The model card does not state the training context length.

## Mixed-precision engine (`out/flung8b_mix05.eng`)
The three mixed engines (mix05, qp, pd) gained nothing, so their files are not published. Each can be rebuilt with the command in its section.

### Recipe
- Generator: `ref/make_recipe.py`, run on CPU with `--quant out/recipes --budgets 0.5,1.0`.
- Inputs, copied into `out/recipes/` so that `golden/quant/` is not written:
  - `golden/quant/layers.jsonl` (sha256 92cded62...b6ce)
  - `golden/quant/matrix_error_proxy.json` (sha256 79d5c4d4...a692)
- `layers.jsonl` holds block results only for blocks 0-8, and only blocks 3, 4, 6 and 8 have positive gain.
- So the 0.5 GB and 1 GB budgets give the same recipe: all four trunk linears of blocks 3, 4, 6 and 8 in W8 (16 matrices, +295 MB).
- `out/flung8b_mix10.eng` is a symlink to mix05.

### Build
`python tools/convert.py models/flung-8b out/flung8b_mix05.eng --gptq golden/quant/gptq --recipe out/recipes/mixed_recipe_0.5gb.json`, CPU only.
- File size 4.92 GB.
- W8 blocks: relerr 0.006, against ~0.15 for the W4 blocks.
- Converter peak RSS 6.96 GB, with plain reads, sampled every 5 s.

### VRAM after load
Device-wide, with no other GPU process running.

| KV | ctx | VRAM |
|---|---|---|
| fp16 | 4096 | 7276 MB |
| fp16 | 4352 | 7402 MB |
| fp8 | 8192 | 7213 MB |
| fp8 | 8704 | 7339 MB |

- Peak during generation is ~11 MB above load: 7287 MB at ctx 4096 fp16.
- Largest context under 7.3 GB: 4096 with fp16 KV (13 MB to spare) and ~8.4k with fp8 KV.

### Parity
Teacher-forced argmax agreement on natalia:

| engine | s64 | s32 |
|---|---|---|
| GPTQ | 98.6% | 97.6% |
| mix05 | 98.62% | 97.54% |
| mix05 + `--kv-fp8` | 98.65% | 97.54% |

- mix05 free replay at s64 takes 39 forwards per block, the same as GPTQ (golden: 44).
- The mix shows no measurable parity gain on this prompt.
- Unscaled fp8 KV costs nothing measurable here.

### Speed
Graphed ms/forward, seed 1973, prompts gsm8k0 / humaneval0 / chat0 / natalia:
- s64: 62.2 / 64.5 / 63.9 / 68.6.
- s32: 54.2 / 56.5 / 56.0 / 58.3.
- This is roughly the GPTQ default (54-65 ms); the W8 GEMMs are slower per byte than W4.

## Binary used for the eval rows
The binaries themselves are not published; build the commit named here to get the same code.
- Since 20:02 on 2026-12-08, the laptop's `build/flung_engine` is built from commit fa57d86.
  Its sha256 is d875be46e18491342f762ef9698de14841ac12d2110eb618391141d0ff86a08d.
- fa57d86 adds per-row fp8 KV exponents.
- The previous build was from 120b6c7; source-wise it is the same as 4b62ce3.
- The fp16 KV path is bit-identical across that change: `out/flung8b_gptq.eng`, gsm8k0, s64, seed 1973.
  - Output ids are identical (128/128, 14 forwards per block) in 5 runs: 2 with the 4b62ce3 build, 3 with fa57d86.
  - In the A/B repeat, fa57d86 takes 52.4-55.5 ms/forward and 4b62ce3 takes 54.3-55.5.

## Per-row fp8 KV scales (commit fa57d86)
- Each (layer, head, token) row of K and of V is stored as e4m3 codes plus an int8 exponent e.
- e is chosen so the row's absmax times 2^-e lands in (224, 448]; it is clamped to [-24, 7].
- Attention multiplies by 2^e while widening the codes to fp16.
- Cost: 1 byte per 64 B row, +1.6% of fp8 KV.
- No calibration is needed, and a later prompt can never exceed the scale.
- `FLUNG_KV_UNSCALED=1` writes e = 0 (the old unscaled e4m3) for A/B.

## qkv+proj W8 engine (`out/flung8b_qp.eng`, `recipes/qp.json`)
- Build: `python tools/convert.py models/flung-8b out/flung8b_qp.eng --gptq golden/quant/gptq --recipe recipes/qp.json`
- GPTQ W4 with qkv and proj in W8 in every block (68 matrices); 5.49 GB, weights 5439 MB in VRAM.
- Converter relerr: 0.006 on the W8 matrices.

### VRAM after load, fp8 KV
| ctx | VRAM after load |
|---|---|
| 4096 | 6796 MB (peak 6807 MB) |
| 6144 | 7304 MB |
| 8192 | 7811 MB |

- Max ctx under 7.3 GB is ~6.0k with fp8 KV, and ~2.9k with fp16 KV (interpolated from the KV size, not measured).
- So 4k context needs `--kv-fp8`.

### Parity
Natalia teacher-forced argmax agreement:

| KV cache | s64 | s32 |
|---|---|---|
| fp8, scaled | 98.79% | 97.21% |
| fp8, unscaled | 98.77% | 97.54% |
| GPTQ engine with fp16 KV, for reference | 98.6% | 97.6% |

- Both the gain over GPTQ and the scaled vs unscaled difference are within noise on this one prompt.
- Free replay at s64: 20 forwards per block (golden: 44).

### Speed and long context
- Graphed ms/forward with fp8 KV:
  - s64: 59.4 / 66.5 / 60.9 / 59.5 for gsm8k0 / humaneval0 / chat0 / natalia.
  - s32: 61.1 / 66.7 / 59.2 / 57.4 for the same prompts.
- The code word in a 3791-token prompt is recalled at ctx 4096 with fp8 KV, with a peak of 6807 MB.

## proj W8 + late down W8 engine (`out/flung8b_pd.eng`, `recipes/pd.json`)
- Build: `python tools/convert.py models/flung-8b out/flung8b_pd.eng --gptq golden/quant/gptq --recipe recipes/pd.json`
- proj is W8 in every block, and mlp.2 is W8 in blocks 18-33 (50 matrices).
- The file is 5.11 GB, and the weights take 5059 MB in VRAM.

### VRAM after load
| KV | ctx | VRAM |
|---|---|---|
| fp16 | 3584 | 7213 MB |
| fp16 | 3840 | 7335 MB |
| fp16 | 4096 | 7461 MB (peak 7471 MB) |
| fp16 | 4352 | 7587 MB |
| fp8 | 4096 | 6416 MB |
| fp8 | 6144 | 6924 MB |
| fp8 | 8192 | 7431 MB |

- Max ctx under 7.3 GB is ~3.7k with fp16 KV and ~7.6k with fp8 KV.
- ctx 4096 with fp16 KV peaks at 7471 MB, which is the ~7.45 GB target.

### Parity
Natalia teacher-forced argmax agreement:

| KV cache | s64 | s32 |
|---|---|---|
| fp16 | 98.95% | 97.77% |
| fp8, scaled | 98.97% | 97.88% |
| fp8, unscaled | 98.92% | 97.88% |

- This is the highest of the W4-based engines on this prompt. GPTQ gives 98.6% / 97.6%, and qp gives 98.79% / 97.21% with fp8 KV.
- The margin is still a few tokens out of 1.8k-5.6k.
- Free replay at s64: 33 forwards per block with fp16 KV and 40 with fp8 KV (golden: 44).

### Speed and long context
- Graphed ms/forward with fp16 KV:
  - s64: 58.5 / 63.6 / 64.1 / 67.9 for gsm8k0 / humaneval0 / chat0 / natalia.
  - s32: 62.9 / 66.1 / 64.5 / 58.9 for the same prompts.
- The code word in a 3791-token prompt is recalled at ctx 4096 with fp16 KV, with a peak of 7471 MB.

## Known gaps
- W4 quality: free-run trajectories diverge from bf16 earlier than the W8 control does.
- FP8 KV scales (per-row, fa57d86) show no measurable parity effect vs unscaled on natalia in any engine tested.
- Per-token W4A8 (the earlier default) cost ~0.1-0.8 pt of teacher-forced agreement on one golden prompt; per-group W4A8 costs 0.07-0.17 pt on the same prompt. The task evals show no measurable quality loss for either.
- Converter peak RSS: 7445 MB with plain reads (default GPTQ conversion, re-measured). The earlier mmap version peaked at 11 GB.
