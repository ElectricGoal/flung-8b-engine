# OrbitQuant on the FLUNG 8B engine

Branch `exp/orbitquant`. Tested 2026-12-18 on an RTX 4060 Laptop GPU (8 GB), 64 steps.
Paper: OrbitQuant, [arXiv 2607.02461](https://arxiv.org/abs/2607.02461).

## Result

A new weight set, `out/flung8b_orbit.eng`, made without any calibration data. Against SVDQ, the current default:

- **Speed:** 22% less time per forward, and 17% (GSM8K) to 19% (HumanEval) more tok/s over whole exams.
- **Memory:** 822 MB less VRAM at the default context (6821 MB against 7643 MB); the file is 4.46 GB against 5.28 GB.
- **Exam scores:** not lower. GSM8K is equal, HumanEval is 2.7 points higher (95% CI +0.4 to +4.9, 5 seeds).
- **Recall in long prompts:** at the level of the original bf16 model on the cells where both were run.

Against GPTQ v1 it takes 32% less time per forward and 155 MB less VRAM. Its exam scores are about 1 point lower,
which is inside noise.

## Numbers

All rows were measured by me after the three agents finished, with binaries rebuilt from the committed code
(`eval/orbit/verify.sh`, `verify2.sh`, logs next to them). Exams: GSM8K first 200 and HumanEval 164, seeds 1973 to 1977.

| | SVDQ | GPTQ v1 | **Orbit** |
|---|---|---|---|
| GSM8K, 5 seeds | 88.3 | 89.4 | **88.4** |
| HumanEval, 5 seeds | 66.0 | 69.5 | **68.7** |
| Time per forward in the exams, GSM8K / HumanEval (seeds 1976-77) | 30.8 / 31.3 ms | 35.3 / 35.5 ms | **23.9 / 24.3 ms** |
| tok/s in the exams, GSM8K / HumanEval (seeds 1976-77) | 120 / 154 | 107 / 145 | **141 / 184** |
| Time per forward, fixed 64 forwards, 3 alternating rounds | 27.8 ms | 32.2 ms | **22.0 ms** |
| Peak VRAM, `--ctx 4096` | 7643 MB | 6976 MB | **6821 MB** |
| Engine file | 5.28 GB | 4.61 GB | **4.46 GB** |
| Agreement with bf16, 8 golden runs (`tests/forced_all.sh`) | 93.4% | 95.3% | **93.0%** |
| Calibration data | 256 prompts | 6 prompts | **none** |

Paired differences over 5 seeds (per problem, 95% CI):

| | GSM8K | HumanEval |
|---|---|---|
| Orbit minus SVDQ | +0.1 (-1.5 to +1.7) | +2.7 (+0.4 to +4.9) |
| Orbit minus GPTQ v1 | -1.0 (-2.5 to +0.5) | -0.9 (-3.2 to +1.5) |

Recall of a passphrase in a long prompt (`eval/recall.py --kv-fp8`, exact answers out of 20; "-" = not run):

| Cell | bf16 | SVDQ | GPTQ v1 | **Orbit** |
|---|---|---|---|---|
| 4k start | 9 | 1 | 2 | **13** |
| 4k multi | 18 | 11 | 18 | **16** |
| 5k start | - | 0 | 0 | **0** |
| 5k middle | - | 17 | 18 | **20** |
| 6k middle | 16 | 7 | 7 | **18** |
| 8k middle | - | 0 | 0 | **8** |

The SVDQ, GPTQ v1 and bf16 recall rows are the runs of 2026-12-17 on the same prompts (`eval/results/recall_*.jsonl`).

## What it is

Every trunk linear (qkv, proj, mlp.0, mlp.2 in all 34 blocks) computes `(W Pi^T)(Pi x)`. `Pi` is the paper's
rotation: a random permutation, random signs and a Hadamard transform per block (512 wide for the 3584-wide inputs,
128 wide for the 9600-wide one), all from a fixed seed. The rotation makes weight rows and inputs look Gaussian,
so one fixed grid fits all of them and nothing has to be calibrated.

- **Converter** (`tools/convert.py --orbit 4 --orbit-twice mlp.2`, primitives in `tools/orbit.py`): rotates each
  weight row, stores 4-bit codes and one scale per row. About 1 minute, about 7.5 GB of RAM.
- **Runtime** (`src/gemm_orbit.cu`): one kernel per linear rotates each token (gather, signs, Hadamard butterflies
  in registers), takes one scale per token and writes int4 codes straight in tensor-core order. The GEMM is int4 x
  int4 with int32 accumulation and one multiply per output.
- **No** per-group scales, zero points, smoothing or fp16 low-rank branch. That is where the speed and the VRAM
  come from.
- The GPTQ and SVDQ files still run unchanged on this binary, with the same answers as before.

### Where it differs from the paper

1. **Uniform int4 grid, not the Lloyd-Max codebook.** Integer tensor cores need uniform codes. The step is the
   best one for a Gaussian (0.3352 x rms).
2. **A second rotation on the input of mlp.2.** That input (the SwiGLU output) is not Gaussian after one rotation:
   excess kurtosis 6.5, because a few huge channels stay inside one 128-wide block. A second permutation and
   Hadamard spread them over all 9600 values (kurtosis 0.06). The paper's form without this reaches only 85 to 90%
   agreement with bf16 on this model. All three agents found this independently.
3. **The paper computes in bf16.** It only measures fake quantization; here the product runs on the integer codes.

## How to use

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
python tools/convert.py models/flung-8b out/flung8b_orbit.eng --orbit 4 --orbit-twice mlp.2
python tools/flung "What is 17 * 23?" --engine out/flung8b_orbit.eng
```

Checks: `python tools/orbit.py` (rotation and grids), `python tests/make_orbit_case.py out/t/o.bin 3584 9600 4 1 2
&& build/test_orbit out/t/o.bin 2` (kernel against a Python reference), `tests/forced_all.sh out/flung8b_orbit.eng`.

A reconverted file has the same quantized weights as the measured one. As with the other weight sets, about 0.05%
of the modulation table entries differ in the last fp16 digit, so the checksum differs (agreement 92.9% against 93.0%).
The measured file has sha256 `5cac9786...bf006c`.

## How it was chosen

Three agents worked independently, each in its own sandboxed folder, sharing one GPU through a queue.

| Agent | Approach | GSM8K / HumanEval, 5 seeds | Time per forward | Peak VRAM | Recall 4k start / 6k middle |
|---|---|---|---|---|---|
| a | paper first, then rotation on the SVDQ int4 kernel with scales per 64 values | 89.0 / 68.2 | 28.0 ms | 7142 MB | 12 / 18 |
| **b** | new kernel, one scale per row and token, second rotation on mlp.2 (`a4t2`, chosen) | 88.4 / 68.7 | 23.9 ms | 6821 MB | 13 / 18 |
| b | the same with int8 activations on mlp.2 instead (`mix`) | 88.4 / 68.3 | 25.3 ms | 6823 MB | 11 / 18 |
| b | int8 activations on mlp.0 and mlp.2 (`m8w`) | 87.9 / 69.0 | 28.9 ms | 6823 MB | 6 / 14 |
| c | rotation without permutation on the SVDQ int4 kernel, scales per 64 values | 89.4 / 70.1 | 28.0 ms | 7142 MB | 6 / 14 |

- All five beat SVDQ on speed and memory and none is below it on the exams. I chose the fastest, which also has
  the lowest VRAM and the best recall.
- **Agent c's file is the alternative if exam accuracy matters more than speed.** It is level with GPTQ v1 on both
  exams (HumanEval +4.2 points over SVDQ, CI +1.8 to +6.5), and still 9% faster per forward than SVDQ. Its code is
  on branch `exp/orbitquant-c` and is not merged here: it changes the SVDQ kernels instead of adding a new one.
- Taken from agent a: `tests/forced_all.sh` and `eval/speed.py`. Agent b's full report, with every variant that
  failed, is `eval/orbit/agent_b_report.md`. The other two reports are `REPORT.md` on `exp/orbitquant-a` and `-c`.
- Rows for a and c use their own runs for seeds 1973 to 1975 and mine for 1976 and 1977.

## Not done

- MBPP, SVAMP, the 8-seed runs used in RESULTS.md, and the NVIDIA L4.
- Recall on the other 18 cells, and bf16 on the cells marked "-".
- Only one rotation seed was built. In agent a's Python study another seed moved agreement by about 0.5 points.
- Why the rotation helps recall is not explained. Agent c's file, without the permutation, helps less.
- The engine on `main` does not know this file format. README, RESULTS.md, the report page and the Hugging Face
  card are unchanged.
