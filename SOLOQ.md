# SoloQ on the FLUNG 8B engine

A fifth weight set, `flung8b_soloq.eng`, and a 4-bit KV cache (`--kv-int4`). Tested on an RTX 4060 Laptop GPU (8 GB), 64 steps.
Orbit stays the default. Paper: SoloQ, [arXiv 2610.07121](https://arxiv.org/abs/2610.07121), the successor of
[OrbitQuant](ORBITQUANT.md).

## Result

Against the shipped Orbit file, both on the binary of this branch:

| | Orbit | **SoloQ** |
|---|---|---|
| Agreement with bf16, 8 golden runs (`tests/forced_all.sh`) | 0.9300 | **0.9617** |
| Agreement with bf16, 634 steps on 24 exam prompts not used for any choice | 0.9250 | **0.9549** |
| Time per forward, fixed 64 forwards, fp8 KV, 6 alternating rounds | 21.79 ms | **18.79 ms** |
| Seconds per reply in the exams, GSM8K / HumanEval | 0.94 / 1.01 | **0.72 / 0.76** |
| Peak VRAM, `--ctx 4096`, fp16 KV | 6821 MB | **5987 MB** |
| Peak VRAM, `--ctx 4096` / 8192 / 16384, `--kv-int4` | not available | **4433 / 4961 / 6022 MB** |
| Engine file | 4.46 GB | **3.62 GB** |
| Calibration data | none | replies the engine writes itself |

Exam scores are not better. 8 seeds, paired per problem, 95% CI:

| | Orbit | SoloQ | Difference |
|---|---|---|---|
| GSM8K (200) | 88.00 | 87.94 | -0.06 (-1.94 to +1.69) |
| HumanEval (164) | 68.52 | 66.84 | -1.68 (-5.18 to +1.68) |
| MBPP (200) | 67.81 | 67.19 | -0.62 (-3.38 to +1.94) |
| SVAMP (200) | 87.00 | 86.50 | -0.50 (-2.50 to +1.56) |
| All 764 problems | 78.27 | 77.60 | -0.67 (-1.93 to +0.57) |

- Every interval includes zero, but all four differences are negative and HumanEval is lower on all 8 seeds.
- With `--kv-int4` (3 seeds): GSM8K 88.50, HumanEval 68.09, agreement 0.9565.
- Recall of a passphrase in a long prompt (`4k start` + `6k middle` + `8k middle`, exact answers out of 60, fp8 KV):
  39 against 39 on the repo's prompts, 26 against 31 on 60 new prompts. With `--kv-int4`: 38 and 25.
- The shipped files give the same agreement on this binary: Orbit 0.9300, GPTQ v1 0.9529, SVDQ 0.9342.

## What it is, and what comes from the paper

From the paper:

- **4-bit KV cache (`--kv-int4`, paper section 4.5).** The block being denoised stays fp16. When it is committed, keys
  are quantized per channel (asymmetric) and values are rotated and quantized with one scale per token. It works with
  SoloQ files only. This is the part of the paper that was new to this repo and clearly pays off.
- **Scale-only bias correction (paper eq. 12)** on the int4 activations and on the cached values. For activations it is
  one constant, 1.0117.
- **Rotated weights and inputs on a uniform int4 grid** (the paper's SoloQ-I variant) for `attn.qkv` and `mlp.0` in
  layers 0 to 32 during denoise passes.

Not from the paper:

- **The weights are fitted with GPTQ** on replies the engine writes itself, so this set is not calibration-free.
  Without the fit the same format scores 0.9392 agreement.
- int8 activations on the other linears, in layer 33 and in all prompt and commit passes; a 4-bit output head; an
  int8 embedding table; GEMM kernels that write their final outputs directly.

Left out:

- **The paper's new rotation** (cross-block mixer and random permutation). It measured as no gain here: 0.9124 against
  0.9118 in fake quantization, and about +0.002 agreement for +0.25 ms per forward in an engine test.
- **NVFP4** needs FP4 matrix hardware that the RTX 4060 does not have. **Lloyd-Max and E8P** codebooks need the 8-bit
  GEMM, which took 26.6 ms per forward or more.

The paper's recipe alone adds little on this model because the repo already ships its predecessor, with a second
rotation on the `mlp.2` input for the weakness the new rotation addresses. The official SoloQ code was not public
when this was built.

## How to use

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
python ref/soloq_run.py collect --model models/flung-8b --engine out/flung8b.eng --data out/soloq_calib.pt
python ref/soloq_run.py quantize --model models/flung-8b --data out/soloq_calib.pt --out out/soloq
python tools/convert.py models/flung-8b out/flung8b_soloq.eng --soloq out/soloq --embed-int8
python tools/flung "What is 17 * 23?" --engine out/flung8b_soloq.eng --kv-int4
```

`collect` and `quantize` need `transformers`, a GPU and about 12 minutes. `--soloq-w8 5` keeps 8-bit weights in the
output head and the last 5 layers: agreement 0.9746, 21.30 ms, 6647 MB, 4.28 GB, GSM8K 89.12, HumanEval 66.38.

The measured file has sha256 `b5300c2c...f43bab`.

Checks: `python tests/make_soloq_case.py out/s.bin res 9600 && build/test_soloq out/s.bin`,
`python tests/make_kv4_case.py out/k.bin 40 3 128 && build/test_kv4 out/k.bin`, `tests/forced_all.sh out/flung8b_soloq.eng`.

## Where the numbers come from

- `eval/soloq/compare.sh` and `compare.log`: agreement, speed and VRAM of Orbit and four candidates, each on its own
  binary. `B` is this branch and `BW8` its `--soloq-w8 5` file; `A` and `C` are two other implementations that were
  not kept.
- `eval/soloq/confirm.sh` and `confirm.log`: the 8-seed exams, the `--kv-int4` exams and recall on new prompts
  (`eval/soloq/recall_new.py`).
- Rows: `eval/results/engine_soloq*_s64.jsonl`, `eval/results/recall_soloq*.jsonl`, `eval/results/recall_m_*.jsonl`.

## Not done

- Fitting only the MLP weights. In one test, fitting the attention weights was what lowered long-prompt recall.
- Exams and recall for the format without the GPTQ fit.
- The NVIDIA L4, 32 steps, and `tests/long_context.sh`.
- `tools/check_convert.py` only checks packing and the schedule on a SoloQ file, not the weights against the source.
- Which layers keep int8 activations was chosen on the 8 golden runs, so 0.9617 is slightly optimistic; the 634-step
  row is the independent figure.
