# ZAYA1.5-8B on the engine: study

## Reference

`ref/zaya_ref.py` is a plain-torch forward of ZAYA1.5-8B written from transformers' `modeling_zaya.py`, with the same
bf16 casts: fp32 residual stream, CCA projection (q/k causal conv of kernel 2 then 2, q/k residual paths, value head 1
delayed by one token), QK L2 norm with the per-KV-head `temp`, partial RoPE (64 of 128 dims, theta 5e6), residual scaling
modules, router MLP with the EDA state carried from layer to layer, 17 router classes with the skip expert, balancing
biases in fp32, top-1 probability not renormalized, lm_head tied to the embedding. It is teacher-forced over whole
sequences (no KV cache). Each of the 40 layers is one shard: the layer is read, moved to the GPU in bf16, run on all
sequences (packed; attention and the conv per sequence, router and experts on all tokens at once), and freed. Peak VRAM
2.6 to 4 GB; one pass over 16 texts takes about 70 s on the RTX 4060 Laptop.

### Check against transformers

`tests/test_zaya_ref.py` builds `ZayaForCausalLM` (transformers 5.x, sdpa attention, bf16) from the real config cut to 2
and to 3 layers, loads the real weights of those layers plus embedding, input scale/bias and final norm, and runs a 30-token
chat prompt (the template with a GSM8K-style question, cut to its first 30 tokens). The same 30 tokens go through `zaya_ref.run(..., n_layers=2|3)`.

```
ZAYA_WHO=a bin/gpu -t 15 python tests/test_zaya_ref.py
```

| Layers | max abs diff of logits | mean abs diff | argmax equal | largest |logit| |
|---|---|---|---|---|
| 2 | 0.0 | 0.0 | 30 / 30 | 61.0 |
| 3 | 0.0 | 0.0 | 30 / 30 | 60.25 |

The logits are bit-identical. `balancing_biases` stays fp32 in the transformers model.

### Reference outputs

16 fixed texts: GSM8K test problems 0-7 and HumanEval problems 0-7. Each is the chat template of the model
(`chat_template.jinja`, one user message = the question or the HumanEval prompt as is, generation prompt added, default
thinking mode `hybrid`, so the prompt ends in `<|im_start|>assistant\n<think>`), then the dataset's reference answer
(GSM8K `answer`, HumanEval `canonical_solution`). Prompt and answer are tokenized separately (no special tokens added; the
template has its own `<bos>`) and joined, so the answer starts at a clean token boundary. Lengths are 88 to 282 tokens
(2973 in all), shorter than I expected; 1374 positions predict an answer token.

```
cd ~/Workspace/zaya/a/repo
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python ref/zaya_ref.py texts --out ../ref
ZAYA_WHO=a bin/gpu -t 10 python ref/zaya_ref.py study --texts ../ref/texts.jsonl --out ../ref --variants none,A,B,C,D,E,F,G
```

Files in `~/Workspace/zaya/a/ref/`:

- `texts.jsonl`: one line per text, `src`, `idx`, `ids`, `answer_start` (index of the first answer token).
- `ref_bf16.npz`: per position, all texts concatenated in order: `argmax` (int32), `top1` (the largest logit), `lse`
  (log-sum-exp of the logits), and `lens`. With these, agreement and the log-prob of any token under bf16 can be checked
  without rerunning.
- `ref_bf16_last8.npy`: the full logits of the last 8 positions of each text, [16, 8, 262272] fp32 (bf16 values).
- `texts_8.jsonl`, `texts_8_ref_bf16.npz`, `texts_8_ref_bf16_last8.npy`: the same for problems 8-15 of each dataset,
  used only to confirm the quantization ranking.

### Logits of one sequence

```
ZAYA_WHO=a bin/gpu -t 10 python ref/zaya_ref.py logits --ids FILE --quant A --out X.npy   # or --quant none
```

`FILE` holds one line of space-separated token ids; `X.npy` is fp32 [T, 262272], every position, for the chosen variant.

## Fake quantization

### Method

For a linear y = W x with K inputs: x' = Pi x (`orbit.rotate(x, *orbit.rpbh(K))`, Hadamard block = largest power of two
dividing K, so one block of 2048 or 1024), W' = W Pi^T, and y = Q(x') Q(W')^T computed in fp32, cast to bf16.

- abits 4: weights on the int4 midrise grid, one scale per row (`quant_rows(W', 4, "uniform")`); activations on the same
  grid, one scale per token.
- abits 8: activations int8 absmax per token (`quant_rows(x', 8, "absmax")`); weights the 4-bit Lloyd-Max codebook per
  row (`quant_rows(W', 4, "lloyd")`).
- W8A8 (row W8 below, not in the engine yet): int8 absmax weights per row and int8 absmax activations per token, after
  the same rotation.

Plan A: the 16 experts' `gate_up_proj` and `down_proj`, and attention `q_proj`, `k_proj`, `v_proj_current`,
`v_proj_delayed` (one input) and `o_proj` (K = 1024) at W4A4. Router, convolutions, norms and residual scales stay as in
bf16. Embedding int8 per row (absmax / 127, round to nearest); lm_head (the same matrix) int8 asymmetric RTN in groups of
128 along K (`quantize_rtn(w, 8)` + `dequant` of `tools/convert.py`) with fp16 activations. Everything not quantized keeps
the bf16 reference math, so the numbers measure the quantization only.

All variants run in the same pass as bf16 (one read of each layer, one fp32 residual and router state per variant), so the
KL is exact. Measured at the 1374 answer positions (positions whose next token is an answer token): top-1 agreement with
bf16 and mean KL(bf16 || variant) over the full vocabulary. Routing flips: share of (token, layer) pairs, over all 2973
positions and 40 layers (118 680), where the chosen router class (argmax of the biased probabilities, the skip class
included) differs from bf16.

### Results

Run commands (on the laptop, in `~/Workspace/zaya/a/repo`, each under `ZAYA_WHO=a bin/gpu -t 10`; results in
`~/Workspace/zaya/a/ref/study_<texts>_<variants>.json`):

1. `python ref/zaya_ref.py study --texts ../ref/texts.jsonl --out ../ref --variants none,A,B,C,D,E,F,G`
2. `... --texts ../ref/texts.jsonl --variants none,Hq,Hv,Ho,Hqkv`
3. `... --texts ../ref/texts.jsonl --variants none,Cg,A2,A3,C2,G2`
4. `... --texts ../ref/texts.jsonl --variants none,Hvo,W8`
5. `... --texts ../ref/texts.jsonl --variants none,W8g,W8s2`
6. `... --texts ../ref/texts.jsonl --variants none,R8,R8e`
7. `... --texts ../ref/texts_8.jsonl --variants none,A,B,C,G,Cg`
8. `... --texts ../ref/texts_8.jsonl --variants none,W8,W8g,Hvo`
9. `... --texts ../ref/texts_8.jsonl --variants none,R8,R8e`

R8 is attention with int8 weights, asymmetric round-to-nearest in groups of 128 along K (`quantize_rtn(w, 8)` + `dequant`),
no rotation, activations cast to fp16; everything else as A. R8e is R8 with the embedding in bf16.

Fixed set (16 texts, 1374 answer positions):

| Variant | What | Agreement | KL | GSM8K agr / KL | HumanEval agr / KL | Routing flips | Run |
|---|---|---|---|---|---|---|---|
| A | plan | 87.12% | 0.281 | 84.8% / 0.337 | 92.3% / 0.155 | 8.58% | 1 |
| B | A, attention bf16 | 91.78% | 0.094 | 91.2% / 0.108 | 93.1% / 0.064 | 4.81% | 1 |
| C | A, attention abits 8 | 88.79% | 0.201 | 86.8% / 0.238 | 93.3% / 0.116 | 6.86% | 1 |
| D | A, expert down_proj abits 8 | 87.34% | 0.263 | 85.2% / 0.309 | 92.3% / 0.159 | 8.33% | 1 |
| E | A, second rotation on down_proj | 88.43% | 0.256 | 86.4% / 0.298 | 93.1% / 0.160 | 8.50% | 1 |
| F | A, lm_head W4A4 | 84.93% | 0.335 | 81.9% / 0.393 | 91.9% / 0.203 | 8.58% | 1 |
| G | A, every linear abits 8 | 90.68% | 0.135 | 88.8% / 0.167 | 95.0% / 0.062 | 5.74% | 1 |
| Hq | A, q/k bf16 | 87.77% | 0.246 | 85.4% / 0.303 | 93.3% / 0.116 | 8.24% | 2 |
| Hv | A, v (current and delayed) bf16 | 88.43% | 0.208 | 87.2% / 0.238 | 91.2% / 0.140 | 7.58% | 2 |
| Ho | A, o_proj bf16 | 90.25% | 0.172 | 89.4% / 0.198 | 92.1% / 0.112 | 6.39% | 2 |
| Hqkv | A, q/k/v bf16 (o_proj W4A4) | 88.72% | 0.190 | 87.2% / 0.215 | 92.1% / 0.134 | 7.29% | 2 |
| Hvo | A, v and o_proj bf16 | 89.59% | 0.126 | 88.2% / 0.149 | 92.8% / 0.074 | 5.32% | 4 |
| Cg | A, attention and gate_up abits 8 | 89.96% | 0.148 | 87.9% / 0.180 | 94.7% / 0.075 | 6.07% | 3 |
| W8 | A, attention W8A8 | 91.70% | 0.099 | 91.5% / 0.113 | 92.1% / 0.068 | 4.81% | 4 |
| W8s2 | W8, rotation seed 2 | 90.32% | 0.108 | 89.3% / 0.118 | 92.6% / 0.084 | 4.91% | 5 |
| W8g | A, attention W8A8, gate_up abits 8 | 93.30% | 0.078 | 92.6% / 0.094 | 95.0% / 0.041 | 3.96% | 5 |
| R8 | A, attention int8 RTN g128 weights, fp16 activations | 91.41% | 0.104 | 90.0% / 0.128 | 94.7% / 0.048 | 4.88% | 6 |
| R8e | R8, embedding bf16 | 92.07% | 0.094 | 91.4% / 0.107 | 93.5% / 0.064 | 4.83% | 6 |
| A2 | A, rotation seed 2 | 86.32% | 0.279 | 83.9% / 0.335 | 91.9% / 0.150 | 8.63% | 3 |
| A3 | A, rotation seed 3 | 85.74% | 0.287 | 83.1% / 0.341 | 91.9% / 0.164 | 8.64% | 3 |
| C2 | C, rotation seed 2 | 89.23% | 0.173 | 87.0% / 0.202 | 94.3% / 0.108 | 6.76% | 3 |
| G2 | G, rotation seed 2 | 90.10% | 0.146 | 88.1% / 0.182 | 94.7% / 0.065 | 5.94% | 3 |

Second set (GSM8K and HumanEval problems 8-15, 1656 answer positions), to check the ranking:

| Variant | Agreement | KL | Routing flips | Run |
|---|---|---|---|---|
| A | 85.14% | 0.297 | 9.11% | 7 |
| B | 90.58% | 0.116 | 4.97% | 7 |
| C | 87.98% | 0.181 | 6.98% | 7 |
| G | 89.73% | 0.149 | 6.15% | 7 |
| Cg | 88.95% | 0.163 | 6.53% | 7 |
| Hvo | 90.28% | 0.126 | 5.61% | 8 |
| W8 | 90.10% | 0.124 | 5.09% | 8 |
| W8g | 92.03% | 0.079 | 4.28% | 8 |
| R8 | 90.34% | 0.100 | 5.09% | 9 |
| R8e | 90.58% | 0.097 | 5.03% | 9 |

Excess kurtosis of the rotated inputs, bf16 path, pooled over all tokens of the 16 texts (z = x' sqrt(K) / |x'| per
token; a Gaussian gives 0, and 0.63% of |z| > 2.73, the edge of the 4-bit Lloyd-Max codebook):

| Input of | layer 0 | layer 20 | layer 39 |
|---|---|---|---|
| q/k/v (K 2048) | -0.05 (0.59%) | -0.07 (0.59%) | 0.04 (0.68%) |
| o_proj (K 1024) | 0.17 (0.77%) | -0.02 (0.61%) | -0.03 (0.56%) |
| expert gate_up (K 2048) | 0.01 (0.63%) | -0.09 (0.59%) | 0.05 (0.69%) |
| expert down (K 2048) | -0.20 (0.43%) | -0.04 (0.59%) | -0.11 (0.53%) |
| expert down, two rotations | -0.00 (0.63%) | 0.01 (0.64%) | -0.01 (0.62%) |
| lm_head (after the final norm) | 0.01 (0.63%), one value | | |

### What the numbers say

- After one rotation every input is close to Gaussian (|excess kurtosis| <= 0.2); there is no outlier channel left as
  there was on FLUNG's mlp.2. The loss is the int4 noise itself, not a badly fitted grid.
- The noise from the rotation seed alone is about 1.4 points of agreement and 0.01 of KL (A, A2, A3: 85.7 to 87.1%, KL
  0.279 to 0.287; C and C2 differ by 0.03 KL). KL is the steadier measure; I rank by it.
- Attention is the most sensitive part. With attention in bf16 (B) the KL falls from 0.28 to 0.09 and routing flips
  halve, although attention is only about 29% of the linear work per token (5.2 M of 17.8 M multiply-adds). Within
  attention, o_proj matters most, then v, then q/k (Ho 0.172, Hv 0.208, Hq 0.246). The value path has only 2 heads of
  128, each shared by 4 query heads.
- Attention with 8-bit weights is as good as bf16 attention, with or without the rotation: W8 (rotated W8A8) 0.099 to
  0.124, R8 (int8 RTN g128 weights, fp16 activations) 0.104, B (bf16 attention) 0.094 to 0.116. Attention at abits 8 with 4-bit Lloyd-Max
  weights (C) is only half way (0.17 to 0.20): at this size the 4-bit weights of attention are a large part of the error.
- Expert down_proj: abits 8 (D) or a second rotation (E) change the KL by 0.02 to 0.03, at the edge of the seed noise;
  as expected from the kurtosis, the input of down_proj is already Gaussian after one rotation of 2048.
- Expert gate_up at abits 8 on top of C (Cg) takes the KL from 0.20 to 0.15; down_proj at abits 8 as well (G) adds a
  little more (0.013 on both text sets).
- The int8 per-row embedding costs 0.003 to 0.01 of KL (R8 0.104 / 0.100 against R8e 0.094 / 0.097), at the level of
  the seed noise.
- The best variant measured is W8g, attention W8A8 and expert gate_up at abits 8: KL 0.078 and 0.079 on the two text
  sets, agreement 93.3% and 92.0%, routing flips 4.0% and 4.3%.
- lm_head W4A4 (F) costs 2 points of agreement and 0.05 of KL against the int8 head: keep the int8 head.
- GSM8K answers lose more than HumanEval answers in every variant (KL 1.5 to 2.7 times as high).

### Recommendation

R8 for the engine: experts W4A4 with one rotation (gate_up and down), attention with int8 RTN weights in groups of 128
and fp16 activations, int8 per-row embedding, int8 RTN lm_head.

- It removes about two thirds of A's loss (KL 0.28 to 0.10, agreement 87.1% to 91.4%, routing flips 8.6% to 4.9%; on
  the second set 0.30 to 0.10, 85.1% to 90.3%) and is within the noise of bf16 attention.
- Attention is about 29% of the multiply-adds per token, so 8-bit attention weights cost much less time than abits 8
  everywhere (G is worse anyway: 0.135). The attention weights grow from about 105 MB to about 210 MB over 40 layers.
- R8 needs neither a rotation nor activation quantization in the attention, and it is level with the rotated W8A8 (W8).
- Not worth it: a second rotation or abits 8 on down_proj (D, E), and the int4 lm_head (F).
- If the exams later show a gap to bf16, the next step is expert gate_up at abits 8 (W8g: KL 0.078). It costs more time
  than the attention change, since gate_up is 47% of the multiply-adds per token (abits 8 runs about 30% slower).

Caveats: 16 + 16 short texts (3030 answer positions), teacher-forced, one rotation seed for most rows; differences below
about 0.02 of KL or 1.5 points of agreement are within the seed noise.
