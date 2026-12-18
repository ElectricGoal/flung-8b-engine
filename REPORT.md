# OrbitQuant on the FLUNG 8B engine (agent b)

## Verdict

TBD

## What I built

An integer-tensor-core form of OrbitQuant (arXiv 2607.02461), end to end: converter, engine file format, runtime and
kernels. All four trunk linears of the 34 blocks (qkv, proj, mlp.0, mlp.2) use it; everything else is as in the
GPTQ/SVDQ engines (int8 output head, fp16 KV or fp8 KV, the same sampler).

**Rotation (paper eq. 9).** Pi_d = blkdiag(H_h D_1 .. H_h D_{d/h}) P_pi with h the largest power of two dividing d
(3584 = 7 x 512, 9600 = 75 x 128), one uniform random permutation and one sign vector per input size, drawn from a
fixed seed (`tools/orbit.py`). Offline the converter rotates each weight row (W' = W Pi^T); online one CUDA kernel per
linear (`orbit_prep_kernel` in `src/gemm_orbit.cu`, one block per token) gathers the token through the permutation and
signs into shared memory, runs the fast Walsh-Hadamard transform per block, picks the token scale and writes the
integer codes directly in the tensor-core fragment order. The rotation cancels in W' x' = W x; no inverse is ever applied.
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
   input (the SwiGLU output) one round leaves heavy tails (excess kurtosis 9.1, 1.7 % of coordinates beyond the outer
   codebook level vs 0.6 % for a Gaussian), because a few huge channels are spread over only the 128 coordinates of
   their Hadamard block. A second permutation sends those 128 coordinates to different blocks, and the second
   Hadamard spreads them over all 9600 (kurtosis 0.08). Cost: one more shared-memory gather and transform in the
   prep kernel.
4. Some variants mix int4 and int8 activations per linear type (per-linear `--orbit`).

TBD: the chosen variant.

## Scorecard

TBD

## What failed

TBD

## How to reproduce

TBD

## Not done and risks

TBD
