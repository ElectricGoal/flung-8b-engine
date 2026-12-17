// Fused elementwise / normalization kernels around the GEMMs. Residual stream h is fp32 [128, D].
#include <cuda_fp8.h>

#include "common.h"
#include "ops.h"

namespace {

constexpr int ROW_THREADS = 512, PER_T = D / ROW_THREADS;  // 7
static_assert(D % ROW_THREADS == 0);
constexpr int LNQ_WARPS = 8, LNQ_THREADS = LNQ_WARPS * 32;  // 256 threads (high occupancy), up to 4 groups/warp
constexpr int LNQ_GROUPS = D / GROUP;                       // 28
constexpr int LNQ_ITERS = (LNQ_GROUPS + LNQ_WARPS - 1) / LNQ_WARPS;  // 4
static_assert(D % GROUP == 0 && GROUP == 128);

__device__ __forceinline__ int kappa_of(int p) {
  const int ks = p >> 4, r = p & 15, tq = (r & 7) >> 1, j = ((r >> 3) << 1) | (r & 1);
  return ks * 16 + tq * 4 + j;
}

__global__ void set_fwd_params_kernel(FwdParams* dst, FwdParams val) { *dst = val; }

__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; i++) t += red[i];
  return t;
}

// y = LN(x) (no affine, eps 1e-6) over D, values held in registers.
__device__ __forceinline__ void layernorm_regs(float (&v)[PER_T], float* red) {
  float s = 0.f;
  for (int i = 0; i < PER_T; i++) s += v[i];
  const float mean = block_sum(s, red) / D;
  float q = 0.f;
  for (int i = 0; i < PER_T; i++) v[i] -= mean, q += v[i] * v[i];
  const float r = rsqrtf(block_sum(q, red) / D + LN_EPS);
  for (int i = 0; i < PER_T; i++) v[i] *= r;
}

// out = (1 + scale) * LN(h) + shift, mod row = p->mod[layer][3*which ..]
__global__ void __launch_bounds__(ROW_THREADS) ln_mod_kernel(const float* __restrict__ h, half* __restrict__ out,
                                                            const FwdParams* __restrict__ p, int layer, int which) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  const half* mod = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which) * D;
  float v[PER_T];
  for (int i = 0; i < PER_T; i++) v[i] = h[static_cast<size_t>(r) * D + threadIdx.x + i * ROW_THREADS];
  layernorm_regs(v, red);
  for (int i = 0; i < PER_T; i++) {
    const int c = threadIdx.x + i * ROW_THREADS;
    out[static_cast<size_t>(r) * D + c] = __float2half((1.f + __half2float(mod[D + c])) * v[i] + __half2float(mod[c]));
  }
}

// Fused ln_mod + per-group (128) int8 activation quantization directly from fp32 registers.
// 8 warps (256 threads, high occupancy); each warp processes 3-4 full 128-element groups.
__global__ void __launch_bounds__(LNQ_THREADS)
    ln_mod_quant_kernel(const float* __restrict__ h, int8_t* __restrict__ a, float* __restrict__ sa,
                        int* __restrict__ ag, const FwdParams* __restrict__ p, int layer, int which) {
  __shared__ float red[32];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const half* mod = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which) * D;
  float v[LNQ_ITERS][4];
  float s = 0.f;
#pragma unroll
  for (int it = 0; it < LNQ_ITERS; it++) {
    const int g = warp + it * LNQ_WARPS;
    if (g < LNQ_GROUPS) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c = g * GROUP + i * 32 + lane;
        v[it][i] = h[static_cast<size_t>(r) * D + c];
        s += v[it][i];
      }
    }
  }
  const float mean = block_sum(s, red) / D;
  float q2 = 0.f;
#pragma unroll
  for (int it = 0; it < LNQ_ITERS; it++) {
    const int g = warp + it * LNQ_WARPS;
    if (g < LNQ_GROUPS) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        v[it][i] -= mean;
        q2 += v[it][i] * v[it][i];
      }
    }
  }
  const float inv_std = rsqrtf(block_sum(q2, red) / D + LN_EPS);
  const int kap = kappa_of(lane);
#pragma unroll
  for (int it = 0; it < LNQ_ITERS; it++) {
    const int g = warp + it * LNQ_WARPS;
    if (g < LNQ_GROUPS) {
      float mx = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int c = g * GROUP + i * 32 + lane;
        v[it][i] = (1.f + __half2float(mod[D + c])) * (v[it][i] * inv_std) + __half2float(mod[c]);
        mx = fmaxf(mx, fabsf(v[it][i]));
      }
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float sc = mx > 0.f ? mx / 127.f : 1.f, inv = 1.f / sc;
      int qs = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int q = max(-127, min(127, __float2int_rn(v[it][i] * inv)));
        a[static_cast<size_t>(r) * D + g * GROUP + i * 32 + kap] = static_cast<int8_t>(q);
        qs += q;
      }
      for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
      if (lane == 0) {
        sa[g * BLK + r] = sc;
        ag[g * BLK + r] = qs;
      }
    }
  }
}

// norm_out then output_head.norm: LN(LN(h))
__global__ void __launch_bounds__(ROW_THREADS) final_ln_kernel(const float* __restrict__ h, half* __restrict__ out) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  float v[PER_T];
  for (int i = 0; i < PER_T; i++) v[i] = h[static_cast<size_t>(r) * D + threadIdx.x + i * ROW_THREADS];
  layernorm_regs(v, red);
  layernorm_regs(v, red);
  for (int i = 0; i < PER_T; i++) out[static_cast<size_t>(r) * D + threadIdx.x + i * ROW_THREADS] = __float2half(v[i]);
}

__device__ __forceinline__ float sum_splits(const float* C, int splits, size_t stride, size_t i) {
  float a = C[i];
  for (int s = 1; s < splits; s++) a += C[s * stride + i];
  return a;
}

// h (+)= gate * sum_s C[s]   (gate = nullptr: h = sum + bias, the input projection)
// stats[r] = {mean, 1 / std} of the new row, as layernorm_regs: lets the next LN run elementwise (gemm_a4.cu).
__global__ void __launch_bounds__(ROW_THREADS)
    residual_kernel(float* __restrict__ h, const float* __restrict__ C, int splits, const FwdParams* __restrict__ p,
                    int layer, int which, const float* __restrict__ bias, float2* __restrict__ stats) {
  __shared__ float red[32];
  const size_t row = static_cast<size_t>(blockIdx.x) * D;
  const half* gate = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which + 2) * D;
  float v[PER_T], s = 0.f, q = 0.f;
  for (int i = 0; i < PER_T; i++) {
    const int c = threadIdx.x + i * ROW_THREADS;
    const float a = sum_splits(C, splits, static_cast<size_t>(BLK) * D, row + c);
    v[i] = bias ? a + bias[c] : h[row + c] + __half2float(gate[c]) * a;
    h[row + c] = v[i], s += v[i];
  }
  if (!stats) return;
  const float mean = block_sum(s, red) / D;
  for (int i = 0; i < PER_T; i++) q += (v[i] - mean) * (v[i] - mean);
  const float r = rsqrtf(block_sum(q, red) / D + LN_EPS);
  if (threadIdx.x == 0) stats[blockIdx.x] = make_float2(mean, r);
}

// u = silu(C[:, :FF]) * C[:, FF:]
__global__ void swiglu_kernel(const float* __restrict__ C, int splits, half* __restrict__ u) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(BLK) * FF) return;
  const size_t r = i / FF, j = i % FF, stride = static_cast<size_t>(BLK) * 2 * FF;
  const float a = sum_splits(C, splits, stride, r * 2 * FF + j);
  const float b = sum_splits(C, splits, stride, r * 2 * FF + FF + j);
  const float val = a / (1.f + __expf(-a)) * b;
  u[i] = __float2half(fmaxf(-65504.f, fminf(65504.f, val)));
}

// Fused swiglu + per-group (128) int8 quantization directly from fp32 (no fp16 intermediate or overflow).
__global__ void __launch_bounds__(GROUP)
    swiglu_quant_kernel(const float* __restrict__ C, int splits, int8_t* __restrict__ qa, float* __restrict__ sa,
                        int* __restrict__ ag) {
  __shared__ float wmax[4];
  __shared__ int wsum[4];
  const int g = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int j = g * GROUP + tid;
  const size_t stride = static_cast<size_t>(BLK) * 2 * FF;
  const float a = sum_splits(C, splits, stride, static_cast<size_t>(r) * 2 * FF + j);
  const float b = sum_splits(C, splits, stride, static_cast<size_t>(r) * 2 * FF + FF + j);
  const float v = a / (1.f + __expf(-a)) * b;
  float mx = fabsf(v);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) wmax[warp] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  const float sc = mx > 0.f ? mx / 127.f : 1.f, inv = 1.f / sc;
  const int q = max(-127, min(127, __float2int_rn(v * inv)));
  qa[static_cast<size_t>(r) * FF + (j & ~31) + kappa_of(j & 31)] = static_cast<int8_t>(q);
  int qs = q;
  for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
  if (lane == 0) wsum[warp] = qs;
  __syncthreads();
  if (tid == 0) {
    sa[g * BLK + r] = sc;
    ag[g * BLK + r] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
  }
}

// One warp per (token, head, q|k|v): QK-RMSNorm (scale), RoPE on (2i, 2i+1) pairs; write Q [h][tok][64], K/V cache.
__global__ void qkv_post_kernel(const float* __restrict__ C, int splits, const float* __restrict__ qn,
                                const float* __restrict__ kn, const float2* __restrict__ rope, half* __restrict__ Q,
                                void* __restrict__ Kc, void* __restrict__ Vc, int cap, int fp8,
                                const FwdParams* __restrict__ p) {
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (gw >= BLK * NH * 3) return;
  const int tok = gw / (NH * 3), rem = gw % (NH * 3), which = rem / NH, h = rem % NH;
  if (which > 0 && tok >= p->n) return;
  const size_t stride = static_cast<size_t>(BLK) * 3 * D;
  const size_t base = static_cast<size_t>(tok) * 3 * D + which * D + h * HD + 2 * lane;
  float x0 = sum_splits(C, splits, stride, base), x1 = sum_splits(C, splits, stride, base + 1);
  if (which < 2) {
    float ss = x0 * x0 + x1 * x1;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(ss / HD + 1e-6f);
    const float* sc = which == 0 ? qn : kn;
    x0 *= r * sc[2 * lane];
    x1 *= r * sc[2 * lane + 1];
    const float2 cs = rope[static_cast<size_t>(p->pos0 + tok) * (HD / 2) + lane];  // (cos, sin)
    const float y0 = cs.x * x0 - cs.y * x1, y1 = cs.y * x0 + cs.x * x1;
    x0 = y0, x1 = y1;
  }
  const half2 v = __floats2half2_rn(x0, x1);
  if (which == 0) {
    *reinterpret_cast<half2*>(Q + (static_cast<size_t>(h) * BLK + tok) * HD + 2 * lane) = v;
  } else {
    const size_t idx = (static_cast<size_t>(h) * cap + p->past + tok) * HD + 2 * lane;
    void* cache = which == 1 ? Kc : Vc;
    if (fp8) {  // fp8 = 1: per-row power-of-two scale (2: unscaled, e = 0): amax * 2^-e in (224, 448]
      float amax = fmaxf(fabsf(x0), fabsf(x1));
      for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
      const int e = fp8 == 2 || amax == 0.f ? 0 : max(-24, min(7, static_cast<int>(ceilf(log2f(amax / 448.f)))));
      reinterpret_cast<__nv_fp8x2_storage_t*>(cache)[idx / 2] =
          __nv_cvt_float2_to_fp8x2(make_float2(ldexpf(x0, -e), ldexpf(x1, -e)), __NV_SATFINITE, __NV_E4M3);
      if (lane == 0) (static_cast<int8_t*>(cache) + static_cast<size_t>(NH) * cap * HD)[static_cast<size_t>(h) * cap + p->past + tok] = e;
    } else
      *reinterpret_cast<half2*>(static_cast<half*>(cache) + idx) = v;
  }
}

// Clean pass input: x = hint = E'[id] (E' = normalize(E) * 1.2); padding rows zero.
__global__ void clean_embed_kernel(const int* __restrict__ ids, const half* __restrict__ E, half* __restrict__ xin,
                                   const FwdParams* __restrict__ p) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    const half v = r < p->n ? E[static_cast<size_t>(ids[r]) * D + c] : __float2half(0.f);
    xin[static_cast<size_t>(r) * 2 * D + c] = v;
    xin[static_cast<size_t>(r) * 2 * D + D + c] = v;
  }
}

}  // namespace

void set_fwd_params(FwdParams* dst, int n, int past, int pos0, const half* mod, cudaStream_t st) {
  set_fwd_params_kernel<<<1, 1, 0, st>>>(dst, FwdParams{n, past, pos0, past + n, mod});
}
void ln_mod(const float* h, half* out, const FwdParams* p, int layer, int which, cudaStream_t st) {
  ln_mod_kernel<<<BLK, ROW_THREADS, 0, st>>>(h, out, p, layer, which);
}
void ln_mod_quant(const float* h, int8_t* a, float* sa, int* ag, const FwdParams* p, int layer, int which, cudaStream_t st) {
  ln_mod_quant_kernel<<<BLK, LNQ_THREADS, 0, st>>>(h, a, sa, ag, p, layer, which);
}
void final_ln(const float* h, half* out, cudaStream_t st) { final_ln_kernel<<<BLK, ROW_THREADS, 0, st>>>(h, out); }
void residual(float* h, const float* C, int splits, const FwdParams* p, int layer, int which, const float* bias,
              float2* stats, cudaStream_t st) {
  residual_kernel<<<BLK, ROW_THREADS, 0, st>>>(h, C, splits, p, layer, which, bias, stats);
}
void swiglu(const float* C, int splits, half* u, cudaStream_t st) {
  swiglu_kernel<<<BLK * FF / 256, 256, 0, st>>>(C, splits, u);
}
void swiglu_quant(const float* C, int splits, int8_t* a, float* sa, int* ag, cudaStream_t st) {
  swiglu_quant_kernel<<<dim3(FF / GROUP, BLK), GROUP, 0, st>>>(C, splits, a, sa, ag);
}
void qkv_post(const float* C, int splits, const float* qn, const float* kn, const float2* rope, half* Q, void* Kc,
              void* Vc, int cap, int fp8, const FwdParams* p, cudaStream_t st) {
  qkv_post_kernel<<<BLK * NH * 3 * 32 / 256, 256, 0, st>>>(C, splits, qn, kn, rope, Q, Kc, Vc, cap, fp8, p);
}
void clean_embed(const int* ids, const half* E, half* xin, const FwdParams* p, cudaStream_t st) {
  clean_embed_kernel<<<BLK, 256, 0, st>>>(ids, E, xin, p);
}
