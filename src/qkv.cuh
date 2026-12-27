// What becomes of the qkv projection, shared by qkv_post (ops.cu) and the SoloQ GEMM that does it in its epilogue.
#pragma once
#include <cuda_fp8.h>

#include "common.h"

// One row of one head of q, k or v (which = 0, 1, 2): QK-RMSNorm (scale), RoPE on (2i, 2i+1) pairs, then Q [h][tok][64] or a row of the K/V
// cache. The 32 pairs are spread over LANES neighbouring lanes: this one has x[j] = pair i + j * LANES.
template <int LANES, int P>
__device__ __forceinline__ void qkv_row(const QkvOut& o, int which, int h, int tok, float2 (&x)[P], int i) {
  static_assert(LANES * P == HD / 2);
  if (which > 0 && tok >= o.p->n) return;
  if (which < 2) {
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < P; j++) ss += x[j].x * x[j].x + x[j].y * x[j].y;
    for (int s = LANES / 2; s; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
    const float r = rsqrtf(ss / HD + 1e-6f);
    const float* sc = which == 0 ? o.qn : o.kn;
#pragma unroll
    for (int j = 0; j < P; j++) {
      const int c = i + j * LANES;
      const float x0 = x[j].x * (r * sc[2 * c]), x1 = x[j].y * (r * sc[2 * c + 1]);
      const float2 cs = o.rope[static_cast<size_t>(o.p->pos0 + tok) * (HD / 2) + c];  // (cos, sin)
      x[j] = make_float2(cs.x * x0 - cs.y * x1, cs.y * x0 + cs.x * x1);
    }
  }
  if (which == 0) {
#pragma unroll
    for (int j = 0; j < P; j++)
      *reinterpret_cast<half2*>(o.Q + (static_cast<size_t>(h) * BLK + tok) * HD + 2 * (i + j * LANES)) = __floats2half2_rn(x[j].x, x[j].y);
    return;
  }
  const size_t idx = (static_cast<size_t>(h) * o.cap + (o.kv_mode == KV_INT4 ? 0 : o.p->past) + tok) * HD;
  void* cache = which == 1 ? o.Kc : o.Vc;
  int e = 0;
  if (o.kv_mode == KV_FP8) {  // per-row power-of-two scale: amax * 2^-e in (224, 448]
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < P; j++) amax = fmaxf(amax, fmaxf(fabsf(x[j].x), fabsf(x[j].y)));
    for (int s = LANES / 2; s; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
    if (amax != 0.f) e = max(-24, min(7, static_cast<int>(ceilf(log2f(amax / 448.f)))));
  }
  const bool fp8 = o.kv_mode == KV_FP8 || o.kv_mode == KV_FP8_UNSCALED;
#pragma unroll
  for (int j = 0; j < P; j++) {
    const size_t at = idx + 2 * (i + j * LANES);
    if (fp8)
      reinterpret_cast<__nv_fp8x2_storage_t*>(cache)[at / 2] =
          __nv_cvt_float2_to_fp8x2(make_float2(ldexpf(x[j].x, -e), ldexpf(x[j].y, -e)), __NV_SATFINITE, __NV_E4M3);
    else
      *reinterpret_cast<half2*>(static_cast<half*>(cache) + at) = __floats2half2_rn(x[j].x, x[j].y);
  }
  if (fp8 && i == 0) (static_cast<int8_t*>(cache) + static_cast<size_t>(NH) * o.cap * HD)[static_cast<size_t>(h) * o.cap + o.p->past + tok] = e;
}
