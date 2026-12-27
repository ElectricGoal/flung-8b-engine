// Flash attention, head_dim 64: 128 block queries vs kv_len cached keys (past + current block).
// No mask inside the range: bidirectional within the block, block-causal by construction of the cache.
// int4 cache (SoloQ, arXiv 2610.07121): blocks are quantized when they are committed, the current block's K and V stay fp16.
// Cached values are rotated, v' = H D v / 8 (RPBH of 64 channels is one Hadamard block); attention undoes it once, on the sum over
// the cached keys, before it adds the current block.
#include <cuda_fp8.h>

#include <type_traits>

#include "common.h"
#include "mma.cuh"

namespace {

constexpr int QT = 64, KT = 64, WARPS = 4;

__device__ __forceinline__ int swz(int r, int c) { return r * HD + ((c ^ (r & 7)) << 3); }

constexpr unsigned long long KV4_SIGNS = 0x9e3779b97f4a7c15ull;  // D: channel c is negated if bit c is set
__device__ __forceinline__ float kv4_sign(int c) { return (KV4_SIGNS >> c) & 1 ? -1.f : 1.f; }
__device__ __forceinline__ void had2(float& a, float& b) { const float x = a, y = b; a = x + y, b = x - y; }
__device__ __forceinline__ float had_lane(float v, int bit) {  // the butterfly between lanes that differ in `bit`
  const float o = __shfl_xor_sync(0xffffffffu, v, bit);
  return threadIdx.x & bit ? o - v : v + o;
}

// FP8 / I4: K/V tiles are copied raw (e4m3 / 4-bit codes) and widened to fp16 in shared memory before the MMAs.
template <int KV>
__global__ void __launch_bounds__(WARPS * 32)
    attn_kernel(const half* __restrict__ Q, const void* __restrict__ Kc_, const void* __restrict__ Vc_, const half* __restrict__ Ka,
                const half* __restrict__ Va, half* __restrict__ O, int cap, const FwdParams* __restrict__ p) {
  constexpr bool FP8 = KV == KV_FP8, I4 = KV == KV_INT4;
  using T = std::conditional_t<FP8, uint8_t, half>;
  constexpr int NBUF = FP8 ? 1 : 2;  // fp16 tiles: double-buffered via cp.async; fp8: raw double buffer below
  __shared__ __align__(16) half sq[QT * HD];
  __shared__ __align__(16) half sk[NBUF][KT * HD];
  __shared__ __align__(16) half sv[NBUF][KT * HD];
  __shared__ __align__(16) uint8_t raw[FP8 ? 2 : 1][2][FP8 ? KT * HD : 16];
  __shared__ __align__(16) int8_t raw_exp[FP8 ? 2 : 1][2][FP8 ? KT : 16];
  __shared__ __align__(16) uint32_t raw4[2][I4 ? KT * HD / 8 : 4];  // int4: one raw tile, refilled once it has been widened
  __shared__ __align__(16) half par4[2][I4 ? 2 * HD : 8];
  const T* Kc = static_cast<const T*>(Kc_);
  const T* Vc = static_cast<const T*>(Vc_);
  const int h = blockIdx.x, q0 = blockIdx.y * QT;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kv_len = p->kv_len;
  const half* q = Q + (static_cast<size_t>(h) * BLK + q0) * HD;
  const T* k = Kc + static_cast<size_t>(h) * cap * HD;
  const T* v = Vc + static_cast<size_t>(h) * cap * HD;
  // fp8 row exponents follow the [NH][cap][64] codes (kv_layer_bytes)
  const int8_t* kexp = reinterpret_cast<const int8_t*>(Kc + static_cast<size_t>(NH) * cap * HD) + static_cast<size_t>(h) * cap;
  const int8_t* vexp = reinterpret_cast<const int8_t*>(Vc + static_cast<size_t>(NH) * cap * HD) + static_cast<size_t>(h) * cap;

  // int4: tiles t < nc come from the cache, whose rows start at RoPE position pad (tiles before it are empty), then the block's own
  const int pad = p->pos0 - p->past, tp = pad / KT, nc = p->past > 0 ? p->pos0 / KT - tp : 0;

  for (int i = tid; i < QT * 8; i += WARPS * 32) cp_async16(sq + swz(i >> 3, i & 7), q + i * 8);
  auto load_kv = [&](int buf, int t0) {
    if (I4 && t0 < nc * KT) {
      const size_t rec = (static_cast<size_t>(h) * (cap / BLK) + ((t0 / KT + tp) >> 1)) * KV4_REC;
      const uint8_t *k4 = static_cast<const uint8_t*>(Kc_) + rec, *v4 = static_cast<const uint8_t*>(Vc_) + rec;
      const int lo = ((t0 / KT + tp) & 1) * KT;  // first token of the tile inside its record
      cp_async16(raw4[0] + tid * 4, k4 + lo * HD / 2 + tid * 16);
      cp_async16(raw4[1] + tid * 4, v4 + lo * HD / 2 + tid * 16);
      if (tid < 16) cp_async16(par4[0] + tid * 8, k4 + BLK * HD / 2 + tid * 16);
      else if (tid < 24) cp_async16(par4[1] + (tid - 16) * 8, v4 + BLK * HD / 2 + lo * 2 + (tid - 16) * 16);
    } else if constexpr (I4) {
      for (int i = tid; i < KT * 8; i += WARPS * 32) {
        const size_t off = (static_cast<size_t>(h) * BLK + t0 - nc * KT + (i >> 3)) * HD + (i & 7) * 8;
        cp_async16(sk[buf] + swz(i >> 3, i & 7), Ka + off);
        cp_async16(sv[buf] + swz(i >> 3, i & 7), Va + off);
      }
    } else if constexpr (FP8) {  // 16 B = 16 elements; rows are 64 B; exponents are 64 B (4 x 16 B)
      for (int i = tid; i < KT * 4; i += WARPS * 32) {
        const size_t off = static_cast<size_t>(t0) * HD + i * 16;
        cp_async16(raw[buf][0] + i * 16, k + off);
        cp_async16(raw[buf][1] + i * 16, v + off);
      }
      if (tid < 4) cp_async16(raw_exp[buf][0] + tid * 16, kexp + t0 + tid * 16);
      else if (tid < 8) cp_async16(raw_exp[buf][1] + (tid - 4) * 16, vexp + t0 + (tid - 4) * 16);
    } else {
      for (int i = tid; i < KT * 8; i += WARPS * 32) {
        const size_t off = static_cast<size_t>(t0 + (i >> 3)) * HD + (i & 7) * 8;
        cp_async16(sk[buf] + swz(i >> 3, i & 7), k + off);
        cp_async16(sv[buf] + swz(i >> 3, i & 7), v + off);
      }
    }
  };
  auto widen = [&](int buf) {  // raw e4m3 * 2^e -> fp16 swizzled tiles (8 elements per 16 B chunk)
    for (int i = tid; i < KT * 8; i += WARPS * 32) {
      const int r = i >> 3, c = i & 7;
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const int e = static_cast<int>(raw_exp[buf][m][r]);  // in [-24, 7]
        const uint32_t h16 = e >= -14 ? static_cast<uint32_t>((e + 15) << 10) : (1u << (e + 24));
        const half2 sc2 = u2h(h16 | (h16 << 16));
        const uint2 src = *reinterpret_cast<const uint2*>(raw[buf][m] + r * HD + c * 8);
        const uint32_t w[2] = {src.x, src.y};
        uint4 dst;
        uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
          d[j] = h2u(__hmul2(u2h(static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16)), sc2));
        }
        *reinterpret_cast<uint4*>((m ? sv[0] : sk[0]) + swz(r, c)) = dst;
      }
    }
  };
  auto widen4 = [&](int buf) {  // code * scale + offset, 8 channels per 16 B chunk; 1024 + code is an fp16 with that bit pattern
    for (int i = tid; i < KT * 8; i += WARPS * 32) {
      const int r = i >> 3, c = i & 7;
      const half2 sv2 = __half2half2(par4[1][r]), ov2 = __hmul2(sv2, __float2half2_rn(-7.5f)), base = __float2half2_rn(1024.f);
      const half2 *ks = reinterpret_cast<const half2*>(par4[0]) + c * 4, *ko = ks + HD / 2;
      const uint32_t wk = raw4[0][r * 8 + c], wv = raw4[1][r * 8 + c];
      uint4 dk, dv;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t a = wk >> (8 * j), b = wv >> (8 * j);
        const half2 qk = __hsub2(u2h(0x64006400u | (a & 15) | ((a & 0xf0) << 12)), base);
        const half2 qv = __hsub2(u2h(0x64006400u | (b & 15) | ((b & 0xf0) << 12)), base);
        reinterpret_cast<uint32_t*>(&dk)[j] = h2u(__hfma2(qk, ks[j], ko[j]));
        reinterpret_cast<uint32_t*>(&dv)[j] = h2u(__hfma2(qv, sv2, ov2));
      }
      *reinterpret_cast<uint4*>(sk[buf] + swz(r, c)) = dk;
      *reinterpret_cast<uint4*>(sv[buf] + swz(r, c)) = dv;
    }
  };
  load_kv(0, 0);
  cp_commit();

  const int k0 = I4 && nc ? pad - tp * KT : 0, k1 = I4 ? nc * KT + p->n : kv_len;  // valid keys [k0, k1)
  const int ntiles = (k1 + KT - 1) / KT;
  uint32_t qa[4][4];
  float o[8][4] = {};
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const float sc = 0.125f * 1.4426950408889634f;  // 1/sqrt(64) * log2(e)
  const int g = lane >> 2, tq = lane & 3;

  for (int t = 0; t < ntiles; t++) {
    if constexpr (I4) {
      cp_wait<0>();
      __syncthreads();
      if (t < nc) {
        widen4(t & 1);
        __syncthreads();
      }
    }
    if (t + 1 < ntiles) load_kv((t + 1) & 1, (t + 1) * KT);
    cp_commit();
    if constexpr (!I4) {
      cp_wait<1>();
      __syncthreads();
    }
    if constexpr (FP8) {
      widen(t & 1);
      __syncthreads();
    }
    if (t == 0) {
#pragma unroll
      for (int ks = 0; ks < 4; ks++) ldmatrix_x4(qa[ks], sq + swz(warp * 16 + (lane & 15), ks * 2 + (lane >> 4)));
    }
    const half* kb = sk[FP8 ? 0 : (t & 1)];
    const half* vb = sv[FP8 ? 0 : (t & 1)];
    float s[8][4] = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int ks2 = 0; ks2 < 2; ks2++) {
        uint32_t b[4];
        ldmatrix_x4(b, kb + swz(j * 8 + (lane & 7), ks2 * 4 + (lane >> 3)));
        mma16816(s[j], qa[2 * ks2], b[0], b[1]);
        mma16816(s[j], qa[2 * ks2 + 1], b[2], b[3]);
      }
    }
    // mask + online softmax (rows g and g+8)
    float mnew[2] = {mrow[0], mrow[1]};
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = t * KT + j * 8 + tq * 2 + (e & 1);
        s[j][e] = key >= k0 && key < k1 ? s[j][e] * sc : -INFINITY;
        mnew[e >> 1] = fmaxf(mnew[e >> 1], s[j][e]);
      }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mnew[r] = fmaxf(mnew[r], __shfl_xor_sync(0xffffffffu, mnew[r], 1));
      mnew[r] = fmaxf(mnew[r], __shfl_xor_sync(0xffffffffu, mnew[r], 2));
    }
    float corr[2], lsum[2] = {0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 2; r++) corr[r] = exp2f(mrow[r] - mnew[r]), mrow[r] = mnew[r];
    uint32_t pa[4][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int e = 0; e < 4; e++) s[j][e] = exp2f(s[j][e] - mnew[e >> 1]), lsum[e >> 1] += s[j][e];
      // C fragment of keys 8j.. -> A fragment of kstep j/2 (FA2 register reuse)
      pa[j >> 1][(j & 1) * 2 + 0] = h2u(__floats2half2_rn(s[j][0], s[j][1]));
      pa[j >> 1][(j & 1) * 2 + 1] = h2u(__floats2half2_rn(s[j][2], s[j][3]));
    }
#pragma unroll
    for (int r = 0; r < 2; r++) lrow[r] = lrow[r] * corr[r] + lsum[r];
#pragma unroll
    for (int n = 0; n < 8; n++) o[n][0] *= corr[0], o[n][1] *= corr[0], o[n][2] *= corr[1], o[n][3] *= corr[1];
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      // A frag order: a0 (row g, keys lo), a1 (row g+8, lo), a2 (row g, hi), a3 (row g+8, hi)
      const uint32_t a[4] = {pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3]};
#pragma unroll
      for (int n2 = 0; n2 < 4; n2++) {
        uint32_t b[4];
        ldmatrix_x4_trans(b, vb + swz(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, n2 * 2 + (lane >> 4)));
        mma16816(o[2 * n2], a, b[0], b[1]);
        mma16816(o[2 * n2 + 1], a, b[2], b[3]);
      }
    }
    if (I4 && t == nc - 1) {  // o = D H o' / 8; channel = 8 n + 2 tq + (e & 1)
#pragma unroll
      for (int n = 0; n < 8; n++) {
        had2(o[n][0], o[n][1]), had2(o[n][2], o[n][3]);
#pragma unroll
        for (int e = 0; e < 4; e++) o[n][e] = had_lane(had_lane(o[n][e], 1), 2);
      }
#pragma unroll
      for (int s1 = 1; s1 < 8; s1 <<= 1)
#pragma unroll
        for (int n = 0; n < 8; n++)
          if (!(n & s1))
#pragma unroll
            for (int e = 0; e < 4; e++) had2(o[n][e], o[n + s1][e]);
#pragma unroll
      for (int n = 0; n < 8; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[n][e] *= 0.125f * kv4_sign(n * 8 + tq * 2 + (e & 1));
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
  const int row = q0 + warp * 16 + g;
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const int col = h * HD + n * 8 + tq * 2;
    *reinterpret_cast<half2*>(O + static_cast<size_t>(row) * D + col) = __floats2half2_rn(o[n][0] / lrow[0], o[n][1] / lrow[0]);
    *reinterpret_cast<half2*>(O + static_cast<size_t>(row + 8) * D + col) = __floats2half2_rn(o[n][2] / lrow[1], o[n][3] / lrow[1]);
  }
}

// One CTA per head and K | V: 4-bit records (KV_INT4 in common.h) of the block's n rows, at rows pos0 % 128 .. of record pos0 / 128.
// K: asymmetric per channel over the block's tokens (KIVI). V: rotated, then one scale per token on the midrise grid, rms * step, with
// the bias correction |v|^2 / <q(v), v>.
constexpr int KC_WARPS = 8;
constexpr float KV4_STEP = 0.33520062f;  // uniform_step(4) of tools/orbit.py
__global__ void __launch_bounds__(KC_WARPS * 32) kv4_commit_kernel(const half* __restrict__ Ka, const half* __restrict__ Va,
                                                                 uint8_t* __restrict__ Kc, uint8_t* __restrict__ Vc, int cap,
                                                                 const FwdParams* __restrict__ p) {
  __shared__ float lo[HD], inv[HD];
  const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, n = p->n, ro = p->pos0 % BLK;
  const size_t rec = (static_cast<size_t>(h) * (cap / BLK) + p->pos0 / BLK) * KV4_REC;
  if (blockIdx.y == 0) {
    const half* x = Ka + static_cast<size_t>(h) * BLK * HD;
    half* par = reinterpret_cast<half*>(Kc + rec + BLK * HD / 2);
    if (tid < HD) {
      float a = INFINITY, b = -INFINITY;
      for (int r = 0; r < n; r++) a = fminf(a, __half2float(x[r * HD + tid])), b = fmaxf(b, __half2float(x[r * HD + tid]));
      const half s = __float2half((b - a) / 15.f), m = __float2half(a);
      par[tid] = s, par[HD + tid] = m;
      lo[tid] = __half2float(m), inv[tid] = __half2float(s) > 0.f ? 1.f / __half2float(s) : 0.f;
    }
    __syncthreads();
    for (int i = tid; i < n * 8; i += KC_WARPS * 32) {  // 8 channels of a token, lowest in the lowest nibble
      const int c = (i & 7) * 8;
      uint32_t w = 0;
      for (int j = 0; j < 8; j++) {
        const int q = __float2int_rn((__half2float(x[(i >> 3) * HD + c + j]) - lo[c + j]) * inv[c + j]);
        w |= static_cast<uint32_t>(max(0, min(15, q))) << (4 * j);
      }
      reinterpret_cast<uint32_t*>(Kc + rec)[ro * 8 + i] = w;
    }
    return;
  }
  const half* x = Va + static_cast<size_t>(h) * BLK * HD;
  half* scale = reinterpret_cast<half*>(Vc + rec + BLK * HD / 2);
  if (tid < ro) scale[tid] = __float2half(0.f);  // the empty rows before a prompt: attention masks them but multiplies by 0
  for (int r = tid >> 5; r < n; r += KC_WARPS) {  // one warp per token, 2 channels per lane
    float v[2] = {__half2float(x[r * HD + 2 * lane]) * kv4_sign(2 * lane), __half2float(x[r * HD + 2 * lane + 1]) * kv4_sign(2 * lane + 1)};
    had2(v[0], v[1]);
    for (int b = 1; b < 32; b <<= 1) v[0] = had_lane(v[0], b), v[1] = had_lane(v[1], b);
    v[0] *= 0.125f, v[1] *= 0.125f;
    float ss = v[0] * v[0] + v[1] * v[1];
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float is = ss > 0.f ? rsqrtf(ss / HD) / KV4_STEP : 0.f;
    int q[2];
    for (int j = 0; j < 2; j++) q[j] = max(-8, min(7, __float2int_rd(v[j] * is)));
    float qv = (q[0] + 0.5f) * v[0] + (q[1] + 0.5f) * v[1];
    uint32_t w = static_cast<uint32_t>((q[0] + 8) | (q[1] + 8) << 4) << (8 * (lane & 3));
    for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(0xffffffffu, qv, o);
    for (int o = 2; o; o >>= 1) w |= __shfl_xor_sync(0xffffffffu, w, o);
    if ((lane & 3) == 0) reinterpret_cast<uint32_t*>(Vc + rec)[(ro + r) * 8 + (lane >> 2)] = w;
    if (lane == 0) scale[ro + r] = __float2half(ss > 0.f ? ss / qv : 0.f);
  }
}

}  // namespace

void attention(const half* Q, const void* Kc, const void* Vc, const half* Ka, const half* Va, half* O, int cap, int kv_mode,
               const FwdParams* p, cudaStream_t st) {
  const dim3 grid(NH, BLK / QT);
  if (kv_mode == KV_INT4) attn_kernel<KV_INT4><<<grid, WARPS * 32, 0, st>>>(Q, Kc, Vc, Ka, Va, O, cap, p);
  else if (kv_mode == KV_FP16) attn_kernel<KV_FP16><<<grid, WARPS * 32, 0, st>>>(Q, Kc, Vc, Ka, Va, O, cap, p);
  else attn_kernel<KV_FP8><<<grid, WARPS * 32, 0, st>>>(Q, Kc, Vc, Ka, Va, O, cap, p);
  CK(cudaGetLastError());
}
void kv4_commit(const half* Ka, const half* Va, void* Kc, void* Vc, int cap, const FwdParams* p, cudaStream_t st) {
  kv4_commit_kernel<<<dim3(NH, 2), KC_WARPS * 32, 0, st>>>(Ka, Va, static_cast<uint8_t*>(Kc), static_cast<uint8_t*>(Vc), cap, p);
  CK(cudaGetLastError());
}
