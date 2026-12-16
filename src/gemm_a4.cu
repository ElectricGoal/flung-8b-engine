// W4A4 linear with a low-rank branch (ref/svdq.py) at M = 128:  y = R z + U (V x),  z = Q4(x / s).
// int4 activations x uint4 weight codes on int4 tensor cores (mma.m16n8k64.s4.u4 -> s32), both in groups of 64 along K.
//
// With only 128 rows per forward the GEMM is limited by reading the weights from DRAM, not by the tensor cores, so:
// - a block is two warps of 64 rows x 32 columns, so every weight is read from DRAM once and straight to registers.
//   There is no shared memory and no barrier: codes, scales and activations are all stored in fragment (per-lane) order,
//   and the activations, which every block needs, come from the caches.
// - LN + modulation run inside the kernel that quantizes the activations, SwiGLU at the end of the GEMM: the 9.8 MB of
//   fp32 output it replaces would not stay in the L2 next to the weights. pair_glu() puts the columns n and n + N/2 in one warp.
// - the low-rank branch costs no extra pass: V x is summed by the kernel that quantizes x, U (V x) by the GEMM itself.
// - the zero points of the weights are K/64 more ranks, so they stay out of the inner loop: 2 FMAs per output and mma.
// y[r, n] = sum_g s[g, n] sa[g, r] sum_{k in g} a[r, k] q[n, k]  +  sum_g (-zero s)[g, n] sm[g, r]  +  sum_i u[n, i] t[r, i]
#include "common.h"
#include "mma.cuh"
#include "ops.h"

namespace {

constexpr int G4 = 64;            // quant group = k of one mma step
constexpr int MF = BLK / 16;      // m16 fragments of the 128 rows
constexpr int WN = 32, NF = WN / 8;
constexpr int MW = 4, WARPS = MF / MW;  // m16 fragments per warp of the GEMM, warps per block
constexpr int MIN_BLOCKS = 6;     // blocks per SM the register count must allow: 3 warps per scheduler hide the mma latency
constexpr int VR = 128;           // the file pads V to 128 rows
constexpr float T_FIX = 262144.f; // V x is summed in fixed point (2^18 = 1, rms 1 by construction): independent of block order
constexpr float MAGIC = 12582912.f;  // 3 * 2^22: an s32 mma that starts from its bits ends as the float MAGIC + sum
constexpr float SM_FIX = 1.f / 64;   // sm in fp16 is stored scaled, so it has the range of x

// f = MAGIC + a b. One constant quad is the accumulator input of every mma, so nothing has to be reset in between.
__device__ __forceinline__ void imma16864(float (&f)[4], const uint4& a, uint32_t b0, uint32_t b1, const int (&init)[4]) {
  int c[4];
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(init[0]), "r"(init[1]), "r"(init[2]), "r"(init[3]));
#pragma unroll
  for (int i = 0; i < 4; i++) f[i] = __int_as_float(c[i]);
}

// ---------------------------------------------------------------- activations: quantize, and V x on the way
__device__ __forceinline__ void load8_half(const half* p, float (&v)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const float2 f[4] = {__half22float2(u2h(u.x)), __half22float2(u2h(u.y)), __half22float2(u2h(u.z)), __half22float2(u2h(u.w))};
#pragma unroll
  for (int i = 0; i < 4; i++) v[2 * i] = f[i].x, v[2 * i + 1] = f[i].y;
}
__device__ __forceinline__ void load8_float(const float* p, float (&v)[8]) {
  *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(p);
  *reinterpret_cast<float4*>(v + 4) = *reinterpret_cast<const float4*>(p + 4);
}

struct SrcHalf {  // x as it is
  const half* x;
  int K;
  __device__ __forceinline__ void load8(int r, int k, float (&v)[8]) const { load8_half(x + static_cast<size_t>(r) * K + k, v); }
};
struct SrcLnMod {  // x = (1 + scale) * LN(h) + shift, as ln_mod() in ops.cu; stats from residual()
  const float* h;
  const float2* stats;
  const FwdParams* p;
  int layer, which;
  __device__ __forceinline__ void load8(int r, int k, float (&v)[8]) const {
    const half* mod = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which) * D + k;
    float shift[8], scale[8];
    load8_half(mod, shift), load8_half(mod + D, scale), load8_float(h + static_cast<size_t>(r) * D + k, v);
    const float2 st = stats[r];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = (1.f + scale[i]) * ((v[i] - st.x) * st.y) + shift[i];
  }
};
// One block per 128 k, one warp per 16 rows. a: [K/64][MF][32 lanes] fragments; sa: [K/64][MF][8] {s, -MAGIC s} of rows g, g + 8; s =
// (value of largest magnitude) / -8, as ref/svdq.py act_int4; sm = sa * code sum: [K/1024][MF][32 lanes] fp16 fragments;
// t: [VR/16][MF][8 words][32 lanes] fixed point.
template <class Src>
__global__ void __launch_bounds__(MF * 32)
    prep_kernel(Src src, const float* __restrict__ inv_s, const uint4* __restrict__ V, int K, uint32_t* __restrict__ a,
                float* __restrict__ sa, half* __restrict__ sm, int* __restrict__ t) {
  __shared__ __align__(16) half sx[BLK][128];
  const int kb = blockIdx.x, lane = threadIdx.x & 31, mf = threadIdx.x >> 5;
  const int ch = lane & 15, k0 = kb * 128 + ch * 8, g = kb * 2 + (ch >> 3), w = ch & 7;
  float is[8];
  *reinterpret_cast<float4*>(is) = *reinterpret_cast<const float4*>(inv_s + k0);
  *reinterpret_cast<float4*>(is + 4) = *reinterpret_cast<const float4*>(inv_s + k0 + 4);
  auto larger = [](float p, float q) {  // ties -> positive, so every lane agrees
    const float ap = fabsf(p), aq = fabsf(q);
    return ap > aq || (ap == aq && p > q) ? p : q;
  };
#pragma unroll
  for (int it = 0; it < 8; it++) {  // two rows at a time: 16 lanes per row, 8 lanes per group
    const int rr = it * 2 + (lane >> 4), r = mf * 16 + rr;
    float v[8];
    src.load8(r, k0, v);
    uint4 h;
    uint32_t* hw = reinterpret_cast<uint32_t*>(&h);
#pragma unroll
    for (int i = 0; i < 4; i++) hw[i] = h2u(__floats2half2_rn(v[2 * i], v[2 * i + 1]));
    if (V) *reinterpret_cast<uint4*>(&sx[r][(ch ^ (r & 7)) * 8]) = h;
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] *= is[i], m = i ? larger(m, v[i]) : v[i];
#pragma unroll
    for (int o = 4; o; o >>= 1) m = larger(m, __shfl_xor_sync(0xffffffffu, m, o));
    // two free mantissa bits make MAGIC * scale exact (gemm_a4_kernel)
    const float sc = fabsf(m) < 1e-20f ? 1.f : __uint_as_float(__float_as_uint(m * -0.125f) & ~3u), inv = 1.f / sc;
    int sum = 0;
    uint32_t word = 0;  // 8 codes, lowest k in the lowest nibble
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int q = max(-8, min(7, __float2int_rn(v[i] * inv)));
      sum += q, word |= static_cast<uint32_t>(q & 15) << (4 * i);
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const int fl = (rr & 7) * 4 + (w & 3), hi = rr >> 3;  // fragment lane; row half
    a[((g * MF + mf) * 32 + fl) * 4 + (w >> 2) * 2 + hi] = word;
    if (w == 0) {
      *reinterpret_cast<float2*>(sa + ((g * MF + mf) * 8 + (rr & 7)) * 4 + hi * 2) = make_float2(sc, -MAGIC * sc);  // exact
      const int gr = g & 15;
      sm[(((g >> 4) * MF + mf) * 32 + (rr & 7) * 4 + ((gr & 7) >> 1)) * 8 + ((gr >> 3) * 2 + hi) * 2 + (gr & 1)] =
          __float2half(sc * static_cast<float>(sum) * SM_FIX);
    }
  }
  if (!V) return;
  __syncwarp();
  float acc[VR / 8][4] = {};
  const int KB = K / 32;
#pragma unroll
  for (int u = 0; u < 4; u++) {  // k32 units
    uint32_t x[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int r = mf * 16 + (lane & 15), c = u * 4 + ks * 2 + (lane >> 4);
      ldmatrix_x4(x[ks], &sx[r][(c ^ (r & 7)) * 8]);
    }
#pragma unroll
    for (int n = 0; n < VR / 32; n++) {
      const uint4* b = V + (static_cast<size_t>(n * KB + kb * 4 + u) * 32 + lane) * 4;
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const uint4 b01 = b[ks * 2], b23 = b[ks * 2 + 1];
        mma16816(acc[n * 4], x[ks], b01.x, b01.y), mma16816(acc[n * 4 + 1], x[ks], b01.z, b01.w);
        mma16816(acc[n * 4 + 2], x[ks], b23.x, b23.y), mma16816(acc[n * 4 + 3], x[ks], b23.z, b23.w);
      }
    }
  }
#pragma unroll
  for (int n = 0; n < VR / 8; n++) {  // C fragment of ranks 8n.. -> words of A fragment n/2
    int* p = t + (((n >> 1) * MF + mf) * 8 + (n & 1) * 4) * 32 + lane;
#pragma unroll
    for (int i = 0; i < 4; i++) atomicAdd(p + i * 32, __float2int_rn(acc[n][i] * T_FIX));
  }
}

// V x as fp16 fragments, once instead of in every GEMM block; leaves t zeroed for the next prep_kernel.
__global__ void v_x_kernel(int* __restrict__ t, half2* __restrict__ vx) {
  const int lane = threadIdx.x & 31, i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // i: [VR/16][MF][4 words]
  int* p = t + i * 64 + lane;
  vx[(i >> 2) * 128 + lane * 4 + (i & 3)] = __floats2half2_rn(p[0] * (1.f / T_FIX), p[32] * (1.f / T_FIX));
  p[0] = p[32] = 0;
}

// ---------------------------------------------------------------- y = R z + U t
// C: [splits][128][N] fp32, or with GLU (one split, W from pair_glu) silu(y[:, :N/2]) * y[:, N/2:] as [128][N/2] fp16
template <bool GLU>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLOCKS)
    gemm_a4_kernel(const uint4* __restrict__ A, const float4* __restrict__ Sa, const uint4* __restrict__ Sm,
                   const uint4* __restrict__ W, const uint4* __restrict__ S, const uint32_t* __restrict__ Z,
                   const uint4* __restrict__ T, const uint4* __restrict__ U, void* __restrict__ C, int N, int K, int rank, int per) {
  const int lane = threadIdx.x & 31, m0 = (threadIdx.x >> 5) * MW, g = lane >> 2, tq = lane & 3, nb = blockIdx.x, KG = K / G4;
  const int k0 = blockIdx.y * per, last = min(KG, k0 + per) - 1;
  W += static_cast<size_t>(nb) * KG * 64, S += static_cast<size_t>(nb) * KG * 4, Z += static_cast<size_t>(nb) * KG * 4;
  float acc[MW][NF][4];
#pragma unroll
  for (int mf = 0; mf < MW; mf++)
#pragma unroll
    for (int nf = 0; nf < NF; nf++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[mf][nf][i] = 0.f;

  int init[4];  // opaque, so that the compiler keeps one quad instead of rebuilding it for every mma
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("mov.b32 %0, 0x4B400000;" : "=r"(init[i]));  // MAGIC
  const uint4 *w = W + ((k0 >> 1) * 32 + lane) * 4, *sp = S + k0 * 4 + tq, *a = A + (k0 * MF + m0) * 32 + lane;
  const float4* rp = Sa + (k0 * MF + m0) * 8 + g;
  for (int k = k0; k <= last; k += 2, w += 128, sp += 8, a += 2 * MF * 32, rp += 2 * MF * 8) {
#pragma unroll
    for (int e = 0; e < 2; e++) {  // two groups share one 64-byte lane entry of the packing
      const uint4 q0 = w[e * 2], q1 = w[e * 2 + 1], s4 = sp[e * 4];
      const uint32_t q[4][2] = {{q0.x, q0.y}, {q0.z, q0.w}, {q1.x, q1.y}, {q1.z, q1.w}};
      const float2 s[4] = {__half22float2(u2h(s4.x)), __half22float2(u2h(s4.y)), __half22float2(u2h(s4.z)), __half22float2(u2h(s4.w))};
#pragma unroll
      for (int mf = 0; mf < MW; mf++) {
        const uint4 am = a[(e * MF + mf) * 32];
        const float4 r = rp[(e * MF + mf) * 8];
#pragma unroll
        for (int nf = 0; nf < NF; nf++) {
          float f[4];
          imma16864(f, am, q[nf][0], q[nf][1], init);
          float* c = acc[mf][nf];
          c[0] = fmaf(fmaf(f[0], r.x, r.y), s[nf].x, c[0]);
          c[1] = fmaf(fmaf(f[1], r.x, r.y), s[nf].y, c[1]);
          c[2] = fmaf(fmaf(f[2], r.z, r.w), s[nf].x, c[2]);
          c[3] = fmaf(fmaf(f[3], r.z, r.w), s[nf].y, c[3]);
        }
      }
    }
  }

  if (blockIdx.y == 0) {
    for (int ks = 0; ks < (KG + 15) / 16; ks++) {  // zero points: B = -zero * s of 16 groups
      uint32_t b[4][2];
#pragma unroll
      for (int j = 0; j < 2; j++) {  // k pairs {2 tq, 2 tq + 1} and + 8
        half v[4][2];
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int k = ks * 16 + j * 8 + tq * 2 + e, at = min(k, KG - 1) * 4 + (g >> 1);
          const uint4 s4 = S[at];
          const uint32_t sw[4] = {s4.x, s4.y, s4.z, s4.w}, z = Z[at];
#pragma unroll
          for (int nf = 0; nf < NF; nf++) {
            const half2 h = u2h(sw[nf]);
            const float zs = static_cast<float>((z >> (8 * nf + 4 * (g & 1))) & 15) * __half2float(g & 1 ? h.y : h.x);
            v[nf][e] = __float2half(k < KG ? zs * (-1.f / SM_FIX) : 0.f);
          }
        }
#pragma unroll
        for (int nf = 0; nf < NF; nf++) b[nf][j] = h2u(__halves2half2(v[nf][0], v[nf][1]));
      }
#pragma unroll
      for (int mf = 0; mf < MW; mf++) {
        const uint4 q = Sm[(ks * MF + m0 + mf) * 32 + lane];
        const uint32_t a[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int nf = 0; nf < NF; nf++) mma16816(acc[mf][nf], a, b[nf][0], b[nf][1]);
      }
    }
    for (int ks = 0; ks < (U ? rank / 16 : 0); ks++) {
      const uint4* u = U + (static_cast<size_t>(nb * (rank / 32) + ks / 2) * 32 + lane) * 4 + (ks & 1) * 2;
      const uint4 b01 = u[0], b23 = u[1];
#pragma unroll
      for (int mf = 0; mf < MW; mf++) {
        const uint4 q = T[(ks * MF + m0 + mf) * 32 + lane];
        const uint32_t a[4] = {q.x, q.y, q.z, q.w};
        mma16816(acc[mf][0], a, b01.x, b01.y), mma16816(acc[mf][1], a, b01.z, b01.w);
        mma16816(acc[mf][2], a, b23.x, b23.y), mma16816(acc[mf][3], a, b23.z, b23.w);
      }
    }
  }
  if (GLU) {
    auto act = [](float a, float b) {
      return __float2half(fmaxf(-65504.f, fminf(65504.f, a / (1.f + __expf(-a)) * b)));
    };
#pragma unroll
    for (int mf = 0; mf < MW; mf++)
#pragma unroll
      for (int nf = 0; nf < 2; nf++) {
        const float *a = acc[mf][nf], *b = acc[mf][nf + 2];
        half2* out = static_cast<half2*>(C) + (static_cast<size_t>((m0 + mf) * 16 + g) * (N / 2) + nb * 16 + nf * 8) / 2 + tq;
        out[0] = __halves2half2(act(a[0], b[0]), act(a[1], b[1])), out[8 * (N / 4)] = __halves2half2(act(a[2], b[2]), act(a[3], b[3]));
      }
    return;
  }
  float* Cout = static_cast<float*>(C) + static_cast<size_t>(blockIdx.y) * BLK * N + nb * WN;
#pragma unroll
  for (int mf = 0; mf < MW; mf++)
#pragma unroll
    for (int nf = 0; nf < NF; nf++) {
      const int row = (m0 + mf) * 16 + g, col = nf * 8 + tq * 2;
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row) * N + col) = make_float2(acc[mf][nf][0], acc[mf][nf][1]);
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[mf][nf][2], acc[mf][nf][3]);
    }
}

// File scales [K/64, N] fp16 s and m = -zero * s  ->  S [N/32][K/64][4] 4 x half2, Z [N/32][K/64][4] 8 x 4 bits (fragment order).
__global__ void pack_scales_kernel(const half* __restrict__ s, const half* __restrict__ m, uint4* __restrict__ S,
                                   uint32_t* __restrict__ Z, int N, int G) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N / WN * G * 4) return;
  const int tq = i & 3, g = (i >> 2) % G, nb = (i >> 2) / G;
  uint32_t sw[4], z = 0;
  for (int nf = 0; nf < NF; nf++) {
    const size_t at = static_cast<size_t>(g) * N + nb * WN + nf * 8 + tq * 2;
    const half2 s2 = *reinterpret_cast<const half2*>(s + at);
    const float2 sf = __half22float2(s2), mf = __half22float2(*reinterpret_cast<const half2*>(m + at));
    sw[nf] = h2u(s2);
    z |= (__float2uint_rn(-mf.x / sf.x) & 15) << (8 * nf) | (__float2uint_rn(-mf.y / sf.y) & 15) << (8 * nf + 4);
  }
  S[i] = make_uint4(sw[0], sw[1], sw[2], sw[3]), Z[i] = z;
}

// T = 16 columns of one entry; src [2 H][len][2]: block 2j + h of dst gets half h of the blocks j and j + H.
template <class T>
__global__ void pair_kernel(const T* __restrict__ src, T* __restrict__ dst, size_t len, int H) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < len * 4 * H; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const size_t nb = i / (2 * len), x = i % (2 * len) / 2, side = i & 1;
    dst[i] = src[((nb / 2 + side * H) * len + x) * 2 + (nb & 1)];
  }
}
template <class T>
void pair(void* p, size_t len, int H) {  // in place
  const size_t bytes = len * 4 * H * sizeof(T);
  T* tmp;
  CK(cudaMalloc(&tmp, bytes));
  CK(cudaMemcpy(tmp, p, bytes, cudaMemcpyDeviceToDevice));
  pair_kernel<T><<<256, 256>>>(tmp, static_cast<T*>(p), len, H);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaFree(tmp));
}

}  // namespace

void pair_glu(const QLinear& W) {
  const int H = W.N / (2 * WN);
  const size_t g4 = static_cast<size_t>(W.K / G4) * 4;
  pair<uint4>(const_cast<uint8_t*>(W.w), g4 * 8, H), pair<uint2>(const_cast<void*>(W.S), g4, H), pair<uint16_t>(const_cast<uint32_t*>(W.Z), g4, H);
  if (W.rank) pair<uint4>(const_cast<uint8_t*>(W.up), W.rank * 2, H);
}

void pack_scales_a4(const half* s, const half* m, void* S, uint32_t* Z, int N, int K, cudaStream_t st) {
  pack_scales_kernel<<<(N / WN * (K / G4) * 4 + 255) / 256, 256, 0, st>>>(s, m, static_cast<uint4*>(S), Z, N, K / G4);
  CK(cudaGetLastError());
}

template <bool GLU, class Src>
static void run(Src src, const QLinear& W, const A4Scratch& b, void* C, int splits, cudaStream_t st) {
  prep_kernel<<<W.K / 128, MF * 32, 0, st>>>(src, W.inv_smooth, W.rank ? reinterpret_cast<const uint4*>(W.down) : nullptr,
                                             W.K, b.a, b.sa, b.sm, b.t);
  CK(cudaGetLastError());
  if (W.rank) v_x_kernel<<<BLK * VR / 2 / 256, 256, 0, st>>>(b.t, b.vx);
  const int per = (W.K / 128 + splits - 1) / splits * 2;  // groups per split, even
  gemm_a4_kernel<GLU><<<dim3(W.N / WN, splits), WARPS * 32, 0, st>>>(
      reinterpret_cast<const uint4*>(b.a), reinterpret_cast<const float4*>(b.sa), reinterpret_cast<const uint4*>(b.sm),
      reinterpret_cast<const uint4*>(W.w), static_cast<const uint4*>(W.S), W.Z, reinterpret_cast<const uint4*>(b.vx),
      W.rank ? reinterpret_cast<const uint4*>(W.up) : nullptr, C, W.N, W.K, W.rank, per);
  CK(cudaGetLastError());
}

void gemm_a4(const half* x, const QLinear& W, const A4Scratch& b, float* C, int splits, cudaStream_t st) {
  run<false>(SrcHalf{x, W.K}, W, b, C, splits, st);
}
void gemm_a4_ln(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                const A4Scratch& b, float* C, int splits, cudaStream_t st) {
  run<false>(SrcLnMod{h, stats, p, layer, which}, W, b, C, splits, st);
}
void gemm_a4_ln_glu(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                    const A4Scratch& b, half* u, cudaStream_t st) {
  run<true>(SrcLnMod{h, stats, p, layer, which}, W, b, u, 1, st);
}
