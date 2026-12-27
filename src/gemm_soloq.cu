// SoloQ linears (arXiv 2610.07121) on the integer tensor cores at M = 128. The input is rotated online: random signs, then a Walsh-Hadamard
// transform per block of h channels, h = largest power of two dividing K. The converter has rotated the weights, so W' x' = W x.
// One scale per token and one per weight row, int32 accumulation over K:
//   y[r, n] = sx[r] sw[n] (sum_k a u + cx[r]) + off[n],  weights (u - 15/2) sw, u in [0, 16),  cx = -15/2 sum_k a.
// Activations: int4 is the paper's uniform variant, half the tensor work and a third less energy of int8, but more noise. int8 replaces the
// paper's 4-bit Lloyd-Max levels, which need the int8 cores as well and so would save nothing here. For attn.qkv and mlp.0 the modulation
// also centres and scales the input per channel; off = W E[x] puts the mean back. The weights stay on a uniform grid, which two masks
// unpack for the int8 cores. Optional 8-bit weights: (u - 255/2) sw, u in [0, 256).
#include <stdexcept>
#include "common.h"
#include "mma.cuh"
#include "qkv.cuh"

namespace {

constexpr int MF = BLK / 16;    // m16 fragments
constexpr int NF = 4;           // n8 fragments of a 32-column block of the packing
constexpr int PT = 256;         // prep threads: one block per row
constexpr float STEP4 = 0.34f;  // int4 grid -8 .. 7 in units of the token's rms: least error for Gaussian coordinates, as after the rotation
constexpr float BC = 1.0117f;   // |x|^2 / <q(x), x> of that grid: the paper's scale-only bias correction, the same for every token to 0.3 %

template <int E>
__device__ __forceinline__ void load_half(const half* p, float (&v)[E]) {
#pragma unroll
  for (int e = 0; e < E; e += 4) {
    const uint2 q = *reinterpret_cast<const uint2*>(p + e);
    const float2 a = __half22float2(u2h(q.x)), b = __half22float2(u2h(q.y));
    v[e] = a.x, v[e + 1] = a.y, v[e + 2] = b.x, v[e + 3] = b.y;
  }
}

struct SrcHalf {  // x [128][K] fp16, read once. stride: Hadamard block b takes channels b, b + nb, ... (nb blocks), not consecutive ones
  static constexpr bool LN = false;
  const half* x;
  int K;
  bool stride;
  template <int E>
  __device__ __forceinline__ void load(int r, int k, float (&v)[E]) const {
    const half* p = x + static_cast<size_t>(r) * K;
    if (!stride) return load_half(p + k, v);
    const int nb = K / (32 * E);
#pragma unroll
    for (int e = 0; e < E; e++) v[e] = __half2float(p[((k + e) & (32 * E - 1)) * nb + k / (32 * E)]);
  }
  // Row r is dead: the L2 may drop it instead of writing it back to memory.
  __device__ __forceinline__ void release(int r) const {
    const char* p = reinterpret_cast<const char*>(x + static_cast<size_t>(r) * K);
    for (int i = threadIdx.x * 128; i < K * 2; i += PT * 128) asm volatile("discard.global.L2 [%0], 128;" ::"l"(p + i));
  }
};

struct SrcLn {  // (1 + scale) LN(h) + shift; layer < 0: LN(h)
  static constexpr bool LN = true;
  const float* h;
  const FwdParams* p;
  int layer, which;
  template <int E>
  __device__ __forceinline__ void load(int r, int k, float (&v)[E]) const {
#pragma unroll
    for (int e = 0; e < E; e += 4) {
      const float4 q = *reinterpret_cast<const float4*>(h + static_cast<size_t>(r) * D + k + e);
      v[e] = q.x, v[e + 1] = q.y, v[e + 2] = q.z, v[e + 3] = q.w;
    }
  }
  // Every linear reads or updates h; without this the weights in between push it out of the L2 (4 ms per forward).
  __device__ __forceinline__ void release(int r) const {
    const char* q = reinterpret_cast<const char*>(h + static_cast<size_t>(r) * D);
    for (int i = threadIdx.x * 128; i < D * 4; i += PT * 128) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(q + i));
  }
  template <int E>
  __device__ __forceinline__ void modulate(int k, float (&v)[E], float mean, float rstd) const {
#pragma unroll
    for (int e = 0; e < E; e++) v[e] = (v[e] - mean) * rstd;
    if (layer < 0) return;
    const half* m = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which) * D + k;
    float shift[E], scale[E];
    load_half(m, shift), load_half(m + D, scale);
#pragma unroll
    for (int e = 0; e < E; e++) v[e] = (1.f + scale[e]) * v[e] + shift[e];
  }
};

// One CUDA block per row, all in registers: warp w takes the Hadamard blocks w, w + 8, ..., lane l holds E = h / 32 consecutive values of each.
// Writes X[r] = {sx, cx} and the codes in the fragment order of the GEMM. The weights are packed for the int4 cores, codes [K/64][MF][32][4]. For
// the int8 cores the masks split each 8 columns into the even and the odd ones, so the codes [K/64][MF][2][32][4] have them in that order.
template <int E, int AB, class Src>
__global__ void __launch_bounds__(PT)
    soloq_prep_kernel(Src src, const float* __restrict__ sign, int K, uint16_t* __restrict__ a, float2* __restrict__ X) {
  constexpr int H = 32 * E, NW = PT / 32, MB = E == 4 ? 10 : 1;  // MB: Hadamard blocks per warp (75 / 8, 7 / 8)
  __shared__ float red[NW];
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NB = K / H;
  float v[MB][E], mx = 0.f;
#pragma unroll
  for (int j = 0; j < MB; j++)
    if (warp + j * NW < NB) src.load(r, (warp + j * NW) * H + lane * E, v[j]);
  if constexpr (Src::LN) {
    static_assert(MB == 1);
    const bool own = warp < NB;
    float s = 0.f, q = 0.f;
#pragma unroll
    for (int e = 0; e < E; e++) s += own ? v[0][e] : 0.f;
    const float mean = block_sum(s, red) / K;
#pragma unroll
    for (int e = 0; e < E; e++) q += own ? (v[0][e] - mean) * (v[0][e] - mean) : 0.f;
    const float rstd = rsqrtf(block_sum(q, red) / K + LN_EPS);
    if (own) src.modulate(warp * H + lane * E, v[0], mean, rstd);
  }
#pragma unroll
  for (int j = 0; j < MB; j++) {
    const int b = warp + j * NW;
    if (b >= NB) continue;
#pragma unroll
    for (int e = 0; e < E; e += 4) {
      const float4 s = *reinterpret_cast<const float4*>(sign + b * H + lane * E + e);
      v[j][e] *= s.x, v[j][e + 1] *= s.y, v[j][e + 2] *= s.z, v[j][e + 3] *= s.w;
    }
    fwht_reg<E>(v[j], lane);
#pragma unroll
    for (int e = 0; e < E; e++) mx = AB == 8 ? fmaxf(mx, fabsf(v[j][e])) : mx + v[j][e] * v[j][e];
  }
  // every thread is past its loads after this
  const float step = AB == 8 ? block_max(mx, red) / 127.f : sqrtf(block_sum(mx, red) / K) * STEP4, inv = step > 0.f ? 1.f / step : 0.f;
  src.release(r);
  int sum = 0;
#pragma unroll
  for (int j = 0; j < MB; j++) {
    const int b = warp + j * NW;
    if (b >= NB) continue;
#pragma unroll
    for (int e = 0; e < E; e += 4) {
      int q[4];
#pragma unroll
      for (int i = 0; i < 4; i++) sum += q[i] = max(AB == 8 ? -127 : -8, min(AB == 8 ? 127 : 7, __float2int_rn(v[j][e + i] * inv)));
      const int k = b * H + lane * E + e, frag = (k >> 6) * MF + (r >> 4), l = (r & 7) * 4 + (k >> 3 & 3), hi = k >> 5 & 1;
      uint16_t* p = a + (AB == 4 ? (frag * 32 + l) * 8 + hi * 4 : ((frag * 2 + hi) * 32 + l) * 8) + (r >> 3 & 1) * 2 + (k >> 2 & 1);
      if constexpr (AB == 4) p[0] = (q[0] & 15) | (q[1] & 15) << 4 | (q[2] & 15) << 8 | (q[3] & 15) << 12;
      else p[0] = (q[0] & 255) | (q[2] & 255) << 8, p[4] = (q[1] & 255) | (q[3] & 255) << 8;
    }
  }
  const float tot = block_sum(static_cast<float>(sum), red);  // |sum| <= 127 K: exact in fp32
  const float sx = step * rsqrtf(static_cast<float>(H));      // the transform came out sqrt(H) too large
  if (threadIdx.x == 0) X[r] = make_float2(AB == 8 ? sx : sx * BC, -7.5f * tot);
}

// c += a u for signed activations a and unsigned weights u
__device__ __forceinline__ void imma8u_acc(int (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void imma4u_acc(int (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// What a warp of the GEMM does with its output. y[j]: columns n = 8 j + 2 (lane & 3), n + 1 of the CTA for rows r0 (y[j][0], y[j][1]) and r0 + 8.
struct OutRes {  // h [128][D] += gate * y, the gate being this row of the modulation
  float* h;
  const FwdParams* p;
  int row;
  template <int J>
  __device__ __forceinline__ void put(int r0, const float (&y)[J][4]) const {
    const int n0 = blockIdx.y * J * 8 + (threadIdx.x & 3) * 2;
    const half* gate = p->mod + static_cast<size_t>(row) * D + n0;
#pragma unroll
    for (int j = 0; j < J; j++) {
      const float2 g = __half22float2(*reinterpret_cast<const half2*>(gate + j * 8));
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float2* o = reinterpret_cast<float2*>(h + static_cast<size_t>(r0 + 8 * i) * D + n0 + j * 8);
        const float2 t = *o;
        *o = make_float2(t.x + g.x * y[j][2 * i], t.y + g.y * y[j][2 * i + 1]);
      }
    }
  }
};

struct OutGlu {  // u [128][N / 2] fp16 = silu(gate) * up; the converter pairs 16 gate and 16 up columns
  half* u;
  int N;
  template <int J>
  __device__ __forceinline__ void put(int r0, const float (&y)[J][4]) const {
    auto act = [](float a, float b) { return __float2half(fmaxf(-65504.f, fminf(65504.f, a / (1.f + __expf(-a)) * b))); };
#pragma unroll
    for (int j = 0; j < J; j++) {
      if (j & 2) continue;
      const float *ga = y[j], *up = y[j + 2];
      half2* o = reinterpret_cast<half2*>(u + static_cast<size_t>(r0) * (N / 2) + (blockIdx.y * J / 4 + j / 4) * 16 + (j & 1) * 8) + (threadIdx.x & 3);
      o[0] = __halves2half2(act(ga[0], up[0]), act(ga[1], up[1]));
      o[8 * (N / 4)] = __halves2half2(act(ga[2], up[2]), act(ga[3], up[3]));
    }
  }
};

struct OutQkv {  // the 64 columns are one head of q, k or v
  QkvOut o;
  template <int J>
  __device__ __forceinline__ void put(int r0, const float (&y)[J][4]) const {
    static_assert(J * 8 == HD);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float2 x[J];
#pragma unroll
      for (int j = 0; j < J; j++) x[j] = make_float2(y[j][2 * i], y[j][2 * i + 1]);
      qkv_row<4>(o, blockIdx.y / NH, blockIdx.y % NH, r0 + 8 * i, x, threadIdx.x & 3);
    }
  }
};

struct OutHead {  // logits C [128][N], and the max key of each row over the 128 columns (head.cu)
  float* C;
  int N;
  const float* bias;
  unsigned long long* ckey;
  template <int J>
  __device__ __forceinline__ void put(int r0, const float (&y)[J][4]) const {
    static_assert(J * 8 == VCHUNK);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      unsigned long long key = 0;
#pragma unroll
      for (int j = 0; j < J; j++) {
        const int n = (blockIdx.y * J + j) * 8 + (threadIdx.x & 3) * 2;
        *reinterpret_cast<float2*>(C + static_cast<size_t>(r0 + 8 * i) * N + n) = make_float2(y[j][2 * i], y[j][2 * i + 1]);
        const float2 b = *reinterpret_cast<const float2*>(bias + n);
        key = max(key, max(max_key(y[j][2 * i] + b.x, n), max_key(y[j][2 * i + 1] + b.y, n + 1)));
      }
      key = max(key, __shfl_xor_sync(0xffffffffu, key, 1));
      key = max(key, __shfl_xor_sync(0xffffffffu, key, 2));
      if ((threadIdx.x & 3) == 0) ckey[static_cast<size_t>(r0 + 8 * i) * (N / VCHUNK) + blockIdx.y] = key;
    }
  }
};

// A CTA does CB column blocks of 32 for NW warps of MW row fragments of 16; its warps read the same weights through the L1.
// WB = 8: every 128 k are stored twice in the 4-bit layout, first the high and then the low digits of the weights.
template <class Out, int WB, int AB, int CB, int MW, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB)
    soloq_gemm_kernel(const uint4* __restrict__ A, const float2* __restrict__ X, const uint4* __restrict__ W, const float* __restrict__ sw,
                      const float* __restrict__ off, int K, Out out) {
  constexpr int KH = AB / 4, P = WB / 4;  // mma calls per 64 k, digits per weight
  const int lane = threadIdx.x & 31, m0 = (blockIdx.x * NW + (threadIdx.x >> 5)) * MW, KG = K / 64;
  const size_t col = static_cast<size_t>(KG) * 64 * P;  // uint4 of one column block
  int acc[MW][CB * NF][4] = {};
  const uint4 *w = W + blockIdx.y * CB * col, *a = A + m0 * KH * 32 + lane;
  for (int k = 0; k < KG; k += 2, w += 128 * P, a += 2 * MF * KH * 32) {
    if (threadIdx.x < 16 * P * CB && k + 2 < KG)  // the weights of the next step, so that the warps wait for the L2 and not for the DRAM
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + 128 * P + threadIdx.x / (16 * P) * col + threadIdx.x % (16 * P) * 8));
#pragma unroll
    for (int e = 0; e < 2; e++) {  // two groups of 64 k share one 64-byte lane entry of the packing
      uint32_t q[P][CB * NF][2];
#pragma unroll
      for (int i = 0; i < P * CB; i++) {
        const int d = i / CB, j = i % CB * 4;
        const uint4 *p = w + i % CB * col + d * 128 + lane * 4 + e * 2, q0 = p[0], q1 = p[1];
        q[d][j][0] = q0.x, q[d][j][1] = q0.y, q[d][j + 1][0] = q0.z, q[d][j + 1][1] = q0.w;
        q[d][j + 2][0] = q1.x, q[d][j + 2][1] = q1.y, q[d][j + 3][0] = q1.z, q[d][j + 3][1] = q1.w;
      }
#pragma unroll
      for (int h = 0; h < KH; h++)  // int8: k + 0..31 and k + 32..63 of the group
#pragma unroll
        for (int mf = 0; mf < MW; mf++) {
          const uint4 am = a[((e * MF + mf) * KH + h) * 32];
#pragma unroll
          for (int j = 0; j < CB * NF; j++) {
            constexpr uint32_t LO = 0x0f0f0f0fu;
            const uint32_t hi = q[0][j][h], lo = q[P - 1][j][h];
            if constexpr (AB == 4) imma4u_acc(acc[mf][j], am, q[0][j][0], q[0][j][1]);
            else if constexpr (WB == 4) imma8u_acc(acc[mf][j], am, lo & LO, lo >> 4 & LO);
            else imma8u_acc(acc[mf][j], am, (hi << 4 & ~LO) | (lo & LO), (hi & ~LO) | (lo >> 4 & LO));
          }
        }
    }
  }
#pragma unroll
  for (int mf = 0; mf < MW; mf++) {
    const int r0 = (m0 + mf) * 16 + (lane >> 2);
    const float2 x0 = X[r0], x1 = X[r0 + 8];
    constexpr float ZP = WB == 4 ? 1.f : 17.f;  // cx is for the zero point 15/2, and 255/2 = 17 * 15/2
    float y[CB * NF][4];
#pragma unroll
    for (int j = 0; j < CB * NF; j++) {
      const int n = (blockIdx.y * CB * NF + j) * 8 + (lane & 3) * 2;
      const float2 s = *reinterpret_cast<const float2*>(sw + n), o = off ? *reinterpret_cast<const float2*>(off + n) : make_float2(0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 x = i < 2 ? x0 : x1;
        y[j][i] = x.x * (i & 1 ? s.y : s.x) * (static_cast<float>(acc[mf][j][i]) + ZP * x.y) + (i & 1 ? o.y : o.x);
      }
    }
    out.put(r0, y);
  }
}

template <int WB, int AB, int CB, int MW, int NW, int MINB, class Src, class Out>
void run(Src src, const QLinear& W, const OrbitScratch& b, Out out, cudaStream_t st) {
  auto* a = reinterpret_cast<uint16_t*>(b.a);
  if (W.hlog == 9 && W.K <= 8 * 512) soloq_prep_kernel<16, AB><<<BLK, PT, 0, st>>>(src, W.sign, W.K, a, b.x);
  else if constexpr (!Src::LN) {
    if (W.hlog != 7 || W.K > 80 * 128) throw std::runtime_error("soloq: no rotation kernel for this width");
    soloq_prep_kernel<4, AB><<<BLK, PT, 0, st>>>(src, W.sign, W.K, a, b.x);
  }
  CK(cudaGetLastError());
  soloq_gemm_kernel<Out, WB, AB, CB, MW, NW, MINB><<<dim3(MF / MW / NW, W.N / 32 / CB), NW * 32, 0, st>>>(
      reinterpret_cast<const uint4*>(b.a), b.x, reinterpret_cast<const uint4*>(W.w), W.sw, W.off, W.K, out);
  CK(cudaGetLastError());
}

}  // namespace

// Shapes: the fastest of about a dozen each on the RTX 4060 under sustained load.
void soloq_res(const half* x, const QLinear& W, const OrbitScratch& b, float* h, const FwdParams* p, int row, cudaStream_t st) {
  if (W.bits == 4) run<4, 8, 1, 2, 2, 12>(SrcHalf{x, W.K, W.stride}, W, b, OutRes{h, p, row}, st);
  else run<8, 8, 1, 4, 1, 12>(SrcHalf{x, W.K, W.stride}, W, b, OutRes{h, p, row}, st);
}
void soloq_qkv(const float* h, int layer, const QLinear& W, const OrbitScratch& b, const QkvOut& o, cudaStream_t st) {
  if (W.abits == 4) run<4, 4, 2, 4, 2, 4>(SrcLn{h, o.p, layer, 0}, W, b, OutQkv{o}, st);
  else if (W.bits == 4) run<4, 8, 2, 2, 4, 4>(SrcLn{h, o.p, layer, 0}, W, b, OutQkv{o}, st);
  else run<8, 8, 2, 4, 1, 8>(SrcLn{h, o.p, layer, 0}, W, b, OutQkv{o}, st);
}
void soloq_glu(const float* h, const FwdParams* p, int layer, const QLinear& W, const OrbitScratch& b, half* u, cudaStream_t st) {
  if (W.abits == 4) run<4, 4, 1, 4, 2, 8>(SrcLn{h, p, layer, 1}, W, b, OutGlu{u, W.N}, st);
  else if (W.bits == 4) run<4, 8, 2, 4, 2, 4>(SrcLn{h, p, layer, 1}, W, b, OutGlu{u, W.N}, st);
  else run<8, 8, 1, 2, 2, 8>(SrcLn{h, p, layer, 1}, W, b, OutGlu{u, W.N}, st);
}
void soloq_head(const float* h, const QLinear& W, const OrbitScratch& b, const float* bias, float* C, unsigned long long* ckey, cudaStream_t st) {
  if (W.bits == 4) run<4, 8, 4, 2, 4, 2>(SrcLn{h, nullptr, -1, 0}, W, b, OutHead{C, W.N, bias, ckey}, st);
  else run<8, 8, 4, 2, 2, 4>(SrcLn{h, nullptr, -1, 0}, W, b, OutHead{C, W.N, bias, ckey}, st);
}
