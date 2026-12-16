// W4A4 linear with a low-rank branch (ref/svdq.py) at M = 128:  y = R z + U (V x),  z = Q4(x / s).
// int4 activations x uint4 weight codes on int4 tensor cores (mma.m16n8k64.s4.u4 -> s32), both in groups of 64 along K.
// Four consecutive k codes form one 16-bit unit, so a k64 fragment is laid out like the fp16 k16 one and the packing is
// tools/convert.py pack_frags(units, 16).
// y[r, n] = sum_g s[g, n] * sa[g, r] * sum_{k in g} a[r, k] q[n, k] + m[g, n] * sm[g, r],  sm = sa * sum_{k in g} a[r, k]
#include "common.h"
#include "mma.cuh"

namespace {

constexpr int BM = 128, BN = 128, BK = 128, STAGES = 3, THREADS = 256, WARPS_N = 4;
constexpr int G4 = 64, GPT = BK / G4;  // quant group, groups per k tile
constexpr int ROW_B = BK / 2;          // bytes of one activation row per tile
constexpr int A_STAGE = BM * ROW_B;
constexpr int UNIT_B = 32 * BK / 2, B_STAGE = (BN / 32) * UNIT_B;  // unit = 32 columns x 128 k
constexpr int S_STAGE = GPT * BN * 2 * sizeof(half);               // [g][s | m][128]
constexpr int R_STAGE = GPT * BM * 2 * sizeof(float);              // [g][sa | sm][128]
constexpr int STAGE = A_STAGE + B_STAGE + S_STAGE + R_STAGE;

// One block per row; each warp quantizes whole groups. scale = (value of largest magnitude) / -8, as ref/svdq.py act_int4.
__global__ void __launch_bounds__(THREADS)
    quant_act4_kernel(const half* __restrict__ x, const float* __restrict__ inv_s, int K, uint32_t* __restrict__ a,
                      float* __restrict__ sa, float* __restrict__ sm) {
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int g = warp; g < K / G4; g += THREADS / 32) {
    float v[2], m = 0.f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int k = g * G4 + i * 32 + lane;
      v[i] = __half2float(x[static_cast<size_t>(r) * K + k]) * inv_s[k];
    }
    auto larger = [](float p, float q) {  // ties -> positive, so every lane agrees
      const float ap = fabsf(p), aq = fabsf(q);
      return ap > aq || (ap == aq && p > q) ? p : q;
    };
    m = larger(v[0], v[1]);
    for (int o = 16; o; o >>= 1) m = larger(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float sc = fabsf(m) < 1e-20f ? 1.f : m * -0.125f, inv = 1.f / sc;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int q = max(-8, min(7, __float2int_rn(v[i] * inv)));
      sum += q;
      uint32_t w = static_cast<uint32_t>(q & 15) << (4 * (lane & 7));  // 8 codes per word, lowest k in the lowest nibble
      for (int o = 4; o; o >>= 1) w |= __shfl_xor_sync(0xffffffffu, w, o);
      if ((lane & 7) == 0) a[(static_cast<size_t>(r) * K + g * G4 + i * 32 + lane) / 8] = w;
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sa[g * BLK + r] = sc, sm[g * BLK + r] = sc * static_cast<float>(sum);
  }
}

__device__ __forceinline__ void imma16864(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(THREADS, 1)
    gemm_a4_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Sa, const float* __restrict__ Sm,
                   const uint8_t* __restrict__ W, const half* __restrict__ S, const half* __restrict__ Mn,
                   float* __restrict__ C, int N, int K, int kt_per_split) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N, g = lane >> 2, tq = lane & 3;
  const int nb0 = blockIdx.x * (BN / 32), KT = K / BK;
  const int kt0 = blockIdx.y * kt_per_split, nkt = min(KT, kt0 + kt_per_split) - kt0;
  float* Cout = C + static_cast<size_t>(blockIdx.y) * BM * N;

  auto load_stage = [&](int stage, int kt) {
    uint8_t* base = smem + stage * STAGE;
#pragma unroll
    for (int i = 0; i < A_STAGE / 16 / THREADS; i++) {  // 4 chunks per row; swizzle: 8 rows of one chunk hit 8 slots of 128 B
      const int idx = tid + i * THREADS, r = idx >> 2, c = idx & 3;
      cp_async16(base + r * ROW_B + ((c ^ ((r >> 1) & 3)) << 4), A + static_cast<size_t>(r) * (K / 2) + kt * ROW_B + c * 16);
    }
    uint8_t* sb = base + A_STAGE;
#pragma unroll
    for (int i = 0; i < B_STAGE / 16 / THREADS; i++) {  // 64 B per lane, chunks swizzled within the lane
      const int idx = tid + i * THREADS, j = idx / (UNIT_B / 16), c = idx % (UNIT_B / 16);
      cp_async16(sb + j * UNIT_B + (c ^ ((c >> 3) & 3)) * 16, W + (static_cast<size_t>(nb0 + j) * KT + kt) * UNIT_B + c * 16);
    }
    half* ss = reinterpret_cast<half*>(sb + B_STAGE);
    float* sr = reinterpret_cast<float*>(sb + B_STAGE + S_STAGE);
    const int gi = tid >> 7, t = tid & 127;  // 128 threads per group: 16 s, 16 m, 32 sa, 32 sm chunks
    const size_t gg = static_cast<size_t>(kt) * GPT + gi;
    if (t < 16) cp_async16(ss + gi * 2 * BN + t * 8, S + gg * N + nb0 * 32 + t * 8);
    else if (t < 32) cp_async16(ss + (gi * 2 + 1) * BN + (t - 16) * 8, Mn + gg * N + nb0 * 32 + (t - 16) * 8);
    else if (t < 64) cp_async16(sr + gi * 2 * BM + (t - 32) * 4, Sa + gg * BM + (t - 32) * 4);
    else if (t < 96) cp_async16(sr + (gi * 2 + 1) * BM + (t - 64) * 4, Sm + gg * BM + (t - 64) * 4);
  };
  static_assert(GPT * 128 == THREADS);

  float acc[4][4][4] = {};
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    if (s < nkt) load_stage(s, kt0 + s);
    cp_commit();
  }
  for (int it = 0; it < nkt; it++) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (it + STAGES - 1 < nkt) load_stage((it + STAGES - 1) % STAGES, kt0 + it + STAGES - 1);
    cp_commit();
    const uint8_t* base = smem + (it % STAGES) * STAGE;
    const uint4* sb = reinterpret_cast<const uint4*>(base + A_STAGE + wn * UNIT_B);
    const half* ss = reinterpret_cast<const half*>(base + A_STAGE + B_STAGE);
    const float* sr = reinterpret_cast<const float*>(base + A_STAGE + B_STAGE + S_STAGE);
#pragma unroll
    for (int gi = 0; gi < GPT; gi++) {  // one k64 mma step per group; frags (gi, nf) = 8 B each
      uint32_t b[4][2];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint4 q = sb[(lane * 4 + gi * 2 + i) ^ ((lane >> 1) & 3)];
        b[2 * i][0] = q.x, b[2 * i][1] = q.y, b[2 * i + 1][0] = q.z, b[2 * i + 1][1] = q.w;
      }
      float2 s2[4], m2[4];
#pragma unroll
      for (int nf = 0; nf < 4; nf++) {
        const int c = gi * 2 * BN + wn * 32 + nf * 8 + tq * 2;
        s2[nf] = __half22float2(*reinterpret_cast<const half2*>(ss + c));
        m2[nf] = __half22float2(*reinterpret_cast<const half2*>(ss + BN + c));
      }
#pragma unroll
      for (int mf = 0; mf < 4; mf++) {
        const int r = wm * 64 + mf * 16 + (lane & 15), c = gi * 2 + (lane >> 4);
        uint32_t a[4];
        ldmatrix_x4(a, base + r * ROW_B + ((c ^ ((r >> 1) & 3)) << 4));
        const float* ra = sr + gi * 2 * BM + wm * 64 + mf * 16 + g;
        const float sa0 = ra[0], sa1 = ra[8], sm0 = ra[BM], sm1 = ra[BM + 8];
#pragma unroll
        for (int nf = 0; nf < 4; nf++) {
          int ic[4] = {};
          imma16864(ic, a, b[nf][0], b[nf][1]);
          acc[mf][nf][0] += s2[nf].x * (sa0 * static_cast<float>(ic[0])) + m2[nf].x * sm0;
          acc[mf][nf][1] += s2[nf].y * (sa0 * static_cast<float>(ic[1])) + m2[nf].y * sm0;
          acc[mf][nf][2] += s2[nf].x * (sa1 * static_cast<float>(ic[2])) + m2[nf].x * sm1;
          acc[mf][nf][3] += s2[nf].y * (sa1 * static_cast<float>(ic[3])) + m2[nf].y * sm1;
        }
      }
    }
  }
  cp_wait<0>();
#pragma unroll
  for (int mf = 0; mf < 4; mf++) {
    const int row = wm * 64 + mf * 16 + g;
#pragma unroll
    for (int nf = 0; nf < 4; nf++) {
      const int col = nb0 * 32 + wn * 32 + nf * 8 + tq * 2;
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row) * N + col) = make_float2(acc[mf][nf][0], acc[mf][nf][1]);
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[mf][nf][2], acc[mf][nf][3]);
    }
  }
}

// t [LR_SPLITS, 128, Np] fp32 -> its sum over the splits, [128, rank] fp16 (the down GEMM pads its output width to 128)
__global__ void narrow_kernel(const float* __restrict__ t, half* __restrict__ out, int np, int rank) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= BLK * rank) return;
  float v = 0.f;
  for (int s = 0; s < LR_SPLITS; s++) v += t[(static_cast<size_t>(s) * BLK + i / rank) * np + i % rank];
  out[i] = __float2half(v);
}

}  // namespace

int low_rank(const half* x, const QLinear& W, const A4Scratch& b, float* C, int splits, cudaStream_t st) {
  if (!W.rank) return splits;
  const int np = (W.rank + BN - 1) / BN * BN;
  gemm(x, QLinear{np, W.K, 16, false, W.down}, b.t, LR_SPLITS, st);
  narrow_kernel<<<(BLK * W.rank + 255) / 256, 256, 0, st>>>(b.t, b.th, np, W.rank);
  CK(cudaGetLastError());
  gemm(b.th, QLinear{W.N, W.rank, 16, false, W.up}, C + static_cast<size_t>(splits) * BLK * W.N, 1, st);
  return splits + 1;
}

int gemm_a4(const half* x, const QLinear& W, const A4Scratch& b, float* C, int splits, cudaStream_t st) {
  if (W.bits != 4 || W.abits != 4 || W.N % BN || W.K % BK) {
    fprintf(stderr, "gemm_a4: needs W4A4, N%%128 == 0, K%%128 == 0 (N=%d K=%d bits=%d/%d)\n", W.N, W.K, W.bits, W.abits);
    exit(1);
  }
  static bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(gemm_a4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE * STAGES));
    init = true;
  }
  quant_act4_kernel<<<BLK, THREADS, 0, st>>>(x, W.inv_smooth, W.K, reinterpret_cast<uint32_t*>(b.a), b.sa, b.sm);
  CK(cudaGetLastError());
  const int per = (W.K / BK + splits - 1) / splits;
  gemm_a4_kernel<<<dim3(W.N / BN, splits), THREADS, STAGE * STAGES, st>>>(b.a, b.sa, b.sm, W.w, W.s, W.m, C, W.N, W.K, per);
  CK(cudaGetLastError());
  return low_rank(x, W, b, C, splits, st);
}
