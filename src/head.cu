// Output head at M = 128: W8A8 on int8 tensor cores (mma.m16n8k32.s8.u8 -> s32, 2x the fp16-accumulate rate), on the
// per-group int8 activations of quant_act (gemm_a8.cu). The 8-bit fragment packing (tools/convert.py pack_frags) has the
// k order of gemm_a8's unpacked 4-bit codes, so the same kappa-ordered A works and the codes feed the MMA as stored.
// The epilogue also writes each row's max key over the block's 128 logits + bias, which the sampler starts from.
#include "common.h"
#include "mma.cuh"

namespace {

constexpr int BM = 128, BN = 128, BK = 128, STAGES = 2, THREADS = 256, WARPS_N = 4;  // 2 stages: 99 KB smem limit
constexpr int UNIT = 1024;  // bytes of one 32x32 unit of 8-bit codes
constexpr int A_STAGE = BM * BK, B_STAGE = (BN / 32) * (BK / 32) * UNIT;
constexpr int S_STAGE = BN * 2 * 2, AG_STAGE = BM * sizeof(int), SA_STAGE = BM * sizeof(float);
constexpr int STAGE = A_STAGE + B_STAGE + S_STAGE + AG_STAGE + SA_STAGE;
static_assert(BK == GROUP && BN == VCHUNK);

__device__ __forceinline__ void imma16832(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// y[r, n] = sum_g sa[g, r] * ( s[g, n] * sum_{k in g} a[r, k] q[n, k] + m[g, n] * ag[g, r] )
__global__ void __launch_bounds__(THREADS, 1)
    head_kernel(const int8_t* __restrict__ A, const float* __restrict__ Sa, const int* __restrict__ Ag,
                const uint8_t* __restrict__ W, const half* __restrict__ S, const half* __restrict__ Mn,
                const float* __restrict__ bias, float* __restrict__ C, unsigned long long* __restrict__ ckey, int N,
                int K) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N, g = lane >> 2, tq = lane & 3;
  const int nb0 = blockIdx.x * (BN / 32), KT = K / BK, KB = K / 32;

  auto load_stage = [&](int stage, int kt) {
    uint8_t* base = smem + stage * STAGE;
#pragma unroll
    for (int i = 0; i < BM * BK / 16 / THREADS; i++) {  // A: 128 rows x 8 chunks of 16 B, swizzled
      const int idx = tid + i * THREADS, r = idx >> 3, c = idx & 7;
      cp_async16(base + r * BK + ((c ^ (r & 7)) << 4), A + static_cast<size_t>(r) * K + kt * BK + c * 16);
    }
    uint8_t* sb = base + A_STAGE;  // B: per nb, 4 consecutive units; a lane's two 16 B chunks swap for lanes 4-7 of
#pragma unroll                     // each 8, so the reads below are free of bank conflicts
    for (int i = 0; i < B_STAGE / 16 / THREADS; i++) {
      const int idx = tid + i * THREADS, j = idx >> 8, c = idx & 255;
      cp_async16(sb + j * 4 * UNIT + (c ^ ((c >> 3) & 1)) * 16,
                 W + (static_cast<size_t>(nb0 + j) * KB + 4 * kt) * UNIT + c * 16);
    }
    half* ss = reinterpret_cast<half*>(sb + B_STAGE);
    int* sag = reinterpret_cast<int*>(sb + B_STAGE + S_STAGE);
    float* ssa = reinterpret_cast<float*>(sb + B_STAGE + S_STAGE + AG_STAGE);
    if (tid < 16) cp_async16(ss + tid * 8, S + static_cast<size_t>(kt) * N + nb0 * 32 + tid * 8);
    else if (tid < 32) cp_async16(ss + BN + (tid - 16) * 8, Mn + static_cast<size_t>(kt) * N + nb0 * 32 + (tid - 16) * 8);
    else if (tid < 64) cp_async16(sag + (tid - 32) * 4, Ag + static_cast<size_t>(kt) * BM + (tid - 32) * 4);
    else if (tid < 96) cp_async16(ssa + (tid - 64) * 4, Sa + static_cast<size_t>(kt) * BM + (tid - 64) * 4);
  };

  float acc[4][4][4] = {};
  load_stage(0, 0);
  cp_commit();
  for (int kt = 0; kt < KT; kt++) {
    cp_wait<0>();
    __syncthreads();
    if (kt + 1 < KT) load_stage((kt + 1) % STAGES, kt + 1);
    cp_commit();
    const uint8_t* base = smem + (kt % STAGES) * STAGE;
    const uint8_t* sb = base + A_STAGE + wn * 4 * UNIT;
    int iacc[4][4][4] = {};
#pragma unroll
    for (int u = 0; u < 4; u++) {  // k32 steps; unit u holds frags f = ks * 4 + nf, this step's (b0, b1) = (f, f + 4)
      const uint4* p = reinterpret_cast<const uint4*>(sb + u * UNIT) + 2 * lane;
      const int sw = (lane >> 2) & 1;
      const uint4 lo = p[sw], hi = p[sw ^ 1];
      const uint32_t R[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int mf = 0; mf < 4; mf++) {
        const int r = wm * 64 + mf * 16 + (lane & 15), c = u * 2 + (lane >> 4);
        uint32_t a[4];
        ldmatrix_x4(a, base + r * BK + ((c ^ (r & 7)) << 4));
#pragma unroll
        for (int nf = 0; nf < 4; nf++) imma16832(iacc[mf][nf], a, R[nf], R[4 + nf]);
      }
    }
    // fold this group: acc += sa * (s * I + m * Ag)
    const half* ss = reinterpret_cast<const half*>(base + A_STAGE + B_STAGE);
    const int* sag = reinterpret_cast<const int*>(base + A_STAGE + B_STAGE + S_STAGE);
    const float* ssa = reinterpret_cast<const float*>(base + A_STAGE + B_STAGE + S_STAGE + AG_STAGE);
    float2 s2[4], m2[4];
#pragma unroll
    for (int nf = 0; nf < 4; nf++) {
      const int c = wn * 32 + nf * 8 + tq * 2;
      s2[nf] = __half22float2(*reinterpret_cast<const half2*>(ss + c));
      m2[nf] = __half22float2(*reinterpret_cast<const half2*>(ss + BN + c));
    }
#pragma unroll
    for (int mf = 0; mf < 4; mf++) {
      const int r0 = wm * 64 + mf * 16 + g;
      const float sa0 = ssa[r0], sa1 = ssa[r0 + 8];
      const float ag0 = static_cast<float>(sag[r0]), ag1 = static_cast<float>(sag[r0 + 8]);
#pragma unroll
      for (int nf = 0; nf < 4; nf++) {
        acc[mf][nf][0] += sa0 * (s2[nf].x * static_cast<float>(iacc[mf][nf][0]) + m2[nf].x * ag0);
        acc[mf][nf][1] += sa0 * (s2[nf].y * static_cast<float>(iacc[mf][nf][1]) + m2[nf].y * ag0);
        acc[mf][nf][2] += sa1 * (s2[nf].x * static_cast<float>(iacc[mf][nf][2]) + m2[nf].x * ag1);
        acc[mf][nf][3] += sa1 * (s2[nf].y * static_cast<float>(iacc[mf][nf][3]) + m2[nf].y * ag1);
      }
    }
  }
  __syncthreads();  // smem is free from here: red[wn][row] = this warp's max key of the row
  unsigned long long* red = reinterpret_cast<unsigned long long*>(smem);
#pragma unroll
  for (int mf = 0; mf < 4; mf++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int row = wm * 64 + mf * 16 + g + 8 * h;
      unsigned long long k = 0;
#pragma unroll
      for (int nf = 0; nf < 4; nf++) {
        const int col = nb0 * 32 + wn * 32 + nf * 8 + tq * 2;
        const float2 v = make_float2(acc[mf][nf][2 * h], acc[mf][nf][2 * h + 1]);
        *reinterpret_cast<float2*>(C + static_cast<size_t>(row) * N + col) = v;
        const float2 b = *reinterpret_cast<const float2*>(bias + col);
        k = max(k, max(max_key(v.x + b.x, col), max_key(v.y + b.y, col + 1)));
      }
      k = max(k, __shfl_xor_sync(0xffffffffu, k, 1));
      k = max(k, __shfl_xor_sync(0xffffffffu, k, 2));
      if (tq == 0) red[wn * BM + row] = k;
    }
  }
  __syncthreads();
  if (tid < BM)
    ckey[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] =
        max(max(red[tid], red[BM + tid]), max(red[2 * BM + tid], red[3 * BM + tid]));
}

}  // namespace

void head_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, const float* bias, float* C,
             unsigned long long* ckey, cudaStream_t st) {
  if (W.bits != 8 || W.N % BN || W.K % BK) {
    fprintf(stderr, "head_a8: needs 8-bit weights, N%%128 == 0, K%%128 == 0 (N=%d K=%d bits=%d)\n", W.N, W.K, W.bits);
    exit(1);
  }
  static bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(head_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE * STAGES));
    init = true;
  }
  head_kernel<<<W.N / BN, THREADS, STAGE * STAGES, st>>>(A, sa, ag, W.w, W.s, W.m, bias, C, ckey, W.N, W.K);
  CK(cudaGetLastError());
}
