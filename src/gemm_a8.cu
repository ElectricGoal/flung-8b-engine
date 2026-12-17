// W4A8 GEMM at M = 128: per-group (128) int8 activations x int4 weight codes on int8 tensor cores
// (mma.m16n8k32.s8.u8 -> s32, 2x the fp16-accumulate rate on GeForce Ada).
// Weight codes come straight from the W4 fragment packing (tools/convert.py pack_frags); the k order of
// the s8 fragment differs from the fp16 one, so quant_act writes activations in the matching order.
// y[r, n] = sum_g sa[g, r] * ( s[g, n] * sum_{k in g} a[r, k] q[n, k] + m[g, n] * ag[g, r] )
#include "common.h"
#include "mma.cuh"
#include "ops.h"

namespace {

constexpr int BM = 128, BN = 128, BK = 128, STAGES = 3, THREADS = 256, WARPS_N = 4;
constexpr int A_STAGE = BM * BK, B_STAGE = (BN / 32) * (BK / 32) * 512;
constexpr int S_STAGE = BN * 2 * 2;          // S[128] + Mn[128] fp16 (512 B)
constexpr int AG_STAGE = BM * sizeof(int);   // Ag[128] int32 (512 B)
constexpr int SA_STAGE = BM * sizeof(float); // Sa[128] fp32 (512 B)
constexpr int STAGE = A_STAGE + B_STAGE + S_STAGE + AG_STAGE + SA_STAGE;
static_assert(BK == GROUP);

// physical k offset (within 32) -> logical position kappa of the s8 fragment (kappa = 4*tq + j (+16))
__device__ __forceinline__ int kappa_of(int p) {
  const int ks = p >> 4, r = p & 15, tq = (r & 7) >> 1, j = ((r >> 3) << 1) | (r & 1);
  return ks * 16 + tq * 4 + j;
}

// One block of 128 threads per (row r, group g): single-pass load, warp-reduced absmax & sum (no atomics),
// writes kappa-ordered int8 a[r, g*128..], transposed sa[g, r] and ag[g, r].
__global__ void __launch_bounds__(GROUP)
    quant_act_kernel(const half* __restrict__ x, int K, int8_t* __restrict__ a, float* __restrict__ sa,
                     int* __restrict__ ag) {
  __shared__ float wmax[4];
  __shared__ int wsum[4];
  const int g = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int k = g * GROUP + tid;
  const float v = __half2float(x[static_cast<size_t>(r) * K + k]);
  float mx = fabsf(v);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) wmax[warp] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  const float s = mx > 0.f ? mx / 127.f : 1.f, inv = 1.f / s;
  const int q = max(-127, min(127, __float2int_rn(v * inv)));
  a[static_cast<size_t>(r) * K + (k & ~31) + kappa_of(k & 31)] = static_cast<int8_t>(q);
  int qs = q;
  for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
  if (lane == 0) wsum[warp] = qs;
  __syncthreads();
  if (tid == 0) {
    sa[g * BLK + r] = s;
    ag[g * BLK + r] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
  }
}

__device__ __forceinline__ void imma16832(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(THREADS, 1)
    gemm_a8_kernel(const int8_t* __restrict__ A, const float* __restrict__ Sa, const int* __restrict__ Ag,
                   const uint8_t* __restrict__ W, const half* __restrict__ S, const half* __restrict__ Mn,
                   float* __restrict__ C, int N, int K, int kt_per_split) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N, g = lane >> 2, tq = lane & 3;
  const int nb0 = blockIdx.x * (BN / 32);
  const int KT = K / BK, KB = K / 32;
  const int kt0 = blockIdx.y * kt_per_split, kt1 = min(KT, kt0 + kt_per_split), nkt = kt1 - kt0;
  float* Cout = C + static_cast<size_t>(blockIdx.y) * BM * N;

  auto load_stage = [&](int stage, int kt) {
    uint8_t* base = smem + stage * STAGE;
#pragma unroll
    for (int i = 0; i < BM * BK / 16 / THREADS; i++) {  // A: 128 rows x 8 chunks of 16 B, swizzled
      const int idx = tid + i * THREADS, r = idx >> 3, c = idx & 7;
      cp_async16(base + r * BK + ((c ^ (r & 7)) << 4), A + static_cast<size_t>(r) * K + kt * BK + c * 16);
    }
    uint8_t* sb = base + A_STAGE;  // B: per nb, 4 consecutive 512 B units
#pragma unroll
    for (int i = 0; i < B_STAGE / 16 / THREADS; i++) {
      const int idx = tid + i * THREADS, j = idx >> 7, c = idx & 127;
      cp_async16(sb + j * 2048 + c * 16, W + (static_cast<size_t>(nb0 + j) * KB + 4 * kt) * 512 + c * 16);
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
    const uint8_t* sb = base + A_STAGE + wn * 2048;
    int iacc[4][4][4] = {};
#pragma unroll
    for (int u = 0; u < 4; u++) {  // k32 steps; unit u holds frags (ks, nf) = this step's (b0, b1)
      const uint4 wv = *reinterpret_cast<const uint4*>(sb + u * 512 + lane * 16);
      const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
      uint32_t R[8];
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t t = wd[w] & 0x0F0F0F0Fu, v = (wd[w] >> 4) & 0x0F0F0F0Fu;
        R[2 * w] = __byte_perm(t, v, 0x6420);      // frag 2w: b0 b1 b2 b3
        R[2 * w + 1] = __byte_perm(t, v, 0x7531);  // frag 2w+1
      }
#pragma unroll
      for (int mf = 0; mf < 4; mf++) {
        const int r = wm * 64 + mf * 16 + (lane & 15), c = u * 2 + (lane >> 4);
        uint32_t a[4];
        ldmatrix_x4(a, base + r * BK + ((c ^ (r & 7)) << 4));
#pragma unroll
        for (int nf = 0; nf < 4; nf++) imma16832(iacc[mf][nf], a, R[nf], R[4 + nf]);
      }
    }
    // fold this group: acc += sa * (s * I + m * Ag); s/m hoisted outside mf, Ag/Sa read from smem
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

}  // namespace

void quant_act(const half* x, int K, int8_t* a, float* sa, int* ag, cudaStream_t st) {
  if (K % GROUP != 0) {
    fprintf(stderr, "quant_act: K=%d must be divisible by %d\n", K, GROUP);
    exit(1);
  }
  quant_act_kernel<<<dim3(K / GROUP, BLK), GROUP, 0, st>>>(x, K, a, sa, ag);
  CK(cudaGetLastError());
}

void gemm_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, float* C, int splits, cudaStream_t st) {
  if (W.bits != 4 || W.N % BN || W.K % BK) {
    fprintf(stderr, "gemm_a8: needs 4-bit weights, N%%128 == 0, K%%128 == 0 (N=%d K=%d bits=%d)\n", W.N, W.K, W.bits);
    exit(1);
  }
  static bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(gemm_a8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE * STAGES));
    init = true;
  }
  const int KT = W.K / BK, per = (KT + splits - 1) / splits;
  gemm_a8_kernel<<<dim3(W.N / BN, splits), THREADS, STAGE * STAGES, st>>>(A, sa, ag, W.w, W.s, W.m, C, W.N, W.K, per);
  CK(cudaGetLastError());
}
