// Sampler kernels: Philox noise, SDE backtrack, sparse top-p clean estimate, arrival.
#include "common.h"
#include "ops.h"

namespace {

// ---------------------------------------------------------------- Philox4x32-10 + Box-Muller
__device__ __forceinline__ uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const uint32_t hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    const uint32_t hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u, k.y += 0xBB67AE85u;
  }
  return c;
}

__global__ void noise_kernel(float* __restrict__ z, int n4, unsigned long long seed, unsigned draw) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const uint4 r = philox(make_uint4(i, draw, 0x464c554e, 0), make_uint2(uint32_t(seed), uint32_t(seed >> 32)));
  const float s = 2.3283064365386963e-10f;  // 2^-32
  // Clamp u1, u3 strictly below 1.0f so fast_math logf(u) is always < 0 (prevents sqrtf(-eps) -> NaN).
  const float u1 = fminf((r.x + 1.f) * s, 0.99999994f), u2 = r.y * s;
  const float u3 = fminf((r.z + 1.f) * s, 0.99999994f), u4 = r.w * s;
  const float a = sqrtf(-2.f * logf(u1)), b = sqrtf(-2.f * logf(u3));
  float s1, c1, s2, c2;
  sincospif(2.f * u2, &s1, &c1);
  sincospif(2.f * u4, &s2, &c2);
  reinterpret_cast<float4*>(z)[i] = make_float4(a * c1, a * s1, b * c2, b * s2);
}

// x = a x + std z; xin = [x | hint] fp16; rows >= n zero
__global__ void backtrack_kernel(float* __restrict__ x, const float* __restrict__ z, const float* __restrict__ hint,
                                 half* __restrict__ xin, float a, float sd, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= BLK * D) return;
  const int r = i / D, c = i % D;
  const float v = a * x[i] + sd * z[i];
  x[i] = v;
  const bool ok = r < n;
  xin[static_cast<size_t>(r) * 2 * D + c] = __float2half(ok ? v : 0.f);
  xin[static_cast<size_t>(r) * 2 * D + D + c] = __float2half(ok ? hint[i] : 0.f);
}

__global__ void arrival_kernel(float* __restrict__ x, const float* __restrict__ x0, const float* __restrict__ z, float tn) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BLK * D) x[i] = (1.f - tn) * x0[i] + tn * z[i];
}

// ---------------------------------------------------------------- top-p clean estimate
constexpr int NT = 1024, NB = 2048, BCAP = 2048;
constexpr int CH = 128, MAXC = 2048;  // vocab chunks with a precomputed max (V % 128 == 0, as for the head GEMM)
constexpr float DMAX = 32.f;
constexpr float HSCALE = 1099511627776.f;  // 2^40  // bins cover (max - l)/T in [0, 32); mass beyond is < 152k * e^-32

__device__ __forceinline__ int bin_of(float d) { return min(static_cast<int>(d * (NB / DMAX)), NB); }

// (ordered float bits << 32) | ~idx: the max key is the max value, lowest index on ties
__device__ __forceinline__ unsigned long long max_key(float x, int v) {
  uint32_t u = __float_as_uint(x);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (static_cast<unsigned long long>(u) << 32) | (0xffffffffu - v);
}
__device__ __forceinline__ float key_val(unsigned long long k) {
  const uint32_t u = static_cast<uint32_t>(k >> 32);
  return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

// Max key of logits + bias per (row, 128-token chunk), one warp per chunk. Every token's d = (mx - l)/T, so its bin, is
// at least that of its chunk's max, which lets the nucleus kernel skip chunks that cannot hold a kept or histogram token.
__global__ void chunk_max_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int V,
                                 unsigned long long* __restrict__ ckey) {
  const int nc = V / CH, c = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, v = c * CH + (threadIdx.x & 31) * 4;
  if (c >= nc) return;
  const float4 x = *reinterpret_cast<const float4*>(logits + static_cast<size_t>(r) * V + v);
  const float4 b = *reinterpret_cast<const float4*>(bias + v);
  unsigned long long k = max(max(max_key(x.x + b.x, v), max_key(x.y + b.y, v + 1)),
                             max(max_key(x.z + b.z, v + 2), max_key(x.w + b.w, v + 3)));
  for (int o = 16; o; o >>= 1) k = max(k, __shfl_xor_sync(0xffffffffu, k, o));
  if ((threadIdx.x & 31) == 0) ckey[static_cast<size_t>(r) * nc + c] = k;
}

// Kept-set description per row, used by the dense fallback when the nucleus overflows the sparse list:
// v kept iff bin < bstar, or bin == bstar and (d, v) <= (dcut, icut) in (d asc, index asc) order.
struct RowMeta {
  float mx, zk, dcut;
  int bstar, icut;
};
__device__ RowMeta g_meta[BLK];

__device__ __forceinline__ bool kept(const RowMeta& m, int v, float d, float top_p) {
  if (top_p >= 1.f) return true;
  const int b = bin_of(d);
  return b < m.bstar || (b == m.bstar && (d < m.dcut || (d == m.dcut && v <= m.icut)));
}

template <typename T, typename Op>
__device__ __forceinline__ T block_reduce(T v, Op op, T* red) {
  for (int o = 16; o; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  T t = red[0];
  for (int i = 1; i < NT / 32; i++) t = op(t, red[i]);
  return t;
}

// One block per row. Kept set = tokens whose preceding (sorted) mass <= top_p, as top_p_mask().
__global__ void __launch_bounds__(NT) nucleus_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                     const unsigned long long* __restrict__ ckey, int V, float invT,
                                                     float top_p, int* __restrict__ argmax_out,
                                                     int* __restrict__ kidx, float* __restrict__ kw,
                                                     int* __restrict__ kcnt, int cap) {
  __shared__ unsigned long long hist[NB];  // fixed-point mass (2^40 = 1): order-independent, deterministic
  __shared__ float bd[BCAP];
  __shared__ int bi[BCAP];
  __shared__ float redf[32];
  __shared__ unsigned long long redu[32];
  __shared__ unsigned short cl[MAXC];  // chunks to visit, in vocab order
  __shared__ int s_bstar, s_nb, s_cnt, s_ncl;
  __shared__ float s_before;
  const int r = blockIdx.x, tid = threadIdx.x, nc = V / CH;
  const float* l = logits + static_cast<size_t>(r) * V;
  const unsigned long long* ck = ckey + static_cast<size_t>(r) * nc;

  // max / first argmax from the chunk maxima
  unsigned long long best = 0;
  for (int c = tid; c < nc; c += NT) best = max(best, ck[c]);
  best = block_reduce(best, [](auto a, auto b) { return a > b ? a : b; }, redu);
  const int amax = 0xffffffffu - static_cast<uint32_t>(best);
  const float mx = l[amax] + bias[amax];
  for (int i = tid; i < NB; i += NT) hist[i] = 0ull;
  if (tid == 0) argmax_out[r] = amax, s_nb = 0, s_cnt = 0;
  // chunks whose max has bin <= bmax: they hold every token with bin <= bmax
  auto list = [&](int bmax) {
    if (tid < 32) {
      int n = 0;
      for (int c0 = 0; c0 < nc; c0 += 32) {
        const int c = c0 + tid;
        const bool f = c < nc && bin_of((mx - key_val(ck[c])) * invT) <= bmax;
        const unsigned m = __ballot_sync(0xffffffffu, f);
        if (f) cl[n + __popc(m & ((1u << tid) - 1))] = c;
        n += __popc(m);
      }
      if (tid == 0) s_ncl = n;
    }
    __syncthreads();
    return s_ncl;
  };

  // pass 2: Z and mass histogram over the chunks that hold bins < NB. The rest have e < e^-32 per token, so leaving them
  // out of Z moves it by < V e^-32 / Z < 2e-9 relative: under fp32 rounding.
  const int n2 = list(NB - 1);
  float z = 0.f;
  for (int p = tid; p < n2 * CH; p += NT) {
    const int v = cl[p / CH] * CH + p % CH;
    const float d = (mx - (l[v] + bias[v])) * invT, e = __expf(-d);
    z += e;
    const int b = bin_of(d);
    if (b < NB) atomicAdd(&hist[b], static_cast<unsigned long long>(e * HSCALE));
  }
  z = block_reduce(z, [](float a, float b) { return a + b; }, redf);
  if (tid < 32) {  // crossing bin: first b with cum(through b) > p * Z. Lane j sums bins [64j, 64j+64).
    static_assert(NB == 32 * 64);
    float part = 0.f;
    for (int j = 0; j < 64; j++) part += hist[tid * 64 + j] / HSCALE;
    float inc = part;
    for (int o = 1; o < 32; o <<= 1) {
      const float t = __shfl_up_sync(0xffffffffu, inc, o);
      if (tid >= o) inc += t;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, inc > top_p * z);
    const int ln = hit ? __ffs(hit) - 1 : 0;
    float acc = __shfl_sync(0xffffffffu, inc - part, ln);
    if (tid == 0) {
      int found = NB + 1;  // none: everything kept
      if (hit) {
        for (int j = 0; j < 64; j++) {
          const float hv = hist[ln * 64 + j] / HSCALE;
          if (acc + hv > top_p * z) { found = ln * 64 + j; break; }
          acc += hv;
        }
      }
      s_bstar = found, s_before = acc;
    }
  }
  __syncthreads();
  const int bstar = s_bstar;

  // pass 3: kept tokens (bins < b*) in vocab order (contiguous range of the chunk list per thread + block scan:
  // deterministic); the crossing bin's members go to smem and are resolved after sorting.
  const int n3 = list(top_p >= 1.f ? NB : bstar) * CH;
  const int per = (n3 + NT - 1) / NT, p0 = min(n3, tid * per), p1 = min(n3, p0 + per);
  auto vat = [&](int p) { return cl[p / CH] * CH + p % CH; };
  auto bin_at = [&](int v) { return top_p >= 1.f ? -1 : bin_of((mx - (l[v] + bias[v])) * invT); };
  int mine = 0;
  for (int p = p0; p < p1; p++) mine += bin_at(vat(p)) < bstar;
  int off = mine;  // inclusive block scan
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, off, o);
    if ((tid & 31) >= o) off += t;
  }
  __shared__ int wsum[NT / 32];
  if ((tid & 31) == 31) wsum[tid >> 5] = off;
  __syncthreads();
  if (tid < 32) {
    int w = wsum[tid];
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, w, o);
      if (tid >= o) w += t;
    }
    wsum[tid] = w;
  }
  __syncthreads();
  off += (tid >= 32 ? wsum[(tid >> 5) - 1] : 0) - mine;
  if (tid == NT - 1) s_cnt = off + mine;
  for (int p = p0; p < p1; p++) {
    const int v = vat(p);
    const float d = (mx - (l[v] + bias[v])) * invT;
    const int b = top_p >= 1.f ? -1 : bin_of(d);
    if (b < bstar) {
      if (off < cap) kidx[static_cast<size_t>(r) * cap + off] = v, kw[static_cast<size_t>(r) * cap + off] = d;
      off++;
    } else if (b == bstar) {
      const int k = atomicAdd(&s_nb, 1);
      if (k < BCAP) bd[k] = d, bi[k] = v;
    }
  }
  __syncthreads();
  // sort crossing bin by d ascending (index tiebreak), bitonic over pow2 >= nb
  const int nb = min(s_nb, BCAP);
  int P = 1;
  while (P < nb) P <<= 1;
  for (int i = nb + tid; i < P; i += NT) bd[i] = INFINITY, bi[i] = 0x7fffffff;
  __syncthreads();
  for (int k = 2; k <= P; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < P; i += NT) {
        const int o = i ^ j;
        if (o > i) {
          const bool up = (i & k) == 0;
          const bool gt = bd[i] > bd[o] || (bd[i] == bd[o] && bi[i] > bi[o]);
          if (gt == up) {
            const float td = bd[i]; bd[i] = bd[o]; bd[o] = td;
            const int ti = bi[i]; bi[i] = bi[o]; bi[o] = ti;
          }
        }
      }
      __syncthreads();
    }
  if (tid == 0) {
    float before = s_before;
    int cnt = s_cnt;
    RowMeta m{mx, 0.f, -INFINITY, bstar, -1};
    if (s_nb > BCAP) {
      // Crossing bin overflowed smem: deterministically keep the entire crossing bin via dense fallback
      // instead of dropping tokens in non-deterministic atomicAdd order.
      m.dcut = INFINITY, m.icut = 0x7fffffff;
      cnt = max(cnt + s_nb, cap + 1);
    } else {
      for (int i = 0; i < nb && before <= top_p * z; i++) {
        if (cnt < cap) kidx[static_cast<size_t>(r) * cap + cnt] = bi[i], kw[static_cast<size_t>(r) * cap + cnt] = bd[i];
        cnt++;
        before += __expf(-bd[i]);
        m.dcut = bd[i], m.icut = bi[i];
      }
    }
    s_cnt = cnt;
    g_meta[r] = m;
  }
  __syncthreads();
  const int cnt = min(s_cnt, cap);
  float zk = 0.f;
  if (s_cnt > cap) {  // overflow: normalizer over the full kept set; x0 takes the dense path
    const RowMeta m = g_meta[r];
    for (int v = tid; v < V; v += NT) {
      const float d = (mx - (l[v] + bias[v])) * invT;
      if (kept(m, v, d, top_p)) zk += __expf(-d);
    }
  } else {
    for (int k = tid; k < cnt; k += NT) zk += __expf(-kw[static_cast<size_t>(r) * cap + k]);
  }
  zk = block_reduce(zk, [](float a, float b) { return a + b; }, redf);
  if (tid == 0) g_meta[r].zk = zk;
  for (int k = tid; k < cnt; k += NT) kw[static_cast<size_t>(r) * cap + k] = __expf(-kw[static_cast<size_t>(r) * cap + k]) / zk;
  if (tid == 0) kcnt[r] = s_cnt;  // > cap means truncated
}

// x0[r] = sum_k w_k E'[idx_k]; rows whose nucleus overflowed the list scan the whole vocabulary (dense fallback)
__global__ void x0_kernel(const half* __restrict__ E, const int* __restrict__ kidx, const float* __restrict__ kw,
                          const int* __restrict__ kcnt, int cap, const float* __restrict__ logits,
                          const float* __restrict__ bias, int V, float invT, float top_p, float* __restrict__ x0) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0.f;
  if (kcnt[r] > cap) {
    const RowMeta m = g_meta[r];
    const float* l = logits + static_cast<size_t>(r) * V;
    for (int v = 0; v < V; v++) {
      const float d = (m.mx - (l[v] + bias[v])) * invT;
      if (kept(m, v, d, top_p)) acc += __expf(-d) * __half2float(E[static_cast<size_t>(v) * D + c]);
    }
    acc /= m.zk;
  } else {
    const int n = kcnt[r];
    const int* ix = kidx + static_cast<size_t>(r) * cap;
    const float* w = kw + static_cast<size_t>(r) * cap;
    for (int k = 0; k < n; k++) acc += w[k] * __half2float(E[static_cast<size_t>(ix[k]) * D + c]);
  }
  x0[static_cast<size_t>(r) * D + c] = acc;
}

}  // namespace

void noise(float* z, unsigned long long seed, unsigned draw, cudaStream_t st) {
  const int n4 = BLK * D / 4;
  noise_kernel<<<(n4 + 255) / 256, 256, 0, st>>>(z, n4, seed, draw);
}
void backtrack(float* x, const float* z, const float* hint, half* xin, float a, float sd, int n, cudaStream_t st) {
  backtrack_kernel<<<BLK * D / 256, 256, 0, st>>>(x, z, hint, xin, a, sd, n);
}
void arrival(float* x, const float* x0, const float* z, float tn, cudaStream_t st) {
  arrival_kernel<<<BLK * D / 256, 256, 0, st>>>(x, x0, z, tn);
}
void clean_estimate(const float* logits, const float* bias, int V, float temperature, float top_p, int* argmax,
                    int* kidx, float* kw, int* kcnt, int cap, const half* E, float* x0, unsigned long long* ckey,
                    cudaStream_t st) {
  if (V % CH || V / CH > MAXC) {
    fprintf(stderr, "clean_estimate: V=%d must be a multiple of %d and at most %d\n", V, CH, CH * MAXC);
    exit(1);
  }
  chunk_max_kernel<<<dim3((V / CH + 7) / 8, BLK), 256, 0, st>>>(logits, bias, V, ckey);
  nucleus_kernel<<<BLK, NT, 0, st>>>(logits, bias, ckey, V, 1.f / temperature, top_p, argmax, kidx, kw, kcnt, cap);
  x0_kernel<<<dim3(D / 256, BLK), 256, 0, st>>>(E, kidx, kw, kcnt, cap, logits, bias, V, 1.f / temperature, top_p, x0);
}
