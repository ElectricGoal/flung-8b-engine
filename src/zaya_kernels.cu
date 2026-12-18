// ZAYA kernels (see zaya.h). Plain CUDA, one block per row where a row is a token; the linears are in gemm_orbit.cu / gemm.cu.
#include <cmath>

#include "mma.cuh"
#include "zaya.h"

namespace zaya {
namespace {

constexpr int T = 256;

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ float block_sum(float v, float* red) {  // T threads
  v = warp_sum(v);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < static_cast<int>(blockDim.x) / 32; i++) t += red[i];
  return t;
}
__device__ __forceinline__ unsigned long long warp_max_u64(unsigned long long v) {
  for (int o = 16; o; o >>= 1) {
    const unsigned long long w = __shfl_xor_sync(0xffffffffu, v, o);
    v = w > v ? w : v;
  }
  return v;
}

__global__ void embed_kernel(const RowMeta* m, const int8_t* Eq, const float* Es, const float* bias, const float* scale, float* h) {
  const int r = blockIdx.x, id = m->ids[r];
  const float s = Es[id];
  for (int c = threadIdx.x; c < ZD; c += T)
    h[static_cast<size_t>(r) * ZD + c] = (static_cast<float>(Eq[static_cast<size_t>(id) * ZD + c]) * s + bias[c]) * scale[c];
}

__global__ void rmsnorm_kernel(const float* h, const int* map, const float* w, float eps, half* out) {
  __shared__ float red[T / 32];
  const int r = blockIdx.x;
  const float* x = h + static_cast<size_t>(map ? map[r] : r) * ZD;
  float ss = 0.f;
  for (int c = threadIdx.x; c < ZD; c += T) ss += x[c] * x[c];
  const float inv = rsqrtf(block_sum(ss, red) / ZD + eps);
  for (int c = threadIdx.x; c < ZD; c += T) out[static_cast<size_t>(r) * ZD + c] = __float2half(x[c] * inv * w[c]);
}

__device__ __forceinline__ const float* src_row(const float* C, const float* state, int idx) {
  return idx >= 0 ? C + static_cast<size_t>(idx) * QKV : state + (idx == -1 ? QKV : 0);
}

// CCA (modeling_zaya.py ZayaCCAProjection + ZayaQKNorm + partial rope) for one row
__global__ void __launch_bounds__(T) cca_kernel(const float* C, const float* state, const RowMeta* m, LayerW w, float theta, half* Q,
                                                half* Kc, half* Vc, int cap, float* xq) {
  __shared__ float x0[QK], o1[QK], o1p[QK], fin[QK];
  __shared__ float scl[NQ + NKV];
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float *a = C + static_cast<size_t>(r) * QKV, *b = src_row(C, state, m->prev1[r]), *c = src_row(C, state, m->prev2[r]);
  for (int i = tid; i < QKV; i += T) xq[static_cast<size_t>(r) * QKV + i] = a[i];
  for (int i = tid; i < QK; i += T) {
    x0[i] = a[i];
    const float w0 = w.dw[2 * i], w1 = w.dw[2 * i + 1];
    o1[i] = w0 * b[i] + w1 * a[i] + w.dw_b[i];   // depthwise conv at t
    o1p[i] = w0 * c[i] + w1 * b[i] + w.dw_b[i];  // and at t - 1
  }
  __syncthreads();
  for (int o = warp; o < QK; o += T / 32) {  // grouped conv: groups of 128 channels, kernel 2
    const int g0 = (o / HDZ) * HDZ;
    const float* wr = w.g + static_cast<size_t>(o) * HDZ * 2;
    float s = 0.f;
    for (int i = lane; i < HDZ; i += 32) s += wr[2 * i] * o1p[g0 + i] + wr[2 * i + 1] * o1[g0 + i];
    s = warp_sum(s);
    if (lane == 0) fin[o] = s + w.g_b[o];
  }
  __syncthreads();
  for (int i = tid; i < NQ * HDZ; i += T) {  // residual paths: q' = (q + k_rep) / 2, k' = mean of its group's q'
    const int h = i / HDZ, d = i % HDZ;
    fin[i] += 0.5f * (x0[i] + x0[NQ * HDZ + (h / (NQ / NKV)) * HDZ + d]);
  }
  for (int i = tid; i < NKV * HDZ; i += T) {
    const int j = i / HDZ, d = i % HDZ;
    float s = 0.f;
    for (int g = 0; g < NQ / NKV; g++) {
      const int qh = j * (NQ / NKV) + g;
      s += 0.5f * (x0[qh * HDZ + d] + x0[NQ * HDZ + j * HDZ + d]);
    }
    fin[NQ * HDZ + i] += s / (NQ / NKV);
  }
  __syncthreads();
  for (int h = warp; h < NQ + NKV; h += T / 32) {  // QK norm to sqrt(head_dim), keys times temp
    float s = 0.f;
    for (int d = lane; d < HDZ; d += 32) s += fin[h * HDZ + d] * fin[h * HDZ + d];
    s = warp_sum(s);
    if (lane == 0) scl[h] = sqrtf(static_cast<float>(HDZ)) / fmaxf(sqrtf(s), 0.0078125f) * (h >= NQ ? w.temp[h - NQ] : 1.f);
  }
  __syncthreads();
  const int pos = m->pos[r], slot = m->slot[r];
  for (int i = tid; i < (NQ + NKV) * HDZ; i += T) {  // NeoX rope on the first ROT dims: pairs (d, d + ROT / 2)
    const int h = i / HDZ, d = i % HDZ;
    const float* v = fin + h * HDZ;
    float out = v[d];
    if (d < ROT) {
      const int j = d % (ROT / 2);
      const float inv = static_cast<float>(1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * j) / ROT));
      const double ang = static_cast<double>(static_cast<float>(pos) * inv);
      const float cs = static_cast<float>(cos(ang)), sn = static_cast<float>(sin(ang));
      out = d < ROT / 2 ? v[d] * cs - v[d + ROT / 2] * sn : v[d] * cs + v[d - ROT / 2] * sn;
    }
    out *= scl[h];
    if (h < NQ) Q[static_cast<size_t>(r) * NQ * HDZ + i] = __float2half(out);
    else Kc[(static_cast<size_t>(h - NQ) * cap + slot) * HDZ + d] = __float2half(out);
  }
  // value: head 0 = v_current of this token, head 1 = v_delayed of the token before
  for (int d = tid; d < HDZ; d += T) {
    Vc[static_cast<size_t>(slot) * HDZ + d] = __float2half(a[QK + d]);
    Vc[(static_cast<size_t>(cap) + slot) * HDZ + d] = __float2half(b[QK + HDZ + d]);
  }
}

// one block per (row, query head); 4 warps split the keys, online softmax, merged at the end
__global__ void __launch_bounds__(128) attn_kernel(const half* Q, const half* Kc, const half* Vc, int cap, const RowMeta* m, half* O) {
  __shared__ float wm[4], wl[4], wacc[4][HDZ];
  const int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, kvh = h / (NQ / NKV);
  const int lim = m->lim[r], lo = m->lo[r], hi = m->hi[r], kmax = max(lim, hi);
  float q[4];
  {
    const half* qp = Q + static_cast<size_t>(r) * NQ * HDZ + h * HDZ + lane * 4;
    for (int i = 0; i < 4; i++) q[i] = __half2float(qp[i]) * rsqrtf(static_cast<float>(HDZ));
  }
  const half *kb = Kc + static_cast<size_t>(kvh) * cap * HDZ + lane * 4, *vb = Vc + static_cast<size_t>(kvh) * cap * HDZ + lane * 4;
  float mx = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = warp; j < kmax; j += 4) {
    if (!(j < lim || (j >= lo && j < hi))) continue;
    const uint2 kr = *reinterpret_cast<const uint2*>(kb + static_cast<size_t>(j) * HDZ);
    const float2 k01 = __half22float2(u2h(kr.x)), k23 = __half22float2(u2h(kr.y));
    const float s = warp_sum(q[0] * k01.x + q[1] * k01.y + q[2] * k23.x + q[3] * k23.y);
    const float mn = fmaxf(mx, s), corr = __expf(mx - mn), p = __expf(s - mn);
    const uint2 vr = *reinterpret_cast<const uint2*>(vb + static_cast<size_t>(j) * HDZ);
    const float2 v01 = __half22float2(u2h(vr.x)), v23 = __half22float2(u2h(vr.y));
    l = l * corr + p;
    acc[0] = acc[0] * corr + p * v01.x, acc[1] = acc[1] * corr + p * v01.y;
    acc[2] = acc[2] * corr + p * v23.x, acc[3] = acc[3] * corr + p * v23.y;
    mx = mn;
  }
  if (lane == 0) wm[warp] = mx, wl[warp] = l;
  for (int i = 0; i < 4; i++) wacc[warp][lane * 4 + i] = acc[i];
  __syncthreads();
  const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
  float den = 0.f;
  for (int w = 0; w < 4; w++) den += wm[w] == -INFINITY ? 0.f : wl[w] * __expf(wm[w] - M);
  const int d = threadIdx.x;
  float num = 0.f;
  for (int w = 0; w < 4; w++) num += wm[w] == -INFINITY ? 0.f : wacc[w][d] * __expf(wm[w] - M);
  O[static_cast<size_t>(r) * NQ * HDZ + h * HDZ + d] = __float2half(num / den);
}

__global__ void residual_kernel(float* h, const float* y, const float* rs4) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < ZD; c += T) {
    const size_t i = static_cast<size_t>(r) * ZD + c;
    h[i] = (y[i] + rs4[c]) * rs4[ZD + c] + (h[i] + rs4[2 * ZD + c]) * rs4[3 * ZD + c];
  }
}

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

__global__ void __launch_bounds__(RH) router_kernel(const half* x, LayerW w, bool eda, float* rs, int* expert, float* prob, float eps) {
  __shared__ float xs[ZD], a[RH], b[RH], red[RH / 32], lg[NE + 1];
  const int r = blockIdx.x, t = threadIdx.x;
  for (int c = t; c < ZD; c += RH) xs[c] = __half2float(x[static_cast<size_t>(r) * ZD + c]);
  __syncthreads();
  float acc = w.down_b[t];
  for (int k = 0; k < ZD; k++) acc += xs[k] * w.down_t[static_cast<size_t>(k) * RH + t];
  if (eda) acc += rs[r * RH + t] * w.eda[t];
  rs[r * RH + t] = acc;
  const float inv = rsqrtf(block_sum(acc * acc, red) / RH + eps);
  a[t] = acc * inv * w.rnorm[t];
  __syncthreads();
  float s = w.fc1_b[t];
  for (int i = 0; i < RH; i++) s += a[i] * w.fc1_t[i * RH + t];
  b[t] = gelu(s);
  __syncthreads();
  s = w.fc2_b[t];
  for (int i = 0; i < RH; i++) s += b[i] * w.fc2_t[i * RH + t];
  a[t] = gelu(s);  // every thread has read a[] above (barrier before b's use)
  __syncthreads();
  if (t <= NE) {
    float z = 0.f;
    for (int i = 0; i < RH; i++) z += a[i] * w.out_t[i * (NE + 1) + t];
    lg[t] = z;
  }
  __syncthreads();
  if (t == 0) {
    float mx = lg[0];
    for (int i = 1; i <= NE; i++) mx = fmaxf(mx, lg[i]);
    float sum = 0.f;
    for (int i = 0; i <= NE; i++) sum += expf(lg[i] - mx);
    int best = 0;
    float bv = -INFINITY;
    for (int i = 0; i <= NE; i++) {
      const float p = expf(lg[i] - mx) / sum + w.rbias[i];
      if (p > bv) bv = p, best = i;
    }
    expert[r] = best == NE ? -1 : best;
    prob[r] = best == NE ? 0.f : expf(lg[best] - mx) / sum;
  }
}

// U[r] = Ue[expert r][r] (zero for the skip expert): the rows of each expert's GLU output that belong to it
__global__ void select_kernel(const half* Ue, const int* expert, half* U) {
  const int r = blockIdx.x, e = expert[r];
  uint4* d = reinterpret_cast<uint4*>(U + static_cast<size_t>(r) * FFZ);
  const uint4* s = reinterpret_cast<const uint4*>(Ue + (static_cast<size_t>(e < 0 ? 0 : e) * MAXM + r) * FFZ);
  for (int c = threadIdx.x; c < FFZ / 8; c += T) d[c] = e < 0 ? make_uint4(0, 0, 0, 0) : s[c];
}

// h = (y + hb) * hs + (h + rb) * rs with y = prob * Ce[expert r][r] (0 for the skip expert)
__global__ void moe_residual_kernel(float* h, const float* Ce, const int* expert, const float* prob, const float* rs4) {
  const int r = blockIdx.x, e = expert[r];
  const float p = prob[r];
  for (int c = threadIdx.x; c < ZD; c += T) {
    const size_t i = static_cast<size_t>(r) * ZD + c;
    const float y = e < 0 ? 0.f : p * Ce[(static_cast<size_t>(e) * MAXM + r) * ZD + c];
    h[i] = (y + rs4[c]) * rs4[ZD + c] + (h[i] + rs4[2 * ZD + c]) * rs4[3 * ZD + c];
  }
}

__global__ void commit_kernel(float* state, const float* xq, int src0, int src1) {
  const int l = blockIdx.x;
  float* s = state + static_cast<size_t>(l) * 2 * QKV;
  const float* x = xq + static_cast<size_t>(l) * MAXM * QKV;
  auto get = [&](int src, int c) { return src >= 0 ? x[static_cast<size_t>(src) * QKV + c] : s[(src == -1 ? QKV : 0) + c]; };
  for (int c = threadIdx.x; c < QKV; c += T) {
    const float a = get(src0, c), b = get(src1, c);
    s[c] = a, s[QKV + c] = b;
  }
}

__global__ void __launch_bounds__(1024) argmax_kernel(const float* logits, int V, int* out) {
  __shared__ unsigned long long red[32];
  const int r = blockIdx.x;
  const float* z = logits + static_cast<size_t>(r) * V;
  unsigned long long best = 0;
  for (int v = threadIdx.x; v < V; v += 1024) {
    const unsigned long long k = max_key(z[v], v);
    best = k > best ? k : best;
  }
  best = warp_max_u64(best);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x < 32) {
    best = warp_max_u64(red[threadIdx.x]);
    if (threadIdx.x == 0) out[r] = static_cast<int>(0xffffffffu - static_cast<uint32_t>(best));
  }
}

__global__ void __launch_bounds__(T) draft_kernel(const float* base, int V, const half* w1, const half* w2, int prev_tok,
                                                  unsigned long long* keys, int step) {
  __shared__ float p[RH];
  __shared__ unsigned long long red[T / 32];
  const int prev = step == 0 ? prev_tok : static_cast<int>(0xffffffffu - static_cast<uint32_t>(keys[step - 1]));
  p[threadIdx.x] = __half2float(w1[static_cast<size_t>(prev) * RH + threadIdx.x]);
  __syncthreads();
  const int v = blockIdx.x * T + threadIdx.x;
  unsigned long long k = 0;
  if (v < V) {
    float z = base[v];
    for (int i = 0; i < RH; i++) z += p[i] * __half2float(w2[static_cast<size_t>(i) * V + v]);
    k = max_key(z, v);
  }
  k = warp_max_u64(k);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = k;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < T / 32; i++) k = red[i] > k ? red[i] : k;
    k = red[0] > k ? red[0] : k;
    atomicMax(keys + step, k);
  }
}

}  // namespace

void embed_rows(const RowMeta* m, int M, const int8_t* Eq, const float* Es, const float* bias, const float* scale, float* h,
                cudaStream_t st) {
  embed_kernel<<<M, T, 0, st>>>(m, Eq, Es, bias, scale, h);
  CK(cudaGetLastError());
}
void rmsnorm_rows(const float* h, const int* map, int M, const float* w, float eps, half* out, cudaStream_t st) {
  rmsnorm_kernel<<<M, T, 0, st>>>(h, map, w, eps, out);
  CK(cudaGetLastError());
}
void cca(const float* C, const float* state, const RowMeta* m, int M, const LayerW& w, float theta, half* Q, half* Kc, half* Vc,
         int cap, float* xq, cudaStream_t st) {
  cca_kernel<<<M, T, 0, st>>>(C, state, m, w, theta, Q, Kc, Vc, cap, xq);
  CK(cudaGetLastError());
}
void attention_zaya(const half* Q, const half* Kc, const half* Vc, int cap, const RowMeta* m, int M, half* O, cudaStream_t st) {
  attn_kernel<<<dim3(M, NQ), 128, 0, st>>>(Q, Kc, Vc, cap, m, O);
  CK(cudaGetLastError());
}
void residual_scale(float* h, const float* y, const float* rs4, int M, cudaStream_t st) {
  residual_kernel<<<M, T, 0, st>>>(h, y, rs4);
  CK(cudaGetLastError());
}
void router(const half* x, int M, const LayerW& w, bool eda, float* rs, int* expert, float* prob, float eps, cudaStream_t st) {
  router_kernel<<<M, RH, 0, st>>>(x, w, eda, rs, expert, prob, eps);
  CK(cudaGetLastError());
}
void select_rows(const half* Ue, const int* expert, int M, half* U, cudaStream_t st) {
  select_kernel<<<M, T, 0, st>>>(Ue, expert, U);
  CK(cudaGetLastError());
}
void moe_residual(float* h, const float* Ce, const int* expert, const float* prob, const float* rs4, int M, cudaStream_t st) {
  moe_residual_kernel<<<M, T, 0, st>>>(h, Ce, expert, prob, rs4);
  CK(cudaGetLastError());
}
void commit_state(float* state, const float* xq, int L, int src0, int src1, cudaStream_t st) {
  commit_kernel<<<L, T, 0, st>>>(state, xq, src0, src1);
  CK(cudaGetLastError());
}
void argmax_rows(const float* logits, int V, int M, int* out, cudaStream_t st) {
  argmax_kernel<<<M, 1024, 0, st>>>(logits, V, out);
  CK(cudaGetLastError());
}
void draft_step(const float* base, int V, const half* w1, const half* w2, int prev_tok, unsigned long long* keys, int step,
                cudaStream_t st) {
  draft_kernel<<<(V + T - 1) / T, T, 0, st>>>(base, V, w1, w2, prev_tok, keys, step);
  CK(cudaGetLastError());
}

}  // namespace zaya
