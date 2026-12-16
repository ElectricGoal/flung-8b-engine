#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

constexpr int D = 3584;       // d_model
constexpr int NH = 56;        // heads
constexpr int HD = 64;        // head dim
constexpr int FF = 9600;      // swiglu hidden
constexpr int BLK = 128;      // tokens per block (= GEMM M)
constexpr int GROUP = 128;    // quant group along K
constexpr int VCHUNK = 128;   // vocab chunk of the per-row max keys the head writes for the sampler
constexpr int LR_SPLITS = 15;  // K splits of the low-rank down GEMM (one N block wide, so this is its only parallelism)
constexpr float LN_EPS = 1e-6f;

// Packed linear (layout: see PLAN.md "Engine weight format").
struct QLinear {
  int N = 0, K = 0, bits = 0;
  bool acc16 = false;          // fp16 accumulation within each 64-k tile
  const uint8_t* w = nullptr;  // fragment-packed codes / fp16
  const half* s = nullptr;     // [K/128, N]
  const half* m = nullptr;     // [K/128, N]
  // linears of ref/svdq.py (gemm_a4.cu). abits 4: s and m are [K/64, N]; abits 8: the W4A8 format above
  int abits = 0, rank = 0;            // rank: multiple of 64, 0 = no low-rank branch
  const float* inv_smooth = nullptr;  // [K], abits 4 only
  const uint8_t *down = nullptr, *up = nullptr;  // fp16 fragments, [rank padded to 128, K] and [N, rank]
};

struct A4Scratch {
  uint8_t* a;  // [128, K/2] int4 activations
  float *sa, *sm;  // [K/64, 128] scales, scale * code sum
  float* t;    // [LR_SPLITS, 128, rank padded to 128]
  half* th;    // [128, rank]
};

// Per-forward parameters read by kernels from device memory, so one captured graph serves every step.
struct FwdParams {
  int n;            // valid tokens in this block (<= 128); rows >= n are padding
  int past;         // KV entries already cached (cache index of row 0)
  int pos0;         // RoPE position of row 0
  int kv_len;       // past + n
  const half* mod;  // [L, 6, D] modulation rows for this step
};

// KV cache per layer: [NH][cap][64] fp16, or e4m3 followed by int8 exponents [NH][cap]: one power-of-two scale per
// (head, token) row of K and of V, chosen so the row's absmax lands in (224, 448].
inline size_t kv_layer_bytes(int cap, bool fp8) {
  return static_cast<size_t>(NH) * cap * (fp8 ? HD + 1 : 2 * HD);
}

// gemm.cu: C[split][128][N] (fp32) = A[128][K] (fp16) * W^T, K range split in `splits` parts.
void gemm(const half* A, const QLinear& W, float* C, int splits, cudaStream_t st);
// gemm_a8.cu (W4A8): quant_act makes per-group (128) int8 A (s8-fragment k order), group scales sa and group sums ag
// laid out [K/128][128]; gemm_a8 then computes the same C as gemm() for 4-bit W on int8 tensor cores.
void quant_act(const half* x, int K, int8_t* a, float* sa, int* ag, cudaStream_t st);
void gemm_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, float* C, int splits, cudaStream_t st);
// head.cu: W8A8 output head on quant_act output; also writes ckey[128][N/VCHUNK], each row's max key (max_key in
// mma.cuh) of logits + bias per vocab chunk.
void head_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, const float* bias, float* C,
             unsigned long long* ckey, cudaStream_t st);
// gemm_a4.cu: low_rank adds U (V x) as one more split of C; gemm_a4 is W4A4 (quantizes x itself) plus low_rank.
// Both return the number of splits now in C.
int low_rank(const half* x, const QLinear& W, const A4Scratch& b, float* C, int splits, cudaStream_t st);
int gemm_a4(const half* x, const QLinear& W, const A4Scratch& b, float* C, int splits, cudaStream_t st);
