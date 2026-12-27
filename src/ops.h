#pragma once
#include "common.h"

// attn.cu
// Ka, Va: the current block's K and V [NH][128][64] fp16 (KV_INT4 only; the other modes read them from the cache)
void attention(const half* Q, const void* Kc, const void* Vc, const half* Ka, const half* Va, half* O, int cap, int kv_mode,
               const FwdParams* p, cudaStream_t st);
void kv4_commit(const half* Ka, const half* Va, void* Kc, void* Vc, int cap, const FwdParams* p, cudaStream_t st);
// ops.cu
void set_fwd_params(FwdParams* dst, int n, int past, int pos0, const half* mod, cudaStream_t st);
void ln_mod(const float* h, half* out, const FwdParams* p, int layer, int which, cudaStream_t st);
void ln_mod_quant(const float* h, int8_t* a, float* sa, int* ag, const FwdParams* p, int layer, int which, cudaStream_t st);
void final_ln(const float* h, half* out, cudaStream_t st);
void residual(float* h, const float* C, int splits, const FwdParams* p, int layer, int which, const float* bias,
              float2* stats, cudaStream_t st);  // stats: LN statistics of the new h, or nullptr
void swiglu(const float* C, int splits, half* u, cudaStream_t st);
void swiglu_quant(const float* C, int splits, int8_t* a, float* sa, int* ag, cudaStream_t st);
void qkv_post(const float* C, int splits, const QkvOut& o, cudaStream_t st);
void clean_embed(const int* ids, const Embed& E, half* xin, const FwdParams* p, cudaStream_t st);
// sampler.cu
void noise(float* z, unsigned long long seed, unsigned draw, cudaStream_t st);
void backtrack(float* x, const float* z, const float* hint, half* xin, float a, float sd, int n, cudaStream_t st);
void arrival(float* x, const float* x0, const float* z, float tn, cudaStream_t st);
void chunk_max(const float* logits, const float* bias, int V, unsigned long long* ckey, cudaStream_t st);  // as head_a8
// ckey: chunk max keys of these logits (head_a8 or chunk_max)
void clean_estimate(const float* logits, const float* bias, int V, float temperature, float top_p, int* argmax,
                    int* kidx, float* kw, int* kcnt, int cap, const Embed& E, float* x0, const unsigned long long* ckey,
                    cudaStream_t st);
