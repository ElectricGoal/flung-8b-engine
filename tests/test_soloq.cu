// Checks the SoloQ kernels (src/gemm_soloq.cu) against the reference of tests/make_soloq_case.py: test_soloq case.bin. Prints the relative
// error of the output and the time per call.
#include <cmath>
#include <functional>
#include <vector>
#include "../src/common.h"
#include "../src/mma.cuh"

int main(int argc, char** argv) {
  FILE* f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
  int hd[8];
  if (!f || fread(hd, 4, 8, f) != 8) return 2;
  enum { RES, HEAD, GLU, QKV };
  const int mode = hd[0], n = hd[1], k = hd[2], pos0 = hd[4], valid = hd[5];
  const size_t wbytes = static_cast<size_t>(n) * k * hd[7] / 8;
  bool ok = true;
  auto device = [](size_t bytes, const void* from) {
    void* d;
    CK(cudaMalloc(&d, bytes));
    if (from) CK(cudaMemcpy(d, from, bytes, cudaMemcpyHostToDevice));
    else CK(cudaMemset(d, 0, bytes));
    return d;
  };
  auto load = [&](size_t bytes) {
    std::vector<uint8_t> h(bytes);
    ok &= fread(h.data(), 1, bytes, f) == bytes;
    return device(bytes, h.data());
  };
  const half* x = mode == RES ? static_cast<half*>(load(256ull * k)) : nullptr;
  const float* h = static_cast<float*>(load(512ull * D));
  const half* mod = mode != HEAD ? static_cast<half*>(load(24ull * D)) : nullptr;
  QLinear L{n, k, hd[7]};
  L.soloq = true, L.stride = hd[3], L.abits = hd[6], L.sign = static_cast<float*>(load(4ull * k));
  for (L.hlog = 0; !(k >> L.hlog & 1);) L.hlog++;
  L.w = static_cast<uint8_t*>(load(wbytes)), L.sw = static_cast<float*>(load(4ull * n));
  if (mode >= GLU) L.off = static_cast<float*>(load(4ull * n));
  const float *bias = mode == HEAD ? static_cast<float*>(load(4ull * n)) : nullptr, *norm = mode == QKV ? static_cast<float*>(load(512)) : nullptr;
  const float2* rope = mode == QKV ? static_cast<float2*>(load(256 * 32 * 8)) : nullptr;
  std::vector<float> y(128ull * n / (mode == GLU ? 2 : 1));
  ok &= fread(y.data(), 4, y.size(), f) == y.size();
  if (!ok) return 3;

  const FwdParams hp{valid, 0, pos0, valid, mod};
  const FwdParams* p = static_cast<FwdParams*>(device(sizeof(hp), &hp));
  const OrbitScratch b{static_cast<uint32_t*>(device(128ull * k, nullptr)), static_cast<float2*>(device(128 * 8, nullptr))};
  const size_t bytes = 512ull * n, part = 256ull * D;  // part: fp16 q, k or v
  uint8_t* out = static_cast<uint8_t*>(device(bytes, nullptr));
  auto* keys = static_cast<unsigned long long*>(device(8ull * 128 * n / VCHUNK, nullptr));
  int kv_mode = KV_FP16;
  auto call = [&](const QLinear& W) {
    if (mode == RES) soloq_res(x, W, b, reinterpret_cast<float*>(out), p, 8, 0);
    if (mode == HEAD) soloq_head(h, W, b, bias, reinterpret_cast<float*>(out), keys, 0);
    if (mode == GLU) soloq_glu(h, p, 1, W, b, reinterpret_cast<half*>(out), 0);
    if (mode == QKV) soloq_qkv(h, 1, W, b, {norm, norm + HD, rope, reinterpret_cast<half*>(out), out + part, out + 2 * part, BLK, kv_mode, p}, 0);
  };
  std::vector<uint8_t> got(bytes);
  auto run = [&] {
    CK(cudaMemset(out, 0, bytes));
    if (mode == RES) CK(cudaMemcpy(out, h, 512ull * D, cudaMemcpyDeviceToDevice));
    call(L);
    CK(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost));
  };
  auto rel = [&](size_t from, size_t count, const std::function<double(size_t)>& at) {
    double err = 0, sum = 0;
    for (size_t i = 0; i < count; i++) err += std::pow(at(i) - y[from + i], 2), sum += std::pow(y[from + i], 2.);
    return std::sqrt(err / sum);
  };
  run();
  const half* g16 = reinterpret_cast<const half*>(got.data());
  const float* g32 = reinterpret_cast<const float*>(got.data());
  const double e = rel(0, y.size(), [&](size_t i) { return mode <= HEAD ? g32[i] : __half2float(g16[i]); });
  ok = e < 1e-3;
  if (mode == HEAD) {  // chunk keys: the largest logit + bias of each chunk and its column
    std::vector<unsigned long long> kg(128ull * n / VCHUNK);
    std::vector<float> bh(n);
    CK(cudaMemcpy(kg.data(), keys, kg.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bh.data(), bias, 4ull * n, cudaMemcpyDeviceToHost));
    for (int r = 0; r < 128; r++)
      for (int v = 0; v < n / VCHUNK; v++) {
        int best = v * VCHUNK;
        auto z = [&](int j) { return g32[static_cast<size_t>(r) * n + j] + bh[j]; };
        for (int j = best; j < (v + 1) * VCHUNK; j++) best = z(j) > z(best) ? j : best;
        ok &= 0xffffffffu - static_cast<uint32_t>(kg[static_cast<size_t>(r) * (n / VCHUNK) + v]) == static_cast<uint32_t>(best);
      }
  }
  double e8 = 0;
  if (mode == QKV) {  // the fp8 cache: e4m3 codes [56][128][64], then a row exponent each
    kv_mode = KV_FP8;
    run();
    e8 = rel(part / 2, part, [&](size_t i) {
      const uint8_t* q = got.data() + part + i / (part / 2) * part;
      i %= part / 2;
      const int ex = q[i] >> 3 & 15, m = q[i] & 7;
      const double v = std::ldexp(ex ? 1 + m / 8. : m / 8., (ex ? ex : 1) - 7 + static_cast<int8_t>(q[part / 2 + i / HD]));
      return q[i] & 128 ? -v : v;
    });
    ok &= e8 < 0.03;
  }

  // time it on copies of the weights that together exceed the L2, as in the engine
  std::vector<QLinear> ls(1 + (256 << 20) / wbytes, L);
  for (QLinear& l : ls) {
    void* d = device(wbytes, nullptr);
    CK(cudaMemcpy(d, l.w, wbytes, cudaMemcpyDeviceToDevice));
    l.w = static_cast<uint8_t*>(d);
  }
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  for (int i = 0; i < 1000; i++) {
    if (i == 800) CK(cudaEventRecord(e0));
    call(ls[i % ls.size()]);
  }
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  printf("%s soloq %s W%dA%d N=%d K=%d rel=%.2e fp8 KV %.2e  %.4f ms\n", ok ? "ok  " : "FAIL", (const char*[]){"res", "head", "glu", "qkv"}[mode], L.bits, L.abits, n, k, e, e8,
         ms / 200);
  return ok ? 0 : 1;
}
