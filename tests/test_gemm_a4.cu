// Checks gemm_a4() (W4A4 + low rank) against tests/make_gemm_case.py OUT N K 4 RANK: test_gemm_a4 case.bin [splits], splits 0: the SwiGLU path (K = 3584)
// The expected output uses the same 4-bit activations, so this is the kernel's own error, not the quantization error.
#include <cmath>
#include <type_traits>
#include <vector>
#include "../src/common.h"

int main(int argc, char** argv) {
  FILE* f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
  int hd[4];
  if (!f || fread(hd, 4, 4, f) != 4 || hd[2] != 44) return 2;
  const int n = hd[0], k = hd[1], rank = hd[3], sp = argc > 2 ? atoi(argv[2]) : 1, splits = sp ? sp : 1;
  const bool glu = !sp;
  bool ok = true;
  auto load = [&](size_t bytes) {  // next tensor of the file, on the device
    std::vector<uint8_t> h(bytes);
    ok &= fread(h.data(), 1, bytes, f) == bytes;
    void* d;
    CK(cudaMalloc(&d, bytes ? bytes : 1));
    CK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    return d;
  };
  const half* x = static_cast<half*>(load(128ull * k * 2));
  QLinear L{n, k, 4, false};
  L.abits = 4, L.rank = rank;
  L.w = static_cast<uint8_t*>(load(static_cast<size_t>(n) * k / 2));
  const half* s = static_cast<half*>(load(static_cast<size_t>(k) / 64 * n * 2));
  const half* m = static_cast<half*>(load(static_cast<size_t>(k) / 64 * n * 2));
  L.inv_smooth = static_cast<float*>(load(k * 4ull));
  if (rank) L.down = static_cast<uint8_t*>(load(128ull * k * 2)), L.up = static_cast<uint8_t*>(load(static_cast<size_t>(n) * rank * 2));
  const size_t nc = 128ull * n;
  std::vector<float> c(nc), got(nc * splits);
  if (!ok || fread(c.data(), 4, nc, f) != nc) return 3;
  A4Scratch b;
  float* dc;
  void* S;
  uint32_t* Z;
  CK(cudaMalloc(&b.a, 64ull * k)); CK(cudaMalloc(&b.sa, 4ull * k * 4)); CK(cudaMalloc(&b.sm, 128ull * (k / 64 + 15) * 2)); CK(cudaMalloc(&b.t, 128ull * 128 * 4)); CK(cudaMemset(b.t, 0, 128ull * 128 * 4)); CK(cudaMalloc(&b.vx, 128ull * 128 * 2)); CK(cudaMalloc(&dc, got.size() * 4));
  CK(cudaMalloc(&S, static_cast<size_t>(k) / 64 * n * 2)); CK(cudaMalloc(&Z, static_cast<size_t>(k) / 64 * n / 2));
  pack_scales_a4(s, m, S, Z, n, k, 0);
  L.S = S, L.Z = Z;
  float* h;       // x as fp32 with identity LN statistics and modulation, for the SwiGLU path
  float2* stats;
  half* mod;
  FwdParams* p;
  CK(cudaMalloc(&h, 128ull * k * 4)); CK(cudaMalloc(&stats, 128 * 8)); CK(cudaMalloc(&mod, 6ull * k * 2)); CK(cudaMalloc(&p, sizeof(FwdParams)));
  if (glu) {
    if (k != D) return 2;
    std::vector<half> xh(128ull * k);
    std::vector<float> hh(xh.size());
    CK(cudaMemcpy(xh.data(), x, xh.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < xh.size(); i++) hh[i] = __half2float(xh[i]);
    CK(cudaMemcpy(h, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice));
    const std::vector<float2> st(128, make_float2(0.f, 1.f));
    CK(cudaMemcpy(stats, st.data(), 128 * 8, cudaMemcpyHostToDevice));
    CK(cudaMemset(mod, 0, 6ull * k * 2));
    const FwdParams hp{128, 0, 0, 128, mod};
    CK(cudaMemcpy(p, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    pair_glu(L);
  }
  auto gemm = [&](const QLinear& W) {
    if (glu) gemm_a4_ln_glu(h, stats, p, 0, 0, W, b, reinterpret_cast<half*>(dc), 0);
    else gemm_a4(x, W, b, dc, splits, 0);
  };
  // time it on copies of the weights that together exceed the L2, as in the engine, where every layer has its own
  auto dup = [&](auto&& p, size_t bytes) {
    void* d;
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemcpy(d, p, bytes, cudaMemcpyDeviceToDevice));
    p = static_cast<std::remove_reference_t<decltype(p)>>(d);
  };
  std::vector<QLinear> ls(1 + (256 << 20) / (static_cast<size_t>(n) * k / 2), L);
  for (QLinear& l : ls) {
    dup(l.w, static_cast<size_t>(n) * k / 2), dup(l.S, static_cast<size_t>(k) / 64 * n * 2), dup(l.Z, static_cast<size_t>(k) / 64 * n / 2);
    if (rank) dup(l.down, 128ull * k * 2), dup(l.up, static_cast<size_t>(n) * rank * 2);
  }
  auto run = [&](int reps) {
    for (int i = 0; i < reps; i++) gemm(ls[i % ls.size()]);
  };
  run(2000);  // warm up until the GPU clock is at its load level
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  cudaEventRecord(e0);
  run(200);
  cudaEventRecord(e1);
  CK(cudaEventSynchronize(e1));
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  CK(cudaMemcpy(got.data(), dc, nc * splits * 4, cudaMemcpyDeviceToHost));
  double err = 0, ref = 0;
  if (glu) {
    const half* u = reinterpret_cast<const half*>(got.data());
    for (size_t i = 0; i < nc / 2; i++) {
      const size_t at = i / (n / 2) * n + i % (n / 2);
      const double want = c[at] / (1. + std::exp(-c[at])) * c[at + n / 2], e = __half2float(u[i]) - want;
      err += e * e, ref += want * want;
    }
  }
  for (size_t i = 0; i < nc && !glu; i++) {
    float v = 0;
    for (int s = 0; s < splits; s++) v += got[s * nc + i];
    err += (v - c[i]) * static_cast<double>(v - c[i]), ref += c[i] * static_cast<double>(c[i]);
  }
  const double rel = std::sqrt(err / ref);
  printf("w4a4 N=%d K=%d rank=%d splits=%d rel=%.2e  %.3f ms\n", n, k, rank, sp, rel, ms / 200);
  return rel < 2e-3 ? 0 : 1;
}
