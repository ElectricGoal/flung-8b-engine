// Checks orbit_linear() (OrbitQuant W4A4, src/gemm_orbit.cu) against tests/make_orbit_case.py OUT N K: test_orbit case.bin [splits],
// splits 0: the LN + SwiGLU path (K = 3584, identity LN statistics and modulation). Prints the time per call.
#include <cmath>
#include <vector>
#include "../src/common.h"

int main(int argc, char** argv) {
  FILE* f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
  int hd[4];
  float step;
  uint4 lut;
  int rounds;
  if (!f || fread(hd, 4, 4, f) != 4 || fread(&step, 4, 1, f) != 1 || fread(&lut, 16, 1, f) != 1 || fread(&rounds, 4, 1, f) != 1) return 2;
  const int n = hd[0], k = hd[1], sp = argc > 2 ? atoi(argv[2]) : 1, splits = sp ? sp : 1;
  const bool glu = !sp;
  bool ok = true;
  auto load = [&](size_t bytes) {
    std::vector<uint8_t> h(bytes);
    ok &= fread(h.data(), 1, bytes, f) == bytes;
    void* d;
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
    return d;
  };
  const half* x = static_cast<half*>(load(128ull * k * 2));
  QLinear L{n, k, 4, false};
  L.abits = hd[2], L.orbit = true, L.hlog = hd[3], L.step = step, L.lut = lut;
  L.perm = static_cast<int*>(load(4ull * k));
  L.sign = static_cast<float*>(load(4ull * k));
  if (rounds == 2) L.perm2 = static_cast<int*>(load(4ull * k)), L.sign2 = static_cast<float*>(load(4ull * k));
  L.w = static_cast<uint8_t*>(load(static_cast<size_t>(n) * k / 2));
  L.wc = static_cast<float2*>(load(8ull * n));
  const size_t nc = 128ull * n;
  std::vector<float> c(nc), got(nc * splits);
  if (!ok || fread(c.data(), 4, nc, f) != nc) return 3;
  OrbitScratch b;
  float* dc;
  CK(cudaMalloc(&b.a, 16ull * k * L.abits)); CK(cudaMalloc(&b.x, 128 * 8)); CK(cudaMalloc(&dc, got.size() * 4));
  float* h;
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
  }
  auto gemm = [&](const QLinear& W) {
    if (glu) orbit_linear_ln_glu(h, stats, p, 0, 0, W, b, reinterpret_cast<half*>(dc), 0);
    else orbit_linear(x, W, b, dc, splits, 0);
  };
  // time it on copies of the weights that together exceed the L2, as in the engine
  std::vector<QLinear> ls(1 + (256 << 20) / (static_cast<size_t>(n) * k / 2), L);
  for (QLinear& l : ls) {
    uint8_t* d;
    CK(cudaMalloc(&d, static_cast<size_t>(n) * k / 2));
    CK(cudaMemcpy(d, l.w, static_cast<size_t>(n) * k / 2, cudaMemcpyDeviceToDevice));
    l.w = d;
  }
  for (int i = 0; i < 2000; i++) gemm(ls[i % ls.size()]);
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < 200; i++) gemm(ls[i % ls.size()]);
  cudaEventRecord(e1);
  CK(cudaEventSynchronize(e1));
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  CK(cudaMemcpy(got.data(), dc, nc * splits * 4, cudaMemcpyDeviceToHost));
  float ms_prep = 0;  // the same call with N = 32 (one column block): about the cost of the rotation / quantization kernel alone
  if (!glu) {
    QLinear l32 = L;
    l32.N = 32;
    cudaEventRecord(e0);
    for (int i = 0; i < 200; i++) orbit_linear(x, l32, b, dc, 1, 0);
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms_prep, e0, e1);
  }
  double err = 0, ref = 0;
  if (glu) {  // columns paired per 32 as the converter does: block j = gate 16 j.. | up 16 j..; c is in that order too
    const half* u = reinterpret_cast<const half*>(got.data());
    for (size_t i = 0; i < nc / 2; i++) {
      const size_t r = i / (n / 2), j = i % (n / 2), at = r * n + (j / 16) * 32 + j % 16;
      const double want = c[at] / (1. + std::exp(-c[at])) * c[at + 16], e = __half2float(u[i]) - want;
      err += e * e, ref += want * want;
    }
  }
  for (size_t i = 0; i < nc && !glu; i++) {
    float v = 0;
    for (int s = 0; s < splits; s++) v += got[s * nc + i];
    err += (v - c[i]) * static_cast<double>(v - c[i]), ref += c[i] * static_cast<double>(c[i]);
  }
  const double rel = std::sqrt(err / ref);
  printf("orbit a%d N=%d K=%d rounds=%d splits=%d rel=%.2e  %.3f ms (N=32: %.3f ms)\n", L.abits, n, k, rounds, sp, rel, ms / 200, ms_prep / 200);
  return rel < 2e-3 ? 0 : 1;
}
