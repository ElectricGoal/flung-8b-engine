// Checks gemm() against tests/make_gemm_case.py output: test_gemm case.bin [splits] [acc16] [a8]
// (a8 with an 8-bit case: head_a8, splits 1, plus its chunk max keys with a zero bias)
#include <algorithm>
#include <cmath>
#include <vector>
#include "../src/common.h"

int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb");
  int n, k, bits;
  if (!f || fread(&n, 4, 1, f) != 1 || fread(&k, 4, 1, f) != 1 || fread(&bits, 4, 1, f) != 1) return 2;
  const int splits = argc > 2 ? atoi(argv[2]) : 1;
  const bool acc16 = argc > 3 && atoi(argv[3]), a8 = argc > 4 && atoi(argv[4]);
  size_t na = 128ull * k * 2, nw = (size_t)n * k * bits / 8, ns = bits < 16 ? (size_t)k / 128 * n * 2 : 0;
  std::vector<uint8_t> a(na), w(nw), s(ns), m(ns);
  std::vector<float> c(128ull * n), got(128ull * n * splits);
  if (fread(a.data(), 1, na, f) != na || fread(w.data(), 1, nw, f) != nw || fread(s.data(), 1, ns, f) != ns ||
      fread(m.data(), 1, ns, f) != ns || fread(c.data(), 4, c.size(), f) != c.size()) return 3;
  void *da, *dw, *ds = nullptr, *dm = nullptr; float* dc;
  CK(cudaMalloc(&da, na)); CK(cudaMalloc(&dw, nw)); CK(cudaMalloc(&dc, got.size() * 4));
  if (ns) { CK(cudaMalloc(&ds, ns)); CK(cudaMalloc(&dm, ns)); CK(cudaMemcpy(ds, s.data(), ns, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dm, m.data(), ns, cudaMemcpyHostToDevice)); }
  CK(cudaMemcpy(da, a.data(), na, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, w.data(), nw, cudaMemcpyHostToDevice));
  QLinear L{n, k, bits, acc16, (const uint8_t*)dw, (const half*)ds, (const half*)dm};
  int8_t* qa; float* sa; int* ag;
  CK(cudaMalloc(&qa, 128ull * k)); CK(cudaMalloc(&sa, 128ull * k / 128 * 4)); CK(cudaMalloc(&ag, 128ull * k / 128 * 4));
  const bool head = a8 && bits == 8;
  const int nc = n / VCHUNK;
  unsigned long long* ck; float* bias;
  CK(cudaMalloc(&ck, 128ull * nc * 8)); CK(cudaMalloc(&bias, n * 4)); CK(cudaMemset(bias, 0, n * 4));
  auto run = [&] {
    if (!a8) return gemm((const half*)da, L, dc, splits, 0);
    quant_act((const half*)da, k, qa, sa, ag, 0);
    if (head) head_a8(qa, sa, ag, L, bias, dc, ck, 0);
    else gemm_a8(qa, sa, ag, L, dc, splits, 0);
  };
  for (int i = 0; i < 2000; i++) run();  // warm up until the GPU clock is at its load level
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0); for (int i = 0; i < 20; i++) run(); cudaEventRecord(e1);
  CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= 20;
  CK(cudaMemcpy(got.data(), dc, got.size() * 4, cudaMemcpyDeviceToHost));
  double err = 0, ref = 0, maxe = 0;
  for (size_t i = 0; i < c.size(); i++) {
    float v = 0; for (int sp = 0; sp < splits; sp++) v += got[sp * c.size() + i];
    err += (v - c[i]) * (v - c[i]); ref += c[i] * c[i]; maxe = fmax(maxe, fabs(v - c[i]));
  }
  double rel = sqrt(err / ref);
  if (head) {  // key = (ordered bits of the chunk max) << 32 | ~(its first index)
    std::vector<unsigned long long> key(128ull * nc);
    CK(cudaMemcpy(key.data(), ck, key.size() * 8, cudaMemcpyDeviceToHost));
    for (int r = 0; r < 128; r++)
      for (int c = 0; c < nc; c++) {
        const float* row = &got[(size_t)r * n + c * VCHUNK];
        const int i = int(std::max_element(row, row + VCHUNK) - row) + c * VCHUNK;
        if (0xffffffffu - uint32_t(key[(size_t)r * nc + c]) != uint32_t(i)) { printf("ckey mismatch row %d chunk %d\n", r, c); return 1; }
      }
  }
  printf("a8=%d acc16=%d N=%d K=%d bits=%d splits=%d rel=%.2e maxabs=%.2e  %.3f ms  %.1f TFLOPS\n", a8, acc16, n, k, bits, splits, rel, maxe, ms, 2.0 * 128 * n * k / ms / 1e9);
  return rel < (a8 ? 2e-2 : acc16 ? 3e-3 : 1e-3) ? 0 : 1;  // a8: per-group int8 A error
}
