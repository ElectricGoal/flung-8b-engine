// Checks kv4_commit() + attention(KV_INT4) (src/attn.cu) against tests/make_kv4_case.py OUT PAD BLOCKS N: test_kv4 case.bin
#include <cmath>
#include <vector>
#include "../src/common.h"
#include "../src/ops.h"

int main(int argc, char** argv) {
  FILE* f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
  int hd[3];
  if (!f || fread(hd, 4, 3, f) != 3) return 2;
  const int pad = hd[0], blocks = hd[1], n = hd[2], cap = (blocks + 1) * BLK;
  const size_t nb = static_cast<size_t>(BLK) * D;
  bool ok = true;
  std::vector<half> host(nb);
  auto dev = [](size_t bytes) { void* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemset(d, 0xff, bytes)); return d; };
  auto load = [&](half* d) { ok &= fread(host.data(), 2, nb, f) == nb; CK(cudaMemcpy(d, host.data(), nb * 2, cudaMemcpyHostToDevice)); };
  half *k = static_cast<half*>(dev(nb * 2)), *v = static_cast<half*>(dev(nb * 2)), *q = static_cast<half*>(dev(nb * 2)), *o = static_cast<half*>(dev(nb * 2));
  void *kc = dev(kv_layer_bytes(cap, KV_INT4)), *vc = dev(kv_layer_bytes(cap, KV_INT4));
  FwdParams* p = static_cast<FwdParams*>(dev(sizeof(FwdParams)));
  int past = 0;
  for (int b = 0; b <= blocks; b++) {
    const int m = b == blocks ? n : b ? BLK : BLK - pad;
    load(k), load(v);
    set_fwd_params(p, m, past, pad + past, nullptr, 0);
    if (b < blocks) kv4_commit(k, v, kc, vc, cap, p, 0), past += m;
    CK(cudaDeviceSynchronize());
  }
  load(q);
  std::vector<float> want(nb);
  if (!ok || fread(want.data(), 4, nb, f) != nb) return 3;
  attention(q, kc, vc, k, v, o, cap, KV_INT4, p, 0);
  CK(cudaMemcpy(host.data(), o, nb * 2, cudaMemcpyDeviceToHost));
  double err = 0, ref = 0;
  for (size_t i = 0; i < nb; i++) err += std::pow(__half2float(host[i]) - want[i], 2), ref += std::pow(want[i], 2);
  printf("kv4 pad=%d blocks=%d n=%d rel=%.2e\n", pad, blocks, n, std::sqrt(err / ref));
  return std::sqrt(err / ref) < 5e-3 ? 0 : 1;  // K codes on a tie may round either way: one of them is worth up to 3e-3 here
}
