#include "flung_ops.h"

#include <map>
#include <tuple>

namespace flung {

void Linear::launch(const Tensor& x, float* y, int splits) {
  if (!a8_) return gemm(x.as<const half>(), w_, y, splits, stream());
  Tensor& qa = rt_.buf("a8.act", static_cast<size_t>(BLK) * w_.K);
  Tensor& sa = rt_.buf("a8.scale", sizeof(float) * BLK);
  Tensor& ag = rt_.buf("a8.gsum", sizeof(int) * BLK * (w_.K / GROUP));
  quant_act(x.as<const half>(), w_.K, qa.as<int8_t>(), sa.as<float>(), ag.as<int>(), stream());
  gemm_a8(qa.as<const int8_t>(), sa.as<const float>(), ag.as<const int>(), w_, y, splits, stream());
}

// Init-time autotune (WeaveLayer 3.4): time each split-K count once per weight shape, keep the fastest.
int Linear::tune(const Tensor& x) {
  using Key = std::tuple<int, int, int, bool, bool>;
  static std::map<Key, int> best;
  const Key key{w_.N, w_.K, w_.bits, w_.acc16, a8_};
  if (auto it = best.find(key); it != best.end()) return it->second;
  constexpr int CANDIDATES[] = {1, 2, 3, 4, 5, 6, 8}, REPS = 20;
  float* tmp = nullptr;  // own scratch: sizing the shared output for the largest candidate would waste VRAM
  CK(cudaMalloc(&tmp, sizeof(float) * 8 * BLK * w_.N));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  int pick = 1;
  float pick_ms = 1e30f;
  for (int s : CANDIDATES) {
    launch(x, tmp, s);  // warm-up
    CK(cudaEventRecord(e0, stream()));
    for (int i = 0; i < REPS; i++) launch(x, tmp, s);
    CK(cudaEventRecord(e1, stream()));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    if (ms < pick_ms) pick_ms = ms, pick = s;
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  CK(cudaFree(tmp));
  fprintf(stderr, "autotune: N=%d K=%d bits=%d a8=%d -> splits %d (%.3f ms)\n", w_.N, w_.K, w_.bits, a8_, pick,
          pick_ms / REPS);
  return best[key] = pick;
}

}  // namespace flung
