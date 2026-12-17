#include "flung_ops.h"

#include <map>
#include <tuple>

namespace flung {

int tune_splits(const std::string& kind, const QLinear& w, cudaStream_t st, const std::function<void(float*, int)>& launch) {
  using Key = std::tuple<std::string, int, int, int, bool>;
  static std::map<Key, int> best;
  const Key key{kind, w.N, w.K, w.bits, w.acc16};
  if (auto it = best.find(key); it != best.end()) return it->second;
  constexpr int CANDIDATES[] = {1, 2, 3, 4, 5, 6, 8}, REPS = 20;
  float* tmp = nullptr;  // own scratch: sizing the shared output for the largest candidate would waste VRAM
  CK(cudaMalloc(&tmp, sizeof(float) * 8 * BLK * w.N));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  int pick = 1;
  float pick_ms = 1e30f;
  for (int s : CANDIDATES) {
    launch(tmp, s);  // warm-up
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < REPS; i++) launch(tmp, s);
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    if (ms < pick_ms) pick_ms = ms, pick = s;
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  CK(cudaFree(tmp));
  fprintf(stderr, "autotune: %s N=%d K=%d bits=%d -> splits %d (%.3f ms)\n", kind.c_str(), w.N, w.K, w.bits, pick,
          pick_ms / REPS);
  return best[key] = pick;
}

}  // namespace flung
