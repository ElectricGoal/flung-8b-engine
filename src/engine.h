#pragma once
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "rt/runtime.h"
#include "weights.h"

struct GenConfig {
  int steps = 64, stable_stop = 4, max_new_tokens = 2048;
  float temperature = 0.3f, top_p = 0.9f;
  unsigned long long seed = 1973;
  int end_id = 151645;              // <|im_end|>
  std::string noise_file;           // replay: raw fp32 draws in RNG order, each [n, 3584]
  std::string force_file;           // parity: teacher forcing (tools/golden_to_raw.py force.raw)
  std::string step_dump;            // parity: per step [block, step, n], x_in, argmax, x0
};

struct GenResult {
  std::vector<int> ids, reply;
  int blocks = 0, forwards = 0, nucleus_overflow = 0;
  double prefill_ms = 0, decode_ms = 0;
  int max_nucleus = 0;
};

class Engine {
 public:
  Engine(const std::string& path, int ctx, int steps, bool acc16 = false, bool kv_fp8 = false,
         bool a8 = false);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  GenResult generate(const std::vector<int>& prompt, const GenConfig& cfg);
  double vram_used_mb() const;
  double weights_mb() const { return w_.bytes() / 1e6; }
  int vocab() const { return V_; }

 private:
  struct Io {
    FILE *noise = nullptr, *force = nullptr, *steps = nullptr;
  };
  void init_forward();
  void trunk(bool head, bool eager);
  rt::Tensor& lin(const std::string& id, const QLinear& W, int splits, int op, rt::Tensor& x);
  void set_params(int n, int past, int pos0, const half* mod);
  void clean_pass(const int* ids_host, int n, int past, int pos0, const char* tag);
  void run_forward(bool head, const char* tag);
  std::vector<int> sample_block(int n, int past, int pos0, const GenConfig& cfg, unsigned& draw, int& nfe,
                                GenResult& res, Io& io);
  void draw_noise(rt::Tensor& dst, int n, const GenConfig& cfg, unsigned& draw, FILE* noise_f);
  void estimate(const GenConfig& cfg);

  int steps_ = 0;
  Weights w_;
  rt::Runtime rt_;
  int L_ = 0, V_ = 0, cap_ = 0;
  QLinear scp_, head_;
  std::vector<QLinear> qkv_, proj_, mlp0_, mlp2_;
  std::vector<const float*> qn_, kn_;
  const float *scp_bias_ = nullptr, *head_bias_ = nullptr;
  const half *embed_ = nullptr, *mod_ = nullptr, *mod_clean_ = nullptr;
  std::vector<double> sched_;  // [steps][t, s, t_next, a, std]
  bool kv_fp8_ = false, a8_ = false, kv_unscaled_ = false, autotune_ = false;
  // bit per trunk op (qkv 1, proj 2, mlp0 4, mlp2 8) that runs W4A8; env FLUNG_A8_MASK. mlp2 off by default: its
  // SwiGLU input has outlier channels that per-token int8 crushes (prefill layer-5 cos 0.985 -> 0.9997).
  int a8_mask_ = 7;
  int kcap_ = 0;
  FwdParams* params_host_ = nullptr;
};
