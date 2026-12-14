// FLUNG Ops: one self-contained Op per kernel (src/*.cu). Params go to the constructor (once, on the init forward),
// tensors to operator(). An Op allocates its own output by the name it is given; the model owns persistent state.
#pragma once
#include <string>
#include <utility>

#include "common.h"
#include "ops.h"
#include "rt/runtime.h"

namespace flung {

using rt::Runtime;
using rt::Tensor;

class FlungOp : public rt::Op {
 protected:
  using rt::Op::Op;
  const FwdParams* params() const { return rt_.get("params").as<const FwdParams>(); }
};

// y[parts][128][N] fp32 = x W^T: fp16-dequant GEMM, or W4A8 (per-token int8 activations) for 4-bit W when a8.
// splits = 0: autotune split-K on the first call. That reorders the fp32 sums, so it is opt-in (FLUNG_AUTOTUNE).
class Linear : public FlungOp {
 public:
  Linear(Runtime& r, const QLinear& w, int splits, std::string out, bool a8)
      : FlungOp(r, a8 && w.bits == 4 ? "LinearW4A8" : "Linear"), w_(w), a8_(a8 && w.bits == 4), splits_(splits),
        out_(std::move(out)) {}
  Tensor& operator()(Tensor& x) {
    if (splits_ == 0) splits_ = tune(x);
    Tensor& y = rt_.buf(out_, sizeof(float) * splits_ * BLK * w_.N);
    y.parts = splits_;
    launch(x, y.as<float>(), splits_);
    done({&x}, {&y});
    return y;
  }

 private:
  void launch(const Tensor& x, float* y, int splits);
  int tune(const Tensor& x);
  QLinear w_;
  bool a8_;
  int splits_;
  std::string out_;
};

// h += modulation gate * sum of c's split parts (+ bias)
class Residual : public FlungOp {
 public:
  Residual(Runtime& r, int layer, int which, const float* bias)
      : FlungOp(r, "Residual"), layer_(layer), which_(which), bias_(bias) {}
  void operator()(Tensor& h, const Tensor& c) {
    residual(h.as<float>(), c.as<const float>(), c.parts, params(), layer_, which_, bias_, stream());
    done({&h, &c}, {&h});
  }

 private:
  int layer_, which_;
  const float* bias_;
};

// LayerNorm + per-step modulation (shift, scale) of block `layer`, `which` = 0 attention / 1 MLP
class LnMod : public FlungOp {
 public:
  LnMod(Runtime& r, std::string out, int layer, int which)
      : FlungOp(r, "LnMod"), out_(std::move(out)), layer_(layer), which_(which) {}
  Tensor& operator()(const Tensor& h) {
    Tensor& y = rt_.buf(out_, sizeof(half) * BLK * D);
    ln_mod(h.as<const float>(), y.as<half>(), params(), layer_, which_, stream());
    done({&h}, {&y});
    return y;
  }

 private:
  std::string out_;
  int layer_, which_;
};

class FinalLn : public FlungOp {
 public:
  FinalLn(Runtime& r, std::string out) : FlungOp(r, "FinalLn"), out_(std::move(out)) {}
  Tensor& operator()(const Tensor& h) {
    Tensor& y = rt_.buf(out_, sizeof(half) * BLK * D);
    final_ln(h.as<const float>(), y.as<half>(), stream());
    done({&h}, {&y});
    return y;
  }

 private:
  std::string out_;
};

// QK-norm + RoPE; writes this block's K/V rows into layer `layer` of the cache, returns Q.
class QkvPost : public FlungOp {
 public:
  QkvPost(Runtime& r, std::string out, int layer, int cap, const float* qn, const float* kn, int fp8)
      : FlungOp(r, "QkvPost"), out_(std::move(out)), layer_(layer), cap_(cap), qn_(qn), kn_(kn), fp8_(fp8) {}
  Tensor& operator()(const Tensor& c, const Tensor& rope, Tensor& kc, Tensor& vc) {
    Tensor& q = rt_.buf(out_, sizeof(half) * BLK * D);
    const size_t off = layer_ * kv_layer_bytes(cap_, fp8_ != 0);
    qkv_post(c.as<const float>(), c.parts, qn_, kn_, rope.as<const float2>(), q.as<half>(), kc.as<uint8_t>() + off,
             vc.as<uint8_t>() + off, cap_, fp8_, params(), stream());
    done({&c, &rope}, {&q, &kc, &vc});
    return q;
  }

 private:
  std::string out_;
  int layer_, cap_;
  const float *qn_, *kn_;
  int fp8_;  // 0 fp16 KV, 1 e4m3 with per-row scales, 2 e4m3 unscaled
};

class Attention : public FlungOp {
 public:
  Attention(Runtime& r, std::string out, int layer, int cap, bool fp8)
      : FlungOp(r, "Attention"), out_(std::move(out)), layer_(layer), cap_(cap), fp8_(fp8) {}
  Tensor& operator()(const Tensor& q, const Tensor& kc, const Tensor& vc) {
    Tensor& o = rt_.buf(out_, sizeof(half) * BLK * D);
    const size_t off = layer_ * kv_layer_bytes(cap_, fp8_);
    attention(q.as<const half>(), kc.as<const uint8_t>() + off, vc.as<const uint8_t>() + off, o.as<half>(), cap_,
              fp8_, params(), stream());
    done({&q, &kc, &vc}, {&o});
    return o;
  }

 private:
  std::string out_;
  int layer_, cap_;
  bool fp8_;
};

class Swiglu : public FlungOp {
 public:
  Swiglu(Runtime& r, std::string out) : FlungOp(r, "Swiglu"), out_(std::move(out)) {}
  Tensor& operator()(const Tensor& c) {
    Tensor& u = rt_.buf(out_, sizeof(half) * BLK * FF);
    swiglu(c.as<const float>(), c.parts, u.as<half>(), stream());
    done({&c}, {&u});
    return u;
  }

 private:
  std::string out_;
};

// xin = [embed(ids) | 0] for a clean (prefill / commit) pass
class CleanEmbed : public FlungOp {
 public:
  CleanEmbed(Runtime& r, const half* embed) : FlungOp(r, "CleanEmbed"), embed_(embed) {}
  void operator()(const Tensor& ids, Tensor& xin) {
    clean_embed(ids.as<const int>(), embed_, xin.as<half>(), params(), stream());
    done({&ids}, {&xin});
  }

 private:
  const half* embed_;
};

// z [128, D] fp32 ~ N(0, 1), counter-based on (seed, draw)
class Noise : public FlungOp {
 public:
  explicit Noise(Runtime& r) : FlungOp(r, "Noise") {}
  void operator()(Tensor& z, unsigned long long seed, unsigned draw) {
    noise(z.as<float>(), seed, draw, stream());
    done({}, {&z});
  }
};

// SDE backtrack x = a x + sd z, and pack xin = [x | hint] for the first n rows
class Backtrack : public FlungOp {
 public:
  explicit Backtrack(Runtime& r) : FlungOp(r, "Backtrack") {}
  void operator()(Tensor& x, const Tensor& z, const Tensor& hint, Tensor& xin, float a, float sd, int n) {
    backtrack(x.as<float>(), z.as<const float>(), hint.as<const float>(), xin.as<half>(), a, sd, n, stream());
    done({&x, &z, &hint}, {&x, &xin});
  }
};

class Arrival : public FlungOp {
 public:
  explicit Arrival(Runtime& r) : FlungOp(r, "Arrival") {}
  void operator()(Tensor& x, const Tensor& x0, const Tensor& z, float tn) {
    arrival(x.as<float>(), x0.as<const float>(), z.as<const float>(), tn, stream());
    done({&x, &x0, &z}, {&x});
  }
};

// Nucleus over the head logits -> argmax ids and the self-conditioning hint x0 = E^T p
class CleanEstimate : public FlungOp {
 public:
  CleanEstimate(Runtime& r, const float* bias, int vocab, int cap, const half* embed)
      : FlungOp(r, "CleanEstimate"), bias_(bias), vocab_(vocab), cap_(cap), embed_(embed) {}
  void operator()(const Tensor& logits, float temperature, float top_p, Tensor& argmax, Tensor& kidx, Tensor& kw,
                  Tensor& kcnt, Tensor& x0) {
    clean_estimate(logits.as<const float>(), bias_, vocab_, temperature, top_p, argmax.as<int>(), kidx.as<int>(),
                   kw.as<float>(), kcnt.as<int>(), cap_, embed_, x0.as<float>(), stream());
    done({&logits}, {&argmax, &kidx, &kw, &kcnt, &x0});
  }

 private:
  const float* bias_;
  int vocab_, cap_;
  const half* embed_;
};

}  // namespace flung
