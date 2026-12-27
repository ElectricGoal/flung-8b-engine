// FLUNG Ops: one self-contained Op per kernel (src/*.cu). Params go to the constructor (once, on the init forward),
// tensors to operator(). An Op allocates its own output by the name it is given; the model owns persistent state.
#pragma once
#include <functional>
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

// Per-group (128) int8 activations: codes, group scales, group sums. One set of buffers, shared by all W4A8 ops.
struct QAct {
  Tensor &a, &s, &g;
};

class QuantOp : public FlungOp {
 protected:
  using FlungOp::FlungOp;
  QAct out(int K) {
    const size_t groups = static_cast<size_t>(BLK) * (K / GROUP);
    return {rt_.buf("a8.act", static_cast<size_t>(BLK) * K), rt_.buf("a8.scale", sizeof(float) * groups),
            rt_.buf("a8.gsum", sizeof(int) * groups)};
  }
};

class QuantAct : public QuantOp {
 public:
  QuantAct(Runtime& r, int K) : QuantOp(r, "QuantAct"), K_(K) {}
  QAct operator()(const Tensor& x) {
    const QAct q = out(K_);
    quant_act(x.as<const half>(), K_, q.a.as<int8_t>(), q.s.as<float>(), q.g.as<int>(), stream());
    done({&x}, {&q.a, &q.s, &q.g});
    return q;
  }

 private:
  int K_;
};

// LnMod + QuantAct in one kernel
class LnModQuant : public QuantOp {
 public:
  LnModQuant(Runtime& r, int layer, int which) : QuantOp(r, "LnModQuant"), layer_(layer), which_(which) {}
  QAct operator()(const Tensor& h) {
    const QAct q = out(D);
    ln_mod_quant(h.as<const float>(), q.a.as<int8_t>(), q.s.as<float>(), q.g.as<int>(), params(), layer_, which_, stream());
    done({&h}, {&q.a, &q.s, &q.g});
    return q;
  }

 private:
  int layer_, which_;
};

// Swiglu + QuantAct in one kernel
class SwigluQuant : public QuantOp {
 public:
  explicit SwigluQuant(Runtime& r) : QuantOp(r, "SwigluQuant") {}
  QAct operator()(const Tensor& c) {
    const QAct q = out(FF);
    swiglu_quant(c.as<const float>(), c.parts, q.a.as<int8_t>(), q.s.as<float>(), q.g.as<int>(), stream());
    done({&c}, {&q.a, &q.s, &q.g});
    return q;
  }
};

// Times each split-K count once per op kind and weight shape and returns the fastest (init forward only).
int tune_splits(const std::string& kind, const QLinear& w, cudaStream_t st, const std::function<void(float*, int)>& launch);

// y[parts][128][N] fp32 = x W^T. splits = 0: autotune on the first call. That reorders the fp32 sums, so it is opt-in
// (FLUNG_AUTOTUNE).
class SplitGemm : public FlungOp {
 protected:
  SplitGemm(Runtime& r, std::string kind, const QLinear& w, int splits, std::string out)
      : FlungOp(r, std::move(kind)), w_(w), splits_(splits), out_(std::move(out)) {}
  template <class F>
  Tensor& run(std::initializer_list<const Tensor*> in, F launch) {  // launch(y, splits)
    if (splits_ == 0) splits_ = tune_splits(kind(), w_, stream(), launch);
    Tensor& y = rt_.buf(out_, sizeof(float) * splits_ * BLK * w_.N);
    y.parts = splits_;
    launch(y.as<float>(), splits_);
    done(in, {&y});
    return y;
  }
  A4Scratch a4() {  // scratch of the W4A4 kernels, shared by all of them
    const size_t K = w_.K;
    return {rt_.buf("a4.act", sizeof(uint32_t) * BLK * K / 8).as<uint32_t>(),
            rt_.buf("a4.scale", sizeof(float) * BLK * (K / 64) * 2).as<float>(),
            rt_.buf("a4.sum", sizeof(half) * BLK * ((K / 64 + 15) / 16 * 16)).as<half>(),
            rt_.buf("a4.vx_fix", sizeof(int) * BLK * BLK).as<int>(),
            rt_.buf("a4.vx", sizeof(half2) * BLK * BLK / 2).as<half2>()};
  }
  OrbitScratch ob() {  // scratch of the OrbitQuant kernels, shared by all of them
    return {rt_.buf("ob.act", static_cast<size_t>(BLK) * w_.K * w_.abits / 8).as<uint32_t>(), rt_.buf("ob.x", sizeof(float2) * BLK).as<float2>()};
  }
  QLinear w_;

 private:
  int splits_;
  std::string out_;
};

// fp16 activations
class Linear : public SplitGemm {
 public:
  Linear(Runtime& r, const QLinear& w, int splits, std::string out) : SplitGemm(r, "Linear", w, splits, std::move(out)) {}
  Tensor& operator()(const Tensor& x) {
    return run({&x}, [&](float* y, int splits) { gemm(x.as<const half>(), w_, y, splits, stream()); });
  }
};

class LinearW4A8 : public SplitGemm {
 public:
  LinearW4A8(Runtime& r, const QLinear& w, int splits, std::string out)
      : SplitGemm(r, "LinearW4A8", w, splits, std::move(out)) {}
  Tensor& operator()(const QAct& x) {
    return run({&x.a, &x.s, &x.g}, [&](float* y, int splits) {
      gemm_a8(x.a.as<const int8_t>(), x.s.as<const float>(), x.g.as<const int>(), w_, y, splits, stream());
    });
  }
};

// SVDQ: W4A4 + low-rank branch; quantizes x itself
class LinearW4A4 : public SplitGemm {
 public:
  LinearW4A4(Runtime& r, const QLinear& w, int splits, std::string out)
      : SplitGemm(r, "LinearW4A4", w, splits, std::move(out)) {}
  Tensor& operator()(const Tensor& x) {
    const A4Scratch b = a4();
    return run({&x}, [&](float* y, int splits) { gemm_a4(x.as<const half>(), w_, b, y, splits, stream()); });
  }
};

// LnMod + LinearW4A4 in one kernel; stats: LN statistics of h, from Residual
class LnLinearW4A4 : public SplitGemm {
 public:
  LnLinearW4A4(Runtime& r, const QLinear& w, int splits, std::string out, int layer, int which)
      : SplitGemm(r, "LnLinearW4A4", w, splits, std::move(out)), layer_(layer), which_(which) {}
  Tensor& operator()(const Tensor& h, const Tensor& stats) {
    const A4Scratch b = a4();
    return run({&h, &stats}, [&](float* y, int splits) {
      gemm_a4_ln(h.as<const float>(), stats.as<const float2>(), params(), layer_, which_, w_, b, y, splits, stream());
    });
  }

 private:
  int layer_, which_;
};

// LnMod + LinearW4A4 + Swiglu in one kernel -> u [128][N/2] fp16; w reordered by pair_glu()
class LnGluW4A4 : public SplitGemm {
 public:
  LnGluW4A4(Runtime& r, const QLinear& w, std::string out, int layer, int which)
      : SplitGemm(r, "LnGluW4A4", w, 1, ""), out_(std::move(out)), layer_(layer), which_(which) {}
  Tensor& operator()(const Tensor& h, const Tensor& stats) {
    const A4Scratch b = a4();
    Tensor& u = rt_.buf(out_, sizeof(half) * BLK * (w_.N / 2));
    gemm_a4_ln_glu(h.as<const float>(), stats.as<const float2>(), params(), layer_, which_, w_, b, u.as<half>(), stream());
    done({&h, &stats}, {&u});
    return u;
  }

 private:
  std::string out_;
  int layer_, which_;
};

// OrbitQuant W4A4 (gemm_orbit.cu): rotates and quantizes x itself
class OrbitLinear : public SplitGemm {
 public:
  OrbitLinear(Runtime& r, const QLinear& w, int splits, std::string out) : SplitGemm(r, "OrbitLinear", w, splits, std::move(out)) {}
  Tensor& operator()(const Tensor& x) {
    const OrbitScratch b = ob();
    return run({&x}, [&](float* y, int splits) { orbit_linear(x.as<const half>(), w_, b, y, splits, stream()); });
  }
};

// LnMod + OrbitLinear; stats: LN statistics of h, from Residual
class OrbitLnLinear : public SplitGemm {
 public:
  OrbitLnLinear(Runtime& r, const QLinear& w, int splits, std::string out, int layer, int which)
      : SplitGemm(r, "OrbitLnLinear", w, splits, std::move(out)), layer_(layer), which_(which) {}
  Tensor& operator()(const Tensor& h, const Tensor& stats) {
    const OrbitScratch b = ob();
    return run({&h, &stats}, [&](float* y, int splits) {
      orbit_linear_ln(h.as<const float>(), stats.as<const float2>(), params(), layer_, which_, w_, b, y, splits, stream());
    });
  }

 private:
  int layer_, which_;
};

// LnMod + OrbitLinear + Swiglu -> u [128][N/2] fp16 (gate and up columns paired by the converter)
class OrbitLnGlu : public SplitGemm {
 public:
  OrbitLnGlu(Runtime& r, const QLinear& w, std::string out, int layer, int which)
      : SplitGemm(r, "OrbitLnGlu", w, 1, ""), out_(std::move(out)), layer_(layer), which_(which) {}
  Tensor& operator()(const Tensor& h, const Tensor& stats) {
    const OrbitScratch b = ob();
    Tensor& u = rt_.buf(out_, sizeof(half) * BLK * (w_.N / 2));
    orbit_linear_ln_glu(h.as<const float>(), stats.as<const float2>(), params(), layer_, which_, w_, b, u.as<half>(), stream());
    done({&h, &stats}, {&u});
    return u;
  }

 private:
  std::string out_;
  int layer_, which_;
};

inline QkvOut qkv_out(const Tensor& q, const Tensor& rope, const Tensor& kc, const Tensor& vc, int layer, int cap, const float* qn, const float* kn,
                      int kv_mode, const FwdParams* p) {
  const size_t off = kv_mode == KV_INT4 ? 0 : layer * kv_layer_bytes(cap, kv_mode);  // KV_INT4: kc and vc are the current block's buffers
  return {qn, kn, rope.as<const float2>(), q.as<half>(), kc.as<uint8_t>() + off, vc.as<uint8_t>() + off, kv_mode == KV_INT4 ? BLK : cap, kv_mode, p};
}

// SoloQ linears (gemm_soloq.cu) do the ops around them as well. LnMod + linear + QkvPost
class SoloqQkv : public SplitGemm {
 public:
  SoloqQkv(Runtime& r, const QLinear& w, std::string out, int layer, int cap, const float* qn, const float* kn, int kv_mode)
      : SplitGemm(r, "SoloqQkv", w, 1, ""), out_(std::move(out)), layer_(layer), cap_(cap), qn_(qn), kn_(kn), kv_mode_(kv_mode) {}
  Tensor& operator()(const Tensor& h, const Tensor& rope, Tensor& kc, Tensor& vc) {
    Tensor& q = rt_.buf(out_, sizeof(half) * BLK * D);
    soloq_qkv(h.as<const float>(), layer_, w_, ob(), qkv_out(q, rope, kc, vc, layer_, cap_, qn_, kn_, kv_mode_, params()), stream());
    done({&h, &rope}, {&q, &kc, &vc});
    return q;
  }

 private:
  std::string out_;
  int layer_, cap_;
  const float *qn_, *kn_;
  int kv_mode_;
};

// LnMod + linear + Swiglu -> u [128][N/2] fp16 (gate and up columns paired by the converter)
class SoloqGlu : public SplitGemm {
 public:
  SoloqGlu(Runtime& r, const QLinear& w, std::string out, int layer) : SplitGemm(r, "SoloqGlu", w, 1, ""), out_(std::move(out)), layer_(layer) {}
  Tensor& operator()(const Tensor& h) {
    Tensor& u = rt_.buf(out_, sizeof(half) * BLK * (w_.N / 2));
    soloq_glu(h.as<const float>(), params(), layer_, w_, ob(), u.as<half>(), stream());
    done({&h}, {&u});
    return u;
  }

 private:
  std::string out_;
  int layer_;
};

// linear + Residual
class SoloqRes : public SplitGemm {
 public:
  SoloqRes(Runtime& r, const QLinear& w, int layer, int which) : SplitGemm(r, "SoloqRes", w, 1, ""), row_(6 * layer + 3 * which + 2) {}
  void operator()(const Tensor& x, Tensor& h) {
    soloq_res(x.as<const half>(), w_, ob(), h.as<float>(), params(), row_, stream());
    done({&x, &h}, {&h});
  }

 private:
  int row_;
};

// FinalLn + SoloQ output head: logits and chunk keys as HeadW8A8
class SoloqHead : public SplitGemm {
 public:
  SoloqHead(Runtime& r, const QLinear& w, const float* bias) : SplitGemm(r, "SoloqHead", w, 1, ""), bias_(bias) {}
  void operator()(const Tensor& h, Tensor& logits, Tensor& ckey) {
    soloq_head(h.as<const float>(), w_, ob(), bias_, logits.as<float>(), ckey.as<unsigned long long>(), stream());
    done({&h}, {&logits, &ckey});
  }

 private:
  const float* bias_;
};

// W8A8 output head; also writes each row's max key per vocab chunk, which CleanEstimate reads
class HeadW8A8 : public FlungOp {
 public:
  HeadW8A8(Runtime& r, const QLinear& w, const float* bias) : FlungOp(r, "HeadW8A8"), w_(w), bias_(bias) {}
  void operator()(const QAct& x, Tensor& logits, Tensor& ckey) {
    head_a8(x.a.as<const int8_t>(), x.s.as<const float>(), x.g.as<const int>(), w_, bias_, logits.as<float>(),
            ckey.as<unsigned long long>(), stream());
    done({&x.a, &x.s, &x.g}, {&logits, &ckey});
  }

 private:
  QLinear w_;
  const float* bias_;
};

// The chunk keys for logits of the fp16 head
class ChunkMax : public FlungOp {
 public:
  ChunkMax(Runtime& r, const float* bias, int vocab) : FlungOp(r, "ChunkMax"), bias_(bias), vocab_(vocab) {}
  void operator()(const Tensor& logits, Tensor& ckey) {
    chunk_max(logits.as<const float>(), bias_, vocab_, ckey.as<unsigned long long>(), stream());
    done({&logits}, {&ckey});
  }

 private:
  const float* bias_;
  int vocab_;
};

// h += modulation gate * sum of c's split parts (+ bias); stats (W4A4 only): LN statistics of the new h
class Residual : public FlungOp {
 public:
  Residual(Runtime& r, int layer, int which, const float* bias)
      : FlungOp(r, "Residual"), layer_(layer), which_(which), bias_(bias) {}
  void operator()(Tensor& h, const Tensor& c, Tensor* stats) {
    residual(h.as<float>(), c.as<const float>(), c.parts, params(), layer_, which_, bias_,
             stats ? stats->as<float2>() : nullptr, stream());
    if (stats) done({&h, &c}, {&h, stats});
    else done({&h, &c}, {&h});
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
  QkvPost(Runtime& r, std::string out, int layer, int cap, const float* qn, const float* kn, int kv_mode)
      : FlungOp(r, "QkvPost"), out_(std::move(out)), layer_(layer), cap_(cap), qn_(qn), kn_(kn), kv_mode_(kv_mode) {}
  Tensor& operator()(const Tensor& c, const Tensor& rope, Tensor& kc, Tensor& vc) {
    Tensor& q = rt_.buf(out_, sizeof(half) * BLK * D);
    qkv_post(c.as<const float>(), c.parts, qkv_out(q, rope, kc, vc, layer_, cap_, qn_, kn_, kv_mode_, params()), stream());
    done({&c, &rope}, {&q, &kc, &vc});
    return q;
  }

 private:
  std::string out_;
  int layer_, cap_;
  const float *qn_, *kn_;
  int kv_mode_;
};

class Attention : public FlungOp {
 public:
  Attention(Runtime& r, std::string out, int layer, int cap, int kv_mode)
      : FlungOp(r, "Attention"), out_(std::move(out)), layer_(layer), cap_(cap), kv_mode_(kv_mode) {}
  Tensor& operator()(const Tensor& q, const Tensor& kc, const Tensor& vc, const Tensor& ka, const Tensor& va) {
    Tensor& o = rt_.buf(out_, sizeof(half) * BLK * D);
    const size_t off = layer_ * kv_layer_bytes(cap_, kv_mode_);
    attention(q.as<const half>(), kc.as<const uint8_t>() + off, vc.as<const uint8_t>() + off, ka.as<const half>(),
              va.as<const half>(), o.as<half>(), cap_, kv_mode_, params(), stream());
    done({&q, &kc, &vc}, {&o});
    return o;
  }

 private:
  std::string out_;
  int layer_, cap_, kv_mode_;
};

// Clean pass, int4 cache: quantizes the current block's K and V into layer `layer` of the cache
class KvCommit : public FlungOp {
 public:
  KvCommit(Runtime& r, int layer, int cap) : FlungOp(r, "KvCommit"), layer_(layer), cap_(cap) {}
  void operator()(const Tensor& ka, const Tensor& va, Tensor& kc, Tensor& vc) {
    const size_t off = layer_ * kv_layer_bytes(cap_, KV_INT4);
    kv4_commit(ka.as<const half>(), va.as<const half>(), kc.as<uint8_t>() + off, vc.as<uint8_t>() + off, cap_, params(), stream());
    done({&ka, &va}, {&kc, &vc});
  }

 private:
  int layer_, cap_;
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
  CleanEmbed(Runtime& r, const Embed& embed) : FlungOp(r, "CleanEmbed"), embed_(embed) {}
  void operator()(const Tensor& ids, Tensor& xin) {
    clean_embed(ids.as<const int>(), embed_, xin.as<half>(), params(), stream());
    done({&ids}, {&xin});
  }

 private:
  Embed embed_;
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
  CleanEstimate(Runtime& r, const float* bias, int vocab, int cap, const Embed& embed)
      : FlungOp(r, "CleanEstimate"), bias_(bias), vocab_(vocab), cap_(cap), embed_(embed) {}
  void operator()(const Tensor& logits, const Tensor& ckey, float temperature, float top_p, Tensor& argmax,
                  Tensor& kidx, Tensor& kw, Tensor& kcnt, Tensor& x0) {
    clean_estimate(logits.as<const float>(), bias_, vocab_, temperature, top_p, argmax.as<int>(), kidx.as<int>(),
                   kw.as<float>(), kcnt.as<int>(), cap_, embed_, x0.as<float>(),
                   ckey.as<const unsigned long long>(), stream());
    done({&logits, &ckey}, {&argmax, &kidx, &kw, &kcnt, &x0});
  }

 private:
  const float* bias_;
  int vocab_, cap_;
  Embed embed_;
};

}  // namespace flung
