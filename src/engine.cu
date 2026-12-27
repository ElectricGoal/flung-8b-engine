// FLUNG 8B as a WeaveLayer-style model package (src/rt/runtime.h): the trunk is a flat sequence of Op calls inside
// graph regions, built by one eager init forward; the sampler loop of generation_flung.py drives it (prefill on the
// 128 grid, SDE backtrack, self-conditioning, early stop, clean re-run).
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "flung_ops.h"

using flung::Arrival;
using flung::Attention;
using flung::Backtrack;
using flung::ChunkMax;
using flung::CleanEmbed;
using flung::CleanEstimate;
using flung::FinalLn;
using flung::HeadW8A8;
using flung::KvCommit;
using flung::Linear;
using flung::LinearW4A4;
using flung::LinearW4A8;
using flung::LnGluW4A4;
using flung::LnLinearW4A4;
using flung::LnMod;
using flung::LnModQuant;
using flung::Noise;
using flung::SoloqGlu;
using flung::SoloqHead;
using flung::SoloqQkv;
using flung::SoloqRes;
using flung::OrbitLinear;
using flung::OrbitLnGlu;
using flung::OrbitLnLinear;
using flung::QkvPost;
using flung::QuantAct;
using flung::Residual;
using flung::Swiglu;
using flung::SwigluQuant;
using rt::Tensor;

namespace {

constexpr int SPLIT_QKV = 2, SPLIT_PROJ = 4, SPLIT_MLP0 = 1, SPLIT_MLP2 = 5, SPLIT_SCP = 4;
constexpr int SPLIT4_QKV = 1, SPLIT4_PROJ = 2, SPLIT4_MLP2 = 2;  // W4A4
constexpr int SPLITO_QKV = 1, SPLITO_PROJ = 2, SPLITO_MLP2 = 3;  // OrbitQuant
constexpr int NUCLEUS_CAP = 16384;
constexpr int ROPE_MAX = 16384 + 2 * BLK;

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// load every tensor except the other step counts' tables
std::function<bool(const std::string&)> keep_for_steps(int steps) {
  const std::string tab = "s" + std::to_string(steps);
  return [tab](const std::string& n) {
    return !((n.rfind("mod.s", 0) == 0 || n.rfind("sched.", 0) == 0) && n != "mod." + tab);
  };
}

void read_exact(FILE* f, void* dst, size_t bytes, const char* what) {
  if (fread(dst, 1, bytes, f) != bytes) throw std::runtime_error(std::string("short read: ") + what);
}

}  // namespace

Engine::Engine(const std::string& path, int ctx, int steps, bool acc16, int kv_mode, bool a8)
    : steps_(steps), w_(path, keep_for_steps(steps)), kv_mode_(kv_mode), a8_(a8) {
  const Json& cfg = w_.config();
  L_ = static_cast<int>(cfg["depth"].i());
  V_ = static_cast<int>(cfg["vocab_size"].i());
  if (cfg["d_model"].i() != D || cfg["n_heads"].i() != NH) throw std::runtime_error("unsupported model dims");
  const std::string tab = "s" + std::to_string(steps);
  if (!w_.has("mod." + tab)) throw std::runtime_error("no modulation table for steps=" + std::to_string(steps));
  sched_ = w_.read_host_f64("sched." + tab);

  if (w_.has("embed.scale")) embed_.i8 = w_.as<int8_t>("embed"), embed_.s = w_.as<float>("embed.scale");
  else embed_.f16 = w_.as<half>("embed");
  scp_ = w_.linear("self_cond_proj");
  scp_.acc16 = acc16;
  scp_bias_ = w_.as<float>("self_cond_proj.bias");
  head_ = w_.linear("output_head.proj");
  head_.acc16 = acc16 && getenv("FLUNG_HEAD_ACC32") == nullptr;
  head_bias_ = w_.as<float>("output_head.bias");
  head_a8_ = a8_ && head_.acc16 && head_.bits == 8 && !head_.abits;  // --no-a8, --acc32: the fp16 head
  mod_ = w_.as<half>("mod." + tab);
  mod_clean_ = w_.as<half>("mod.clean");
  for (int l = 0; l < L_; l++) {
    const std::string b = "blocks." + std::to_string(l) + ".";
    qkv_.push_back(w_.linear(b + "attn.qkv"));
    proj_.push_back(w_.linear(b + "attn.proj"));
    mlp0_.push_back(w_.linear(b + "mlp.0"));
    mlp2_.push_back(w_.linear(b + "mlp.2"));
    if (mlp0_[l].abits == 4 && !mlp0_[l].orbit && !mlp0_[l].soloq) pair_glu(mlp0_[l]);
    for (auto* v : {&qkv_, &proj_, &mlp0_, &mlp2_}) {
      v->back().acc16 = acc16;
      if (v->back().orbit != qkv_[0].orbit || v->back().soloq != qkv_[0].soloq ||
          (!qkv_[0].orbit && !qkv_[0].soloq && v->back().abits != qkv_[0].abits))  // those two: int4/int8 per linear
        throw std::runtime_error("W4A4, OrbitQuant and SoloQ must each cover all trunk linears or none: " + b);
    }
    qn_.push_back(w_.as<float>(b + "q_norm"));
    kn_.push_back(w_.as<float>(b + "k_norm"));
  }
  if (const char* m = getenv("FLUNG_A8_MASK")) a8_mask_ = atoi(m);
  if (kv_mode_ == KV_FP8 && getenv("FLUNG_KV_UNSCALED")) kv_mode_ = KV_FP8_UNSCALED;  // A/B against the per-row fp8 KV scales
  autotune_ = getenv("FLUNG_AUTOTUNE") != nullptr;
  kcap_ = getenv("FLUNG_NUCLEUS_CAP") ? std::max(1, atoi(getenv("FLUNG_NUCLEUS_CAP"))) : NUCLEUS_CAP;  // test hook

  // persistent state; the Ops allocate their own intermediates on the init forward
  const int unit = kv_mode_ == KV_INT4 ? BLK : 64;
  cap_ = (ctx + 2 * BLK + unit - 1) / unit * unit;  // + room for the padded first chunk and the block being denoised
  const size_t kv_bytes = L_ * kv_layer_bytes(cap_, kv_mode_);
  rt_.buf("params", sizeof(FwdParams));
  rt_.buf("ids", sizeof(int) * BLK);
  rt_.buf("xin", sizeof(half) * BLK * 2 * D);
  rt_.buf("h", sizeof(float) * BLK * D);
  rt_.buf("kv.k", kv_bytes);
  rt_.buf("kv.v", kv_bytes);
  if (kv_mode_ == KV_INT4)
    for (const char* n : {"kv.k_block", "kv.v_block"}) rt_.buf(n, sizeof(half) * BLK * D);
  for (const char* n : {"x", "x0", "z"}) rt_.buf(n, sizeof(float) * BLK * D);
  rt_.buf("nucleus.idx", sizeof(int) * BLK * kcap_);
  rt_.buf("nucleus.w", sizeof(float) * BLK * kcap_);
  rt_.buf("nucleus.count", sizeof(int) * BLK);
  rt_.buf("argmax", sizeof(int) * BLK);
  rt_.buf("logits", sizeof(float) * BLK * V_);
  rt_.buf("chunk_keys", sizeof(unsigned long long) * BLK * (V_ / VCHUNK));
  if (qkv_[0].abits == 4 || qkv_[0].orbit) rt_.buf("ln_stats", sizeof(float2) * BLK);
  {  // RoPE table exactly as _rope(): angle in float64, cos/sin rounded to fp32
    std::vector<float2> rope(static_cast<size_t>(ROPE_MAX) * (HD / 2));
    for (int p = 0; p < ROPE_MAX; p++)
      for (int i = 0; i < HD / 2; i++) {
        const double omega = 1.0 / std::pow(10000.0, (2.0 * i) / HD);
        const double a = static_cast<double>(static_cast<float>(p)) * omega;
        rope[static_cast<size_t>(p) * (HD / 2) + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
      }
    rt_.constant("rope", rope.data(), rope.size() * sizeof(float2));
  }
  CK(cudaMallocHost(&ids_host_, BLK * sizeof(int)));
  CK(cudaMallocHost(&cnt_host_, BLK * sizeof(int)));
  init_forward();
}

Engine::~Engine() {
  cudaFreeHost(ids_host_);
  cudaFreeHost(cnt_host_);
}

// Init by one forward (WeaveLayer 3.4): every Op runs once, eagerly, at the largest block (128 rows) on dummy inputs.
// That builds the Ops and their buffers (and autotunes); freeze() then zeroes all state and fixes the addresses.
void Engine::init_forward() {
  const std::vector<int> ids(BLK, 0);
  clean_pass(ids.data(), BLK, 0, 0, "init");
  set_params(BLK, 0, 0, mod_);
  Tensor &x = rt_.get("x"), &z = rt_.get("z"), &x0 = rt_.get("x0");
  rt_.op<Noise>("noise")(x, 0, 0);
  rt_.fork("noise");  // creates the side stream now rather than on the first decode step
  rt_.op<Noise>("noise")(z, 0, 1);
  rt_.fork_end();
  rt_.wait("noise");
  rt_.op<Backtrack>("backtrack")(x, z, x0, rt_.get("xin"), static_cast<float>(sched_[3]),
                                 static_cast<float>(sched_[4]), BLK);
  trunk(true, false, false);
  estimate(GenConfig{});
  rt_.op<Arrival>("arrival")(x, x0, z, static_cast<float>(sched_[2]));
  rt_.freeze();
}

double Engine::vram_used_mb() const {
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  return (tot - fr) / 1e6;
}

// The model, as code (WeaveLayer 3.3). One graph region per variant: "clean" (no head) and "denoise".
// Trunk linears run W4A4 (SVDQ files), W4A8, or with fp16 activations (--no-a8, FLUNG_A8_MASK).
// commit: a clean pass, whose K and V later passes read from the cache.
void Engine::trunk(bool head, bool eager, bool commit) {
  if (!rt_.region_begin(head ? "denoise" : "clean", eager)) return;
  Tensor &h = rt_.get("h"), &kc = rt_.get("kv.k"), &vc = rt_.get("kv.v"), &rope = rt_.get("rope");
  const bool soloq = qkv_[0].soloq, ob = qkv_[0].orbit, a4 = qkv_[0].abits == 4 && !soloq;
  Tensor* stats = a4 || ob ? &rt_.get("ln_stats") : nullptr;
  const bool kv4 = kv_mode_ == KV_INT4;
  Tensor &ka = kv4 ? rt_.get("kv.k_block") : kc, &va = kv4 ? rt_.get("kv.v_block") : vc;  // where qkv_post writes this block
  const size_t hbytes = sizeof(float) * BLK * D;
  auto sp = [&](int splits) { return autotune_ ? 0 : splits; };
  auto at = [&](QLinear w) {  // SoloQ: int8 activations in a clean pass, for every later pass reads its K and V, and there are few
    if (!head) w.abits = 8;
    return w;
  };

  Tensor& sc = rt_.op<Linear>("scp", scp_, SPLIT_SCP, "c")(rt_.get("xin"));
  rt_.op<Residual>("scp.res", 0, 0, scp_bias_)(h, sc, stats);
  rt_.probe(h, hbytes);
  for (int l = 0; l < L_; l++) {
    const std::string p = "l" + std::to_string(l) + ".";
    const QLinear &Wqkv = qkv_[l], &Wproj = proj_[l], &W0 = mlp0_[l], &W2 = mlp2_[l];
    if (soloq) {
      const std::string c = head ? "" : ".clean";
      Tensor& q = rt_.op<SoloqQkv>(p + "qkv" + c, at(Wqkv), "q", l, cap_, qn_[l], kn_[l], kv_mode_)(h, rope, ka, va);
      Tensor& o = rt_.op<Attention>(p + "attn", "o", l, cap_, kv_mode_)(q, kc, vc, ka, va);
      if (kv4 && commit) rt_.op<KvCommit>(p + "kv_commit", l, cap_)(ka, va, kc, vc);
      rt_.op<SoloqRes>(p + "proj", Wproj, l, 0)(o, h);
      rt_.op<SoloqRes>(p + "mlp2", W2, l, 1)(rt_.op<SoloqGlu>(p + "mlp0" + c, at(W0), "u", l)(h), h);
      rt_.probe(h, hbytes);
      continue;
    }
    Tensor& qkv =
        ob                ? rt_.op<OrbitLnLinear>(p + "qkv", Wqkv, sp(SPLITO_QKV), "c", l, 0)(h, *stats)
        : a4              ? rt_.op<LnLinearW4A4>(p + "qkv", Wqkv, sp(SPLIT4_QKV), "c", l, 0)(h, *stats)
        : use_a8(Wqkv, 0) ? rt_.op<LinearW4A8>(p + "qkv", Wqkv, sp(SPLIT_QKV), "c")(rt_.op<LnModQuant>(p + "ln1", l, 0)(h))
                          : rt_.op<Linear>(p + "qkv", Wqkv, sp(SPLIT_QKV), "c")(rt_.op<LnMod>(p + "ln1", "act", l, 0)(h));
    Tensor& q = rt_.op<QkvPost>(p + "qkv_post", "q", l, cap_, qn_[l], kn_[l], kv_mode_)(qkv, rope, ka, va);
    Tensor& o = rt_.op<Attention>(p + "attn", "o", l, cap_, kv_mode_)(q, kc, vc, ka, va);
    if (kv4 && commit) rt_.op<KvCommit>(p + "kv_commit", l, cap_)(ka, va, kc, vc);
    Tensor& proj =
        ob                 ? rt_.op<OrbitLinear>(p + "proj", Wproj, sp(SPLITO_PROJ), "c")(o)
        : a4               ? rt_.op<LinearW4A4>(p + "proj", Wproj, sp(SPLIT4_PROJ), "c")(o)
        : use_a8(Wproj, 1) ? rt_.op<LinearW4A8>(p + "proj", Wproj, sp(SPLIT_PROJ), "c")(rt_.op<QuantAct>(p + "proj_q", D)(o))
                           : rt_.op<Linear>(p + "proj", Wproj, sp(SPLIT_PROJ), "c")(o);
    rt_.op<Residual>(p + "res1", l, 0, nullptr)(h, proj, stats);
    Tensor* y;
    if (ob) {
      y = &rt_.op<OrbitLinear>(p + "mlp2", W2, sp(SPLITO_MLP2), "c")(rt_.op<OrbitLnGlu>(p + "mlp0", W0, "u", l, 1)(h, *stats));
    } else if (a4) {
      y = &rt_.op<LinearW4A4>(p + "mlp2", W2, sp(SPLIT4_MLP2), "c")(rt_.op<LnGluW4A4>(p + "mlp0", W0, "u", l, 1)(h, *stats));
    } else {
      Tensor& c =
          use_a8(W0, 2) ? rt_.op<LinearW4A8>(p + "mlp0", W0, sp(SPLIT_MLP0), "c")(rt_.op<LnModQuant>(p + "ln2", l, 1)(h))
                        : rt_.op<Linear>(p + "mlp0", W0, sp(SPLIT_MLP0), "c")(rt_.op<LnMod>(p + "ln2", "act", l, 1)(h));
      y = use_a8(W2, 3) ? &rt_.op<LinearW4A8>(p + "mlp2", W2, sp(SPLIT_MLP2), "c")(rt_.op<SwigluQuant>(p + "swiglu")(c))
                        : &rt_.op<Linear>(p + "mlp2", W2, sp(SPLIT_MLP2), "c")(rt_.op<Swiglu>(p + "swiglu", "u")(c));
    }
    rt_.op<Residual>(p + "res2", l, 1, nullptr)(h, *y, stats);
    rt_.probe(h, hbytes);
  }
  if (head && head_.soloq) {
    rt_.op<SoloqHead>("head", head_, head_bias_)(h, rt_.get("logits"), rt_.get("chunk_keys"));
  } else if (head) {
    Tensor &a = rt_.op<FinalLn>("final_ln", "act")(h), &logits = rt_.get("logits"), &keys = rt_.get("chunk_keys");
    if (head_a8_) {
      rt_.op<HeadW8A8>("head", head_, head_bias_)(rt_.op<QuantAct>("head_q", D)(a), logits, keys);
    } else {
      rt_.op<ChunkMax>("chunk_max", head_bias_, V_)(rt_.op<Linear>("head", head_, 1, "logits")(a), keys);
    }
    rt_.probe(logits, sizeof(float) * BLK * V_);
  }
  rt_.region_end();
}

void Engine::estimate(const GenConfig& cfg) {
  rt_.op<CleanEstimate>("estimate", head_bias_, V_, kcap_, embed_)(
      rt_.get("logits"), rt_.get("chunk_keys"), cfg.temperature, cfg.top_p, rt_.get("argmax"), rt_.get("nucleus.idx"), rt_.get("nucleus.w"),
      rt_.get("nucleus.count"), rt_.get("x0"));
}

void Engine::set_params(int n, int past, int pos0, const half* mod) {
  set_fwd_params(rt_.get("params").as<FwdParams>(), n, past, pos0, mod, rt_.main_stream());
}

void Engine::clean_pass(const int* ids_host, int n, int past, int pos0, const char* tag) {
  set_params(n, past, pos0, mod_clean_);
  Tensor& ids = rt_.get("ids");
  CK(cudaMemcpyAsync(ids.p, ids_host, n * sizeof(int), cudaMemcpyHostToDevice, rt_.main_stream()));
  rt_.op<CleanEmbed>("embed", embed_)(ids, rt_.get("xin"));
  run_forward(false, tag);
}

// Parity: FLUNG_DUMP=file FLUNG_DUMP_AT=prefill0|lastprefill|b0s0 dumps h_in, h_00..h_33, logits of that pass.
void Engine::run_forward(bool head, const char* tag) {
  static const char* path = getenv("FLUNG_DUMP");
  static const char* at = getenv("FLUNG_DUMP_AT");
  static const bool profile = getenv("FLUNG_PROFILE") != nullptr;
  static bool done = false;
  if (path && !done && rt_.frozen() && strcmp(at ? at : "prefill0", tag) == 0) {
    FILE* f = fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    rt_.set_probe(f);
    trunk(true, true, !head);
    rt_.set_probe(nullptr);
    fclose(f);
    done = true;
    return;
  }
  trunk(head, profile && head, !head);
}

void Engine::draw_noise(Tensor& dst, int n, const GenConfig& cfg, unsigned& draw, FILE* noise_f) {
  if (noise_f) {
    std::vector<float> buf(static_cast<size_t>(BLK) * D, 0.f);
    if (fread(buf.data(), sizeof(float), static_cast<size_t>(n) * D, noise_f) != static_cast<size_t>(n) * D)
      throw std::runtime_error("noise file exhausted at draw " + std::to_string(draw));
    CK(cudaMemcpyAsync(dst.p, buf.data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice, rt_.main_stream()));
    CK(cudaStreamSynchronize(rt_.main_stream()));
  } else {
    rt_.op<Noise>("noise")(dst, cfg.seed, draw);
  }
  draw++;
}

std::vector<int> Engine::sample_block(int n, int past, int pos0, const GenConfig& cfg, unsigned& draw, int& nfe,
                                      GenResult& res, Io& io) {
  static const bool profile = getenv("FLUNG_PROFILE") != nullptr;
  const cudaStream_t st = rt_.main_stream();
  Tensor &x = rt_.get("x"), &x0 = rt_.get("x0"), &z = rt_.get("z"), &xin = rt_.get("xin");
  const size_t nd = static_cast<size_t>(n) * D;
  std::vector<float> hbuf;
  int forced_steps = 0;
  std::vector<int> forced_ids(n);
  if (io.force) {  // teacher forcing: [nsteps, n, ids[n]] then per step x_in[n*D], hint[n*D]
    int hdr[2];
    read_exact(io.force, hdr, sizeof(hdr), "force header");
    if (hdr[1] != n) throw std::runtime_error("force file block size mismatch");
    forced_steps = hdr[0];
    read_exact(io.force, forced_ids.data(), n * sizeof(int), "force ids");
    hbuf.assign(static_cast<size_t>(BLK) * D, 0.f);
  } else {
    draw_noise(x, n, cfg, draw, io.noise);
  }
  CK(cudaMemsetAsync(x0.p, 0, sizeof(float) * BLK * D, st));  // hint = 0
  std::vector<int> ids(n), prev;
  std::vector<int> cnt(BLK);
  int unchanged = 0;
  const int nsteps = io.force ? forced_steps : cfg.steps;
  // The arrival noise of step i does not depend on the forward: draw it on a side stream (WeaveLayer 3.5).
  const bool overlap = !io.force && !io.noise;
  for (int i = 0; i < nsteps; i++) {
    const double* sc = &sched_[i * 5];  // t, s, t_next, a, std
    if (io.force) {
      read_exact(io.force, hbuf.data(), nd * sizeof(float), "force x_in");
      CK(cudaMemcpyAsync(x.p, hbuf.data(), hbuf.size() * sizeof(float), cudaMemcpyHostToDevice, st));
      CK(cudaStreamSynchronize(st));
      read_exact(io.force, hbuf.data(), nd * sizeof(float), "force hint");
      CK(cudaMemcpyAsync(x0.p, hbuf.data(), hbuf.size() * sizeof(float), cudaMemcpyHostToDevice, st));
      rt_.op<Backtrack>("backtrack")(x, z, x0, xin, 1.f, 0.f, n);  // just packs [x | hint]; z is finite (zeroed)
    } else {
      draw_noise(z, n, cfg, draw, io.noise);
      rt_.op<Backtrack>("backtrack")(x, z, x0, xin, static_cast<float>(sc[3]), static_cast<float>(sc[4]), n);
    }
    const bool side = overlap && i < cfg.steps - 1;  // the last step returns before its arrival draw
    if (side) {
      rt_.fork("noise");
      draw_noise(z, n, cfg, draw, nullptr);
      rt_.fork_end();
    }
    set_params(n, past, pos0, mod_ + static_cast<size_t>(i) * L_ * 6 * D);
    if (io.steps) {
      CK(cudaStreamSynchronize(st));
      std::vector<float> xh(nd);
      CK(cudaMemcpy(xh.data(), x.p, nd * sizeof(float), cudaMemcpyDeviceToHost));
      const int hdr[3] = {res.blocks, i, n};
      fwrite(hdr, sizeof(int), 3, io.steps);
      fwrite(xh.data(), sizeof(float), nd, io.steps);
    }
    if (profile) rt_.profile_begin();
    run_forward(true, res.blocks == 0 && i == 0 ? "b0s0" : "denoise");
    estimate(cfg);
    if (profile) rt_.profile_end();
    CK(cudaMemcpyAsync(ids_host_, rt_.get("argmax").p, n * sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(cnt_host_, rt_.get("nucleus.count").p, BLK * sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::copy(ids_host_, ids_host_ + n, ids.begin());
    std::copy(cnt_host_, cnt_host_ + BLK, cnt.begin());
    if (io.steps) {
      std::vector<float> x0h(nd);
      CK(cudaMemcpy(x0h.data(), x0.p, nd * sizeof(float), cudaMemcpyDeviceToHost));
      fwrite(ids.data(), sizeof(int), n, io.steps);
      fwrite(x0h.data(), sizeof(float), nd, io.steps);
    }
    nfe++;
    for (int r = 0; r < n; r++) {
      res.max_nucleus = std::max(res.max_nucleus, cnt[r]);
      res.nucleus_overflow += cnt[r] > kcap_;
    }
    if (io.force) continue;
    if (!prev.empty()) unchanged = ids == prev ? unchanged + 1 : 0;
    if (i == cfg.steps - 1) return ids;
    prev = ids;
    if (side) rt_.wait("noise");  // before an early stop too: the next block draws into z again
    if (cfg.stable_stop && unchanged >= cfg.stable_stop) {
      if (io.noise && fseeko(io.noise, static_cast<off_t>(nd * sizeof(float)), SEEK_CUR) != 0)
        throw std::runtime_error("noise file seek failed");
      draw += !side;  // the RNG stream counts the arrival draw; a side draw already did
      return ids;
    }
    if (!side) draw_noise(z, n, cfg, draw, io.noise);
    rt_.op<Arrival>("arrival")(x, x0, z, static_cast<float>(sc[2]));
  }
  return io.force ? forced_ids : ids;
}

GenResult Engine::generate(const std::vector<int>& prompt, const GenConfig& cfg) {
  if (cfg.steps != steps_) throw std::runtime_error("engine loaded for steps=" + std::to_string(steps_));
  GenResult res;
  const int len = static_cast<int>(prompt.size());
  const int pad = (BLK - len % BLK) % BLK;
  const int budget = std::min(cfg.max_new_tokens, cap_ - 2 * BLK - len);
  if (len == 0 || budget <= 0) throw std::runtime_error("prompt empty or longer than the context capacity");
  Io io;
  auto open = [](const std::string& path, const char* mode) {
    FILE* f = path.empty() ? nullptr : fopen(path.c_str(), mode);
    if (!path.empty() && !f) throw std::runtime_error("cannot open " + path);
    return f;
  };
  io.noise = open(cfg.noise_file, "rb");
  io.force = open(cfg.force_file, "rb");
  io.steps = open(cfg.step_dump, "wb");
  const cudaStream_t st = rt_.main_stream();

  auto t0 = Clock::now();
  int past = 0;
  for (int start = 0; start < len;) {
    const int end = std::min(len, start + BLK - (pad + start) % BLK);
    clean_pass(prompt.data() + start, end - start, past, pad + start, end == len ? "lastprefill" : start == 0 ? "prefill0" : "prefill");
    past += end - start;
    start = end;
  }
  CK(cudaStreamSynchronize(st));
  res.prefill_ms = ms_since(t0);

  t0 = Clock::now();
  unsigned draw = 0;
  int produced = 0;
  while (produced < budget) {
    const int n = std::min(BLK, budget - produced);
    std::vector<int> ids = sample_block(n, past, pad + past, cfg, draw, res.forwards, res, io);
    res.ids.insert(res.ids.end(), ids.begin(), ids.end());
    res.blocks++;
    produced += n;
    if (std::find(ids.begin(), ids.end(), cfg.end_id) != ids.end() || produced >= budget) break;
    clean_pass(ids.data(), n, past, pad + past, "commit");
    past += n;
  }
  CK(cudaStreamSynchronize(st));
  res.decode_ms = ms_since(t0);
  for (FILE* f : {io.noise, io.force, io.steps})
    if (f) fclose(f);
  auto e = std::find(res.ids.begin(), res.ids.end(), cfg.end_id);
  res.reply.assign(res.ids.begin(), e);
  return res;
}
