#include "runtime.h"

#include <cctype>
#include <cstdlib>

namespace rt {

cudaStream_t Op::stream() const { return rt_.stream(); }

void Op::done(std::initializer_list<const Tensor*> in, std::initializer_list<const Tensor*> out) {
  rt_.record(*this, in, out);
}

Runtime::Runtime() {
  CK(cudaStreamCreateWithFlags(&main_, cudaStreamNonBlocking));
  cur_ = main_;
  if (const char* path = getenv("FLUNG_TRACE")) {
    trace_ = fopen(path, "w");
    if (!trace_) throw std::runtime_error(std::string("cannot write ") + path);
  }
}

Runtime::~Runtime() {
  if (prof_n_) {
    double tot = 0;
    for (auto& [k, v] : prof_ms_) tot += v;
    fprintf(stderr, "profile over %d spans (ungraphed), per span:\n", prof_n_);
    for (auto& [k, v] : prof_ms_) fprintf(stderr, "  %-14s %7.3f ms  %5.1f%%\n", k.c_str(), v / prof_n_, 100 * v / tot);
    fprintf(stderr, "  %-14s %7.3f ms\n", "total", tot / prof_n_);
  }
  if (trace_) fclose(trace_);
  ops_.clear();
  for (auto& [n, g] : graphs_) cudaGraphExecDestroy(g);
  for (auto& [n, t] : bufs_) cudaFree(t.p);
  for (auto& [n, s] : sides_) cudaEventDestroy(s.fork), cudaEventDestroy(s.join), cudaStreamDestroy(s.st);
  cudaStreamDestroy(main_);
}

Tensor& Runtime::buf(const std::string& name, size_t bytes) {
  Tensor& t = bufs_[name];
  if (t.bytes >= bytes) return t;
  if (frozen_) throw std::runtime_error("buffer " + name + " grown after init");
  if (t.constant) throw std::runtime_error("constant " + name + " used as a buffer");
  CK(cudaDeviceSynchronize());  // init only: earlier launches may still use the old allocation
  if (t.p) CK(cudaFree(t.p));
  t.name = name;
  CK(cudaMalloc(&t.p, bytes));
  CK(cudaMemset(t.p, 0, bytes));
  t.bytes = bytes;
  return t;
}

Tensor& Runtime::get(const std::string& name) {
  auto it = bufs_.find(name);
  if (it == bufs_.end()) throw std::runtime_error("no buffer " + name);
  return it->second;
}

Tensor& Runtime::constant(const std::string& name, const void* host, size_t bytes) {
  if (bufs_.count(name)) throw std::runtime_error("constant " + name + " defined twice");
  Tensor& t = bufs_[name];
  t.name = name, t.bytes = bytes, t.constant = true;
  CK(cudaMalloc(&t.p, bytes));
  CK(cudaMemcpy(t.p, host, bytes, cudaMemcpyHostToDevice));
  return t;
}

void Runtime::freeze() {
  CK(cudaDeviceSynchronize());
  for (auto& [n, t] : bufs_)
    if (!t.constant) CK(cudaMemset(t.p, 0, t.bytes));  // the init forward ran on dummy inputs
  CK(cudaDeviceSynchronize());
  frozen_ = true;
  if (trace_) fclose(trace_), trace_ = nullptr;
}

bool Runtime::region_begin(const std::string& name, bool eager) {
  if (mode_ != Mode::none) throw std::runtime_error("region " + name + " nested in " + region_);
  if (!frozen_ || eager || probe_) {
    region_ = name, mode_ = Mode::eager;
    trace("region " + name + " {");
    return true;
  }
  auto it = graphs_.find(name);
  if (it != graphs_.end()) {
    CK(cudaGraphLaunch(it->second, main_));
    return false;
  }
  region_ = name, mode_ = Mode::capture;
  CK(cudaStreamBeginCapture(main_, cudaStreamCaptureModeThreadLocal));
  return true;
}

void Runtime::region_end() {
  if (mode_ == Mode::none) throw std::runtime_error("region_end without region_begin");
  if (cur_ != main_) throw std::runtime_error("region " + region_ + " ends inside a fork");
  if (mode_ == Mode::capture) {
    cudaGraph_t g;
    CK(cudaStreamEndCapture(main_, &g));
    cudaGraphExec_t& ex = graphs_[region_];
    CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphDestroy(g));
    CK(cudaGraphLaunch(ex, main_));
  } else {
    trace("}");
  }
  mode_ = Mode::none;
  region_.clear();
}

void Runtime::fork(const std::string& name) {
  if (cur_ != main_) throw std::runtime_error("fork " + name + " inside another fork");
  Side& s = sides_[name];
  if (!s.st) {
    CK(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&s.fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.join, cudaEventDisableTiming));
  }
  CK(cudaEventRecord(s.fork, main_));
  CK(cudaStreamWaitEvent(s.st, s.fork, 0));
  cur_ = s.st;
  trace("fork " + name + " {");
}

void Runtime::fork_end() {
  for (auto& [n, s] : sides_)
    if (s.st == cur_) {
      CK(cudaEventRecord(s.join, cur_));
      cur_ = main_;
      trace("}");
      return;
    }
  throw std::runtime_error("fork_end outside a fork");
}

void Runtime::wait(const std::string& name) {
  auto it = sides_.find(name);
  if (it == sides_.end()) throw std::runtime_error("wait on unknown stream " + name);
  CK(cudaStreamWaitEvent(main_, it->second.join, 0));
  trace("wait " + name);
}

void Runtime::profile_begin() {
  profiling_ = true;
  cudaEvent_t e;
  CK(cudaEventCreate(&e));
  CK(cudaEventRecord(e, main_));
  marks_.push_back({"start", e});
}

void Runtime::profile_end() {
  profiling_ = false;
  CK(cudaStreamSynchronize(main_));
  for (size_t i = 1; i < marks_.size(); i++) {
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, marks_[i - 1].second, marks_[i].second));
    prof_ms_[marks_[i].first] += ms;
  }
  for (auto& m : marks_) CK(cudaEventDestroy(m.second));
  marks_.clear();
  prof_n_++;
}

void Runtime::probe(const Tensor& t, size_t bytes) {
  if (!probe_) return;
  std::vector<char> host(bytes);
  CK(cudaMemcpyAsync(host.data(), t.p, bytes, cudaMemcpyDeviceToHost, main_));
  CK(cudaStreamSynchronize(main_));
  fwrite(host.data(), 1, bytes, probe_);
}

namespace {
// "l12.qkv" -> "qkv": per-layer ops share one profile row
std::string profile_key(const std::string& id) {
  size_t i = 0;
  if (!id.empty() && id[0] == 'l') {
    i = 1;
    while (i < id.size() && isdigit(static_cast<unsigned char>(id[i]))) i++;
    if (i > 1 && i < id.size() && id[i] == '.') return id.substr(i + 1);
  }
  return id;
}
}  // namespace

void Runtime::record(const Op& op, std::initializer_list<const Tensor*> in, std::initializer_list<const Tensor*> out) {
  if (profiling_ && cur_ == main_) {
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, main_));
    marks_.push_back({profile_key(op.id()), e});
  }
  if (!trace_ || frozen_) return;
  std::string line = op.id() + "  " + op.kind() + "  in=[";
  for (const Tensor* t : in) line += (line.back() == '[' ? "" : ",") + t->name;
  line += "]  out=[";
  for (const Tensor* t : out) line += (line.back() == '[' ? "" : ",") + t->name;
  trace(line + "]");
}

void Runtime::trace(const std::string& line) {
  if (trace_ && !frozen_) fprintf(trace_, "%s\n", line.c_str());
}

}  // namespace rt
