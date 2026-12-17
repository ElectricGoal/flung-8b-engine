// Model-agnostic runtime after WeaveLayer (arXiv 2612.03253, sections 3.3-3.5).
//
// A model is plain code: a flat sequence of `rt.op<T>(id, params...)(inputs...)` calls (the code is the IR).
// - Init by one forward (3.4): the first call of each op id constructs the Op (buffers, autotuning). The model runs
//   one eager forward at its largest input, then calls freeze(): every buffer is zeroed and further growth or new
//   ops are refused, so later calls reuse fixed addresses.
// - Region markers (3.5): region_begin/region_end wrap a span of op calls in a CUDA graph (captured on first use
//   after freeze, replayed after that). fork/fork_end/wait run ops on a named side stream and join it back.
// - FLUNG_TRACE=file writes the dataflow graph recorded during the init forward: one line per op call.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"

namespace rt {

struct Tensor {
  std::string name;
  void* p = nullptr;
  size_t bytes = 0;
  int parts = 1;          // split-K: partial sums stacked along the leading dim
  bool constant = false;  // uploaded once, never zeroed
  template <class T>
  T* as() const { return static_cast<T*>(p); }
};

class Runtime;

class Op {
 public:
  Op(Runtime& rt, std::string kind) : rt_(rt), kind_(std::move(kind)) {}
  virtual ~Op() = default;
  Op(const Op&) = delete;
  Op& operator=(const Op&) = delete;
  const std::string& id() const { return id_; }
  const std::string& kind() const { return kind_; }

 protected:
  cudaStream_t stream() const;
  // Call after launching: records this call in the init trace and, when profiling, an event.
  void done(std::initializer_list<const Tensor*> in, std::initializer_list<const Tensor*> out);
  Runtime& rt_;

 private:
  friend class Runtime;
  std::string kind_, id_;
};

class Runtime {
 public:
  Runtime();
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  template <class T, class... A>
  T& op(const std::string& id, A&&... args) {
    if (auto it = ops_.find(id); it != ops_.end()) {
      if (auto* t = dynamic_cast<T*>(it->second.get())) return *t;
      throw std::runtime_error("op id reused with another type: " + id);
    }
    if (frozen_) throw std::runtime_error("op built after init: " + id);
    auto o = std::make_unique<T>(*this, std::forward<A>(args)...);
    o->id_ = id;
    T& r = *o;
    ops_.emplace(id, std::move(o));
    return r;
  }

  Tensor& buf(const std::string& name, size_t bytes);  // named device buffer, zeroed; grows only before freeze()
  Tensor& get(const std::string& name);                 // an existing buffer
  Tensor& constant(const std::string& name, const void* host, size_t bytes);
  void freeze();  // end of the init forward
  bool frozen() const { return frozen_; }

  cudaStream_t main_stream() const { return main_; }
  cudaStream_t stream() const { return cur_; }

  // `if (rt.region_begin("x")) { ...ops...; rt.region_end(); }`: false means the cached graph was launched.
  // eager = true runs the body without a graph (profiling, dumps). Before freeze() regions always run eagerly.
  bool region_begin(const std::string& name, bool eager = false);
  void region_end();
  void fork(const std::string& name);  // later ops run on side stream `name`, after the work queued so far
  void fork_end();                     // back to the main stream; the side stream keeps running
  void wait(const std::string& name);  // main stream waits for the side stream's work up to its fork_end

  void profile_begin();  // eager span timed per op (main stream only)
  void profile_end();
  void set_probe(FILE* f) { probe_ = f; }
  bool probing() const { return probe_ != nullptr; }
  void probe(const Tensor& t, size_t bytes);  // debug dump; never inside a captured graph

 private:
  friend class Op;
  void record(const Op& op, std::initializer_list<const Tensor*> in, std::initializer_list<const Tensor*> out);
  void trace(const std::string& line);

  struct Side {
    cudaStream_t st = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
  };
  enum class Mode { none, eager, capture };

  std::map<std::string, std::unique_ptr<Op>> ops_;
  std::map<std::string, Tensor> bufs_;
  std::map<std::string, cudaGraphExec_t> graphs_;
  std::map<std::string, Side> sides_;
  bool frozen_ = false;
  cudaStream_t main_ = nullptr, cur_ = nullptr;
  std::string region_;
  Mode mode_ = Mode::none;
  FILE* trace_ = nullptr;
  FILE* probe_ = nullptr;
  bool profiling_ = false;
  std::vector<std::pair<std::string, cudaEvent_t>> marks_;
  std::map<std::string, double> prof_ms_;
  int prof_n_ = 0;
};

}  // namespace rt
