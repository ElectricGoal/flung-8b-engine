// FLUNGENG v1 engine file: JSON header (config, tensors, linears) + 4 KiB-aligned tensor data.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "common.h"
#include "json.h"

class Weights {
 public:
  // Tensors for which keep(name) is true are loaded into one device buffer; the rest stay on disk (read_host).
  Weights(const std::string& path, const std::function<bool(const std::string&)>& keep);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  const Json& config() const { return header_["config"]; }
  bool has(const std::string& name) const { return header_["tensors"].has(name); }
  const void* ptr(const std::string& name) const;
  template <class T>
  const T* as(const std::string& name) const { return static_cast<const T*>(ptr(name)); }
  QLinear linear(const std::string& name);  // once per name: repacks W4A4 scales in place
  std::vector<double> read_host_f64(const std::string& name) const;
  size_t bytes() const { return bytes_; }

 private:
  std::string path_;
  Json header_;
  size_t data_start_ = 0, bytes_ = 0;
  void* dev_ = nullptr;
  std::map<std::string, size_t> off_;
};
