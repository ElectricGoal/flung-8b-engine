#include "weights.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
using File = std::unique_ptr<FILE, int (*)(FILE*)>;
File open_file(const std::string& path) {
  File f(fopen(path.c_str(), "rb"), fclose);
  if (!f) throw std::runtime_error("cannot open " + path);
  return f;
}
}  // namespace

Weights::Weights(const std::string& path, const std::function<bool(const std::string&)>& keep) : path_(path) {
  File f = open_file(path);
  char magic[8];
  uint32_t ver = 0, hlen = 0;
  if (fread(magic, 1, 8, f.get()) != 8 || memcmp(magic, "FLUNGENG", 8) != 0 || fread(&ver, 4, 1, f.get()) != 1 ||
      fread(&hlen, 4, 1, f.get()) != 1 || ver != 1)
    throw std::runtime_error("not a v1 flung engine file: " + path);
  std::string hs(hlen, '\0');
  if (fread(hs.data(), 1, hlen, f.get()) != hlen) throw std::runtime_error("truncated header");
  header_ = Json::parse(hs);
  data_start_ = (16 + hlen + 4095) / 4096 * 4096;

  for (const auto& [name, e] : header_["tensors"].obj) {
    if (!keep(name)) continue;
    off_[name] = bytes_;
    bytes_ += (e["nbytes"].i() + 255) / 256 * 256;
  }
  CK(cudaMalloc(&dev_, bytes_));
  constexpr size_t CHUNK = 64 << 20;
  void* pinned = nullptr;
  CK(cudaMallocHost(&pinned, CHUNK));
  for (const auto& [name, off] : off_) {
    const Json& e = header_["tensors"][name];
    const size_t n = e["nbytes"].i(), src = data_start_ + e["offset"].i();
    for (size_t done = 0; done < n; done += CHUNK) {
      const size_t m = std::min(CHUNK, n - done);
      if (fseeko(f.get(), static_cast<off_t>(src + done), SEEK_SET) != 0 || fread(pinned, 1, m, f.get()) != m) {
        cudaFreeHost(pinned);
        throw std::runtime_error("read failed: " + name);
      }
      CK(cudaMemcpy(static_cast<uint8_t*>(dev_) + off + done, pinned, m, cudaMemcpyHostToDevice));
    }
  }
  CK(cudaFreeHost(pinned));
}

Weights::~Weights() { cudaFree(dev_); }

const void* Weights::ptr(const std::string& name) const {
  auto it = off_.find(name);
  if (it == off_.end()) throw std::runtime_error("missing tensor " + name);
  return static_cast<const uint8_t*>(dev_) + it->second;
}

QLinear Weights::linear(const std::string& name) const {
  const Json& m = header_["linears"][name];
  QLinear q;
  q.N = static_cast<int>(m["N"].i()), q.K = static_cast<int>(m["K"].i()), q.bits = static_cast<int>(m["bits"].i());
  q.w = as<uint8_t>(name + ".qweight");
  if (q.bits < 16) q.s = as<half>(name + ".scale"), q.m = as<half>(name + ".min");
  return q;
}

std::vector<double> Weights::read_host_f64(const std::string& name) const {
  const Json& e = header_["tensors"][name];
  std::vector<double> out(e["nbytes"].i() / 8);
  File f = open_file(path_);
  if (fseeko(f.get(), static_cast<off_t>(data_start_ + e["offset"].i()), SEEK_SET) != 0 ||
      fread(out.data(), 8, out.size(), f.get()) != out.size())
    throw std::runtime_error("read failed: " + name);
  return out;
}
