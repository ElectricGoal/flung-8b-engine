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

QLinear Weights::linear(const std::string& name) {
  const Json& m = header_["linears"][name];
  QLinear q;
  q.N = static_cast<int>(m["N"].i()), q.K = static_cast<int>(m["K"].i()), q.bits = static_cast<int>(m["bits"].i());
  q.w = as<uint8_t>(name + ".qweight");
  if (m.has("soloq")) {
    const Json& o = m["soloq"];
    q.soloq = true, q.abits = static_cast<int>(m["abits"].i());
    if (q.abits != 4 && q.abits != 8) throw std::runtime_error(name + ": SoloQ linears need 4- or 8-bit activations");
    q.sw = as<float>(name + ".sw"), q.sign = as<float>(o["sign"].str);
    if (o.has("off")) q.off = as<float>(name + ".off");
    q.hlog = static_cast<int>(o["hlog"].i()), q.stride = o.has("stride");
    return q;
  }
  if (m.has("orbit")) {
    const Json& o = m["orbit"];
    q.orbit = true, q.abits = static_cast<int>(m["abits"].i());
    if (q.abits != 4 && q.abits != 8) throw std::runtime_error(name + ": OrbitQuant linears need 4- or 8-bit activations");
    if (q.abits == 8) {  // the codebook: 16 signed bytes
      uint8_t b[16];
      for (int i = 0; i < 16; i++) b[i] = static_cast<uint8_t>(static_cast<int>(o["lut"].arr.at(i).num));
      memcpy(&q.lut, b, 16);
    }
    q.wc = as<float2>(name + ".wc");
    if (!o["perm"].str.empty()) q.perm = as<int>(o["perm"].str);
    q.sign = as<float>(o["sign"].str);
    if (o.has("perm2")) q.perm2 = as<int>(o["perm2"].str), q.sign2 = as<float>(o["sign2"].str);
    q.hlog = static_cast<int>(o["hlog"].i()), q.step = static_cast<float>(o["step"].num);
    return q;
  }
  if (q.bits < 16) q.s = as<half>(name + ".scale"), q.m = as<half>(name + ".min");
  if (m.has("abits")) {
    q.abits = static_cast<int>(m["abits"].i()), q.rank = static_cast<int>(m["rank"].i());
    if (q.abits != 4) throw std::runtime_error(name + ": low-rank linears need 4-bit activations");
    q.inv_smooth = as<float>(name + ".inv_smooth");
    if (q.rank) q.down = as<uint8_t>(name + ".down"), q.up = as<uint8_t>(name + ".up");
    // repack in place: S takes the bytes of s, Z a quarter of those of m
    const size_t nb = static_cast<size_t>(q.K / 64) * q.N * sizeof(half);
    uint8_t* tmp = nullptr;
    CK(cudaMalloc(&tmp, nb + nb / 4));
    pack_scales_a4(q.s, q.m, tmp, reinterpret_cast<uint32_t*>(tmp + nb), q.N, q.K, nullptr);
    CK(cudaMemcpy(const_cast<half*>(q.s), tmp, nb, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(const_cast<half*>(q.m), tmp + nb, nb / 4, cudaMemcpyDeviceToDevice));
    CK(cudaFree(tmp));
    q.S = q.s, q.Z = reinterpret_cast<const uint32_t*>(q.m), q.s = q.m = nullptr;
  }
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
