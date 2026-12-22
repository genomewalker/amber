#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef AMBER_USE_OPENSSL_SHA256
#include <openssl/evp.h>
#include <memory>
#endif
namespace amber {
inline bool accelerated_file_hash=true;
struct FileHashMode {
  bool previous;
  explicit FileHashMode(bool enabled):previous(accelerated_file_hash){accelerated_file_hash=enabled;}
  ~FileHashMode(){accelerated_file_hash=previous;}
};
// Streaming SHA-256 (FIPS 180-4); provenance only, no external
// command/dependency.
class Sha256 {
  std::array<uint32_t, 8> h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::array<unsigned char, 64> block{};
  size_t used = 0;
  uint64_t bytes = 0;
  static uint32_t r(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void compress() {
    static constexpr uint32_t k[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(block[4 * i]) << 24) |
             (uint32_t(block[4 * i + 1]) << 16) |
             (uint32_t(block[4 * i + 2]) << 8) | block[4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] +
             (r(w[i - 15], 7) ^ r(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
             w[i - 7] + (r(w[i - 2], 17) ^ r(w[i - 2], 19) ^ (w[i - 2] >> 10));
    auto a = h;
    for (int i = 0; i < 64; ++i) {
      uint32_t t = a[7] + (r(a[4], 6) ^ r(a[4], 11) ^ r(a[4], 25)) +
                   ((a[4] & a[5]) ^ (~a[4] & a[6])) + k[i] + w[i];
      uint32_t u = (r(a[0], 2) ^ r(a[0], 13) ^ r(a[0], 22)) +
                   ((a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]));
      for (int j = 7; j > 0; --j)
        a[j] = a[j - 1];
      a[4] += t;
      a[0] = t + u;
    }
    for (int i = 0; i < 8; ++i)
      h[i] += a[i];
  }

public:
  void add(const char *p, size_t n) {
    bytes += n;
    for (size_t i = 0; i < n; ++i) {
      block[used++] = static_cast<unsigned char>(p[i]);
      if (used == 64) {
        compress();
        used = 0;
      }
    }
  }
  std::string finish() {
    uint64_t bits = bytes * 8;
    block[used++] = 0x80;
    if (used > 56) {
      while (used < 64)
        block[used++] = 0;
      compress();
      used = 0;
    }
    while (used < 56)
      block[used++] = 0;
    for (int i = 7; i >= 0; --i)
      block[used++] = static_cast<unsigned char>(bits >> (8 * i));
    compress();
    std::ostringstream o;
    o << std::hex << std::setfill('0');
    for (auto v : h)
      o << std::setw(8) << v;
    return o.str();
  }
};
inline std::string sha256_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot hash " + path);
#ifdef AMBER_USE_OPENSSL_SHA256
  if(accelerated_file_hash) {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!context||EVP_DigestInit_ex(context.get(),EVP_sha256(),nullptr)!=1)throw std::runtime_error("SHA256 initialization failed");
    std::array<char,65536> buffer;
    while(in){in.read(buffer.data(),buffer.size());if(EVP_DigestUpdate(context.get(),buffer.data(),in.gcount())!=1)throw std::runtime_error("SHA256 update failed");}
    if(!in.eof())throw std::runtime_error("hash read failed: "+path);
    std::array<unsigned char,EVP_MAX_MD_SIZE> digest;unsigned int n=0;
    if(EVP_DigestFinal_ex(context.get(),digest.data(),&n)!=1||n!=32)throw std::runtime_error("SHA256 finalization failed");
    std::ostringstream out;out<<std::hex<<std::setfill('0');for(unsigned int i=0;i<n;++i)out<<std::setw(2)<<int(digest[i]);return out.str();
  }
#endif
  Sha256 h;
  std::array<char, 65536> b;
  while (in) {
    in.read(b.data(), b.size());
    h.add(b.data(), in.gcount());
  }
  if (!in.eof())
    throw std::runtime_error("hash read failed: " + path);
  return h.finish();
}
inline std::string sha256_text(const std::string &s) {
  Sha256 h;
  h.add(s.data(), s.size());
  return h.finish();
}
} // namespace amber
