#pragma once
// Custom columnar evidence format. No Parquet/Arrow dependency.
#include "all_genotype_likelihood.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <zlib.h>
namespace amber::genotypes::binary {
static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
                  std::numeric_limits<float>::is_iec559 &&
                  std::numeric_limits<double>::is_iec559,
              "IEEE754 binary32/binary64 required");
using Bytes = std::vector<unsigned char>;
inline constexpr const char *schema =
    "pos:u32;offset:u64;P_A:f32;P_C:f32;P_G:f32;P_T:f32;flags:u8;base:0..1;end:"
    "2..3;reverse:4;role:5..6;unknown3p:7";
struct Contig {
  std::string name;
  uint64_t length;
};
struct Header {
  std::string reference_sha, bam_sha, provenance;
  Policy policy;
  std::vector<Contig> contigs;
};
struct Observation {
  std::array<float, 4> probability;
  uint8_t flags;
};
struct Row {
  uint32_t contig = 0, pos = 0;
  std::vector<Observation> observations;
};
struct Chunk {
  uint32_t contig = 0;
  uint64_t offset = 0, length = 0, rows = 0, observations = 0;
  uint32_t first = 0, last = 0, checksum = 0;
};
inline void put(Bytes &b, uint64_t value, int n) {
  for (int i = 0; i < n; ++i)
    b.push_back(static_cast<unsigned char>(value >> (8 * i)));
}
inline uint64_t get(const Bytes &b, size_t &at, int n) {
  if (at > b.size() || size_t(n) > b.size() - at)
    throw std::runtime_error("truncated genotype binary");
  uint64_t v = 0;
  for (int i = 0; i < n; ++i)
    v |= uint64_t(b[at++]) << (8 * i);
  return v;
}
inline void put_text(Bytes &b, const std::string &s) {
  if (s.size() > UINT32_MAX)
    throw std::runtime_error("binary text too long");
  put(b, s.size(), 4);
  b.insert(b.end(), s.begin(), s.end());
}
inline std::string get_text(const Bytes &b, size_t &at) {
  auto n = get(b, at, 4);
  if (n > b.size() - at)
    throw std::runtime_error("truncated binary text");
  std::string s(b.begin() + at, b.begin() + at + n);
  at += n;
  return s;
}
inline void put_double(Bytes &b, double d) {
  uint64_t bits;
  std::memcpy(&bits, &d, 8);
  put(b, bits, 8);
}
inline double get_double(const Bytes &b, size_t &at) {
  auto bits = get(b, at, 8);
  double d;
  std::memcpy(&d, &bits, 8);
  return d;
}
inline uint32_t crc(const Bytes &b) {
  uLong value = crc32(0L, Z_NULL, 0);
  size_t at = 0;
  while (at < b.size()) {
    auto n = std::min<size_t>(b.size() - at, 1 << 20);
    value = crc32(value, b.data() + at, n);
    at += n;
  }
  return value;
}
inline void write(std::ostream &out, const Bytes &b) {
  out.write(reinterpret_cast<const char *>(b.data()), b.size());
}
inline Bytes read(std::istream &in, uint64_t n) {
  if (n > uint64_t(std::numeric_limits<size_t>::max()))
    throw std::runtime_error("binary size overflow");
  Bytes b(static_cast<size_t>(n));
  if (n && !in.read(reinterpret_cast<char *>(b.data()), n))
    throw std::runtime_error("truncated genotype evidence file");
  return b;
}
inline bool hash_valid(const std::string &s) {
  return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
inline void validate(const Header &h) {
  if (!hash_valid(h.reference_sha) || !hash_valid(h.bam_sha) ||
      h.policy.min_depth < 3 || !std::isfinite(h.policy.min_posterior) ||
      h.policy.min_posterior < .99 || h.policy.min_posterior > 1 ||
      !h.policy.mixed_depth || !std::isfinite(h.policy.minor) ||
      h.policy.minor <= 0 || h.policy.minor > .5 ||
      (h.policy.interior_veto!="off" && h.policy.interior_veto!="raw-ctga" && h.policy.interior_veto!="ta") || h.contigs.size() > UINT32_MAX)
    throw std::runtime_error("invalid binary genotype metadata");
  std::vector<std::string> names;
  for (const auto &c : h.contigs) {
    if (c.name.empty() || !c.length || c.length > UINT32_MAX)
      throw std::runtime_error("invalid binary contig");
    names.push_back(c.name);
  }
  std::sort(names.begin(), names.end());
  if (std::adjacent_find(names.begin(), names.end()) != names.end())
    throw std::runtime_error("duplicate binary contig");
}
inline Bytes encode(const Header &h) {
  validate(h);
  Bytes b;
  put(b, 2, 4);
  put_text(b, schema);
  put_text(b, h.reference_sha);
  put_text(b, h.bam_sha);
  put_text(b, h.provenance);
  put(b, h.policy.min_depth, 4);
  put_double(b, h.policy.min_posterior);
  put(b, h.policy.mixed, 1);
  put(b, h.policy.mixed_depth, 8);
  put_double(b, h.policy.minor);
  put_text(b, h.policy.interior_veto);
  put(b, h.contigs.size(), 4);
  for (const auto &c : h.contigs) {
    put_text(b, c.name);
    put(b, c.length, 8);
  }
  return b;
}
inline Header decode(const Bytes &b) {
  size_t at = 0;
  auto version = get(b, at, 4);
  if ((version != 1 && version != 2) || get_text(b, at) != schema)
    throw std::runtime_error("unsupported genotype binary schema");
  Header h;
  h.reference_sha = get_text(b, at);
  h.bam_sha = get_text(b, at);
  h.provenance = get_text(b, at);
  h.policy.min_depth = get(b, at, 4);
  h.policy.min_posterior = get_double(b, at);
  auto mixed = get(b, at, 1);
  if (mixed > 1)
    throw std::runtime_error("invalid binary policy");
  h.policy.mixed = mixed;
  h.policy.mixed_depth = get(b, at, 8);
  h.policy.minor = get_double(b, at);
  if(version >= 2) h.policy.interior_veto = get_text(b, at);
  auto n = get(b, at, 4);
  if (n > (b.size() - at) / 12)
    throw std::runtime_error("invalid contig dictionary size");
  for (uint64_t i = 0; i < n; ++i) {
    auto name = get_text(b, at);
    h.contigs.push_back({name, get(b, at, 8)});
  }
  if (at != b.size())
    throw std::runtime_error("extra binary header fields");
  validate(h);
  return h;
}
inline uint64_t chunk_size(uint64_t rows, uint64_t n) {
  if (rows > (UINT64_MAX - 8) / 12 || n > (UINT64_MAX - 12 * rows - 8) / 17)
    throw std::runtime_error("binary chunk overflow");
  return rows * 4 + (rows + 1) * 8 + n * 17;
}
class Writer {
  std::ofstream out;
  Header header;
  std::vector<Chunk> chunks;
  std::vector<uint32_t> positions;
  std::vector<uint64_t> offsets{0};
  std::array<std::vector<float>, 4> probabilities;
  std::vector<uint8_t> flags;
  uint32_t contig = 0, last_contig = 0, last_pos = 0;
  bool any = false, closed = false;

public:
  explicit Writer(const std::filesystem::path &path, Header h)
      : header(std::move(h)) {
    if (std::filesystem::exists(path))
      throw std::runtime_error("evidence output exists");
    out.open(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    auto b = encode(header);
    if (b.size() > 64 * 1024 * 1024)
      throw std::runtime_error("binary header exceeds schema limit");
    out.write("AMBGTC01", 8);
    Bytes size;
    put(size, b.size(), 8);
    write(out, size);
    write(out, b);
    Bytes check;
    put(check, crc(b), 4);
    write(out, check);
  }
  const Header &metadata() const { return header; }
  void flush() {
    if (positions.empty())
      return;
    Bytes b;
    b.reserve(chunk_size(positions.size(), flags.size()));
    for (auto p : positions)
      put(b, p, 4);
    for (auto p : offsets)
      put(b, p, 8);
    for (const auto &column : probabilities)
      for (float p : column) {
        uint32_t bits;
        std::memcpy(&bits, &p, 4);
        put(b, bits, 4);
      }
    b.insert(b.end(), flags.begin(), flags.end());
    Chunk c{
        contig,       uint64_t(out.tellp()), b.size(),         positions.size(),
        flags.size(), positions.front(),     positions.back(), crc(b)};
    write(out, b);
    chunks.push_back(c);
    positions.clear();
    offsets.assign(1, 0);
    for (auto &column : probabilities)
      column.clear();
    flags.clear();
  }
  void append(const Row &row) {
    if (closed || row.contig >= header.contigs.size() ||
        row.pos >= header.contigs[row.contig].length ||
        (any && (row.contig < last_contig ||
                 (row.contig == last_contig && row.pos <= last_pos))))
      throw std::runtime_error("unordered/out-of-range genotype evidence");
    if (!positions.empty() &&
        (row.contig != contig || positions.size() >= 4096 ||
         flags.size() + row.observations.size() > 1048576))
      flush();
    contig = row.contig;
    positions.push_back(row.pos);
    for (const auto &o : row.observations) {
      for (int g = 0; g < 4; ++g) {
        float p = o.probability[g];
        if (!std::isfinite(p) || p < 0 || p > 1)
          throw std::runtime_error("invalid binary emission");
        probabilities[g].push_back(p);
      }
      flags.push_back(o.flags);
    }
    offsets.push_back(flags.size());
    last_contig = row.contig;
    last_pos = row.pos;
    any = true;
  }
  // Sorted contig merge can copy already checksummed column chunks unchanged.
  void copy(const Chunk &source, const Bytes &data) {
    flush();
    if (closed || source.contig >= header.contigs.size() ||
        source.last >= header.contigs[source.contig].length || !source.rows ||
        source.first > source.last || data.size() != source.length ||
        source.length != chunk_size(source.rows, source.observations) ||
        crc(data) != source.checksum ||
        (any && (source.contig < last_contig ||
                 (source.contig == last_contig && source.first <= last_pos))))
      throw std::runtime_error("invalid copied evidence chunk");
    auto c = source;
    c.offset = uint64_t(out.tellp());
    write(out, data);
    chunks.push_back(c);
    any = true;
    last_contig = c.contig;
    last_pos = c.last;
  }
  void close() {
    if (closed)
      return;
    flush();
    auto footer = uint64_t(out.tellp());
    Bytes index;
    put(index, chunks.size(), 8);
    for (const auto &c : chunks) {
      put(index, c.contig, 4);
      put(index, c.offset, 8);
      put(index, c.length, 8);
      put(index, c.rows, 8);
      put(index, c.observations, 8);
      put(index, c.first, 4);
      put(index, c.last, 4);
      put(index, c.checksum, 4);
    }
    out.write("AMBGTF01", 8);
    write(out, index);
    Bytes tail;
    put(tail, crc(index), 4);
    put(tail, footer, 8);
    write(out, tail);
    out.write("AMBGTEND", 8);
    out.close();
    closed = true;
  }
};
class Reader {
  std::ifstream in;
  uint64_t file_size = 0, data_start = 0, footer = 0;
  Header header;
  std::vector<Chunk> chunks;
  Bytes loaded;
  size_t chunk_index = 0, row_index = 0;
  bool have = false;

public:
  explicit Reader(const std::filesystem::path &path) {
    in.open(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open binary evidence");
    in.seekg(0, std::ios::end);
    file_size = in.tellg();
    if (file_size < 44)
      throw std::runtime_error("truncated binary evidence");
    in.seekg(0);
    auto magic = read(in, 8);
    if (std::string(magic.begin(), magic.end()) != "AMBGTC01")
      throw std::runtime_error("bad genotype binary magic");
    auto length = read(in, 8);
    size_t at = 0;
    auto n = get(length, at, 8);
    if (n > file_size - 40 || n > 64 * 1024 * 1024)
      throw std::runtime_error("invalid binary header size");
    auto b = read(in, n);
    auto sum = read(in, 4);
    at = 0;
    if (get(sum, at, 4) != crc(b))
      throw std::runtime_error("binary header checksum mismatch");
    header = decode(b);
    data_start = in.tellg();
    in.seekg(file_size - 16);
    auto trailer = read(in, 16);
    at = 0;
    footer = get(trailer, at, 8);
    if (std::string(trailer.begin() + 8, trailer.end()) != "AMBGTEND" ||
        footer < data_start || footer > file_size - 36)
      throw std::runtime_error("bad genotype binary footer");
    in.seekg(footer);
    magic = read(in, 8);
    if (std::string(magic.begin(), magic.end()) != "AMBGTF01")
      throw std::runtime_error("missing binary index");
    auto bytes = read(in, file_size - footer - 28);
    sum = read(in, 4);
    at = 0;
    if (get(sum, at, 4) != crc(bytes))
      throw std::runtime_error("binary index checksum mismatch");
    at = 0;
    n = get(bytes, at, 8);
    if (n != (bytes.size() - 8) / 48 || (bytes.size() - 8) % 48)
      throw std::runtime_error("invalid binary index size");
    uint64_t end = data_start;
    for (uint64_t i = 0; i < n; ++i) {
      Chunk c;
      c.contig = get(bytes, at, 4);
      c.offset = get(bytes, at, 8);
      c.length = get(bytes, at, 8);
      c.rows = get(bytes, at, 8);
      c.observations = get(bytes, at, 8);
      c.first = get(bytes, at, 4);
      c.last = get(bytes, at, 4);
      c.checksum = get(bytes, at, 4);
      if (c.contig >= header.contigs.size() || !c.rows || c.first > c.last ||
          c.last >= header.contigs[c.contig].length || c.offset != end ||
          c.offset > footer || c.length > footer - c.offset ||
          c.length != chunk_size(c.rows, c.observations) ||
          (!chunks.empty() && (c.contig < chunks.back().contig ||
                               (c.contig == chunks.back().contig &&
                                c.first <= chunks.back().last))))
        throw std::runtime_error("invalid binary chunk index");
      end = c.offset + c.length;
      chunks.push_back(c);
    }
    if (end != footer)
      throw std::runtime_error("unindexed binary bytes");
  }
  const Header &metadata() const { return header; }
  const std::vector<Chunk> &index() const { return chunks; }
  void seek_contig(uint32_t contig) {
    chunk_index=std::lower_bound(chunks.begin(),chunks.end(),contig,
      [](const Chunk& c,uint32_t id){return c.contig<id;})-chunks.begin();
    row_index=0;have=false;loaded.clear();in.clear();
  }
  Bytes raw(size_t index) {
    const auto &c = chunks.at(index);
    in.seekg(c.offset);
    auto b = read(in, c.length);
    if (crc(b) != c.checksum)
      throw std::runtime_error("binary chunk checksum mismatch");
    return b;
  }
  bool next(Row &row) {
    if (chunk_index >= chunks.size())
      return false;
    const auto &c = chunks[chunk_index];
    if (!have) {
      loaded = raw(chunk_index);
      row_index = 0;
      have = true;
    }
    size_t at = row_index * 4;
    row.contig = c.contig;
    row.pos = get(loaded, at, 4);
    if ((row_index == 0 && row.pos != c.first) ||
        (row_index + 1 == c.rows && row.pos != c.last) || row.pos < c.first ||
        row.pos > c.last || (row_index && row.pos <= ([&] {
                                            size_t p = (row_index - 1) * 4;
                                            return get(loaded, p, 4);
                                          }())))
      throw std::runtime_error("invalid binary position column");
    at = c.rows * 4 + row_index * 8;
    auto begin = get(loaded, at, 8), end = get(loaded, at, 8);
    if (begin > end || end > c.observations || (row_index == 0 && begin != 0) ||
        (row_index + 1 == c.rows && end != c.observations))
      throw std::runtime_error("invalid binary observation offsets");
    row.observations.resize(end - begin);
    auto base = c.rows * 4 + (c.rows + 1) * 8;
    for (uint64_t i = begin; i < end; ++i) {
      auto &o = row.observations[i - begin];
      for (int g = 0; g < 4; ++g) {
        at = base + (g * c.observations + i) * 4;
        uint32_t bits = get(loaded, at, 4);
        std::memcpy(&o.probability[g], &bits, 4);
        if (!std::isfinite(o.probability[g]) || o.probability[g] < 0 ||
            o.probability[g] > 1)
          throw std::runtime_error("invalid binary probability column");
      }
      at = base + 16 * c.observations + i;
      o.flags = get(loaded, at, 1);
    }
    if (++row_index == c.rows) {
      ++chunk_index;
      have = false;
    }
    return true;
  }
};
} // namespace amber::genotypes::binary
