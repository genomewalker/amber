#pragma once
#include "../util/sha256.h"
#include "damage_profile.h"
#include "sequence_utils.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <htslib/sam.h>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>

namespace amber::profiles {
namespace fs = std::filesystem;
struct Context {
  std::string library, sample, reference_sha, source_bam_sha, pool_sha;
  std::map<std::string, std::string> filters;
};
struct Request {
  Context context;
  fs::path input;
  std::string expected_sha;
  bool write = false;
  const DamageAnalysis *shared_model = nullptr;
};
inline std::string hash(const std::string &s) {
  if (s.size() != 64 || !std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isxdigit(c);
      }))
    throw std::runtime_error("invalid damage-profile SHA256");
  std::string out = s;
  for (char &c : out)
    c = std::tolower(static_cast<unsigned char>(c));
  return out;
}
inline std::string number(double d) {
  std::ostringstream s;
  s << std::setprecision(17) << d;
  return s.str();
}
inline std::string hex(const std::string &s) {
  const char *d = "0123456789abcdef";
  std::string out;
  for (unsigned char c : s) {
    out += d[c >> 4];
    out += d[c & 15];
  }
  return out;
}
inline std::string unhex(const std::string &s) {
  if (s.size() % 2)
    throw std::runtime_error("invalid profile text encoding");
  std::string out;
  for (size_t i = 0; i < s.size(); i += 2) {
    auto digit = [](char c) -> int {
      if (c >= '0' && c <= '9')
        return c - '0';
      if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
      throw std::runtime_error("invalid profile text encoding");
    };
    out += char(16 * digit(s[i]) + digit(s[i + 1]));
  }
  return out;
}
inline uint64_t integer(const std::string &s) {
  size_t n = 0;
  if (s.empty() || s[0] == '-')
    throw std::runtime_error("invalid profile integer");
  auto v = std::stoull(s, &n);
  if (n != s.size())
    throw std::runtime_error("invalid profile integer");
  return v;
}
inline double real(const std::string &s) {
  size_t n = 0;
  auto v = std::stod(s, &n);
  if (n != s.size() || !std::isfinite(v))
    throw std::runtime_error("invalid/nonfinite profile number");
  return v;
}
inline std::vector<std::string> fields(const std::string &s) {
  std::vector<std::string> out;
  std::istringstream in(s);
  std::string value;
  while (std::getline(in, value, '\t'))
    out.push_back(value);
  return out;
}
inline std::map<std::string, std::string> metadata(const Context &c) {
  auto out = c.filters;
  std::map<std::string, std::string> all;
  for (const auto &[k, v] : out)
    all["filter." + k] = v;
  all["schema"] = "AMBER_library_damage_v1";
  all["library"] = c.library;
  all["sample"] = c.sample;
  all["reference_sha256"] = c.reference_sha;
  all["source_bam_sha256"] = c.source_bam_sha;
  all["filtered_pool_sha256"] = c.pool_sha;
  return all;
}
inline void valid_curve(const DamageCurveParams &c) {
  for (auto v : {c.amplitude, c.amplitude_se, c.lambda, c.lambda_se, c.baseline,
                 c.baseline_se, c.concentration})
    if (!std::isfinite(v) || v < 0)
      throw std::runtime_error("invalid damage curve");
  if (c.amplitude > 1 || c.baseline > 1 || c.lambda <= 0 ||
      c.concentration <= 0)
    throw std::runtime_error("invalid damage curve range");
}
inline void write(const fs::path &path, const Context &context,
                  const DamageAnalysis &a) {
  auto values = metadata(context);
  const auto &m = a.global_model;
  values["library_type"] = a.library_type;
  values["calibrated_error_rate"] = number(a.calibrated_error_rate);
  values["error_rate_se"] = number(a.error_rate_se);
  values["p_ancient"] = number(m.p_ancient);
  values["log_bf"] = number(m.log_bf);
  values["classification"] = std::to_string(int(m.classification));
  values["significant"] = std::to_string(m.is_significant);
  values["reason_hex"] = hex(m.significance_reason);
  values["total_obs"] = std::to_string(m.total_obs);
  values["coverage"] = number(m.effective_coverage);
  values["r_squared"] = number(m.fit_r_squared);
  values["evidence_strength"] = number(m.evidence_strength);
  for (auto item :
       {std::make_pair("5p", &m.curve_5p), std::make_pair("3p", &m.curve_3p)}) {
    valid_curve(*item.second);
    const auto &c = *item.second;
    std::string p = std::string("curve.") + item.first + ".";
    values[p + "amplitude"] = number(c.amplitude);
    values[p + "amplitude_se"] = number(c.amplitude_se);
    values[p + "lambda"] = number(c.lambda);
    values[p + "lambda_se"] = number(c.lambda_se);
    values[p + "baseline"] = number(c.baseline);
    values[p + "baseline_se"] = number(c.baseline_se);
    values[p + "concentration"] = number(c.concentration);
  }
  values["stats5_count"] = std::to_string(m.stats_5p.size());
  values["stats3_count"] = std::to_string(m.stats_3p.size());
  uint64_t entry_count = 0;
  for (const auto &[name, entries] : a.profile.per_contig)
    entry_count += entries.size();
  values["entry_count"] = std::to_string(entry_count);
  std::ofstream out(path);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(17);
  for (const auto &[key, value] : values) {
    if (value.find_first_of("\t\r\n") != std::string::npos)
      throw std::runtime_error("invalid profile metadata text");
    out << key << '\t' << value << '\n';
  }
  for (auto item : {std::make_pair("stats5", &m.stats_5p),
                    std::make_pair("stats3", &m.stats_3p)})
    for (const auto &p : *item.second)
      out << item.first << '\t' << p.position << '\t' << p.n_opportunities
          << '\t' << p.n_mismatches << '\t' << p.rate << '\t' << p.ci_lower
          << '\t' << p.ci_upper << '\n';
  std::set<std::string> contigs;
  for (const auto &[name, entries] : a.profile.per_contig)
    contigs.insert(name);
  for (const auto &name : contigs)
    for (const auto &p : a.profile.per_contig.at(name))
      out << "entry\t" << hex(name) << '\t' << p.pos << '\t' << p.c_to_t << '\t'
          << p.a_to_g << '\t' << p.g_to_a << '\t' << p.t_to_c << '\t' << p.total
          << '\t' << p.countA << '\t' << p.countC << '\t' << p.countG << '\t'
          << p.countT << '\n';
  out << "end\t1\n";
  out.close();
  auto digest = sha256_file(path.string());
  std::ofstream sidecar(path.string() + ".sha256");
  sidecar.exceptions(std::ios::badbit | std::ios::failbit);
  sidecar << digest << "  " << path.filename().string() << '\n';
  sidecar.close();
}
inline DamageAnalysis load(const fs::path &path,
                           const std::string &expected_hash,
                           const Context &expected) {
  if (sha256_file(path.string()) != hash(expected_hash))
    throw std::runtime_error("damage-profile hash mismatch: " +
                             expected.library);
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open damage profile");
  std::map<std::string, std::string> values;
  DamageAnalysis a;
  std::string line;
  bool ended = false;
  while (std::getline(in, line)) {
    if (ended)
      throw std::runtime_error("extra damage profile records");
    auto f = fields(line);
    if (!line.empty() && line.back() == '\t')
      f.push_back("");
    if (f.size() == 2 && f[0] == "end") {
      if (f[1] != "1")
        throw std::runtime_error("invalid profile terminator");
      ended = true;
      continue;
    }
    if (!f.empty() && (f[0] == "stats5" || f[0] == "stats3")) {
      if (f.size() != 7)
        throw std::runtime_error("invalid profile stats");
      PositionDamageStats p;
      auto pos = integer(f[1]);
      if (!pos || pos > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("invalid profile position");
      p.position = int(pos);
      p.n_opportunities = integer(f[2]);
      p.n_mismatches = integer(f[3]);
      if (p.n_mismatches > p.n_opportunities)
        throw std::runtime_error("invalid profile counts");
      p.rate = real(f[4]);
      p.ci_lower = real(f[5]);
      p.ci_upper = real(f[6]);
      auto &stats =
          f[0] == "stats5" ? a.global_model.stats_5p : a.global_model.stats_3p;
      if (!stats.empty() && stats.back().position >= p.position)
        throw std::runtime_error("unordered profile statistics");
      stats.push_back(p);
      continue;
    }
    if (!f.empty() && f[0] == "entry") {
      if (f.size() != 12)
        throw std::runtime_error("invalid raw profile entry");
      DamageEntry e;
      auto pos = integer(f[2]);
      if (pos > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("invalid raw profile position");
      e.pos = int(pos);
      e.c_to_t = real(f[3]);
      e.a_to_g = real(f[4]);
      e.g_to_a = real(f[5]);
      e.t_to_c = real(f[6]);
      long *counts[] = {&e.total, &e.countA, &e.countC, &e.countG, &e.countT};
      for (int j = 0; j < 5; ++j) {
        auto n = integer(f[7 + j]);
        if (n > uint64_t(std::numeric_limits<long>::max()))
          throw std::runtime_error("raw profile count overflow");
        *counts[j] = long(n);
      }
      a.profile.per_contig[unhex(f[1])].push_back(e);
      continue;
    }
    if (f.size() != 2 || !values.emplace(f[0], f[1]).second)
      throw std::runtime_error("invalid/duplicate profile key");
  }
  if (in.bad() || !ended)
    throw std::runtime_error("truncated damage profile");
  auto take = [&](const std::string &key) {
    auto it = values.find(key);
    if (it == values.end())
      throw std::runtime_error("missing damage profile key: " + key);
    auto v = it->second;
    values.erase(it);
    return v;
  };
  const auto required = metadata(expected);
  for (const auto &[key, value] : required)
    if (take(key) != value)
      throw std::runtime_error("damage-profile provenance mismatch: " + key +
                               " library=" + expected.library);
  for (const auto &[key, value] : values)
    if (key.rfind("filter.", 0) == 0)
      throw std::runtime_error("extra profile assignment filter: " + key);
  a.library_type = take("library_type");
  a.calibrated_error_rate = real(take("calibrated_error_rate"));
  a.error_rate_se = real(take("error_rate_se"));
  auto &m = a.global_model;
  m.p_ancient = real(take("p_ancient"));
  m.log_bf = real(take("log_bf"));
  auto cls = integer(take("classification"));
  if (cls > 2)
    throw std::runtime_error("invalid profile classification");
  m.classification = DamageClassification(cls);
  auto sig = integer(take("significant"));
  if (sig > 1)
    throw std::runtime_error("invalid profile significance");
  m.is_significant = sig;
  m.significance_reason = unhex(take("reason_hex"));
  m.total_obs = integer(take("total_obs"));
  m.effective_coverage = real(take("coverage"));
  m.fit_r_squared = real(take("r_squared"));
  m.evidence_strength = real(take("evidence_strength"));
  for (auto item :
       {std::make_pair("5p", &m.curve_5p), std::make_pair("3p", &m.curve_3p)}) {
    auto &c = *item.second;
    std::string p = std::string("curve.") + item.first + ".";
    c.amplitude = real(take(p + "amplitude"));
    c.amplitude_se = real(take(p + "amplitude_se"));
    c.lambda = real(take(p + "lambda"));
    c.lambda_se = real(take(p + "lambda_se"));
    c.baseline = real(take(p + "baseline"));
    c.baseline_se = real(take(p + "baseline_se"));
    c.concentration = real(take(p + "concentration"));
    valid_curve(c);
  }
  if (integer(take("stats5_count")) != m.stats_5p.size() ||
      integer(take("stats3_count")) != m.stats_3p.size())
    throw std::runtime_error("profile statistic count mismatch");
  uint64_t entries = 0;
  for (const auto &[name, rows] : a.profile.per_contig)
    entries += rows.size();
  if (integer(take("entry_count")) != entries)
    throw std::runtime_error("profile entry count mismatch");
  if (!values.empty())
    throw std::runtime_error("unknown damage profile key: " +
                             values.begin()->first);
  return a;
}
// Validate MD semantically against the CURRENT reference and CIGAR. This
// accepts equivalent zero runs, handles insertions/deletions/skips, and never
// trusts MD alone as reference truth. It runs only in the opt-in library
// estimation path.
inline void
validate_md(const std::string &path,
            const std::map<std::string, const std::string *> &references,
            bool require_nm = false) {
  samFile *sf = sam_open(path.c_str(), "rb");
  if (!sf)
    throw std::runtime_error("cannot open MD-validation BAM");
  auto close_sam = [](samFile *f) { sam_close(f); };
  std::unique_ptr<samFile, decltype(close_sam)> input(sf, close_sam);
  std::unique_ptr<bam_hdr_t, decltype(&bam_hdr_destroy)> h(sam_hdr_read(sf),
                                                           &bam_hdr_destroy);
  if (!h)
    throw std::runtime_error("invalid MD-validation header");
  std::unique_ptr<bam1_t, decltype(&bam_destroy1)> b(bam_init1(),
                                                     &bam_destroy1);
  int rc;
  while ((rc = sam_read1(sf, h.get(), b.get())) >= 0) {
    auto *read = b.get();
    if (read->core.flag &
        (BAM_FUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY | BAM_FDUP))
      continue;
    auto ref = references.find(h->target_name[read->core.tid]);
    if (ref == references.end())
      continue;
    auto fail = [&]() {
      throw std::runtime_error(
          "missing/stale MD or inconsistent CIGAR/NM: molecule=" +
          std::string(bam_get_qname(read)));
    };
    auto *tag = bam_aux_get(read, "MD");
    if (!tag || *tag != 'Z')
      fail();
    const char *md = bam_aux2Z(tag);
    if (!md || !*md)
      fail();
    struct Event {
      char reference, observed;
      bool deletion;
    };
    std::vector<Event> events;
    hts_pos_t rp = read->core.pos;
    int qp = 0;
    uint64_t nm = 0;
    auto reference = [&](hts_pos_t pos) {
      if (pos < 0 || uint64_t(pos) >= ref->second->size())
        fail();
      return char(
          std::toupper(static_cast<unsigned char>((*ref->second)[pos])));
    };
    const auto *cigar = bam_get_cigar(read);
    for (int i = 0; i < read->core.n_cigar; ++i) {
      int op = bam_cigar_op(cigar[i]), n = bam_cigar_oplen(cigar[i]);
      if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF)
        for (int j = 0; j < n; ++j) {
          if (qp + j >= read->core.l_qseq)
            fail();
          char r = reference(rp + j);
          int code = bam_seqi(bam_get_seq(read), qp + j);
          char q = code ? "=ACMGRSVTWYHKDBN"[code] : r;
          events.push_back({r, q, false});
        }
      else if (op == BAM_CDEL)
        for (int j = 0; j < n; ++j)
          events.push_back({reference(rp + j), '-', true});
      if (op == BAM_CINS)
        nm += n;
      if (bam_cigar_type(op) & 1)
        qp += n;
      if (bam_cigar_type(op) & 2)
        rp += n;
    }
    if (qp != read->core.l_qseq)
      fail();
    size_t at = 0, k = 0;
    while (md[k]) {
      if (std::isdigit(static_cast<unsigned char>(md[k]))) {
        uint64_t n = 0;
        while (std::isdigit(static_cast<unsigned char>(md[k]))) {
          if (n > events.size())
            fail();
          n = n * 10 + (md[k++] - '0');
        }
        if (n > events.size() - at)
          fail();
        for (uint64_t j = 0; j < n; ++j) {
          const auto &e = events[at++];
          if (e.deletion || e.reference != e.observed)
            fail();
        }
      } else if (md[k] == '^') {
        ++k;
        size_t start = k;
        while (std::isalpha(static_cast<unsigned char>(md[k]))) {
          if (at >= events.size() || !events[at].deletion ||
              events[at].reference !=
                  std::toupper(static_cast<unsigned char>(md[k])))
            fail();
          ++at;
          ++k;
          ++nm;
        }
        if (k == start)
          fail();
      } else if (std::isalpha(static_cast<unsigned char>(md[k]))) {
        if (at >= events.size())
          fail();
        const auto &e = events[at++];
        if (e.deletion ||
            e.reference != std::toupper(static_cast<unsigned char>(md[k])) ||
            (e.reference == e.observed &&
             std::string("ACGT").find(e.reference) != std::string::npos))
          fail();
        ++k;
        ++nm;
      } else
        fail();
    }
    if (at != events.size())
      fail();
    auto *nm_tag = bam_aux_get(read, "NM");
    if (require_nm && !nm_tag)
      fail();
    if (nm_tag) {
      if (std::string("cCsSiI").find(char(*nm_tag)) == std::string::npos ||
          bam_aux2i(nm_tag) < 0 || uint64_t(bam_aux2i(nm_tag)) != nm)
        fail();
    }
  }
  if (rc != -1)
    throw std::runtime_error("MD-validation BAM read error");
}
} // namespace amber::profiles
