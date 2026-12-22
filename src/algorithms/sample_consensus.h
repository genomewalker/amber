#pragma once
#include "consensus_policy.h"
#include "sequence_utils.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace amber::samples {
namespace fs = std::filesystem;
struct Options {
  bool mixed = false, report = false;
  double minor = 0.2;
  uint64_t mixed_depth = 5;
  std::optional<double> max_discordance;
  std::optional<uint64_t> min_shared;
  std::set<std::string> replicate_samples{"S17", "S13", "S16"};
};
struct Input {
  std::string library, sample;
  fs::path table;
};
inline uint64_t integer(const std::string &s) {
  size_t n = 0;
  if (s.empty() || s[0] == '-')
    throw std::runtime_error("invalid nonnegative integer: " + s);
  auto value = std::stoull(s, &n);
  if (n != s.size())
    throw std::runtime_error("invalid integer: " + s);
  return value;
}
inline std::vector<std::string> fields(const std::string &line) {
  std::vector<std::string> f;
  std::istringstream s(line);
  std::string x;
  while (std::getline(s, x, '\t'))
    f.push_back(x);
  return f;
}
inline std::ofstream output(const fs::path &p) {
  std::ofstream s(p);
  s.exceptions(std::ios::badbit | std::ios::failbit);
  return s;
}
struct Cell {
  std::array<uint64_t, 6> raw{};
  uint64_t masked = 0;
  char called = 'N';
  double zone_share = std::numeric_limits<double>::quiet_NaN();
  int zone5 = -1, zone3 = -1;
  uint64_t depth() const {
    uint64_t n = 0;
    for (int i = 0; i < 4; ++i) {
      if (n > std::numeric_limits<uint64_t>::max() - raw[i])
        throw std::runtime_error("callable depth overflow");
      n += raw[i];
    }
    return n;
  }
  Cell &operator+=(const Cell &c) {
    for (int i = 0; i < 6; ++i) {
      if (raw[i] > std::numeric_limits<uint64_t>::max() - c.raw[i])
        throw std::runtime_error("pooled allele count overflow");
      raw[i] += c.raw[i];
    }
    if (masked > std::numeric_limits<uint64_t>::max() - c.masked)
      throw std::runtime_error("pooled masked count overflow");
    masked += c.masked;
    return *this;
  }
};
class TableReader {
  std::ifstream in;
  std::map<std::string, size_t> columns;
  std::string context;
  std::vector<std::string> row;
  const std::string &get(const std::string &name) const {
    auto i = columns.find(name);
    if (i == columns.end() || i->second >= row.size())
      throw std::runtime_error("missing C5 column " + name + ": " + context);
    return row[i->second];
  }

public:
  explicit TableReader(const fs::path &p) : in(p), context(p.string()) {
    if (!in)
      throw std::runtime_error("cannot open C5 audit: " + context);
    std::string line;
    bool header = false;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#')
        continue;
      auto f = fields(line);
      for (size_t j = 0; j < f.size(); ++j)
        if (!columns.emplace(f[j], j).second)
          throw std::runtime_error("duplicate C5 column");
      header = true;
      break;
    }
    if (!header)
      throw std::runtime_error("missing C5 header: " + context);
  }
  std::optional<std::pair<std::pair<std::string, uint64_t>, Cell>> next() {
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#')
        continue;
      row = fields(line);
      if (get("channel") != "all")
        continue;
      Cell c;
      const char *names[] = {"A", "C", "G", "T", "N", "del"};
      for (int j = 0; j < 6; ++j) {
        c.raw[j] = integer(get(std::string("raw_") + names[j]));
        size_t n = 0;
        double weight = std::stod(get(names[j]), &n);
        if (n != get(names[j]).size() || !std::isfinite(weight) ||
            weight != double(c.raw[j]))
          throw std::runtime_error("all-channel support is not unweighted: " +
                                   context);
      }
      if (integer(get("depth_molecules")) != c.depth())
        throw std::runtime_error("C5 callable depth mismatch: " + context);
      c.masked = integer(get("masked_depth"));
      auto call = get("called_base");
      if (call.size() != 1 ||
          call.find_first_not_of("ACGTN") != std::string::npos)
        throw std::runtime_error("invalid C5 call");
      c.called = call[0];
      c.zone5 = std::stoi(get("zone_5p"));
      c.zone3 = std::stoi(get("zone_3p"));
      c.zone_share = std::stod(get("damage_zone_support_share"));
      uint64_t pos = integer(get("pos"));
      if (!pos)
        throw std::runtime_error("C5 positions are one-based");
      return std::make_pair(std::make_pair(get("contig"), pos), c);
    }
    if (in.bad())
      throw std::runtime_error("C5 audit read failed: " + context);
    return std::nullopt;
  }
};
enum MaskFlag : uint16_t {
  mixed_site = 128,
  library_discordance = 256,
  low_depth = 512,
  library_mixture = 1024
};
struct Decision {
  ConsensusTableRow row;
  char majority = 'N', unmasked = 'N', masked = 'N';
  bool mixed = false, fixed = false, discordant = false, library_mixed = false;
};
inline Decision decide(const Cell &c, int min_depth, const Options &options,
                       bool discordant = false, bool library_mixed = false) {
  ConsensusSupport votes;
  ConsensusTableSupport detail;
  const uint64_t depth = c.depth();
  if (depth > uint64_t(std::numeric_limits<int>::max()) ||
      c.masked > uint64_t(std::numeric_limits<int>::max()))
    throw std::runtime_error("consensus depth exceeds C5 representation");
  votes.molecules = detail.depth = int(depth);
  detail.masked_depth = int(c.masked);
  for (int j = 0; j < 6; ++j) {
    if (c.raw[j] > std::numeric_limits<uint32_t>::max())
      throw std::runtime_error("consensus count exceeds C5 representation");
    detail.raw[j] = uint32_t(c.raw[j]);
    detail.weight[j] = double(c.raw[j]);
    if (j < 4)
      votes.weight[j] = double(c.raw[j]);
  }
  Decision d;
  d.majority = votes.majority(min_depth);
  d.discordant = discordant;
  d.library_mixed = library_mixed;
  std::array<uint64_t, 4> sorted{c.raw[0], c.raw[1], c.raw[2], c.raw[3]};
  std::sort(sorted.begin(), sorted.end());
  d.mixed = options.mixed && depth >= options.mixed_depth && depth > 0 &&
            double(sorted[2]) / double(depth) >= options.minor;
  d.unmasked = discordant ? 'N' : d.majority;
  const bool veto_library = library_mixed;
  d.masked = (d.mixed || veto_library) ? 'N' : d.unmasked;
  d.fixed = d.masked != 'N' && !d.mixed;
  d.row = consensus_table_row(detail, 0, 2, d.masked, min_depth, c.zone5,
                              c.zone3, false, false);
  // Zone share is retained for a library; pooled alternate-allele zone support
  // cannot be reconstructed from the original C5 table and stays unavailable.
  d.row.zone_share = c.zone_share;
  if (d.mixed)
    d.row.flags |= mixed_site;
  if (discordant)
    d.row.flags |= library_discordance;
  if (depth == 3 || depth == 4)
    d.row.flags |= low_depth;
  if (veto_library)
    d.row.flags |= library_mixture;
  return d;
}
inline uint8_t state(const Decision &d) {
  auto pos = std::string("NACGT").find(d.masked);
  return uint8_t(pos) | ((d.mixed || d.library_mixed) ? 8 : 0) |
         (d.fixed ? 16 : 0);
}
struct Entity {
  std::string id, sample, kind;
  std::ofstream unmasked, masked, table, mask;
  std::vector<uint8_t> states;
  std::string sequence, masked_sequence;
  explicit Entity(std::string i, std::string s, std::string k,
                  const fs::path &dir, const Options &options, int min_depth)
      : id(std::move(i)), sample(std::move(s)), kind(std::move(k)) {
    fs::create_directories(dir);
    unmasked = output(dir / "all_consensus.fa");
    masked = output(dir / (id + "_masked.fa"));
    table = output(dir / "consensus_table.tsv");
    mask = output(dir / "mask.tsv");
    std::ostringstream header;
    write_consensus_table_header(header);
    auto h = header.str();
    auto at = h.find("AMBER_consensus_v1");
    if (at != std::string::npos)
      h.replace(at, std::string("AMBER_consensus_v1").size(),
                "AMBER_sample_consensus_v1");
    table << "# kind=" << kind << "; id=" << id << "; sample=" << sample
          << "; min_depth=" << min_depth
          << "; mixed_mask=" << (options.mixed ? "enabled" : "disabled")
          << "; minor=" << options.minor
          << "; mixed_depth=" << options.mixed_depth << "\n"
          << "# "
             "extra_flags=128:mixed,256:discordant_fixed_libraries,512:depth_3_"
             "or_4,1024:mixed_library_veto\n"
          << "# called_base matches authoritative masked FASTA; unmasked_base "
             "matches all_consensus.fa; fixed means a supported non-mixed "
             "call, not "
             "population fixation\n"
          << h.substr(0, h.size() - 1)
          << "\tsample\tentity\tmajority_base\tunmasked_"
             "base\tmixed\tfixed\tdiscordant_fixed_libraries\tmixed_"
             "libraries\tmask_reason\n";
    mask << "contig\tpos\treason\n";
  }
  void emit(const std::string &contig, int pos, Decision d) {
    d.row.pos = pos;
    std::ostringstream line;
    write_consensus_table_row(line, contig, d.row);
    auto text = line.str();
    table << text.substr(0, text.size() - 1) << '\t' << sample << '\t' << id
          << '\t' << d.majority << '\t' << d.unmasked << '\t' << d.mixed << '\t'
          << d.fixed << '\t' << d.discordant << '\t' << d.library_mixed << '\t';
    std::string reason;
    if (d.mixed)
      reason = kind == "sample" ? "pooled_mixed" : "library_mixed";
    if (d.discordant)
      reason += (reason.empty() ? "" : ";") + std::string("discordant_fixed");
    if ((d.row.flags & library_mixture) != 0)
      reason += (reason.empty() ? "" : ";") + std::string("library_mixed");
    table << (reason.empty() ? "." : reason) << '\n';
    if (!reason.empty())
      mask << contig << '\t' << pos + 1 << '\t' << reason << '\n';
    sequence += d.unmasked;
    masked_sequence += d.masked;
    states.push_back(state(d));
  }
  void finish_contig(const std::string &contig) {
    for (auto item : {std::make_pair(&unmasked, &sequence),
                      std::make_pair(&masked, &masked_sequence)}) {
      *item.first << '>' << contig << '\n';
      for (size_t i = 0; i < item.second->size(); i += 80)
        *item.first << item.second->substr(i, 80) << '\n';
      item.second->clear();
    }
  }
  void close() {
    unmasked.close();
    masked.close();
    table.close();
    mask.close();
  }
};
struct PairStats {
  uint64_t callable_a = 0, callable_b = 0, shared = 0, private_a = 0,
           private_b = 0, differences = 0, discordant_fixed = 0, mixed_a = 0,
           mixed_b = 0;
};
inline PairStats compare(const Entity &a, const Entity &b) {
  if (a.states.size() != b.states.size())
    throw std::runtime_error("replicate coordinate mismatch");
  PairStats out;
  for (size_t j = 0; j < a.states.size(); ++j) {
    uint8_t x = a.states[j], y = b.states[j];
    bool ca = (x & 7) != 0, cb = (y & 7) != 0;
    out.callable_a += ca;
    out.callable_b += cb;
    out.private_a += ca && !cb;
    out.private_b += cb && !ca;
    out.mixed_a += (x & 8) != 0;
    out.mixed_b += (y & 8) != 0;
    if (ca && cb) {
      ++out.shared;
      bool diff = (x & 7) != (y & 7);
      out.differences += diff;
      out.discordant_fixed += diff && (x & 16) && (y & 16);
    }
  }
  return out;
}
struct Result {
  bool requested = false, passed = true;
  uint64_t comparisons = 0, min_shared_observed = 0;
  double max_discordance_observed = std::numeric_limits<double>::quiet_NaN();
  std::string missing_samples;
};
inline Result report(const fs::path &stage,
                     const std::vector<std::unique_ptr<Entity>> &libraries,
                     const std::vector<std::unique_ptr<Entity>> &samples,
                     const Options &options) {
  Result result;
  result.requested = true;
  uint64_t min_shared = std::numeric_limits<uint64_t>::max();
  double max_rate = 0;
  auto out = output(stage / "replicate_report.tsv");
  out << std::setprecision(17)
      << "level\tleft\tleft_sample\tright\tright_sample\tcallable_"
         "left\tcallable_right\tshared_callable\tprivate_left\tprivate_"
         "right\tdifferences\tdiscordant_fixed\tmixed_left\tmixed_"
         "right\tdifference_rate\tmin_shared\tmax_discordance\tstatus\n";
  std::set<std::string> present;
  for (const auto &e : samples)
    present.insert(e->sample);
  for (const auto &expected : options.replicate_samples)
    if (!present.count(expected)) {
      if (!result.missing_samples.empty())
        result.missing_samples += ",";
      result.missing_samples += expected;
      result.passed = false;
      out << "sample\t" << expected << '\t' << expected
          << "\t.\t.\t0\t0\t0\t0\t0\t0\t0\tNA\tNA\tnan\t" << *options.min_shared
          << '\t' << *options.max_discordance << "\tMISSING_SAMPLE\n";
    }
  for (const auto *entities : {&libraries, &samples})
    for (size_t i = 0; i < entities->size(); ++i)
      for (size_t j = i + 1; j < entities->size(); ++j) {
        const auto &a = *(*entities)[i];
        const auto &b = *(*entities)[j];
        if (!options.replicate_samples.count(a.sample) ||
            !options.replicate_samples.count(b.sample))
          continue;
        auto stats = compare(a, b);
        const double rate = stats.shared
                                ? double(stats.differences) / stats.shared
                                : std::numeric_limits<double>::quiet_NaN();
        std::string status = stats.shared < *options.min_shared
                                 ? "INSUFFICIENT_SHARED"
                             : rate > *options.max_discordance ? "FAIL"
                                                               : "PASS";
        result.passed &= status == "PASS";
        ++result.comparisons;
        min_shared = std::min(min_shared, stats.shared);
        if (stats.shared)
          max_rate = std::max(max_rate, rate);
        out << a.kind << '\t' << a.id << '\t' << a.sample << '\t' << b.id
            << '\t' << b.sample << '\t' << stats.callable_a << '\t'
            << stats.callable_b << '\t' << stats.shared << '\t'
            << stats.private_a << '\t' << stats.private_b << '\t'
            << stats.differences << '\t' << stats.discordant_fixed << '\t';
        if (options.mixed)
          out << stats.mixed_a << '\t' << stats.mixed_b;
        else
          out << "NA\tNA";
        out << '\t' << rate << '\t' << *options.min_shared << '\t'
            << *options.max_discordance << '\t' << status << '\n';
      }
  // G6 also reports the jointly callable intersection across ALL own libraries,
  // not only pairwise intersections or pooled sample calls.
  auto aggregate = output(stage / "sample_library_report.tsv");
  aggregate << std::setprecision(17)
            << "sample\tlibraries\tcallable_union\tshared_callable_"
               "all\tprivate_calls\tdifferences_all_shared\tdiscordant_fixed_"
               "sites\tmixed_any_library\tsample_mixed_mask_sites\tdifference_"
               "rate\tmin_shared\tmax_discordance\tstatus\n";
  std::map<std::string, std::vector<const Entity *>> by_sample;
  for (const auto &library : libraries)
    if (options.replicate_samples.count(library->sample))
      by_sample[library->sample].push_back(library.get());
  for (const auto &[sample, own] : by_sample) {
    uint64_t union_calls = 0, shared_all = 0, private_calls = 0,
             differences = 0, discordant = 0, mixed_any = 0, sample_mixed = 0;
    for (size_t pos = 0; pos < own.front()->states.size(); ++pos) {
      size_t called = 0;
      uint8_t first = 0, first_fixed = 0;
      bool differs = false, fixed_diff = false, has_mixed = false;
      for (const auto *entity : own) {
        uint8_t code = entity->states[pos], base = code & 7;
        has_mixed |= bool(code & 8);
        if (base) {
          ++called;
          if (first && first != base)
            differs = true;
          first = base;
          if (code & 16) {
            if (first_fixed && first_fixed != base)
              fixed_diff = true;
            first_fixed = base;
          }
        }
      }
      union_calls += called > 0;
      private_calls += called == 1 && own.size() > 1;
      if (called == own.size()) {
        ++shared_all;
        differences += differs;
      }
      discordant += fixed_diff;
      mixed_any += has_mixed;
    }
    for (const auto &entity : samples)
      if (entity->sample == sample)
        for (auto code : entity->states)
          sample_mixed += bool(code & 8);
    const double rate = shared_all ? double(differences) / shared_all
                                   : std::numeric_limits<double>::quiet_NaN();
    const std::string status = own.size() < 2 ? "SINGLE_LIBRARY"
                               : shared_all < *options.min_shared
                                   ? "INSUFFICIENT_SHARED"
                               : rate > *options.max_discordance ? "FAIL"
                                                                 : "PASS";
    if (own.size() > 1) {
      ++result.comparisons;
      result.passed &= status == "PASS";
      min_shared = std::min(min_shared, shared_all);
      if (shared_all)
        max_rate = std::max(max_rate, rate);
    }
    aggregate << sample << '\t' << own.size() << '\t' << union_calls << '\t'
              << shared_all << '\t' << private_calls << '\t' << differences
              << '\t' << discordant << '\t';
    if (options.mixed)
      aggregate << mixed_any << '\t' << sample_mixed;
    else
      aggregate << "NA\tNA";
    aggregate << '\t' << rate << '\t' << *options.min_shared << '\t'
              << *options.max_discordance << '\t' << status << '\n';
  }
  aggregate.close();
  if (!result.comparisons)
    result.passed = false;
  result.min_shared_observed = result.comparisons ? min_shared : 0;
  if (result.comparisons && min_shared > 0)
    result.max_discordance_observed = max_rate;
  out.close();
  auto gate = output(stage / "replicate_gate.tsv");
  gate << std::setprecision(17)
       << "status\tmin_shared\tmax_discordance\tobserved_min_shared\tobserved_"
          "max_discordance\tcomparisons\tmissing_samples\tdenominator\n"
       << (result.passed ? "PASS" : "FAIL") << '\t' << *options.min_shared
       << '\t' << *options.max_discordance << '\t' << result.min_shared_observed
       << '\t' << result.max_discordance_observed << '\t' << result.comparisons
       << '\t'
       << (result.missing_samples.empty() ? "." : result.missing_samples)
       << "\tjointly_callable_masked_positions\n";
  gate.close();
  return result;
}
inline Result write(const fs::path &stage, const std::vector<Input> &inputs,
                    const std::string &reference, int min_depth,
                    const Options &options) {
  std::vector<std::unique_ptr<TableReader>> readers;
  std::vector<std::unique_ptr<Entity>> libraries, samples;
  std::map<std::string, size_t> sample_indices;
  std::vector<size_t> group;
  for (const auto &input : inputs) {
    readers.push_back(std::make_unique<TableReader>(input.table));
    libraries.push_back(std::make_unique<Entity>(
        input.library, input.sample, "library",
        stage / "library_genomes" / input.library, options, min_depth));
    auto it = sample_indices.find(input.sample);
    if (it == sample_indices.end()) {
      size_t n = samples.size();
      sample_indices.emplace(input.sample, n);
      samples.push_back(std::make_unique<Entity>(
          input.sample, input.sample, "sample",
          stage / "samples" / input.sample, options, min_depth));
      group.push_back(n);
    } else
      group.push_back(it->second);
  }
  FASTAReader ref(reference);
  FASTASequence sequence;
  while (ref.next(sequence))
    for (size_t pos = 0; pos < sequence.sequence.size(); ++pos) {
      std::vector<Cell> pooled(samples.size());
      std::vector<char> fixed(samples.size(), 'N');
      std::vector<bool> conflict(samples.size(), false),
          mixed(samples.size(), false);
      for (size_t j = 0; j < inputs.size(); ++j) {
        auto input = readers[j]->next();
        if (!input || input->first.first != sequence.id ||
            input->first.second != pos + 1)
          throw std::runtime_error(
              "C5 audit coordinates differ from reference: " +
              inputs[j].library);
        auto decision = decide(input->second, min_depth, options);
        if (decision.majority != input->second.called)
          throw std::runtime_error("C5 call differs from its support: " +
                                   inputs[j].library);
        libraries[j]->emit(sequence.id, pos, decision);
        auto g = group[j];
        pooled[g] += input->second;
        mixed[g] = mixed[g] || decision.mixed;
        if (decision.fixed) {
          if (fixed[g] != 'N' && fixed[g] != decision.masked)
            conflict[g] = true;
          fixed[g] = decision.masked;
        }
      }
      for (size_t j = 0; j < samples.size(); ++j)
        samples[j]->emit(
            sequence.id, pos,
            decide(pooled[j], min_depth, options, conflict[j], mixed[j]));
      if (pos + 1 == sequence.sequence.size())
        for (auto *entities : {&libraries, &samples})
          for (auto &entity : *entities)
            entity->finish_contig(sequence.id);
    }
  for (auto &reader : readers)
    if (reader->next())
      throw std::runtime_error("extra C5 audit positions");
  for (auto *entities : {&libraries, &samples})
    for (auto &entity : *entities)
      entity->close();
  return options.report ? report(stage, libraries, samples, options) : Result{};
}
} // namespace amber::samples
