#include <exception>
#pragma once
#include "consensus_policy.h"
#include "genotype_evidence.h"
#include "joint_genotype.h"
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
#include <string_view>
#include <vector>

namespace amber::samples {
namespace fs = std::filesystem;
struct Options {
  bool mixed = false, report = false, genotype=false;
  double genotype_posterior=.99;
  std::string interior_veto="off";
  double minor = 0.2;
  uint64_t mixed_depth = 5;
  std::optional<double> max_discordance;
  std::optional<uint64_t> min_shared;
  std::set<std::string> replicate_samples{"S17", "S13", "S16"};
  int threads=1;
  bool contig_parallel=true;
  bool joint_genotype=false, independent_damage=false, terminal_recovery=false;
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
  genotypes::Evidence evidence;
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
    if(c.evidence.enabled){if(evidence.enabled&&evidence.reference!=c.evidence.reference)throw std::runtime_error("pooled genotype reference mismatch");evidence.enabled=true;evidence.reference=c.evidence.reference;evidence.observations.insert(evidence.observations.end(),c.evidence.observations.begin(),c.evidence.observations.end());}
    else if(evidence.enabled)throw std::runtime_error("cannot mix genotype and majority evidence");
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
  fs::path binary_path;
  std::unique_ptr<genotypes::binary::Reader> binary_reader;
  std::optional<genotypes::Policy> binary_policy;
  std::string bound_contig;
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
      if(line.rfind("# genotype_binary\t",0)==0){
        auto f=fields(line);if(f.size()!=4||binary_reader)throw std::runtime_error("invalid/duplicate binary locator");
        binary_path=(p.parent_path()/f[1]).lexically_normal();binary_reader=std::make_unique<genotypes::binary::Reader>(binary_path);
        const auto& h=binary_reader->metadata();if(h.reference_sha!=f[2]||h.bam_sha!=f[3])throw std::runtime_error("binary provenance differs from C5");
      }
      if(line.rfind("# genotype_policy ",0)==0){genotypes::Policy policy;std::istringstream values(line.substr(18));if(!(values>>policy.min_depth>>policy.min_posterior>>policy.mixed>>policy.mixed_depth>>policy.minor)||binary_policy)throw std::runtime_error("invalid/duplicate genotype policy");values >> policy.interior_veto;binary_policy=policy;}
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
    if(binary_reader&&(!binary_policy||!genotypes::same_policy(*binary_policy,binary_reader->metadata().policy)))throw std::runtime_error("C5/binary policy mismatch");
    if(columns.count("genotype_evidence"))throw std::runtime_error("text genotype evidence is no longer supported");
  }
  const fs::path& evidence_path()const{return binary_path;}
  std::map<std::string,std::streampos> contig_offsets() {
    const auto begin=in.tellg();std::map<std::string,std::streampos> offsets;
    std::string line,last;
    while(true) {
      auto offset=in.tellg();if(!std::getline(in,line))break;
      if(line.empty()||line[0]=='#')continue;
      size_t start=0;for(size_t k=0;k<columns.at("contig");++k){start=line.find('\t',start);if(start==std::string::npos)throw std::runtime_error("truncated C5 row");++start;}
      auto name=line.substr(start,line.find('\t',start)-start);
      if(name!=last){if(!offsets.emplace(name,offset).second)throw std::runtime_error("noncontiguous C5 contig");last=name;}
    }
    if(in.bad())throw std::runtime_error("C5 index read failed");
    in.clear();in.seekg(begin);return offsets;
  }
  void seek_contig(const std::string& name,std::streampos offset) {
    in.clear();in.seekg(offset);bound_contig=name;
    if(binary_reader) {
      const auto& dictionary=binary_reader->metadata().contigs;
      auto it=std::find_if(dictionary.begin(),dictionary.end(),[&](const auto& c){return c.name==name;});
      if(it==dictionary.end())throw std::runtime_error("missing binary contig");
      binary_reader->seek_contig(it-dictionary.begin());
    }
  }
  const genotypes::binary::Header& evidence_header()const{if(!binary_reader)throw std::runtime_error("missing primary binary evidence");return binary_reader->metadata();}
  std::optional<std::pair<std::pair<std::string, uint64_t>, Cell>> next() {
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#')
        continue;
      row = fields(line);
      if(!bound_contig.empty()&&get("contig")!=bound_contig)return std::nullopt;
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
      if(binary_reader) {
        c.evidence.enabled=true;const auto& reference=get("genotype_reference");
        if(reference.size()!=1||reference.find_first_not_of("ACGTNacgtn")!=std::string::npos)throw std::runtime_error("invalid genotype reference");
        c.evidence.reference=reference[0];genotypes::binary::Row binary;
        if(!binary_reader->next(binary)||binary.contig>=binary_reader->metadata().contigs.size()||binary_reader->metadata().contigs[binary.contig].name!=get("contig")||uint64_t(binary.pos)+1!=integer(get("pos")))throw std::runtime_error("C5/binary coordinates differ");
        c.evidence.observations=genotypes::from_binary(binary);
        std::array<uint64_t,4> counts{};for(const auto&o:c.evidence.observations){if(o.count>UINT64_MAX-counts[o.observed_base])throw std::runtime_error("genotype evidence overflow");counts[o.observed_base]+=o.count;}
        for(int k=0;k<4;++k)if(counts[k]!=c.raw[k])throw std::runtime_error("genotype evidence/raw count mismatch");
      }
      c.zone5 = std::stoi(get("zone_5p"));
      c.zone3 = std::stoi(get("zone_3p"));
      c.zone_share = std::stod(get("damage_zone_support_share"));
      uint64_t pos = integer(get("pos"));
      if (!pos)
        throw std::runtime_error("C5 positions are one-based");
      return std::make_pair(std::make_pair(get("contig"), pos), c);
    }
    if(binary_reader){genotypes::binary::Row extra;if(binary_reader->next(extra))throw std::runtime_error("extra binary evidence rows");}
    if (in.bad())
      throw std::runtime_error("C5 audit read failed: " + context);
    return std::nullopt;
  }
};
enum MaskFlag : uint16_t {
  mixed_site = 128,
  library_discordance = 256,
  low_depth = 512,
  library_mixture = 1024,
  recovered_mixture = 2048,
  library_likelihood_conflict = 4096
};
struct Decision {
  ConsensusTableRow row;
  std::array<double,4> allele_posterior{.25,.25,.25,.25};
  std::string genotype_extra,genotype_reason;
  const genotypes::Evidence* evidence=nullptr;
  char majority = 'N', unmasked = 'N', masked = 'N';
  char interior = 'N';
  int interior_depth = 0;
  bool unanimous_interior = false;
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
  genotypes::Site genotype;
  if(options.genotype) {
    if(!c.evidence.enabled)throw std::runtime_error("missing damage genotype evidence");
    genotypes::Policy policy{min_depth,options.genotype_posterior,options.mixed,options.mixed_depth,options.minor,options.interior_veto};
    d.evidence=&c.evidence;genotype=genotypes::call_site(c.evidence,policy);d.mixed=genotype.full.mixed;
    d.allele_posterior = genotype.full.posterior;
    d.interior = genotype.interior.base;
    d.interior_depth = genotype.interior.depth;
    if (d.interior != 'N' && d.interior_depth >= 3 && genotype.interior.posterior[
            std::string_view("ACGT").find(d.interior)] >= .99) {
      const auto allele = std::string_view("ACGT").find(d.interior);
      d.unanimous_interior = std::all_of(
          c.evidence.observations.begin(), c.evidence.observations.end(),
          [allele](const auto &o) {
            return !o.count || !o.interior || size_t(o.observed_base) == allele;
          });
    }
    d.genotype_extra=genotypes::extra(c.evidence,genotype);d.genotype_reason=genotype.reason;
  }
  d.unmasked = discordant ? 'N' : options.genotype?genotype.full.unmasked:d.majority;
  const bool veto_library = library_mixed;
  d.masked = (d.mixed || veto_library || discordant) ? 'N' : options.genotype?genotype.base:d.unmasked;
  d.fixed = d.masked != 'N' && !d.mixed;
  d.row = consensus_table_row(detail, 0, 2, d.masked, min_depth, c.zone5,
                              c.zone3, false, false);
  // Zone share is retained for a library; pooled alternate-allele zone support
  // cannot be reconstructed from the original C5 table and stays unavailable.
  d.row.zone_share = c.zone_share;
  if(options.genotype)d.row.posterior=*std::max_element(genotype.full.posterior.begin(),genotype.full.posterior.end());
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
// An isolated mixed-library veto can obscure a dominant base in a pool.
// Never use another sample, a reference allele or a missing library as a vote.
inline void guard_library_likelihood(Decision &pool,
                                      const std::vector<Decision> &calls,
                                      const std::vector<size_t> &members) {
  if (members.size() < 2 || pool.unmasked == 'N') return;
  if (genotypes::shared_log_bf(calls,members) <= -std::log(genotypes::independent_odds)) {
    pool.masked = pool.row.called = 'N';
    pool.fixed = false;
    pool.row.flags |= table_uncalled | library_likelihood_conflict;
  }
}

struct MixedReview {
  const char *reason = nullptr; // No mixed-library veto to review.
  std::optional<size_t> strong = std::nullopt; // Empty until the library checks ran.
  bool recovered = false;
};

inline MixedReview review_mixture(const Decision &pool,
                                  const std::vector<Decision> &calls,
                                  const std::vector<size_t> &members) {
  if (!pool.library_mixed) return {};
  if (pool.row.flags & library_likelihood_conflict) return {"library_likelihood_conflict"};
  if (pool.discordant) return {"discordant_fixed"};
  if (pool.mixed) return {"pooled_mixed"};
  if (pool.masked != 'N' || pool.genotype_reason != "PASS")
    return {"genotype_veto"};
  if (members.size() < 3) return {"too_few_libraries"};

  const char base = pool.unmasked;
  const auto allele = std::string_view("ACGT").find(base);
  if (allele == std::string_view::npos || pool.interior != base ||
      !(pool.row.posterior >= 0.99 && pool.row.support_fraction >= 0.90))
    return {"pool_support"};

  size_t strong = 0;
  bool residual_support = true, interior_corroboration = false;
  for (const size_t j : members) {
    const auto &lib = calls.at(j);
    const auto &r = lib.row;
    if (lib.interior != 'N' && lib.interior != base)
      return {"opposing_interior"};
    if (lib.masked == base && lib.genotype_reason == "PASS" &&
        r.depth >= 5 && r.support_fraction >= 0.90 && r.posterior >= 0.99 &&
        lib.interior == base && lib.interior_depth >= 2) {
      ++strong;
    } else {
      // Every remaining member, including the mixed one, must corroborate it.
      const bool raw_support = r.depth >= 3 && 3ULL * r.raw[allele] >= 2ULL * r.depth;
      // Only a mixed member can use this path. All non-terminal observations
      // must agree and the full-library call must favour the same base.
      const bool inside = lib.mixed && lib.genotype_reason == "likelihood_mixed" &&
          lib.unmasked == base && lib.interior == base && lib.unanimous_interior &&
          lib.interior_depth >= 3 && 2ULL * r.raw[allele] > r.depth &&
          r.posterior >= .99;
      residual_support &= raw_support || inside;
      interior_corroboration |= !raw_support && inside;
    }
  }
  if (strong < 2) return {"library_support", strong};
  if (!residual_support) return {"remaining_library_support", strong};
  return {interior_corroboration ? "recovered_interior" : "recovered", strong, true};
}

// Conservative additional rescue for a library veto. Require evidence
// against the configured minor fraction, not a significance test at a
// boundary. Any competing interior observation disqualifies this rescue.
inline MixedReview review_terminal(const Decision& pool,
                                   const std::vector<Decision>& calls,
                                   const std::vector<size_t>& members,
                                   double minor) {
  if(!pool.library_mixed || pool.mixed || pool.discordant ||
     (pool.row.flags & library_likelihood_conflict) || pool.genotype_reason!="PASS" ||
     pool.masked!='N' || members.size()<3 || !pool.unanimous_interior ||
     pool.interior!=pool.unmasked || !(pool.row.posterior>=.99) ||
     (pool.unmasked!='C' && pool.unmasked!='G')) return {};
  const int base=pool.unmasked=='C'?1:2, alt=base==1?3:0;
  size_t strong=0;
  double log_ratio=0;
  bool saw_alternate=false;
  for(size_t j:members){
    const auto& lib=calls.at(j);
    if(!lib.evidence || lib.unmasked!=pool.unmasked ||
       (lib.genotype_reason!="PASS" && lib.genotype_reason!="likelihood_mixed") ||
       !(lib.row.posterior>=.99) || lib.interior_depth<1) return {};
    if(lib.unanimous_interior && lib.interior==pool.unmasked) ++strong;
    for(const auto& o:lib.evidence->observations) {
      if(!o.count) continue;
      if(o.observed_base!=base) {
        const int expected=((base==1)^bool(o.flags&16))?1:2;
        if(o.interior || o.observed_base!=alt || (o.flags&128) ||
           ((o.flags>>2)&3)!=expected) return {};
        saw_alternate=true;
      }
      const double p=o.probability[base],q=o.probability[alt];
      if(!(p>0)) return {};
      log_ratio+=o.count*std::log(p/((1-minor)*p+minor*q));
    }
  }
  if(strong<2 || !saw_alternate || !(log_ratio>=std::log(10.0)))return {};
  return {"recovered_terminal",strong,true};
}

inline uint8_t state(const Decision &d) {
  auto pos = std::string("NACGT").find(d.masked);
  return uint8_t(pos) | ((d.mixed || d.library_mixed) ? 8 : 0) |
         (d.fixed ? 16 : 0);
}
// The mixture bit records evidence even after recovery. Only an N is masked.
inline bool masked_by_mixture(uint8_t code) {
  return (code & 8) && !(code & 7);
}
struct Entity {
  std::string id, sample, kind;
  std::ofstream unmasked, masked, table, mask;
  std::ofstream strict, audit;
  bool terminal_recovery=false;
  double minor=.2;
  std::string strict_sequence;
  std::vector<uint8_t> states;
  std::string sequence, masked_sequence;
  std::unique_ptr<genotypes::binary::Writer> evidence_writer;
  std::map<std::string,uint32_t> evidence_contigs;
  fs::path directory;
  explicit Entity(std::string i, std::string s, std::string k,
                  const fs::path &dir, const Options &options, int min_depth,
                  const genotypes::binary::Header* metadata=nullptr,const fs::path& shared={},
                  size_t member_count=1)
      : id(std::move(i)), sample(std::move(s)), kind(std::move(k)) {
    directory=dir;
    terminal_recovery=options.terminal_recovery;
    minor=options.minor;
    fs::create_directories(dir);
    unmasked = output(dir / "all_consensus.fa");
    masked = output(dir / (id + "_masked.fa"));
    table = output(dir / "consensus_table.tsv");
    mask = output(dir / "mask.tsv");
    if (kind == "sample" && options.genotype && options.mixed && member_count >= 3) {
      strict = output(dir / (id + "_strict_masked.fa"));
      audit = output(dir / "mixed_library_recovery.tsv");
      audit << "contig\tpos\tstrict\tfinal\tdecision\tlibraries\tstrong\t"
               "pool_call\tpool_interior\tpool_posterior\tpool_support\n"
            << std::setprecision(17);
    }
    if(options.genotype){
      if(!metadata)throw std::runtime_error("missing primary evidence metadata");
      auto path=shared.empty()?dir/"genotype_evidence.bin":shared;
      genotypes::write_locator(table,dir/"consensus_table.tsv",path,*metadata);
      if(shared.empty()){evidence_writer=std::make_unique<genotypes::binary::Writer>(path,*metadata);for(size_t i=0;i<metadata->contigs.size();++i)evidence_contigs[metadata->contigs[i].name]=i;}
    }
    if(options.genotype)genotypes::write_policy(table,{min_depth,options.genotype_posterior,options.mixed,options.mixed_depth,options.minor,options.interior_veto});
    std::ostringstream header;
    if(options.genotype)genotypes::write_header(header);else write_consensus_table_header(header);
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
             "or_4,1024:mixed_library_veto"
          << (audit.is_open() ? ",2048:recovered_mixed_library\n" : "\n")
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
  // Apply recovery only to the sample. The per-library calls and the pooled
  // genotype likelihoods remain the original evidence for this decision.
  void emit_sample(const std::string &contig, int pos, Decision d,
                   const std::vector<Decision> &calls,
                   const std::vector<size_t> &members) {
    if (audit.is_open()) {
      strict_sequence += d.masked;
      auto review = review_mixture(d, calls, members);
      if(terminal_recovery && !review.recovered) {
        auto extra=review_terminal(d,calls,members,minor);
        if(extra.recovered) review=extra;
      }
      if (review.recovered) {
        d.masked = d.row.called = d.unmasked;
        d.row.flags &= ~table_uncalled;
        d.row.flags |= recovered_mixture;
        // A corroborated dominant base does not imply fixation.
        d.fixed = false;
      }
      if (review.reason) {
        audit << contig << '\t' << pos + 1 << "\tN\t" << d.masked << '\t'
              << review.reason << '\t' << members.size() << '\t' << (review.strong ? std::to_string(*review.strong) : "NA")
              << '\t' << d.unmasked << '\t' << d.interior << '\t'
              << d.row.posterior << '\t' << d.row.support_fraction << '\n';
      }
    }
    emit(contig, pos, std::move(d));
  }
  void emit(const std::string &contig, int pos, Decision d) {
    timing::Phase phase("g5_masking");
    d.row.pos = pos;
    if(evidence_writer){if(!d.evidence)throw std::runtime_error("missing pooled evidence");evidence_writer->append(genotypes::binary_row(evidence_contigs.at(contig),pos,*d.evidence));}
    std::ostringstream line;
    write_consensus_table_row(line, contig, d.row);
    auto text = line.str();
    if(!d.genotype_extra.empty())text=text.substr(0,text.size()-1)+'\t'+d.genotype_extra+'\n';
    table << text.substr(0, text.size() - 1) << '\t' << sample << '\t' << id
          << '\t' << d.majority << '\t' << d.unmasked << '\t' << d.mixed << '\t'
          << d.fixed << '\t' << d.discordant << '\t' << d.library_mixed << '\t';
    std::string reason;
    if(!d.genotype_reason.empty()&&d.genotype_reason!="PASS")reason=d.genotype_reason;
    if (d.mixed)
      reason = kind == "sample" ? "pooled_mixed" : "library_mixed";
    if (d.row.flags & library_likelihood_conflict)
      reason += (reason.empty() ? "" : ";") + std::string("library_likelihood_conflict");
    if (d.discordant)
      reason += (reason.empty() ? "" : ";") + std::string("discordant_fixed");
    if ((d.row.flags & library_mixture) && !(d.row.flags & recovered_mixture))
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
                      std::make_pair(&masked, &masked_sequence),
                      std::make_pair(&strict, &strict_sequence)}) {
      if (!item.first->is_open()) continue;
      *item.first << '>' << contig << '\n';
      for (size_t i = 0; i < item.second->size(); i += 80)
        *item.first << item.second->substr(i, 80) << '\n';
      item.second->clear();
    }
  }
  void close() {
    if(evidence_writer)evidence_writer->close();
    if (strict.is_open()) strict.close();
    if (audit.is_open()) audit.close();
    unmasked.close();
    masked.close();
    table.close();
    mask.close();
  }
  void merge(const Entity& part) {
    for(auto item:{std::make_pair(&unmasked,fs::path("all_consensus.fa")),
                   std::make_pair(&masked,fs::path(id+"_masked.fa")),
                   std::make_pair(&strict,fs::path(id+"_strict_masked.fa")),
                   std::make_pair(&audit,fs::path("mixed_library_recovery.tsv")),
                   std::make_pair(&table,fs::path("consensus_table.tsv")),
                   std::make_pair(&mask,fs::path("mask.tsv"))}) {
      if (!item.first->is_open()) continue;
      std::ifstream in(part.directory/item.second);if(!in)throw std::runtime_error("missing contig output");
      if(item.first==&table) {
        std::string line;while(std::getline(in,line))if(!line.empty()&&line[0]!='#')break;
      } else if(item.first==&mask || item.first==&audit){std::string header;std::getline(in,header);}
      // Empty mask bodies are valid and ostream<<rdbuf would set failbit.
      std::array<char,65536> buffer;
      while(in){in.read(buffer.data(),buffer.size());item.first->write(buffer.data(),in.gcount());}
      if(in.bad())throw std::runtime_error("contig output read failed");
    }
    if(evidence_writer) {
      genotypes::binary::Reader input(part.directory/"genotype_evidence.bin");
      for(size_t i=0;i<input.index().size();++i)evidence_writer->copy(input.index()[i],input.raw(i));
    }
    states.insert(states.end(),part.states.begin(),part.states.end());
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
          sample_mixed += masked_by_mixture(code);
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
struct WriteParts {
  std::vector<std::unique_ptr<Entity>> libraries,samples;
};
using ContigOffsets=std::vector<std::map<std::string,std::streampos>>;
inline Result write(const fs::path &stage, const std::vector<Input> &inputs,
                    const std::string &reference, int min_depth,
                    const Options &options,WriteParts* parts=nullptr,
                    const std::string& only_contig={},const ContigOffsets* offsets=nullptr,
                    const FASTASequence* selected_reference=nullptr) {
  timing::Phase recount_phase("recount");
  std::vector<std::unique_ptr<TableReader>> readers;
  std::vector<std::unique_ptr<Entity>> libraries, samples;
  std::map<std::string, size_t> sample_indices;
  std::vector<size_t> group;
  std::map<std::string, std::vector<size_t>> by_sample;
  for (size_t j=0; j<inputs.size(); ++j)
    by_sample[inputs[j].sample].push_back(j);
  std::vector<const std::vector<size_t> *> members;
  for(const auto& input:inputs)readers.push_back(std::make_unique<TableReader>(input.table));
  if(!only_contig.empty())for(size_t i=0;i<readers.size();++i)
    readers[i]->seek_contig(only_contig,offsets->at(i).at(only_contig));
  for (size_t input_index=0;input_index<inputs.size();++input_index) {
    const auto& input=inputs[input_index];auto& reader=*readers[input_index];
    libraries.push_back(std::make_unique<Entity>(
        input.library, input.sample, "library",
        stage / "library_genomes" / input.library, options, min_depth,options.genotype?&reader.evidence_header():nullptr,reader.evidence_path()));
    auto it = sample_indices.find(input.sample);
    if (it == sample_indices.end()) {
      size_t n = samples.size();
      sample_indices.emplace(input.sample, n);
      members.push_back(&by_sample.at(input.sample));
      genotypes::binary::Header pooled_header;fs::path shared;
      if(options.genotype){
        pooled_header=reader.evidence_header();std::string provenance;size_t members=0;
        for(size_t k=0;k<inputs.size();++k)if(inputs[k].sample==input.sample){
          const auto& h=readers[k]->evidence_header();if(h.reference_sha!=pooled_header.reference_sha||h.contigs.size()!=pooled_header.contigs.size()||!genotypes::same_policy(h.policy,pooled_header.policy))throw std::runtime_error("pooled evidence metadata mismatch");
          for(size_t i=0;i<h.contigs.size();++i)if(h.contigs[i].name!=pooled_header.contigs[i].name||h.contigs[i].length!=pooled_header.contigs[i].length)throw std::runtime_error("pooled contig dictionary mismatch");
          provenance+=inputs[k].library+":"+h.bam_sha+":"+h.provenance+"\n";++members;
        }
        if(members==1)shared=reader.evidence_path();else {pooled_header.bam_sha=sha256_text(provenance);pooled_header.provenance=provenance;}
      }
      samples.push_back(std::make_unique<Entity>(
          input.sample, input.sample, "sample",
          stage / "samples" / input.sample, options, min_depth,options.genotype?&pooled_header:nullptr,shared,by_sample.at(input.sample).size()));
      group.push_back(n);
    } else
      group.push_back(it->second);
  }
  FASTAReader ref(reference);
  FASTASequence sequence;
  const bool contig_parallel=options.genotype&&options.contig_parallel&&options.threads>1&&only_contig.empty();
  if(contig_parallel) {
    ContigOffsets index;for(auto& reader:readers)index.push_back(reader->contig_offsets());
    std::vector<FASTASequence> sequences;std::vector<std::string> names;
    while(ref.next(sequence)){names.push_back(sequence.id);sequences.push_back(sequence);}
    for(const auto& entry:index){if(entry.size()!=names.size())throw std::runtime_error("C5/reference contig mismatch");for(const auto& name:names)if(!entry.count(name))throw std::runtime_error("missing C5 contig");}
    std::vector<WriteParts> spools(names.size());std::vector<std::exception_ptr> errors(names.size());
    auto local_options=options;local_options.threads=1;local_options.report=false;
    const auto work=stage/"contig_recount_spool";fs::create_directories(work);
    #pragma omp parallel for num_threads(options.threads) schedule(dynamic,1)
    for(size_t ci=0;ci<names.size();++ci)try {
      write(work/std::to_string(ci),inputs,reference,min_depth,local_options,&spools[ci],names[ci],&index,&sequences[ci]);
    } catch(...){errors[ci]=std::current_exception();}
    for(size_t ci=0;ci<names.size();++ci) {
      if(errors[ci])std::rethrow_exception(errors[ci]);
      for(size_t j=0;j<libraries.size();++j)libraries[j]->merge(*spools[ci].libraries[j]);
      for(size_t j=0;j<samples.size();++j)samples[j]->merge(*spools[ci].samples[j]);
      fs::remove_all(work/std::to_string(ci));
    }
    fs::remove(work);
  }
  bool used_reference=false;
  auto next_reference=[&](){
    if(!selected_reference)return ref.next(sequence);
    if(used_reference)return false;sequence=*selected_reference;used_reference=true;return true;
  };
  while (next_reference()) {
    if(!only_contig.empty()&&sequence.id!=only_contig)continue;
    // Bound evidence memory independently of contig length. Read and emit in
    // reference order; only likelihood work touches these independent slots.
    constexpr size_t tile_size=1024;
    for(size_t begin=0;begin<sequence.sequence.size();begin+=tile_size) {
      const size_t count=std::min(tile_size,sequence.sequence.size()-begin);
      std::vector<std::vector<Cell>> cells(count,std::vector<Cell>(inputs.size())),
          pooled(count,std::vector<Cell>(samples.size()));
      std::vector<std::vector<Decision>> library_calls(count,std::vector<Decision>(inputs.size())),
          sample_calls(count,std::vector<Decision>(samples.size()));
      std::vector<std::exception_ptr> errors(count);
      for(size_t k=0;k<count;++k)for(size_t j=0;j<inputs.size();++j) {
        auto input=readers[j]->next();
        if(!input || input->first.first!=sequence.id || input->first.second!=begin+k+1)
          throw std::runtime_error("C5 audit coordinates differ from reference: "+inputs[j].library);
        cells[k][j]=std::move(input->second);
      }
      #pragma omp parallel for num_threads(options.threads) schedule(dynamic,16)
      for(size_t k=0;k<count;++k) {
        try {
          std::vector<char> fixed(samples.size(),'N');
          std::vector<bool> conflict(samples.size(),false),mixed(samples.size(),false);
          for(size_t j=0;j<inputs.size();++j) {
            auto& decision=library_calls[k][j];
            decision=decide(cells[k][j],min_depth,options);
            if((options.genotype?decision.masked:decision.majority)!=cells[k][j].called)
              throw std::runtime_error("C5 call differs from its support: "+inputs[j].library);
            auto g=group[j];
            pooled[k][g]+=cells[k][j];
            mixed[g]=mixed[g]||decision.mixed;
            if(decision.fixed) {
              if(fixed[g]!='N'&&fixed[g]!=decision.masked)conflict[g]=true;
              fixed[g]=decision.masked;
            }
          }
          for(size_t j=0;j<samples.size();++j) {
            sample_calls[k][j]=decide(pooled[k][j],min_depth,options,conflict[j],mixed[j]);
            if (options.joint_genotype)
              guard_library_likelihood(sample_calls[k][j], library_calls[k], *members[j]);
          }
        } catch(...) {errors[k]=std::current_exception();}
      }
      for(size_t k=0;k<count;++k) {
        if(errors[k])std::rethrow_exception(errors[k]);
        for(size_t j=0;j<libraries.size();++j)libraries[j]->emit(sequence.id,begin+k,library_calls[k][j]);
        for (size_t j=0; j<samples.size(); ++j)
          samples[j]->emit_sample(sequence.id, begin+k, std::move(sample_calls[k][j]),
                                  library_calls[k], *members[j]);
      }
    }
    for(auto* entities:{&libraries,&samples})for(auto& entity:*entities)entity->finish_contig(sequence.id);
  }
  if(!contig_parallel)for (auto &reader : readers)
    if (reader->next())
      throw std::runtime_error("extra C5 audit positions");
  for (auto *entities : {&libraries, &samples})
    for (auto &entity : *entities)
      entity->close();
  recount_phase.stop();
  timing::Phase report_phase("reports");
  if(parts){parts->libraries=std::move(libraries);parts->samples=std::move(samples);return {};}
  return options.report ? report(stage, libraries, samples, options) : Result{};
}
} // namespace amber::samples
