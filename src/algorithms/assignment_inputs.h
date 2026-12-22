#pragma once
#include "../util/sha256.h"
#include "../util/phase_timer.h"
#include "library_damage_profile.h"
#include "molecule_routes.h"
#include "sample_consensus.h"
#include "sequence_utils.h"
#include "split_halves.h"
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <unistd.h>
namespace amber::assignment {
namespace fs = std::filesystem;
struct Library {
  std::string id, sample;
  fs::path bam, damage_profile;
  std::string damage_profile_sha;
};
inline bool safe_id(const std::string &s) {
  return !s.empty() && s != "." && s != ".." &&
         std::all_of(s.begin(), s.end(), [](unsigned char c) {
           return std::isalnum(c) || c == '_' || c == '-' || c == '.';
         });
}
inline std::ofstream output(const fs::path &p) {
  std::ofstream o(p);
  o.exceptions(std::ios::badbit | std::ios::failbit);
  return o;
}
inline double probability(const std::string &s) {
  size_t n = 0;
  double v = std::stod(s, &n);
  if (n != s.size() || !std::isfinite(v) || v < 0 || v > 1)
    throw std::runtime_error("invalid probability: " + s);
  return v;
}
inline std::vector<Library> manifest(const fs::path &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open manifest: " + path.string());
  std::string line;
  std::vector<Library> libs;
  std::set<std::string> ids, paths;
  size_t num = 0, width = 0;
  while (std::getline(in, line)) {
    ++num;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty() || line[0] == '#')
      continue;
    if (libs.empty() &&
        (line == "library\tsample\tbam" ||
         line ==
             "library\tsample\tbam\tdamage_profile\tdamage_profile_sha256")) {
      size_t n = std::count(line.begin(), line.end(), '\t') + 1;
      if (width && width != n)
        throw std::runtime_error("mixed manifest widths");
      width = n;
      continue;
    }
    auto f = profiles::fields(line);
    size_t n = std::count(line.begin(), line.end(), '\t') + 1;
    if ((n != 3 && n != 5) || f.size() != n || (!width ? false : width != n) ||
        !safe_id(f[0]) || !safe_id(f[1]) || f[2].empty())
      throw std::runtime_error("invalid or mixed-width manifest row " +
                               std::to_string(num));
    width = n;
    fs::path bam = f[2];
    if (bam.is_relative())
      bam = path.parent_path() / bam;
    bam = fs::canonical(bam);
    if (!ids.insert(f[0]).second || !paths.insert(bam.string()).second)
      throw std::runtime_error("duplicate library or BAM at row " +
                               std::to_string(num));
    Library lib{f[0], f[1], bam};
    if (n == 5) {
      fs::path profile = f[3];
      if (profile.is_relative())
        profile = path.parent_path() / profile;
      lib.damage_profile = fs::canonical(profile);
      lib.damage_profile_sha = profiles::hash(f[4]);
    }
    libs.push_back(std::move(lib));
  }
  if (in.bad() || libs.empty())
    throw std::runtime_error("empty/unreadable manifest");
  return libs;
}
struct BamDelete {
  void operator()(bam1_t *b) const { bam_destroy1(b); }
};
struct HeaderDelete {
  void operator()(bam_hdr_t *h) const { bam_hdr_destroy(h); }
};
struct SamDelete {
  void operator()(samFile *s) const {
    if (s)
      sam_close(s);
  }
};
using Bam = std::unique_ptr<bam1_t, BamDelete>;
using Header = std::unique_ptr<bam_hdr_t, HeaderDelete>;
using Sam = std::unique_ptr<samFile, SamDelete>;
inline double zp(const bam1_t *b, const Library &lib) {
  auto *tag = bam_aux_get(b, "ZP");
  std::string context = "library=" + lib.id + " molecule=" + bam_get_qname(b);
  if (!tag || (*tag != 'f' && *tag != 'd'))
    throw std::runtime_error("missing/non-floating ZP: " + context);
  double p = bam_aux2f(tag);
  if (!std::isfinite(p) || p < 0 || p > 1)
    throw std::runtime_error("nonfinite/out-of-range ZP: " + context);
  return p;
}
// Pair validation precedes reference subsetting and per-contig flushing.
// Keep only metadata: sequence/quality storage stays bounded by a contig.
struct PrimaryMate {
  int tid, mtid, flag, mapq;
  hts_pos_t pos, mpos, tlen;
  double posterior;
  char zp_type;
};
struct PrimaryPair {
  std::vector<PrimaryMate> mates;
};
inline bool expects_mate(const bam1_t *b) {
  return (b->core.flag & BAM_FPAIRED) && !(b->core.flag & BAM_FMUNMAP) &&
         !rescued_single(b);
}
inline std::map<std::string, PrimaryPair>
split_pairs(const Library &lib, const std::map<std::string, size_t> &targets) {
  Sam input(sam_open(lib.bam.c_str(), "rb"));
  if (!input)
    throw std::runtime_error("cannot open BAM: " + lib.id);
  Header header(sam_hdr_read(input.get()));
  if (!header)
    throw std::runtime_error("invalid BAM header: " + lib.id);
  std::map<std::string, PrimaryPair> pairs;
  Bam b(bam_init1());
  int rc;
  while ((rc = sam_read1(input.get(), header.get(), b.get())) >= 0) {
    const auto &c = b->core;
    if (c.flag & (BAM_FUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY))
      continue;
    const double posterior = zp(b.get(), lib);
    if (!expects_mate(b.get()))
      continue;
    std::string name = bam_get_qname(b.get());
    auto &pair = pairs[name];
    pair.mates.push_back({c.tid, c.mtid, c.flag, c.qual, c.pos, c.mpos, c.isize,
                          posterior, char(*bam_aux_get(b.get(), "ZP"))});
    if (pair.mates.size() > 2)
      throw std::runtime_error("more than two primary records: library=" +
                               lib.id + " molecule=" + name);
  }
  if (rc != -1)
    throw std::runtime_error("BAM pair-validation read error");
  for (auto it = pairs.begin(); it != pairs.end();) {
    const auto &name = it->first;
    const auto &mates = it->second.mates;
    const std::string context = "library=" + lib.id + " molecule=" + name;
    if (mates.size() != 2)
      throw std::runtime_error("mate missing from BAM: " + context);
    const auto &a = mates[0];
    const auto &b = mates[1];
    const bool different_ends =
        bool(a.flag & BAM_FREAD1) != bool(b.flag & BAM_FREAD1);
    const bool reciprocal = a.mtid == b.tid && b.mtid == a.tid &&
                            a.pos == b.mpos && b.pos == a.mpos &&
                            different_ends;
    if (!reciprocal)
      throw std::runtime_error("nonreciprocal primary mates: " + context);
    if (a.tid < 0 || b.tid < 0 || a.tid >= header->n_targets ||
        b.tid >= header->n_targets)
      throw std::runtime_error("invalid primary pair target: " + context);
    const bool selected_a = targets.count(header->target_name[a.tid]);
    const bool selected_b = targets.count(header->target_name[b.tid]);
    if (a.tid != b.tid && (selected_a || selected_b)) {
      // These are not a same-placement fragem pair unit. Audit both per-record
      // posteriors without averaging/minimising; exclude before any ZP cutoff.
      if (!selected_a)
        std::swap(it->second.mates[0], it->second.mates[1]);
      ++it;
    } else {
      if (a.tid == b.tid) {
        if (a.tlen == 0 || a.tlen != -b.tlen ||
            bool(a.flag & BAM_FREVERSE) == bool(b.flag & BAM_FREVERSE))
          throw std::runtime_error("nonreciprocal primary mates: " + context);
        if (a.posterior != b.posterior)
          throw std::runtime_error("unequal mate ZP (tolerance=0): " + context);
      }
      it = pairs.erase(it);
    }
  }
  return pairs;
}
inline void keep_rescued_single_unpaired(bam1_t *b) {
  if (!rescued_single(b) &&
      !((b->core.flag & BAM_FPAIRED) && (b->core.flag & BAM_FMUNMAP)))
    return;
  // Trust only an explicit input rescue/unmapped-mate declaration; never rescue
  // a record whose mate was discarded by our target or assignment filters.
  b->core.flag &= ~(BAM_FPAIRED | BAM_FPROPER_PAIR | BAM_FMUNMAP |
                    BAM_FMREVERSE | BAM_FREAD1 | BAM_FREAD2);
  b->core.mtid = -1;
  b->core.mpos = -1;
  b->core.isize = 0;
  if (bam_aux_update_str(b, "ZU", -1, "single-mate") < 0)
    throw std::runtime_error("cannot preserve rescued-single annotation");
}
struct Counts {
  uint64_t kept = 0, mapq = 0, duplicate = 0, zp = 0, unselected = 0,
           kept_records = 0, duplicate_records = 0, mapq_records = 0,
           zp_records = 0, aligned_bases = 0, low_baseq = 0,
           ambiguous_bases = 0, split_pair = 0, split_pair_records = 0;
};
inline std::vector<Counts> filter(const Library &lib,
                                  const std::vector<double> &levels,
                                  int min_mapq, int min_baseq,
                                  const std::map<std::string, size_t> &targets,
                                  const std::vector<fs::path> &dirs,
                                  std::ostream &audit, std::ostream &summary) {
  Sam in(sam_open(lib.bam.c_str(), "rb"));
  if (!in)
    throw std::runtime_error("cannot open BAM: " + lib.bam.string());
  Header h(sam_hdr_read(in.get()));
  if (!h)
    throw std::runtime_error("bad BAM header");
  hts_idx_t *idx = sam_index_load(in.get(), lib.bam.c_str());
  if (!idx)
    throw std::runtime_error("input BAM must be indexed: " + lib.id);
  hts_idx_destroy(idx);
  const auto splits = split_pairs(lib, targets);
  std::vector<Sam> outs;
  std::vector<Counts> counts(levels.size());
  for (const auto &d : dirs) {
    fs::create_directories(d);
    outs.emplace_back(sam_open((d / "assigned.bam").c_str(), "wb"));
    if (!outs.back() || sam_hdr_write(outs.back().get(), h.get()) < 0)
      throw std::runtime_error("BAM output header failed");
  }
  for (int i = 0; i < h->n_targets; ++i) {
    auto t = targets.find(h->target_name[i]);
    if (t != targets.end() && t->second != h->target_len[i])
      throw std::runtime_error("reference/BAM length mismatch: " +
                               std::string(h->target_name[i]));
  }
  uint64_t ordinal = 0, unmapped = 0, secondary = 0, supplementary = 0,
           outside = 0, records = 0;
  for (auto &c : counts)
    c.split_pair = splits.size();
  for (const auto &[name, pair] : splits) {
    const auto &a = pair.mates[0];
    const auto &b = pair.mates[1];
    if (name.find_first_of("\t\r\n") != std::string::npos)
      throw std::runtime_error("unsafe molecule name");
    const int selected_records = int(targets.count(h->target_name[a.tid])) +
                                 int(targets.count(h->target_name[b.tid]));
    ++ordinal;
    for (double level : levels) {
      const double cutoff = a.zp_type == 'f' ? double(float(level)) : level;
      audit << lib.id << '\t' << lib.sample << '\t' << h->target_name[a.tid]
            << '\t' << name << '\t' << ordinal << '\t' << a.posterior << '\t'
            << std::min(a.mapq, b.mapq) << '\t' << level << '\t' << cutoff
            << "\tsplit_pair\t2\t" << h->target_name[b.tid] << '\t'
            << b.posterior << '\t' << selected_records << '\n';
    }
  }
  std::vector<Bam> owned;
  int tid = -1;
  hts_pos_t lastpos = -1;
  std::vector<bam1_t *> reads;
  auto flush = [&]() {
    if (owned.empty())
      return;
    reads.clear();
    for (auto &b : owned)
      reads.push_back(b.get());
    // Validate every primary tag before selection or a numeric comparison.
    std::vector<double> ps;
    for (auto *b : reads)
      ps.push_back(zp(b, lib));
    std::map<std::string, std::vector<int>> names;
    for (size_t i = 0; i < reads.size(); ++i)
      if (expects_mate(reads[i]))
        names[bam_get_qname(reads[i])].push_back(i);
    for (const auto &[name, v] : names) {
      if (v.size() > 2)
        throw std::runtime_error("ambiguous primary mate group: library=" +
                                 lib.id + " molecule=" + name);
      if (v.size() == 2) {
        if (!reciprocal_mates(reads[v[0]], reads[v[1]]))
          throw std::runtime_error("nonreciprocal primary mates: library=" +
                                   lib.id + " molecule=" + name);
        if (ps[v[0]] != ps[v[1]])
          throw std::runtime_error("unequal mate ZP (tolerance=0): library=" +
                                   lib.id + " molecule=" + name);
      }
    }
    auto routes = molecule_placements(reads, 0);
    std::vector<std::vector<bool>> keep(levels.size(),
                                        std::vector<bool>(reads.size()));
    for (size_t i = 0; i < reads.size(); ++i) {
      if (!routes[i].selected) {
        for (auto &c : counts)
          ++c.unselected;
        continue;
      }
      if (routes[i].mate >= 0 && !routes[i].leader)
        continue;
      int mate = routes[i].mate;
      int mq = reads[i]->core.qual;
      bool dup = reads[i]->core.flag & BAM_FDUP;
      if (mate >= 0) {
        mq = std::min(mq, int(reads[mate]->core.qual));
        dup |= reads[mate]->core.flag & BAM_FDUP;
      }
      const auto name = std::string(bam_get_qname(reads[i]));
      if (name.find_first_of("\t\r\n") != std::string::npos)
        throw std::runtime_error("unsafe molecule name");
      ++ordinal;
      uint64_t nb = 0, nlow = 0, namb = 0;
      for (int k : {int(i), mate})
        if (k >= 0) {
          const auto *b = reads[k];
          int q = 0;
          const auto *cg = bam_get_cigar(b);
          for (int ci = 0; ci < b->core.n_cigar; ++ci) {
            int op = bam_cigar_op(cg[ci]), n = bam_cigar_oplen(cg[ci]);
            if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF)
              for (int bq = q; bq < q + n; ++bq) {
                ++nb;
                int base = bam_seqi(bam_get_seq(b), bq);
                if (bam_get_qual(b)[bq] < min_baseq)
                  ++nlow;
                else if (base != 1 && base != 2 && base != 4 && base != 8)
                  ++namb;
              }
            if (bam_cigar_type(op) & 1)
              q += n;
          }
        }
      for (size_t j = 0; j < levels.size(); ++j) {
        // Compare in the tag's storage precision: decimal 0.9 encoded as ZP:f
        // must meet a declared 0.9 cutoff, without a general epsilon
        // relaxation.
        const double cutoff = *bam_aux_get(reads[i], "ZP") == 'f'
                                  ? double(float(levels[j]))
                                  : levels[j];
        std::string reason = dup              ? "duplicate"
                             : mq < min_mapq  ? "mapq"
                             : ps[i] < cutoff ? "zp"
                                              : "kept";
        auto &c = counts[j];
        const int nr = mate >= 0 ? 2 : 1;
        if (reason == "duplicate") {
          ++c.duplicate;
          c.duplicate_records += nr;
        } else if (reason == "mapq") {
          ++c.mapq;
          c.mapq_records += nr;
        } else if (reason == "zp") {
          ++c.zp;
          c.zp_records += nr;
        } else {
          ++c.kept;
          c.kept_records += nr;
          c.aligned_bases += nb;
          c.low_baseq += nlow;
          c.ambiguous_bases += namb;
          keep[j][i] = true;
          if (mate >= 0)
            keep[j][mate] = true;
        }
        audit << lib.id << '\t' << lib.sample << '\t' << h->target_name[tid]
              << '\t' << name << '\t' << ordinal << '\t' << ps[i] << '\t' << mq
              << '\t' << levels[j] << '\t' << cutoff << '\t' << reason << '\t'
              << (mate >= 0 ? 2 : 1) << '\t'
              << (mate >= 0 ? h->target_name[reads[mate]->core.tid] : ".")
              << '\t'
              << (mate >= 0 ? ps[mate]
                            : std::numeric_limits<double>::quiet_NaN())
              << '\t' << (mate >= 0 ? 2 : 1) << '\n';
      }
    }
    // Original coordinate order, not molecule order, is required for indexing.
    for (size_t i = 0; i < reads.size(); ++i)
      for (size_t j = 0; j < levels.size(); ++j)
        if (keep[j][i] && sam_write1(outs[j].get(), h.get(), reads[i]) < 0)
          throw std::runtime_error("BAM output write failed");
    owned.clear();
  };
  Bam b(bam_init1());
  int rc;
  while ((rc = sam_read1(in.get(), h.get(), b.get())) >= 0) {
    ++records;
    int flag = b->core.flag;
    if (flag & BAM_FSECONDARY) {
      ++secondary;
      continue;
    }
    if (flag & BAM_FSUPPLEMENTARY) {
      ++supplementary;
      continue;
    }
    if (flag & BAM_FUNMAP) {
      ++unmapped;
      continue;
    }
    if (b->core.tid < 0 || b->core.tid >= h->n_targets)
      throw std::runtime_error("invalid mapped target");
    zp(b.get(), lib);
    if (!targets.count(h->target_name[b->core.tid])) {
      ++outside;
      continue;
    }
    if (expects_mate(b.get()) && splits.count(bam_get_qname(b.get()))) {
      for (auto &c : counts)
        ++c.split_pair_records;
      continue;
    }
    keep_rescued_single_unpaired(b.get());
    if (b->core.tid != tid) {
      if (b->core.tid < tid)
        throw std::runtime_error("BAM not coordinate sorted");
      flush();
      tid = b->core.tid;
      lastpos = -1;
    }
    if (b->core.pos < lastpos)
      throw std::runtime_error("BAM not coordinate sorted");
    lastpos = b->core.pos;
    owned.emplace_back(bam_dup1(b.get()));
  }
  if (rc != -1)
    throw std::runtime_error("BAM read error");
  flush();
  for (size_t j = 0; j < levels.size(); ++j) {
    auto *s = outs[j].release();
    if (sam_close(s) < 0)
      throw std::runtime_error("BAM close failed");
    if (sam_index_build((dirs[j] / "assigned.bam").c_str(), 14) < 0)
      throw std::runtime_error("filtered BAM index failed");
    const auto &c = counts[j];
    summary << lib.id << '\t' << lib.sample << '\t' << levels[j] << '\t'
            << records << '\t' << unmapped << '\t' << secondary << '\t'
            << supplementary << '\t' << c.unselected << '\t' << c.duplicate
            << '\t' << c.mapq << '\t' << c.zp << '\t' << c.kept << '\t'
            << outside << '\t' << c.duplicate_records << '\t' << c.mapq_records
            << '\t' << c.zp_records << '\t' << c.kept_records << '\t'
            << c.aligned_bases << '\t' << c.low_baseq << '\t'
            << c.ambiguous_bases << '\t' << c.split_pair << '\t'
            << c.split_pair_records << '\n';
  }
  return counts;
}
inline std::map<std::string, std::string> fasta(const fs::path &p) {
  std::ifstream in(p);
  if (!in)
    throw std::runtime_error("missing ladder FASTA: " + p.string());
  std::map<std::string, std::string> out;
  std::string line, id;
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] == '>') {
      id = line.substr(1);
      if (!out.emplace(id, "").second)
        throw std::runtime_error("duplicate FASTA id");
    } else if (!line.empty()) {
      if (id.empty() || line.find_first_not_of("ACGTN") != std::string::npos)
        throw std::runtime_error("bad FASTA");
      out[id] += line;
    }
  }
  if (in.bad() || out.empty())
    throw std::runtime_error("empty/unreadable FASTA");
  return out;
}
// Step A prepares library-scoped evidence. Sample pooling is explicitly Step B.
inline int
workflow(const std::vector<std::string> &args,
         const std::function<int(std::vector<std::string>,
                                 const profiles::Request *)> &legacy) {
  std::string list, bam, library, sample, ref, out, global_profile,
      global_profile_sha;
  bool write_profile = false;
  std::optional<uint64_t> split_seed;
  bool separate_pass=false;
  bool phase_timers=false;
  std::optional<double> primary;
  std::set<double> levelset;
  std::vector<std::string> forward;
  int mapq = 30, baseq = 20, consensus_depth = 0;
  samples::Options sample_options;
  bool replicate_samples_explicit = false;
  bool pair = false, all = false, depth = false;
  const std::set<std::string> valued = {"--contigs",
                                        "--bam",
                                        "--output",
                                        "--library-type",
                                        "--min-length",
                                        "--min-mapq",
                                        "--min-baseq",
                                        "--threads",
                                        "--damage-positions",
                                        "--em-iterations",
                                        "--min-ancient-depth",
                                        "--min-modern-depth",
                                        "--length-weight",
                                        "--mode-length-ancient",
                                        "--std-length-ancient",
                                        "--mode-length-modern",
                                        "--std-length-modern",
                                        "--identity-weight",
                                        "--mode-identity-ancient",
                                        "--std-identity-ancient",
                                        "--mode-identity-modern",
                                        "--std-identity-modern",
                                        "--prior",
                                        "--modern-bam-threshold",
                                        "--ancient-bam-threshold",
                                        "--consensus-min-depth",
                                        "--consensus-channel",
                                        "--genotype-folds", "--genotype-posterior",
                                        "--consensus-mask-ends",
                                        "--divergence"};
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &a = args[i];
    auto value = [&]() {
      if (++i >= args.size() || args[i].rfind("--", 0) == 0)
        throw std::runtime_error("missing value: " + a);
      return args[i];
    };
    if(a=="--interior-veto") {auto v=value();if(v!="off"&&v!="ta"&&v!="raw-ctga")throw std::runtime_error("invalid interior veto scope");sample_options.interior_veto=v;forward.insert(forward.end(),{a,v});}
    else if(a=="--independent-damage") {sample_options.independent_damage=true;forward.push_back(a);}
    else if(a=="--terminal-recovery") {sample_options.terminal_recovery=true;}
    else if(a=="--joint-genotype") {sample_options.joint_genotype=true;forward.push_back(a);}
    else if(a=="--genotype-oxidation") forward.push_back(a);
    else if(a=="--damage-genotype") {sample_options.genotype=true;sample_options.mixed=true;forward.push_back(a);}
    else if(a=="--genotype-posterior") {auto v=value();sample_options.genotype_posterior=probability(v);forward.insert(forward.end(),{a,v});}
    else if (a == "--split-halves")
      split_seed = samples::integer(value());
    else if (a == "--write-damage-profile")
      write_profile = true;
    else if (a == "--damage-profile")
      global_profile = value();
    else if (a == "--damage-profile-sha256")
      global_profile_sha = profiles::hash(value());
    else if (a == "--g1-separate-pass") separate_pass=true;
    else if (a == "--phase-timers") phase_timers=true;
    else if (a == "--mixed-mask") {
      const auto v = value();
      const auto comma = v.find(',');
      if (comma == std::string::npos ||
          v.find(',', comma + 1) != std::string::npos)
        throw std::runtime_error("--mixed-mask requires MINOR,DEPTH");
      sample_options.minor = probability(v.substr(0, comma));
      sample_options.mixed_depth = samples::integer(v.substr(comma + 1));
      if (sample_options.minor <= 0 || sample_options.minor > 0.5 ||
          !sample_options.mixed_depth)
        throw std::runtime_error("invalid mixed mask thresholds");
      sample_options.mixed = true;
    } else if (a == "--replicate-report")
      sample_options.report = true;
    else if (a == "--replicate-max-discordance")
      sample_options.max_discordance = probability(value());
    else if (a == "--replicate-min-shared") {
      auto n = samples::integer(value());
      if (!n)
        throw std::runtime_error("replicate minimum shared must be positive");
      sample_options.min_shared = n;
    } else if (a == "--replicate-samples") {
      replicate_samples_explicit = true;
      sample_options.replicate_samples.clear();
      std::istringstream in(value());
      std::string id;
      while (std::getline(in, id, ',')) {
        if (!safe_id(id) || !sample_options.replicate_samples.insert(id).second)
          throw std::runtime_error("invalid replicate sample list");
      }
      if (sample_options.replicate_samples.size() < 2)
        throw std::runtime_error(
            "replicate report requires at least two declared samples");
    } else if (a == "--bam-list")
      list = value();
    else if (a == "--library-id")
      library = value();
    else if (a == "--sample-id")
      sample = value();
    else if (a == "--min-zp")
      primary = probability(value());
    else if (a == "--zp-ladder") {
      std::string v = value();
      if (v.empty() || v.back() == ',')
        throw std::runtime_error("empty ladder entry");
      std::istringstream in(v);
      std::string s;
      while (std::getline(in, s, ','))
        levelset.insert(probability(s));
    } else if (a == "--bam")
      bam = value();
    else if (a == "--output")
      out = value();
    else {
      forward.push_back(a);
      if (valued.count(a)) {
        auto v = value();
        forward.push_back(v);
        if(a=="--threads"){sample_options.threads=std::stoi(v);if(sample_options.threads<1)throw std::runtime_error("threads must be positive");}
        if (a == "--contigs")
          ref = v;
        if (a == "--min-mapq") {
          size_t n = 0;
          mapq = std::stoi(v, &n);
          if (n != v.size() || mapq < 0 || mapq > 255)
            throw std::runtime_error("bad MAPQ");
        }
        if (a == "--min-baseq") {
          size_t n = 0;
          baseq = std::stoi(v, &n);
          if (n != v.size() || baseq < 0 || baseq > 255)
            throw std::runtime_error("bad baseQ");
        }
        if (a == "--consensus-min-depth") {
          auto n = samples::integer(v);
          if (!n || n > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("bad consensus depth");
          consensus_depth = int(n);
          depth = true;
        }
        if (a == "--consensus-channel")
          all = v == "all";
      }
      if (a == "--pair-ends")
        pair = true;
    }
  }
  if (!primary || ref.empty() || out.empty() || !pair || !all || !depth)
    throw std::runtime_error(
        "Step A requires --min-zp, --contigs, --output, --pair-ends, "
        "--consensus-channel all and --consensus-min-depth");
  if (split_seed && std::find(forward.begin(), forward.end(),
                              "--fixed-damage") == forward.end())
    throw std::runtime_error("--split-halves requires --fixed-damage; floor is "
                             "conditional on shared estimation");
  if (sample_options.independent_damage && !sample_options.genotype)
    throw std::runtime_error("--independent-damage requires --damage-genotype");
  if (sample_options.terminal_recovery && !(sample_options.independent_damage && sample_options.joint_genotype))
    throw std::runtime_error("--terminal-recovery requires --independent-damage and --joint-genotype");
  if (sample_options.joint_genotype && !sample_options.genotype)
    throw std::runtime_error("--joint-genotype requires --damage-genotype");
  if (sample_options.report &&
      (!sample_options.min_shared || !sample_options.max_discordance))
    throw std::runtime_error(
        "--replicate-report requires --replicate-min-shared and "
        "--replicate-max-discordance");
  if (sample_options.report && !replicate_samples_explicit)
    throw std::runtime_error("--replicate-report requires --replicate-samples");
  if (!sample_options.report &&
      (sample_options.min_shared || sample_options.max_discordance ||
       replicate_samples_explicit))
    throw std::runtime_error("replicate parameters require --replicate-report");
  if (std::find(forward.begin(), forward.end(), "--write-consensus-table") ==
      forward.end())
    forward.push_back("--write-consensus-table");
  std::vector<samples::Input> sample_inputs;
  std::map<std::string, size_t> targets;
  {
    FASTAReader reader(ref);
    FASTASequence seq;
    while (reader.next(seq)) {
      if (!targets.emplace(seq.id, seq.sequence.size()).second)
        throw std::runtime_error("duplicate reference contig: " + seq.id);
    }
    if (targets.empty())
      throw std::runtime_error("empty reference");
  }
  std::vector<Library> libs;
  if (!list.empty()) {
    if (!bam.empty() || !library.empty() || !sample.empty())
      throw std::runtime_error(
          "--bam-list conflicts with --bam/--library-id/--sample-id");
    libs = manifest(fs::absolute(list));
  } else {
    if (bam.empty() || !safe_id(library) || !safe_id(sample))
      throw std::runtime_error(
          "single-BAM assignment requires --bam --library-id --sample-id");
    libs.push_back({library, sample, fs::canonical(bam)});
  }
  if (sample_options.terminal_recovery) {
    std::map<std::string, size_t> by_sample;
    for (const auto& lib : libs) ++by_sample[lib.sample];
    if (std::none_of(by_sample.begin(), by_sample.end(),
                     [](const auto& item) { return item.second >= 3; }))
      throw std::runtime_error("--terminal-recovery requires a pool of at least three libraries");
  }
  if (global_profile.empty() != global_profile_sha.empty())
    throw std::runtime_error(
        "--damage-profile requires --damage-profile-sha256");
  if (!global_profile.empty()) {
    if (libs.size() != 1 || !libs.front().damage_profile.empty())
      throw std::runtime_error(
          "a global damage profile requires exactly one unbound library");
    libs.front().damage_profile = fs::canonical(global_profile);
    libs.front().damage_profile_sha = global_profile_sha;
  }
  levelset.insert(*primary);
  std::vector<double> levels(levelset.begin(), levelset.end());
  fs::path destination = fs::absolute(out);
  if(separate_pass)sample_options.contig_parallel=false;
  FileHashMode file_hash_mode(!separate_pass);
  if (fs::exists(destination))
    throw std::runtime_error("assignment output must not exist: " +
                             destination.string());
  fs::create_directories(destination.parent_path());
  fs::path stage =
      destination.string() + ".partial." + std::to_string(getpid());
  if (!fs::create_directory(stage))
    throw std::runtime_error("staging output already exists");
  timing::Session phase_session(phase_timers);
  auto provenance = output(stage / "provenance.tsv");
  provenance << "kind\tlibrary\tsample\tpath_or_value\tsha256\n";
  std::vector<std::pair<fs::path, std::string>> inputs;
  auto pin = [&](const std::string &kind, const Library *l, const fs::path &p) {
    auto hash = sha256_file(p.string());
    inputs.emplace_back(p, hash);
    provenance << kind << '\t' << (l ? l->id : ".") << '\t'
               << (l ? l->sample : ".") << '\t' << fs::absolute(p).string()
               << '\t' << hash << '\n';
    return hash;
  };
  const auto reference_hash = pin("reference", nullptr, ref);
  pin("binary", nullptr, fs::read_symlink("/proc/self/exe"));
  if (!list.empty())
    pin("manifest", nullptr, list);
  std::string argv;
  for (const auto &a : args) {
    if (a.find_first_of("\t\r\n") != std::string::npos)
      throw std::runtime_error("control character in argument");
    argv += std::to_string(a.size()) + ":" + a;
  }
  provenance << "arguments\t.\t.\t" << argv << '\t' << sha256_text(argv)
             << '\n';
  provenance
      << "contract\t.\t.\tZP_float;mate_tolerance=0;MAPQ=min;exclude=unmapped,"
         "secondary,supplementary,duplicate,split_pair;sample_pooling=within_"
         "sample_only\t.\n";
  auto audit = output(stage / "molecules.tsv"),
       loss = output(stage / "losses.tsv"),
       summary = output(stage / "ladder.tsv"),
       resolved = output(stage / "libraries.tsv"),
       origins = output(stage / "model_origins.tsv");
  origins << "library\tsample\tlevel\tthreshold\torigin\tprofile_"
             "path\tfiltered_pool_sha256\n";
  struct ModelLevel {
    std::string prefix, library, level, origin;
  };
  std::vector<ModelLevel> model_levels;
  audit << std::setprecision(17)
        << "library\tsample\tcontig\tqname\tordinal\tzp\tmin_"
           "mapq\tthreshold\teffective_threshold\tdecision\trecords\tmate_"
           "contig\tmate_zp\tselected_records\n";
  loss << std::setprecision(17)
       << "library\tsample\tthreshold\tinput_records\tunmapped_"
          "records\tsecondary_records\tsupplementary_records\tunselected_"
          "records\tduplicate_molecules\tmapq_molecules\tzp_molecules\tkept_"
          "molecules\toutside_reference_records\tduplicate_records\tmapq_"
          "records\tzp_records\tkept_records\taligned_raw_bases\tlow_baseq_raw_"
          "bases\tambiguous_raw_bases\tsplit_pair\tsplit_pair_records\n";
  summary << std::setprecision(17)
          << "library\tsample\tthreshold\tprimary\tcallable\tshared_with_"
             "primary\tdifferences_from_primary\tsplit_pair\tmodel_origin\n";
  resolved << "library\tsample\tbam\tprimary_level\n";
  for (const auto &l : libs) {
    const auto source_hash = pin("bam", &l, l.bam);
    if (!l.damage_profile.empty() &&
        pin("damage_profile", &l, l.damage_profile) != l.damage_profile_sha)
      throw std::runtime_error("damage-profile hash mismatch: " + l.id);
    fs::path index;
    for (const auto &p :
         {fs::path(l.bam.string() + ".csi"), fs::path(l.bam.string() + ".bai"),
          fs::path(l.bam).replace_extension(".bai")})
      if (fs::exists(p)) {
        index = p;
        break;
      }
    if (index.empty())
      throw std::runtime_error("missing BAM index: " + l.id);
    pin("index", &l, index);
    std::vector<fs::path> dirs;
    for (size_t j = 0; j < levels.size(); ++j)
      dirs.push_back(stage / "libraries" / l.id /
                     ("level_" + std::to_string(j)));
    const auto filter_counts =
        filter(l, levels, mapq, baseq, targets, dirs, audit, loss);
    std::vector<std::map<std::string, std::string>> calls;
    size_t pi =
        std::find(levels.begin(), levels.end(), *primary) - levels.begin();
    sample_inputs.push_back(
        {l.id, l.sample, dirs[pi] / "calls" / "consensus_table.tsv"});
    resolved << l.id << '\t' << l.sample << '\t' << l.bam.string() << '\t' << pi
             << '\n';
    for (size_t j = 0; j < levels.size(); ++j) {
      auto a = forward;
      a.insert(a.end(), {"--bam", (dirs[j] / "assigned.bam").string(),
                         "--output", (dirs[j] / "calls").string()});
      profiles::Request request;
      request.serial_calibration=separate_pass;
      request.genotype_evidence=sample_options.genotype && j==pi;
      request.genotype_mixed=sample_options.mixed;request.genotype_minor=sample_options.minor;request.genotype_mixed_depth=sample_options.mixed_depth;
      request.write = write_profile || (split_seed && j == pi);
      request.context.library = l.id;
      request.context.sample = l.sample;
      request.context.reference_sha = reference_hash;
      request.context.source_bam_sha = source_hash;
      request.context.pool_sha =
          sha256_file((dirs[j] / "assigned.bam").string());
      request.context.filters = {
          {"assignment_schema", "AMBER_assignment_v1"},
          {"min_zp", profiles::number(levels[j])},
          {"duplicate_policy", "FDUP_either_mate"},
          {"split_pair_policy", "exclude_cross_contig"},
          {"mate_zp_policy", "exact_equal_same_placement"},
          {"target_policy", "selected_reference"},
          {"excluded_flags", "unmapped_secondary_supplementary"}};
      if (j == pi && !l.damage_profile.empty()) {
        request.input = l.damage_profile;
        request.expected_sha = l.damage_profile_sha;
      }
      const std::string origin = request.input.empty()
                                     ? "estimated"
                                     : "loaded:" + request.expected_sha;
      model_levels.push_back({fs::relative(dirs[j], stage).string() + "/", l.id,
                              std::to_string(j), origin});
      const auto half_base=stage / "split_halves" / "libraries" / l.id;
      if(split_seed && j==pi) {
        timing::Phase phase("g7_halves");
        halves::split(dirs[j]/"assigned.bam",l.id,*split_seed,half_base);
        if(sample_options.genotype && !separate_pass) {
          request.batch=std::make_shared<profiles::G1Batch>();
          request.batch->seed=*split_seed;request.batch->library=l.id;
          for(int h=0;h<2;++h){
            request.batch->directories[h]=half_base/(h?"B":"A")/"calls";
            request.batch->pool_sha[h]=sha256_file((half_base/(h?"B":"A")/"assigned.bam").string());
          }
        }
      }
      int rc = legacy(a, &request);
      if (split_seed && j == pi && rc == 0) {
        const auto base = stage / "split_halves" / "libraries" / l.id;
        const auto profile = dirs[j] / "calls" / "library_damage_profile.tsv";
        auto context = request.context;
        // Restore the exact context emitted by the primary worker, which adds
        // the fit settings to the assignment filters.
        std::ifstream meta(profile);
        std::string line;
        while (std::getline(meta, line)) {
          auto f = profiles::fields(line);
          if (f.size() == 2 && f[0].rfind("filter.", 0) == 0)
            context.filters[f[0].substr(7)] = f[1];
        }
        auto model =
            profiles::load(profile, sha256_file(profile.string()), context);
        for (const auto *half : {"A", "B"}) {
          auto half_args = forward;
          half_args.insert(half_args.end(),
                           {"--bam", (base / half / "assigned.bam").string(),
                            "--output", (base / half / "calls").string()});
          profiles::Request half_request=request;
          half_request.batch_half=std::string(half)=="A"?0:1;
          half_request.write=false;half_request.input.clear();half_request.expected_sha.clear();
          half_request.training_pool_sha=context.pool_sha;
          half_request.context = context;
          half_request.context.pool_sha =
              sha256_file((base / half / "assigned.bam").string());
          half_request.shared_model = &model;
          timing::Phase half_phase("g7_halves");
          if (legacy(half_args, &half_request))
            throw std::runtime_error("half library call failed: " + l.id);
        }
      }
      origins << l.id << '\t' << l.sample << '\t' << j << '\t'
              << std::setprecision(17) << levels[j] << '\t' << origin << '\t'
              << (request.write ? fs::relative(dirs[j] / "calls" /
                                                   "library_damage_profile.tsv",
                                               stage)
                                      .string()
                                : ".")
              << '\t' << request.context.pool_sha << '\n';
      if (rc)
        throw std::runtime_error("library call failed: " + l.id +
                                 " exit=" + std::to_string(rc));
      calls.push_back(fasta(dirs[j] / "calls" / "all_consensus.fa"));
    }
    for (size_t j = 0; j < levels.size(); ++j) {
      uint64_t callable = 0, shared = 0, diff = 0;
      if (calls[j].size() != calls[pi].size())
        throw std::runtime_error("ladder contig mismatch");
      for (const auto &[id, seq] : calls[j]) {
        auto it = calls[pi].find(id);
        if (it == calls[pi].end() || it->second.size() != seq.size())
          throw std::runtime_error("ladder coordinates mismatch");
        for (size_t k = 0; k < seq.size(); ++k) {
          callable += seq[k] != 'N';
          if (seq[k] != 'N' && it->second[k] != 'N') {
            ++shared;
            diff += seq[k] != it->second[k];
          }
        }
      }
      summary << l.id << '\t' << l.sample << '\t' << levels[j] << '\t'
              << (j == pi) << '\t' << callable << '\t' << shared << '\t' << diff
              << '\t' << filter_counts[j].split_pair << '\t'
              << (j == pi && !l.damage_profile.empty()
                      ? "loaded:" + l.damage_profile_sha
                      : "estimated")
              << '\n';
    }
  }
  if (split_seed) {
    timing::Phase phase("g7_halves_matched");
    halves::report(stage / "split_halves", sample_inputs, ref, consensus_depth,
                   sample_options, *split_seed);
  }
  const auto sample_result = samples::write(stage, sample_inputs, ref,
                                            consensus_depth, sample_options);
  timing::Phase reports_phase("reports");
  audit.close();
  loss.close();
  summary.close();
  resolved.close();
  provenance.close();
  origins.close();
  for (const auto &[p, hash] : inputs)
    if (sha256_file(p.string()) != hash)
      throw std::runtime_error("input changed during run: " + p.string());
  auto complete = output(stage / "complete.tsv");
  complete << std::setprecision(17)
           << "status\tpath\tsha256\tlibrary\tlevel\tmodel_origin";
  if (sample_result.requested)
    complete << "\tgate\tobserved_min_shared\tobserved_max_discordance\tmin_"
                "shared\tmax_discordance\tmissing_samples";
  complete << '\n';
  std::vector<fs::path> products;
  for (const auto &e : fs::recursive_directory_iterator(stage))
    if (e.is_regular_file() && e.path() != stage / "complete.tsv")
      products.push_back(e.path());
  std::sort(products.begin(), products.end());
  for (const auto &p : products) {
    complete << (sample_result.passed ? "PASS" : "GATE_FAILED") << '\t'
             << fs::relative(p, stage).string() << '\t'
             << sha256_file(p.string());
    const std::string relative = fs::relative(p, stage).string();
    const ModelLevel *model = nullptr;
    for (const auto &candidate : model_levels)
      if (relative.rfind(candidate.prefix, 0) == 0) {
        model = &candidate;
        break;
      }
    if (model)
      complete << '\t' << model->library << '\t' << model->level << '\t'
               << model->origin;
    else
      complete << "\t.\t.\tsee:model_origins.tsv";
    if (sample_result.requested)
      complete << '\t' << (sample_result.passed ? "passed" : "failed") << '\t'
               << sample_result.min_shared_observed << '\t'
               << sample_result.max_discordance_observed << '\t'
               << *sample_options.min_shared << '\t'
               << *sample_options.max_discordance << '\t'
               << (sample_result.missing_samples.empty()
                       ? "."
                       : sample_result.missing_samples);
    complete << '\n';
  }
  complete.close();
  reports_phase.stop();
  if(phase_timers)phase_session.recorder.write(stage/"phases.tsv");
  fs::rename(stage, destination);
  return sample_result.passed ? 0 : 2;
}
} // namespace amber::assignment
