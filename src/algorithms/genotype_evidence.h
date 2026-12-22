#pragma once
#include "../util/sha256.h"
#include "../util/phase_timer.h"
#include "all_genotype_likelihood.h"
#include "consensus_policy.h"
#include "genotype_binary.h"
#include <iomanip>
#include <map>
#include <sstream>
#include <tuple>
namespace amber::genotypes {
struct Evidence {
  bool enabled = false;
  char reference = 0;
  std::vector<Observation> observations;
};
struct Site {
  Call full, interior;
  char base = 'N';
  std::string reason;
  std::string interior_decision="not_applicable";
};
inline Site call_site(const Evidence &e, const Policy &policy) {
  Site result;
  timing::Phase calling_phase("calling");
  result.full = infer(e.observations, policy);
  calling_phase.stop();
  timing::Phase veto_phase("interior_veto");
  std::vector<Observation> inside;
  for (const auto &o : e.observations)
    if (o.interior)
      inside.push_back(o);
  result.interior = infer(inside, policy);
  result.base = result.full.base;
  result.reason = result.full.reason;
  // An interior conflict has the same evidential weight for a retained
  // assembly allele as for a proposed substitution.
  if (result.base != 'N' &&
      result.interior.base != 'N' && result.interior.base != result.base) {
    result.base = 'N';
    result.reason = "interior_rescue_conflict";
  }
  const bool targeted = policy.interior_veto == "ta" ?
      (result.full.base == 'T' || result.full.base == 'A') :
      policy.interior_veto == "raw-ctga" &&
      ((e.reference == 'C' && result.full.base == 'T') ||
       (e.reference == 'G' && result.full.base == 'A'));
  if(targeted && result.reason=="interior_rescue_conflict"){
    result.interior_decision=result.reason;
    return result;
  }
  if(targeted)result.interior_decision="rescued";
  if (targeted && (result.interior.base != result.full.base ||
      result.interior.depth < 3 ||
      *std::max_element(result.interior.posterior.begin(), result.interior.posterior.end()) < .99)) {
    result.base = 'N';
    const bool mixed_only = result.interior.depth >= 3 &&
        result.interior.unmasked == result.full.base &&
        result.interior.reason == "likelihood_mixed";
    result.reason = mixed_only ? "interior_likelihood_mixed" : "terminal_unrescued";
    result.interior_decision=result.reason;
  }
  return result;
}
inline std::string columns() {
  return "genotype_reference\tpost_A\tpost_C\tpost_G\tpost_T\tfraction_"
         "A\tfraction_C\tfraction_G\tfraction_T\tinterior_call\tinterior_post_"
         "A\tinterior_post_C\tinterior_post_G\tinterior_post_T\tgenotype_"
         "reason\tinterior_depth\tinterior_decision";
}
inline std::string extra(const Evidence &e, const Site &site) {
  std::ostringstream out;
  out << std::setprecision(17) << e.reference;
  for (auto p : site.full.posterior)
    out << '\t' << p;
  for (auto p : site.full.fraction)
    out << '\t' << p;
  out << '\t' << site.interior.base;
  for (auto p : site.interior.posterior)
    out << '\t' << p;
  out << '\t' << site.reason << '\t' << site.interior.depth << '\t'
      << site.interior_decision;
  return out.str();
}
inline std::array<double, 4> quantize(std::array<double, 4> p) {
  for (auto &value : p)
    value = static_cast<float>(value);
  return p;
}
inline binary::Row binary_row(uint32_t contig, uint32_t pos,
                              const Evidence &evidence) {
  binary::Row row;
  row.contig = contig;
  row.pos = pos;
  for (const auto &o : evidence.observations) {
    binary::Observation b;
    for (int g = 0; g < 4; ++g)
      b.probability[g] = static_cast<float>(o.probability[g]);
    b.flags = (o.flags & ~3u) | o.observed_base;
    if (o.interior)
      b.flags &= ~12u;
    else if (!(b.flags & 12u))
      b.flags |= 12u;
    if (o.count > SIZE_MAX - row.observations.size())
      throw std::runtime_error("binary observation count overflow");
    for (uint64_t i = 0; i < o.count; ++i)
      row.observations.push_back(b);
  }
  return row;
}
inline std::vector<Observation> from_binary(const binary::Row &row) {
  std::vector<Observation> result;
  result.reserve(row.observations.size());
  for (const auto &b : row.observations) {
    Observation o;
    for (int g = 0; g < 4; ++g)
      o.probability[g] = b.probability[g];
    o.observed_base = b.flags & 3;
    o.interior = ((b.flags >> 2) & 3) == 0;
    o.flags = b.flags;
    result.push_back(o);
  }
  return result;
}
inline bool same_policy(const Policy &a, const Policy &b) {
  return a.min_depth == b.min_depth && a.min_posterior == b.min_posterior &&
         a.mixed == b.mixed && a.mixed_depth == b.mixed_depth &&
         a.minor == b.minor && a.interior_veto == b.interior_veto;
}
inline void write_locator(std::ostream &out, const std::filesystem::path &table,
                          const std::filesystem::path &sidecar,
                          const binary::Header &h) {
  out << "# genotype_binary\t"
      << std::filesystem::relative(sidecar, table.parent_path())
             .generic_string()
      << '\t' << h.reference_sha << '\t' << h.bam_sha << '\n';
}
inline void write_policy(std::ostream &out, const Policy &p) {
  out << std::setprecision(17) << "# genotype_policy " << p.min_depth << ' '
      << p.min_posterior << ' ' << p.mixed << ' ' << p.mixed_depth << ' '
      << p.minor << ' ' << p.interior_veto << '\n';
}
inline void write_header(std::ostream &out) {
  std::ostringstream old;
  write_consensus_table_header(old);
  auto text = old.str();
  auto at = text.find("# posterior=");
  auto end = text.find('\n', at);
  if (at != std::string::npos)
    text.replace(at, end - at,
                 "# all-channel posterior=uniform-prior damage genotype "
                 "posterior; ancestor/modern posterior unavailable");
  out << text.substr(0, text.size() - 1) << '\t' << columns() << '\n';
}
inline void write_row(std::ostream &out, const std::string &name,
                      const ConsensusTableRow &row, const std::string &extra) {
  std::ostringstream base;
  write_consensus_table_row(base, name, row);
  auto text = base.str();
  out << text.substr(0, text.size() - 1) << '\t' << extra << '\n';
}
} // namespace amber::genotypes
