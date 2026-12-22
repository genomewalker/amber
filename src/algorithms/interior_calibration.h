#pragma once
#include "molecule_routes.h"
#include <array>
#include <map>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace amber {
// Use a single deterministic observation per physical endpoint family in the
// calibration pass only. This is a conservative proxy, not a UMI assignment.
inline void
select_calibration_families(const std::vector<bam1_t *> &reads,
                            std::vector<MoleculePlacement> &routes) {
  std::map<std::tuple<int64_t, int64_t, bool>, size_t> chosen;
  auto drop = [&](size_t i) {
    auto &p = routes[i];
    p.selected = false;
    if (p.mate >= 0)
      routes[p.mate].selected = false;
  };
  for (size_t i = 0; i < routes.size(); ++i) {
    auto &p = routes[i];
    if (!p.selected || !p.leader)
      continue;
    if (p.route == MoleculeRoute::single) {
      drop(i);
      continue;
    }
    int64_t lo = std::min(p.end5, p.end3), hi = std::max(p.end5, p.end3);
    if (p.route == MoleculeRoute::merged) {
      lo = reads[i]->core.pos;
      hi = bam_endpos(reads[i]) - 1;
      auto *c = bam_get_cigar(reads[i]);
      int n = reads[i]->core.n_cigar;
      auto clip = [&](int j) {
        int op = bam_cigar_op(c[j]);
        return op == BAM_CSOFT_CLIP || op == BAM_CHARD_CLIP;
      };
      for (int j = 0; j < n && clip(j); ++j)
        lo -= bam_cigar_oplen(c[j]);
      for (int j = n - 1; j >= 0 && clip(j); --j)
        hi += bam_cigar_oplen(c[j]);
    } else if (p.reverse ? p.end5 <= p.end3 : p.end5 >= p.end3) {
      drop(i);
      continue;
    }
    auto [it, first] = chosen.emplace(std::make_tuple(lo, hi, p.reverse), i);
    if (!first) {
      auto &prev = it->second;
      if (std::strcmp(bam_get_qname(reads[i]), bam_get_qname(reads[prev])) <
          0) {
        drop(prev);
        prev = i;
      } else
        drop(i);
    }
  }
}

struct InteriorVotes {
  std::array<uint32_t, 4> count{};
  static bool eligible(int q, int five, int three, int left, int right) {
    return q >= 30 && q != 255 && std::min({five, three, left, right}) > 15;
  }
  void add(char base) {
    auto i = std::string_view("ACGT").find(base);
    if (i < 4)
      ++count[i];
  }
  char held_out(char base, bool contributed) const {
    auto votes = count;
    if (contributed) {
      auto i = std::string_view("ACGT").find(base);
      if (i >= 4 || !votes[i])
        throw std::logic_error("inconsistent interior votes");
      --votes[i];
    }
    auto best = std::max_element(votes.begin(), votes.end());
    auto n = std::accumulate(votes.begin(), votes.end(), uint64_t{0});
    return n >= 3 && 5ULL * (*best) >= 4ULL * n ? "ACGT"[best - votes.begin()]
                                                : 'N';
  }
};
} // namespace amber
