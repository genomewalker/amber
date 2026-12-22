#include "algorithms/damage_profile.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
using namespace amber;
namespace fs = std::filesystem;
static void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

// Three merged interior witnesses and a complete pair on each contig.
// The fourth witness is a coordinate copy. One third of scored families
// have both substitutions, and all their duplicate copies are damaged.
int main() try {
  auto path = fs::current_path() /
              ("independent-profile-" + std::to_string(getpid()) + ".sam");
  std::ofstream out(path);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << "@HD\tVN:1.6\tSO:coordinate\n";
  for (int i = 0; i < 60; ++i)
    out << "@SQ\tSN:c" << i << "\tLN:200\n";
  for (int i = 0; i < 60; ++i) {
    std::string ref(200, 'A');
    ref[40] = 'C';
    ref[115] = 'G';
    auto sam = [&](std::string id, int flags, int pos, int mate, int len,
                   std::string s) {
      std::string md = std::to_string(s.size());
      if (pos == 41 && s.front() == 'T')
        md = "0C49";
      if (pos == 67 && s.back() == 'A')
        md = "49G0";
      out << id << '\t' << flags << "\tc" << i << '\t' << pos << "\t60\t"
          << s.size() << "M\t" << (mate ? "=" : "*") << '\t' << mate << '\t'
          << len << '\t' << s << '\t' << std::string(s.size(), 'I')
          << "\tZP:f:1\tMD:Z:" << md << '\n';
    };
    for (int j = 0; j < 4; ++j) {
      int start = std::min(j, 2);
      sam("anchor" + std::to_string(j), 0, 1 + start, 0, 0,
          ref.substr(start, 155));
    }
    const bool reverse = i % 2;
    for (int side = 0; side < 2; ++side)
      for (int copy = 0; copy < 3; ++copy) {
        auto value = ref.substr(side ? 66 : 40, 50);
        if (i % 3 == 0 || copy)
          value[side ? 49 : 0] = side ? 'A' : 'T';
        int flag = reverse ? (side ? 83 : 163) : (side ? 147 : 99);
        sam("pair" + std::to_string(copy), flag, side ? 67 : 41, side ? 41 : 67,
            side ? -76 : 76, value);
      }
  }
  out.close();
  DamageComputeConfig c;
  c.independent_calibration = c.pair_ends = c.genotype_extraction = true;
  c.min_baseq = 20;
  c.min_mapq = 0;
  c.min_zp = .9;
  c.require_zp = true;
  c.max_position = 25;
  DamageAnalysis a;
  std::string error;
  if (!compute_damage_analysis(path.string(), a, error, c))
    throw std::runtime_error(error);
  fs::remove(path);
  for (auto b : {a.global_model.stats_5p[0], a.global_model.stats_3p[0]}) {
    std::cout << b.n_mismatches << "/" << b.n_opportunities << "\n";
    check(b.n_opportunities == 60 && b.n_mismatches == 20,
          "unexpected held-out first-base counts");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
