#include "algorithms/all_genotype_likelihood.h"
#include <cassert>
#include <iostream>
using namespace amber;
int main() {
  DamageModelResult profile;
  profile.curve_5p.amplitude = profile.curve_3p.amplitude = .18;
  profile.curve_5p.baseline = profile.curve_3p.baseline = .02;
  profile.curve_5p.lambda = profile.curve_3p.lambda = .35;
  auto obs = [&](char base, int distance, bool reverse = false,
                 uint64_t count = 1) {
    return genotypes::Observation{
        genotype_emission_probabilities({base, 30, distance, 40, 40, reverse},
                                        profile),
        count, int(std::string("ACGT").find(base))};
  };
  auto analytic = genotypes::infer({obs('C', 1, false, 2), obs('T', 1)});
  double e = .001, d = .2, pc = (1 - d) * (1 - e) + d * e / 3,
         pt = d * (1 - e) + (1 - d) * e / 3;
  double lc = pc * pc * pt, lt = (e / 3) * (e / 3) * (1 - e),
         other = (e / 3) * (e / 3) * (e / 3);
  assert(std::abs(analytic.posterior[1] - lc / (lc + lt + 2 * other)) < 1e-12);
  for (int g = 0; g < 4; ++g) {
    double total = 0;
    for (char b : std::string("ACGT"))
      total += obs(b, 1).probability[g];
    assert(std::abs(total - 1) < 1e-12);
  }
  auto reverse = genotypes::infer({obs('G', 1, true, 2), obs('A', 1, true)});
  assert(std::abs(reverse.posterior[2] - analytic.posterior[1]) < 1e-12);
  auto interiorT = genotypes::infer({obs('T', 40, false, 3)});
  assert(interiorT.base == 'T');
  auto damaged =
      genotypes::infer({obs('C', 1, false, 80), obs('T', 1, false, 20)});
  assert(damaged.base == 'C');
  auto interiorDamage =
      genotypes::infer({obs('C', 40, false, 98), obs('T', 40, false, 2)});
  assert(interiorDamage.base == 'C');
  profile.curve_5p.amplitude = 0;
  profile.curve_5p.baseline = .8;
  auto ambiguous = genotypes::infer({obs('T', 1, false, 3)});
  assert(ambiguous.base == 'N');
  auto enough = genotypes::infer({obs('T', 1, false, 40)});
  assert(enough.base == 'T');
  std::cout
      << "ANALYTIC_FOUR_BASE_POSTERIOR_AND_REVERSE_ORIENTATION_PASS\nDAMAGE_"
         "END_AND_INTERIOR_C_PRESERVED_TRUE_T_AND_UNIDENTIFIABLE_N_PASS\n";
}
