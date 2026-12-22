#pragma once
#include "damage_likelihood.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace amber::genotypes {
struct Observation {
  std::array<double, 4> probability;
  uint64_t count = 1;
  int observed_base = 0;
  bool interior = false;
  uint8_t flags = 0;
};
struct Policy {
  int min_depth = 3;
  double min_posterior = .99;
  bool mixed = true;
  uint64_t mixed_depth = 5;
  double minor = .2;
  std::string interior_veto = "off";
};
struct Call {
  std::array<double, 4> posterior{.25, .25, .25, .25},
      fraction{.25, .25, .25, .25};
  uint64_t depth = 0;
  char unmasked = 'N', base = 'N';
  bool mixed = false, converged = true;
  int iterations = 0;
  std::string reason = "below_depth";
};
inline Call infer(const std::vector<Observation> &observations,
                  const Policy &policy = {}) {
  if (policy.min_depth < 3 || !std::isfinite(policy.min_posterior) ||
      policy.min_posterior < .25 || policy.min_posterior > 1 ||
      policy.minor <= 0 || policy.minor > .5 || !policy.mixed_depth)
    throw std::invalid_argument("invalid damage genotype policy");
  Call out;
  std::array<double, 4> logs{};
  for (const auto &observation : observations) {
    if (!observation.count)
      continue;
    if (observation.count > std::numeric_limits<uint64_t>::max() - out.depth)
      throw std::overflow_error("genotype depth overflow");
    out.depth += observation.count;
    bool any = false;
    for (int g = 0; g < 4; ++g) {
      double p = observation.probability[g];
      if (!std::isfinite(p) || p < 0 || p > 1)
        throw std::invalid_argument("invalid genotype emission");
      any |= p > 0;
      logs[g] += observation.count * std::log(std::max(p, 1e-300));
    }
    if (!any)
      throw std::invalid_argument("zero likelihood for every genotype");
  }
  if (!out.depth)
    return out;
  const double maximum = *std::max_element(logs.begin(), logs.end());
  double norm = 0;
  for (int g = 0; g < 4; ++g) {
    out.posterior[g] = std::exp(logs[g] - maximum);
    norm += out.posterior[g];
  }
  for (auto &p : out.posterior)
    p /= norm; // uniform prior over A/C/G/T, no reference preference
  int best = std::max_element(out.posterior.begin(), out.posterior.end()) -
             out.posterior.begin();
  if (out.depth >= uint64_t(policy.min_depth) &&
      out.posterior[best] >= policy.min_posterior)
    out.unmasked = "ACGT"[best];
  out.reason = out.depth < uint64_t(policy.min_depth) ? "below_depth"
               : out.unmasked == 'N'                  ? "below_posterior"
                                                      : "PASS";
  // Concave likelihood mixture, not raw alternate fraction. Pairwise exact
  // coordinate maximization permits boundary zeros. Plain EM approaches a
  // zero-frequency boundary arbitrarily slowly and can mislabel a calibrated
  // damage-only site as numerical nonconvergence.
  out.fraction.fill(.25);
  out.converged = false;
  for (int iter = 0; iter < 4096; ++iter) {
    const auto before = out.fraction;
    for (int a = 0; a < 4; ++a)
      for (int b = a + 1; b < 4; ++b) {
        const double mass = out.fraction[a] + out.fraction[b];
        if (mass == 0)
          continue;
        const auto derivative = [&](double fraction) {
          double gradient = 0;
          for (const auto &o : observations) {
            double denominator = 0;
            for (int g = 0; g < 4; ++g)
              if (g != a && g != b)
                denominator += out.fraction[g] * o.probability[g];
            denominator += fraction * o.probability[a] +
                           (mass - fraction) * o.probability[b];
            gradient += o.count * (o.probability[a] - o.probability[b]) /
                        std::max(denominator, 1e-300);
          }
          return gradient;
        };
        double fraction;
        if (derivative(0) <= 0)
          fraction = 0;
        else if (derivative(mass) >= 0)
          fraction = mass;
        else {
          double left = 0, right = mass;
          for (int step = 0; step < 60; ++step) {
            double middle = (left + right) * .5;
            if (derivative(middle) > 0)
              left = middle;
            else
              right = middle;
          }
          fraction = (left + right) * .5;
        }
        out.fraction[a] = fraction;
        out.fraction[b] = mass - fraction;
      }
    double change = 0;
    for (int g = 0; g < 4; ++g)
      change = std::max(change, std::abs(out.fraction[g] - before[g]));
    out.iterations = iter + 1;
    if (change < 1e-10) {
      out.converged = true;
      break;
    }
  }
  auto ordered = out.fraction;
  std::sort(ordered.begin(), ordered.end());
  out.mixed = policy.mixed && out.depth >= policy.mixed_depth &&
              ordered[2] >= policy.minor;
  out.base = out.unmasked;
  if (!out.converged) {
    out.base = 'N';
    out.reason = "allele_fraction_not_converged";
  } else if (out.mixed) {
    out.base = 'N';
    out.reason = "likelihood_mixed";
  }
  return out;
}
} // namespace amber::genotypes
