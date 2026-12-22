#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace amber::genotypes {

// ZP is conditional on the supplied candidate placements. A misplaced
// observation is modelled by averaging its emissions over a uniform base.
// This preserves the probability of the observed symbol and is independent
// of the contig allele. Apply once, after mate overlap suppression.
inline std::array<double,4> placement_emission(std::array<double,4> p, double zp) {
    if (!std::isfinite(zp) || zp < 0 || zp > 1)
        throw std::invalid_argument("invalid joint-genotype placement weight");
    if (zp == 1) return p;
    const double background = (p[0] + p[1] + p[2] + p[3]) / 4;
    for (double &x : p) x = zp * x + (1 - zp) * background;
    return p;
}

// One shared allele vs independent uniform alleles per library. Each
// posterior must come from the same uniform-prior, four-base likelihood.
// Uniform/empty libraries cancel. Work in log space across libraries.
template<class Libraries>
inline double shared_log_bf(const Libraries &libraries,
                            const std::vector<size_t> &members) {
    std::array<double,4> joint{};
    for (size_t j : members) {
        const auto &p = libraries.at(j).allele_posterior;
        for (size_t g=0; g<4; ++g)
            joint[g] += std::log(std::max(p[g], 1e-300) * 4);
    }
    const double best = *std::max_element(joint.begin(),joint.end());
    double sum = 0;
    for (double x : joint) sum += std::exp(x - best);
    return best + std::log(sum / 4);
}

// Predeclared sensitivity guard. This is a likelihood ratio threshold,
// not a posterior probability of biological heterogeneity.
inline constexpr double independent_odds = 100.0;
} // namespace amber::genotypes
