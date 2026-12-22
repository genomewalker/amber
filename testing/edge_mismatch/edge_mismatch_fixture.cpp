// Fixture for src/bin2/clustering/edge_mismatch.h. Build: c++ -std=c++17 -I src testing/edge_mismatch/edge_mismatch_fixture.cpp
// Prints EDGE_MISMATCH_FIXTURE PASS or exits 1.
#include "bin2/clustering/edge_mismatch.h"

#include <cstdio>
#include <string>

namespace em = amber::bin2::edge_mismatch;
using amber::bin2::WeightedEdge;
static int fails = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); fails++; }
}
static bool close(double a, double b) { return std::fabs(a - b) <= 1e-6 * std::max(1.0, std::fabs(b)); }

int main() {
    // damage z: r = (k+0.5)/(n+1); two-proportion z; n = 0 abstains
    {
        em::Terminal a{10, 99}, b{60, 99};
        double ra = 10.5 / 100, rb = 60.5 / 100;
        double z = std::fabs(ra - rb) / std::sqrt(ra * (1 - ra) / 100 + rb * (1 - rb) / 100);
        check(close(em::damage_z(a, b), z), "damage z formula");
        check(std::isnan(em::damage_z(a, em::Terminal{0, 0})), "n = 0 abstains");
    }
    // 12 nodes; TNF: node 0 far from the others; edges form a star from node 1 plus edge (0,1)
    std::vector<std::array<float, 136>> tnf(12);
    for (int i = 0; i < 12; i++)
        for (int j = 0; j < 136; j++) tnf[i][j] = 0.1f + 0.001f * ((i * 7 + j) % 5);
    for (int j = 0; j < 136; j++) tnf[0][j] = (j % 2) ? 1.0f : 0.0f;
    std::vector<em::Terminal> term(12, em::Terminal{20, 200});
    term[2] = {150, 200};  // high damage
    term[3] = {0, 0};      // no evidence
    std::vector<WeightedEdge> base;
    base.emplace_back(1, 0, 1.0f);
    for (int v = 2; v < 12; v++) base.emplace_back(v, 1, 1.0f);
    {
        auto e = base;
        std::vector<uint8_t> f;
        auto s = em::apply(e, 12, term, tnf, &f);
        check(s.damage_used && s.tnf_used, "both terms used");
        check(f[0] == em::kTnf && close(e[0].w, std::exp(-3.0)), "TNF outlier edge x exp(-3)");
        check(f[1] == em::kDamage && close(e[1].w, std::exp(-3.0)), "damage mismatch edge (2,1) x exp(-3)");
        check(f[2] == em::kDamageAbstain && e[2].w == 1.0f, "no-evidence endpoint abstains, weight unchanged");
        check(f[5] == 0 && e[5].w == 1.0f, "ordinary edge unchanged");
        check(s.damage == 1 && s.tnf == 1 && s.both == 0 && s.damage_abstain == 1, "counts");
    }
    {
        auto t2 = term;
        t2[0] = {150, 200};
        auto e = base;
        std::vector<uint8_t> f;
        auto s = em::apply(e, 12, t2, tnf, &f);
        check(f[0] == (em::kTnf | em::kDamage) && close(e[0].w, std::exp(-6.0)) && s.both == 1, "both terms x exp(-6)");
    }
    {
        std::vector<std::array<float, 136>> flat(12, tnf[5]);
        auto e = base;
        auto s = em::apply(e, 12, term, flat);
        check(!s.tnf_used && s.tnf_mad == 0.0, "TNF MAD 0 disables the TNF term");
    }
    {
        auto e = base;
        auto s = em::apply(e, 12, std::vector<em::Terminal>(5), tnf);
        check(!s.damage_used && s.damage == 0 && s.damage_abstain == 0, "wrong-size damage input disables the term");
        auto e2 = base;
        auto s2 = em::apply(e2, 12, {}, {});
        bool same = true;
        for (size_t k = 0; k < e2.size(); k++) same = same && e2[k].w == base[k].w;
        check(!s2.damage_used && !s2.tnf_used && same, "no inputs: no change");
    }
    std::printf(fails ? "EDGE_MISMATCH_FIXTURE FAIL\n" : "EDGE_MISMATCH_FIXTURE PASS\n");
    return fails ? 1 : 0;
}
