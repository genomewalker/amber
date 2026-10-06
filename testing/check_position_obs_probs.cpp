// Check for position_obs_probs: with divergence > 0, P(obs | ref) sums to 1 over the four observed bases for every
// reference base, quality and damage endpoint, in both classes. Build: g++ -std=c++17 -Isrc/algorithms -Iinclude
#include "damage_read_classifier.h"
#include <cstdio>
int main() {
    int bad = 0;
    for (double dv : {1e-4, 0.002, 0.01, 0.3})
        for (double q : {0.001, 0.01, 0.1})
            for (double d : {0.0, 0.05, 0.5, 1.0})
                for (char r : {'A', 'C', 'G', 'T'}) {
                    double sa = 0, sm = 0;
                    for (char o : {'A', 'C', 'G', 'T'}) { double a, m; amber::position_obs_probs(r, o, q, d, d, dv, a, m); sa += a; sm += m; }
                    if (std::abs(sa - 1) > 1e-9 || std::abs(sm - 1) > 1e-9) { printf("FAIL dv=%g q=%g d=%g ref=%c anc=%.12f mod=%.12f\n", dv, q, d, r, sa, sm); bad++; }
                }
    printf(bad ? "FAILED %d\n" : "OK\n", bad);
    return bad != 0;
}
