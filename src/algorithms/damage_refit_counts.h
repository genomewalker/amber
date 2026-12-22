#pragma once
#include <vector>
namespace amber {
// Distances are one-based. Entries0..14 are terminal positions1..15;
// entries15..19 explicitly supply the existing fitter's interior baseline16..20.
inline void accumulate_fixed_refit(std::vector<double>& n, std::vector<double>& k,
                                   int distance, double weight, bool mismatch) {
    if(distance<1 || distance>20) return;
    const auto index=static_cast<size_t>(distance-1);
    n.at(index)+=weight;
    if(mismatch)k.at(index)+=weight;
}
}
