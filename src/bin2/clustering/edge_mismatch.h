#pragma once
// Opt-in fixed edge penalty for damage or TNF mismatch between the two endpoints of a clustering edge
// (bin --edge-mismatch-penalty). Applied to the edges given to Leiden, after the distance cutoff and SCG adjustment.
//
// Damage: per contig, pooled terminal counts k = C->T at 5' position 0 + G->A at 3' position 0 and n = their
// opportunities; r = (k + 0.5) / (n + 1) as in finalize_damage_counts. Edge z = |r_u - r_v| / sqrt(se_u^2 + se_v^2),
// se^2 = r (1 - r) / (n + 1). An endpoint with n = 0 has no damage evidence and the damage term abstains for that edge.
// TNF: L2 distance between the endpoints' 136-dim TNF vectors; robust z over this edge list,
// z = (d - median) / (1.4826 * MAD). MAD = 0 or no TNF disables the TNF term.
// Each term with z > 3 multiplies the weight by exp(-3); both terms give exp(-6). The constants are those of
// resolve --outlier-mad 3 and of the shared-SCG-marker edge penalty; they are not configurable.
#include "bin2/clustering/clustering_types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace amber::bin2::edge_mismatch {

constexpr double kZ = 3.0;
constexpr double kFactor = 3.0;
enum Flag : uint8_t { kDamage = 1, kTnf = 2, kDamageAbstain = 4 };

struct Terminal {
    uint64_t k = 0;
    uint64_t n = 0;
};

struct Stats {
    size_t edges = 0, damage = 0, tnf = 0, both = 0, damage_abstain = 0;
    bool damage_used = false, tnf_used = false;
    double tnf_median = NAN, tnf_mad = NAN;
};

inline double damage_z(const Terminal& a, const Terminal& b) {
    if (a.n == 0 || b.n == 0) return NAN;
    double ra = (a.k + 0.5) / (a.n + 1.0), rb = (b.k + 0.5) / (b.n + 1.0);
    double v = ra * (1.0 - ra) / (a.n + 1.0) + rb * (1.0 - rb) / (b.n + 1.0);
    return std::fabs(ra - rb) / std::sqrt(v);
}

inline double tnf_dist(const std::array<float, 136>& a, const std::array<float, 136>& b) {
    double s = 0.0;
    for (int j = 0; j < 136; j++) {
        double d = static_cast<double>(a[j]) - b[j];
        s += d * d;
    }
    return std::sqrt(s);
}

inline double median_of(std::vector<double> v) {
    size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if (v.size() % 2) return hi;
    return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + m));
}

// term and tnf are indexed by contig; an empty vector, or one whose size is not n_nodes, disables that term.
inline Stats apply(std::vector<WeightedEdge>& edges, size_t n_nodes, const std::vector<Terminal>& term,
                   const std::vector<std::array<float, 136>>& tnf, std::vector<uint8_t>* flags = nullptr) {
    Stats s;
    s.edges = edges.size();
    s.damage_used = term.size() == n_nodes && n_nodes > 0;
    std::vector<double> dist;
    if (tnf.size() == n_nodes && !edges.empty()) {
        dist.resize(edges.size());
        std::vector<double> fin;
        fin.reserve(edges.size());
        for (size_t k = 0; k < edges.size(); k++) {
            dist[k] = tnf_dist(tnf[edges[k].u], tnf[edges[k].v]);
            if (std::isfinite(dist[k])) fin.push_back(dist[k]);
        }
        if (!fin.empty()) {
            s.tnf_median = median_of(fin);
            for (double& x : fin) x = std::fabs(x - s.tnf_median);
            s.tnf_mad = median_of(fin);
            s.tnf_used = s.tnf_mad > 0.0 && std::isfinite(s.tnf_mad);
        }
    }
    if (flags) flags->assign(edges.size(), 0);
    for (size_t k = 0; k < edges.size(); k++) {
        uint8_t f = 0;
        if (s.damage_used) {
            double z = damage_z(term[edges[k].u], term[edges[k].v]);
            if (!std::isfinite(z)) {
                f |= kDamageAbstain;
                s.damage_abstain++;
            } else if (z > kZ) {
                f |= kDamage;
            }
        }
        if (s.tnf_used && std::isfinite(dist[k]) && (dist[k] - s.tnf_median) / (1.4826 * s.tnf_mad) > kZ) f |= kTnf;
        int m = ((f & kDamage) ? 1 : 0) + ((f & kTnf) ? 1 : 0);
        s.damage += (f & kDamage) ? 1 : 0;
        s.tnf += (f & kTnf) ? 1 : 0;
        s.both += m == 2;
        if (m) edges[k].w = static_cast<float>(edges[k].w * std::exp(-kFactor * m));
        if (flags) (*flags)[k] = f;
    }
    return s;
}

}  // namespace amber::bin2::edge_mismatch
