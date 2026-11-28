#pragma once
// Damage-type mismatches in one alignment, read orientation: ref C -> read T counted by distance from the read 5' end and
// ref G -> read A by distance from the read 3' end. Needs the MD tag (returns 0 without it). Positions count the full
// read (soft clips included), matching pysam query_length in amber_dmgpush_20261125/sens/idsens.py.
//   damage_mismatches(aln, win)            fixed window: each such mismatch within `win` nt counts 1.
//   damage_posterior_mismatches(aln, c)    each such mismatch counts its per-position posterior P(damage | mismatch)
//                                          from a DamageCurve (0 beyond the curve).
#include <htslib/sam.h>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace amber::bin2 {

// Calls f(ref_base, read_base, d5, d3) for every MD mismatch, bases and distances in read orientation.
template <typename F>
inline void walk_mismatches(const bam1_t* aln, F&& f) {
    const uint8_t* md = bam_aux_get(aln, "MD");
    if (!md) return;
    const char* p = bam_aux2Z(md);
    const uint32_t* cig = bam_get_cigar(aln);
    std::vector<int> qpos;
    int q = 0;
    for (uint32_t i = 0; i < aln->core.n_cigar; ++i) {
        int op = bam_cigar_op(cig[i]), len = bam_cigar_oplen(cig[i]);
        if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF) for (int k = 0; k < len; ++k) qpos.push_back(q++);
        else if (op == BAM_CINS || op == BAM_CSOFT_CLIP) q += len;
    }
    const uint8_t* seq = bam_get_seq(aln);
    const int L = aln->core.l_qseq;
    const bool rev = aln->core.flag & BAM_FREVERSE;
    auto comp = [](char c) { return c == 'A' ? 'T' : c == 'C' ? 'G' : c == 'G' ? 'C' : c == 'T' ? 'A' : 'N'; };
    size_t idx = 0;
    while (*p) {
        if (std::isdigit(static_cast<unsigned char>(*p))) {
            char* end;
            idx += std::strtol(p, &end, 10);
            p = end;
        } else if (*p == '^') {
            ++p;
            while (*p && std::isalpha(static_cast<unsigned char>(*p))) ++p;
        } else {
            char rb = static_cast<char>(std::toupper(static_cast<unsigned char>(*p++)));
            if (idx < qpos.size()) {
                int qp = qpos[idx];
                char qb = seq_nt16_str[bam_seqi(seq, qp)];
                int d5 = rev ? L - 1 - qp : qp, d3 = L - 1 - d5;
                if (rev) { rb = comp(rb); qb = comp(qb); }
                f(rb, qb, d5, d3);
            }
            ++idx;
        }
    }
}

inline int damage_mismatches(const bam1_t* aln, int win) {
    int n = 0;
    walk_mismatches(aln, [&](char rb, char qb, int d5, int d3) {
        if ((rb == 'C' && qb == 'T' && d5 < win) || (rb == 'G' && qb == 'A' && d3 < win)) ++n;
    });
    return n;
}

// p5[i]: P(damage | ref C -> read T at distance i from the read 5' end); p3[i]: same for ref G -> read A from the 3' end.
// File (damage_curve.py): leading '#' lines skipped, then TSV header "end pos ... posterior" with end in {5p, 3p}, pos 0..n-1 contiguous per end,
// posterior finite in [0,1]; anything else throws.
struct DamageCurve { std::vector<double> p5, p3; };

inline DamageCurve load_damage_curve(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open damage curve " + path);
    std::string line;
    while (std::getline(in, line) && !line.empty() && line[0] == '#') {}
    std::vector<std::string> h;
    { std::istringstream ss(line); std::string t; while (std::getline(ss, t, '\t')) h.push_back(t); }
    int ie = -1, ip = -1, iq = -1;
    for (int i = 0; i < static_cast<int>(h.size()); ++i) {
        if (h[i] == "end") ie = i; else if (h[i] == "pos") ip = i; else if (h[i] == "posterior") iq = i;
    }
    if (ie < 0 || ip < 0 || iq < 0) throw std::runtime_error("damage curve header lacks end/pos/posterior: " + path);
    DamageCurve c;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::vector<std::string> f;
        { std::istringstream ss(line); std::string t; while (std::getline(ss, t, '\t')) f.push_back(t); }
        if (static_cast<int>(f.size()) <= std::max(ie, std::max(ip, iq))) throw std::runtime_error("short damage curve row");
        auto& v = f[ie] == "5p" ? c.p5 : f[ie] == "3p" ? c.p3 : throw std::runtime_error("damage curve end not 5p/3p");
        size_t pos = std::stoul(f[ip]);
        double q = std::stod(f[iq]);
        if (pos != v.size() || !std::isfinite(q) || q < 0.0 || q > 1.0) throw std::runtime_error("bad damage curve row: " + line);
        v.push_back(q);
    }
    if (c.p5.empty() || c.p3.empty()) throw std::runtime_error("damage curve lacks 5p or 3p rows: " + path);
    return c;
}

inline double damage_posterior_mismatches(const bam1_t* aln, const DamageCurve& c) {
    double s = 0.0;
    walk_mismatches(aln, [&](char rb, char qb, int d5, int d3) {
        if (rb == 'C' && qb == 'T' && d5 < static_cast<int>(c.p5.size())) s += c.p5[d5];
        else if (rb == 'G' && qb == 'A' && d3 < static_cast<int>(c.p3.size())) s += c.p3[d3];
    });
    return s;
}

}  // namespace amber::bin2
