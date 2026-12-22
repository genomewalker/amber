// Fixture for terminal_walk / is_molecule_end (src/bin2/damage_mask.h): which alignment ends count as molecule ends
// and which (distance, query index, reference offset) each terminal base gets.
// Build: c++ -std=c++17 -I src -I $CONDA_PREFIX/include testing/molecule_end/molecule_end_fixture.cpp
// Prints MOLECULE_END_FIXTURE PASS or exits 1.
#include "bin2/damage_mask.h"

#include <cstdio>

using amber::bin2::terminal_walk;
static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); fails++; }
}
static uint32_t C(int len, int op) { return static_cast<uint32_t>(len) << BAM_CIGAR_SHIFT | op; }
static bool first(const std::vector<amber::bin2::TerminalBase>& v, int p, int q, int r) {
    return !v.empty() && v[0].p == p && v[0].q == q && v[0].r == r;
}

int main() {
    const uint32_t m50[] = {C(50, BAM_CMATCH)};
    const uint16_t pf = BAM_FPAIRED | BAM_FREAD1, pr = BAM_FPAIRED | BAM_FREAD1 | BAM_FREVERSE;
    const uint16_t r2f = BAM_FPAIRED | BAM_FREAD2, r2r = BAM_FPAIRED | BAM_FREAD2 | BAM_FREVERSE;
    // merged / single-end: both ends, forward or reverse
    for (uint16_t f : {uint16_t(0), uint16_t(BAM_FREVERSE)}) {
        auto l = terminal_walk(m50, 1, 50, f, true, 15, 15), r = terminal_walk(m50, 1, 50, f, false, 15, 15);
        check(l.size() == 15 && first(l, 0, 0, 0) && l[14].p == 14 && l[14].q == 14, "SE left end, 15 positions");
        check(r.size() == 15 && first(r, 0, 49, 0) && r[14].q == 35 && r[14].r == 14, "SE right end, 15 positions");
    }
    // paired mates: only the 5' end in read orientation (left if forward, right if reverse), read1 and read2 alike
    for (uint16_t f : {pf, r2f}) {
        check(!terminal_walk(m50, 1, 50, f, true, 15, 15).empty(), "forward mate: left (5') end counted");
        check(terminal_walk(m50, 1, 50, f, false, 15, 15).empty(), "forward mate: right (inner 3') end dropped");
    }
    for (uint16_t f : {pr, r2r}) {
        check(terminal_walk(m50, 1, 50, f, true, 15, 15).empty(), "reverse mate: left (inner 3') end dropped");
        check(!terminal_walk(m50, 1, 50, f, false, 15, 15).empty(), "reverse mate: right (5') end counted");
    }
    // soft clips: distance from the read end includes the clip; query index skips it; reference offset starts at 0
    const uint32_t s5[] = {C(5, BAM_CSOFT_CLIP), C(45, BAM_CMATCH)};
    check(first(terminal_walk(s5, 2, 50, 0, true, 15, 15), 5, 5, 0), "5S45M left starts at p 5, q 5");
    check(terminal_walk(s5, 2, 50, 0, true, 15, 15).size() == 10, "5S45M left stops at p 14");
    check(first(terminal_walk(s5, 2, 50, 0, false, 15, 15), 0, 49, 0), "5S45M right unclipped");
    const uint32_t s3[] = {C(35, BAM_CMATCH), C(15, BAM_CSOFT_CLIP)};
    check(terminal_walk(s3, 2, 50, 0, false, 15, 15).empty(), "35M15S right: clip covers all 15 positions");
    check(first(terminal_walk(s3, 2, 50, 0, false, 20, 20), 15, 34, 0), "35M15S right with max_p 20: p 15, q 34");
    // indel next to the end: walk stops at the aligned block
    const uint32_t ind[] = {C(3, BAM_CMATCH), C(1, BAM_CINS), C(46, BAM_CMATCH)};
    check(terminal_walk(ind, 3, 50, 0, true, 15, 15).size() == 3, "3M1I46M left walks 3 bases");
    const uint32_t del[] = {C(46, BAM_CMATCH), C(2, BAM_CDEL), C(4, BAM_CMATCH)};
    auto rd = terminal_walk(del, 3, 50, 0, false, 15, 15);
    check(rd.size() == 4 && rd[3].q == 46 && rd[3].r == 3, "46M2D4M right walks 4 bases");
    // hard-clipped end abstains; the other end still counts
    const uint32_t h[] = {C(5, BAM_CHARD_CLIP), C(50, BAM_CMATCH)};
    check(terminal_walk(h, 2, 50, 0, true, 15, 15).empty(), "5H50M left abstains");
    check(first(terminal_walk(h, 2, 50, 0, false, 15, 15), 0, 49, 0), "5H50M right counts");
    const uint32_t h3[] = {C(50, BAM_CMATCH), C(5, BAM_CHARD_CLIP)};
    check(terminal_walk(h3, 2, 50, 0, false, 15, 15).empty(), "50M5H right abstains");
    const uint32_t hs[] = {C(5, BAM_CHARD_CLIP), C(5, BAM_CSOFT_CLIP), C(45, BAM_CMATCH)};
    check(terminal_walk(hs, 3, 50, 0, true, 15, 15).empty(), "5H5S45M left abstains");
    // equivalent CIGAR spellings give the same walk in both directions
    const uint32_t eqx[] = {C(5, BAM_CEQUAL), C(1, BAM_CDIFF), C(44, BAM_CEQUAL)};
    const uint32_t eqx3[] = {C(44, BAM_CEQUAL), C(1, BAM_CDIFF), C(5, BAM_CEQUAL)};
    for (bool left : {true, false}) {
        auto a = terminal_walk(m50, 1, 50, 0, left, 15, 15);
        for (const uint32_t* c : {eqx, eqx3}) {
            auto b = terminal_walk(c, 3, 50, 0, left, 15, 15);
            bool same = a.size() == b.size();
            for (size_t j = 0; same && j < a.size(); j++) same = a[j].p == b[j].p && a[j].q == b[j].q && a[j].r == b[j].r;
            check(same, "50M and =/X spellings walk identically");
        }
    }
    // max_i caps the walk
    check(terminal_walk(m50, 1, 50, 0, true, 15, 6).size() == 6, "max_i caps walked bases");
    std::printf(fails ? "MOLECULE_END_FIXTURE FAIL\n" : "MOLECULE_END_FIXTURE PASS\n");
    return fails ? 1 : 0;
}
