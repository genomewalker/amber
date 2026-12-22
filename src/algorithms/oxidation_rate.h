#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace amber {
// First three cells are C>A in molecule orientation, last three are G>T.
// Prefer the nearer physical end on short molecules; ties go to the 5' cell.
inline int oxidation_cell(char truth, int five, int three) {
    if ((truth != 'C' && truth != 'G') || five < 1 || three < 1) return -1;
    int position = 2;
    if (std::min(five, three) <= 5) position = five <= three ? 0 : 1;
    return (truth == 'G' ? 3 : 0) + position;
}
struct OxidationCount {
    uint64_t opportunities = 0, mismatches = 0;
    double expected_errors = 0, sensitivity = 0;
    void observe(bool mismatch, double error, double deamination) {
        ++opportunities;
        mismatches += mismatch;
        expected_errors += error / 3;
        sensitivity += (1 - deamination) * (1 - 4 * error / 3);
    }
    void add(const OxidationCount& b) {
        opportunities += b.opportunities;
        mismatches += b.mismatches;
        expected_errors += b.expected_errors;
        sensitivity += b.sensitivity;
    }
    double rate() const {
        if (opportunities < 1000 || sensitivity <= 0) return 0;
        return std::clamp((mismatches - expected_errors) / sensitivity, 0., 1.);
    }
};
using OxidationCounts = std::array<OxidationCount, 6>;
}
