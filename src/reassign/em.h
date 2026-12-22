#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace amber::reassign {
struct Pool {
    std::size_t n_refs = 0;
    std::vector<std::size_t> read_starts{0};
    std::vector<std::uint32_t> refs;
    std::vector<float> scores;
    std::size_t n_reads() const { return read_starts.size() - 1; }
};

struct Fit {
    std::vector<float> zp; // One posterior per placement, zero for rejected units.
    std::size_t iterations = 0;
    bool converged = false;
};

Fit fit(const Pool& pool, std::size_t threads);
} // namespace amber::reassign
