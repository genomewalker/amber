#pragma once
#include <string>

namespace amber::reassign {
struct Options {
    std::string input, output;
    int threads = 8, min_length = 30, max_length = 10000;
    float identity = 90;
    bool orphans = false;
};
void run(const Options& options);
} // namespace amber::reassign
