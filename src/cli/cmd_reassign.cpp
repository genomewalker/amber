#include "reassign/bam.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace amber {
namespace {
constexpr char usage[] =
    "Usage: amber reassign --bam INPUT.bam --out OUTPUT.bam [options]\n"
    "  Input must be coordinate-sorted and indexed, with MD:Z tags.\n"
    "  --min-length N          Minimum SEQ length (default 30)\n"
    "  --max-length N          Maximum SEQ length (default 10000, limit 50000)\n"
    "  --min-identity-pct P    Minimum MD identity in percent (default 90)\n"
    "  --threads N             EM and compression threads (default 8)\n"
    "  --keep-orphan-mates     Keep one mate's alternatives if no pair survives\n";
int integer(const std::string& value) {
    size_t n = 0;
    int result = std::stoi(value, &n);
    if (n != value.size())
        throw std::invalid_argument("Invalid integer: " + value);
    return result;
}
} // namespace

int cmd_reassign(int argc, char** argv) {
    try {
        reassign::Options opt;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--help" || key == "-h") {
                std::cout << usage;
                return 0;
            }
            if (key == "--keep-orphan-mates") {
                opt.orphans = true;
                continue;
            }
            if (++i == argc)
                throw std::invalid_argument("Missing value for " + key);
            std::string value = argv[i];
            if (key == "--bam")
                opt.input = value;
            else if (key == "--out")
                opt.output = value;
            else if (key == "--threads")
                opt.threads = integer(value);
            else if (key == "--min-length")
                opt.min_length = integer(value);
            else if (key == "--max-length")
                opt.max_length = integer(value);
            else if (key == "--min-identity-pct") {
                size_t n = 0;
                opt.identity = std::stof(value, &n);
                if (n != value.size())
                    throw std::invalid_argument("Invalid identity");
            } else
                throw std::invalid_argument("Unknown option " + key);
        }
        if (opt.input.empty() || opt.output.empty())
            throw std::invalid_argument(usage);
        if (opt.threads < 1)
            throw std::invalid_argument("--threads must be positive");
        if (opt.min_length < 0 || opt.min_length > opt.max_length || opt.max_length > 50000)
            throw std::invalid_argument("Require 0 <= min-length <= max-length <= 50000");
        if (!std::isfinite(opt.identity) || opt.identity < 0 || opt.identity > 100)
            throw std::invalid_argument("Identity must be in [0,100]");
        reassign::run(opt);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "amber reassign: " << e.what() << '\n';
        return 1;
    }
}
} // namespace amber
