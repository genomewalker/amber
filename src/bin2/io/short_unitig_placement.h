#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace amber {

struct AssignedUnitig {
    std::string id;
    std::string sequence;
    std::string reference_bin;
    std::string reference;
    char strand;
    int start, end, mapq, matches, block, query_span, aligned, novel;
};

// All membership decisions use the final in-memory core partition, before
// bin emission. Auxiliary sequences have no rows in the measured core matrix.
class ShortUnitigPlacement {
  public:
    ShortUnitigPlacement(const std::filesystem::path &manifest, const std::filesystem::path &core_fasta);
    ~ShortUnitigPlacement();
    void assign(const std::vector<std::pair<std::string, std::string>> &core,
                const std::map<int, std::vector<size_t>> &clusters, size_t minimum_bin_bp);
    const std::vector<AssignedUnitig> &members(int cluster) const;
    void write_provenance(const std::filesystem::path &output,
                          const std::map<int, std::string> &bin_names) const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace amber
