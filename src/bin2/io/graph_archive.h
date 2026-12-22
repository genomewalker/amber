#pragma once

#include "../clustering/clustering_types.h"
#include "../../bin2_config.h"

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace amber {

// The only supported producer profile is the single-sample, three-restart
// mismatch-weighted legacy run. Archive initialization is verification-only.
struct GraphArchive {
    explicit GraphArchive(const std::filesystem::path& manifest);
    Bin2Config configuration(const std::string& output) const;

    std::map<std::string, std::filesystem::path> paths;
    std::vector<std::string> ordered_names;
    std::vector<int> initial;
    std::vector<std::vector<std::vector<float>>> embeddings;
    std::vector<std::vector<bin2::WeightedEdge>> edges;
};

} // namespace amber
