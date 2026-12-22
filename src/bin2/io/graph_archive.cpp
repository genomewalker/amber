#include "graph_archive.h"

#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>

namespace amber {
namespace fs = std::filesystem;
namespace {
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("graph archive: " + reason);
}

std::string hash_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "cannot read " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> md(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(md && EVP_DigestInit_ex(md.get(), EVP_sha256(), nullptr) == 1, "SHA-256 initialization");
    std::array<char, 65536> buf;
    while (input) {
        input.read(buf.data(), buf.size());
        require(EVP_DigestUpdate(md.get(), buf.data(), input.gcount()) == 1, "SHA-256 update");
    }
    require(input.eof() && !input.bad(), "read failure " + path.string());
    unsigned char hash[EVP_MAX_MD_SIZE]; unsigned int len = 0;
    require(EVP_DigestFinal_ex(md.get(), hash, &len) == 1 && len == 32, "SHA-256 finalization");
    std::ostringstream result;
    for (unsigned i = 0; i < len; ++i)
        result << std::hex << std::setw(2) << std::setfill('0') << unsigned(hash[i]);
    return result.str();
}

template<class T> T read_value(std::ifstream& in) {
    T value;
    require(bool(in.read(reinterpret_cast<char*>(&value), sizeof(T))), "truncated binary record");
    return value;
}
}

GraphArchive::GraphArchive(const fs::path& manifest) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const uint32_t endian = 1;
    require(*reinterpret_cast<const unsigned char*>(&endian) == 1, "little-endian input required");
    std::ifstream in(manifest);
    std::string line;
    require(bool(std::getline(in, line)) && line ==
        "AMBER_GRAPH_V1 bd342d753a80863e8ba926703eb30ba7e081c55c single_legacy_mismatch_r3",
        "unsupported producer or configuration");
    std::set<std::string> expected = {"assembly", "bam", "bai", "hmm", "bacteria", "archaea", "seeds", "hits", "init"};
    for (int run = 1; run <= 3; ++run) {
        expected.insert("emb" + std::to_string(run));
        expected.insert("edges" + std::to_string(run));
    }
    while (std::getline(in, line)) {
        auto sep = line.find('\t'), next = line.find('\t', sep == std::string::npos ? sep : sep+1);
        require(sep != std::string::npos && next != std::string::npos, "expected role, SHA-256, path");
        std::string role = line.substr(0, sep), hash = line.substr(sep+1, next-sep-1);
        require(expected.erase(role) == 1, "unknown or duplicate role " + role);
        fs::path path = manifest.parent_path() / line.substr(next+1);
        require(fs::is_regular_file(path) && hash_file(path) == hash, "input identity mismatch: " + role);
        paths.emplace(role, fs::canonical(path));
    }
    require(in.eof() && !in.bad() && expected.empty(), "missing or unreadable manifest records");
    require(fs::equivalent(paths.at("bai"), paths.at("bam").string()+".bai"), "BAM index path mismatch");
    std::ifstream ids(paths.at("init"));
    std::set<std::string> unique;
    while (std::getline(ids, line)) {
        std::istringstream row(line);
        std::string name, extra; int label;
        require(bool(row >> name >> label) && label >= 0 && !(row >> extra) && unique.insert(name).second,
                "invalid initial membership record");
        ordered_names.push_back(name);
        initial.push_back(label);
    }
    require(!initial.empty() && initial.size() <= size_t(std::numeric_limits<int>::max()), "invalid node count");
    for (int run = 1; run <= 3; ++run) {
        auto emb_path = paths.at("emb"+std::to_string(run)), edge_path = paths.at("edges"+std::to_string(run));
        std::ifstream emb(emb_path, std::ios::binary), graph(edge_path, std::ios::binary);
        auto n = read_value<uint32_t>(emb), dim = read_value<uint32_t>(emb);
        require(n == initial.size() && dim == 157 && fs::file_size(emb_path) == 8 + uint64_t(n)*dim*4,
                "embedding shape mismatch");
        auto& matrix = embeddings.emplace_back(n, std::vector<float>(dim));
        for (auto& row : matrix) {
            require(bool(emb.read(reinterpret_cast<char*>(row.data()), dim*4)) &&
                    std::all_of(row.begin(), row.end(), [](float x){ return std::isfinite(x); }), "invalid embedding");
        }
        auto count = read_value<uint32_t>(graph);
        require(count > 0 && uint64_t(count) <= uint64_t(n)*100 &&
                fs::file_size(edge_path) == 4 + uint64_t(count)*12, "invalid edge count");
        auto& records = edges.emplace_back();
        records.reserve(count);
        for (uint32_t j = 0; j < count; ++j) {
            int u = read_value<int32_t>(graph), v = read_value<int32_t>(graph);
            float w = read_value<float>(graph);
            require(u >= 0 && v >= 0 && uint32_t(u)<n && uint32_t(v)<n && u!=v &&
                    std::isfinite(w) && w >= 0, "invalid weighted edge");
            records.emplace_back(u,v,w);
        }
    }
}

Bin2Config GraphArchive::configuration(const std::string& output) const {
    Bin2Config cfg;
    cfg.contigs_path = paths.at("assembly");
    cfg.bam_path = paths.at("bam");
    cfg.bam_paths = {cfg.bam_path};
    cfg.sample_labels = {paths.at("bam").stem().string()};
    cfg.seed_file = paths.at("seeds");
    cfg.hmm_file = paths.at("hmm");
    cfg.bacteria_ms_file = paths.at("bacteria");
    cfg.archaea_ms_file = paths.at("archaea");
    cfg.output_dir = output;
    cfg.legacy_encoder_init = cfg.legacy_encode_scaler = cfg.edge_mismatch_penalty = true;
    cfg.force_cpu = true;
    return cfg;
}
} // namespace amber
