#include "bin2/io/short_unitig_placement.h"
#include <fstream>
#include <filesystem>
#include <iostream>
namespace fs = std::filesystem;
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    std::ifstream fasta(argv[2]);
    std::map<std::string, std::string> input;
    std::string line, name;
    while (std::getline(fasta, line)) {
        if (line[0] == '>') {
            name = line.substr(1, line.find_first_of(" \t", 1) - 1);
            continue;
        }
        input[name] += line;
    }
    amber::ShortUnitigPlacement aux(argv[1], argv[2]);
    std::vector<std::pair<std::string, std::string>> core;
    std::map<int, std::vector<size_t>> clusters;
    std::ifstream part(argv[3]);
    int cl;
    while (part >> name >> cl) {
        clusters[cl].push_back(core.size());
        core.emplace_back(name, input.at(name));
    }
    if (!part.eof())
        return 3;
    aux.assign(core, clusters, 200000);
    std::map<int, std::string> labels;
    int n = 0;
    for (const auto &kv : clusters) {
        size_t bp = 0;
        for (auto i : kv.second)
            bp += core[i].second.size();
        if (bp >= 200000)
            labels[kv.first] = "bin_" + std::to_string(n++);
    }
    fs::create_directory(argv[4]);
    aux.write_provenance(argv[4], labels);
    std::cout << "core=" << core.size() << " bins=" << n << '\n';
}
