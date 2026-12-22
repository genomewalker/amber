// Phase 4A (run_phase2) near-HQ acceptance and its per-run diagnostic records.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

namespace amber::bin2 {

// Near-HQ branch (parent contamination < 15). legacy is the original rule; extra accepts a below-MQ parent with an
// MQ viable child (AMBER class thresholds); changed marks acceptances the original rule would not make.
struct NearHqDecision {
    bool legacy, extra, changed, accept;
};

inline NearHqDecision near_hq_decision(int child_hq, int parent_hq, float wcont, float wcomp, float parent_comp,
                                       float parent_cont, bool any_mq_child) {
    const bool legacy = (child_hq > parent_hq) || (wcont <= parent_cont - 1.0f && wcomp >= parent_comp - 2.0f);
    const bool parent_mq = parent_comp >= 50.0f && parent_cont <= 10.0f;
    const bool extra = !parent_mq && any_mq_child;
    return {legacy, extra, !legacy && extra, legacy || extra};
}

inline bool is_mq_or_better(float comp, float cont) { return comp >= 50.0f && cont <= 10.0f; }

// SHA-256 (FIPS 180-4).
inline std::string sha256_hex(const std::string& msg) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string m = msg;
    const uint64_t bits = static_cast<uint64_t>(msg.size()) * 8;
    m.push_back(static_cast<char>(0x80));
    while (m.size() % 64 != 56) m.push_back('\0');
    for (int i = 7; i >= 0; --i) m.push_back(static_cast<char>((bits >> (8 * i)) & 0xff));
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(uint8_t(m[off + 4 * i])) << 24) | (uint32_t(uint8_t(m[off + 4 * i + 1])) << 16) |
                   (uint32_t(uint8_t(m[off + 4 * i + 2])) << 8) | uint32_t(uint8_t(m[off + 4 * i + 3]));
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
}

// Canonical membership: names byte-sorted, each followed by '\n' (= `LC_ALL=C sort | sha256sum` of the name list).
inline std::string membership_hash(std::vector<std::string> names) {
    std::sort(names.begin(), names.end());
    std::string s;
    for (const auto& n : names) { s += n; s += '\n'; }
    return sha256_hex(s);
}

// Diagnostic sink for one encoder run's decontaminate() call. Active only when a run tag is given. Records go to stderr
// ("[phase4a] " + record) and, when AMBER_DUMP_DIR is set, to phase4a_run<k>.tsv; member lists of every hashed set
// to phase4a_members_run<k>.tsv once per hash. Writing has no effect on labels.
struct Phase4aDiag {
    std::string run;
    int iteration = 0;
    std::ofstream records, members;
    std::unordered_set<std::string> written;
    std::map<std::string, int> exits;
    int scanned = 0, triggered = 0;

    explicit Phase4aDiag(const std::string& run_tag) : run(run_tag) {
        if (const char* d = std::getenv("AMBER_DUMP_DIR")) {
            records.open(std::string(d) + "/phase4a_run" + run + ".tsv");
            members.open(std::string(d) + "/phase4a_members_run" + run + ".tsv");
        }
    }
    void emit(const std::string& rec) {
        std::cerr << ("[phase4a] " + rec + "\n");
        if (records.is_open()) records << rec << '\n';
    }
    std::string hash_members(const std::vector<std::string>& names) {
        const std::string h = membership_hash(names);
        if (members.is_open() && written.insert(h).second) {
            std::vector<std::string> sorted = names;
            std::sort(sorted.begin(), sorted.end());
            for (const auto& n : sorted) members << h << '\t' << n << '\n';
        }
        return h;
    }
    void begin_iteration(int iter) { iteration = iter; exits.clear(); scanned = triggered = 0; }
    void summary() {
        std::string rec = "summary\t" + run + "\t" + std::to_string(iteration) + "\t" + std::to_string(scanned) + "\t" +
                          std::to_string(triggered);
        std::string ex;
        for (const auto& [k, v] : exits) ex += (ex.empty() ? "" : ";") + k + "=" + std::to_string(v);
        emit(rec + "\t" + (ex.empty() ? "none" : ex));
    }
    void done(int iterations) {
        emit("done\t" + run + "\t" + std::to_string(iterations));
        if (records.is_open()) records.flush();
        if (members.is_open()) members.flush();
    }
};

}  // namespace amber::bin2
