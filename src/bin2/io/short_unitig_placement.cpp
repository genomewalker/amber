#include "short_unitig_placement.h"

#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace amber {
namespace {
namespace fs = std::filesystem;
using Intervals = std::vector<std::pair<int, int>>;
using Key = std::pair<int, std::string>;
using Digest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;
void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error("short-unitig placement: " + msg);
}
std::vector<std::string> split(const std::string &s, char c) {
    std::vector<std::string> v;
    size_t i = 0;
    for (;;) {
        auto j = s.find(c, i);
        v.emplace_back(s.substr(i, j - i));
        if (j == std::string::npos)
            return v;
        i = j + 1;
    }
}
int number(const std::string &s) {
    int value = -1;
    auto r = std::from_chars(s.data(), s.data() + s.size(), value);
    require(!s.empty() && r.ec == std::errc{} && r.ptr == s.data() + s.size() && value >= 0,
            "invalid nonnegative integer: " + s);
    return value;
}
std::string file_hash(const fs::path &f) {
    std::ifstream in(f, std::ios::binary);
    require(in.is_open(), "cannot open " + f.string());
    SHA256_CTX ctx;
    SHA256_Init(&ctx);
    std::array<char, 65536> buf;
    while (in.read(buf.data(), buf.size()) || in.gcount())
        SHA256_Update(&ctx, buf.data(), in.gcount());
    require(in.eof() && !in.bad(), "read failure " + f.string());
    Digest h;
    SHA256_Final(h.data(), &ctx);
    std::ostringstream s;
    for (auto v : h)
        s << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(v);
    return s.str();
}
Digest canonical_hash(const std::string &s) {
    static const std::string bases = "ACGTRYMKSWBDHVN", complement = "TGCAYRKMSWVHDBN";
    std::string rev;
    rev.reserve(s.size());
    for (auto it = s.rbegin(); it != s.rend(); ++it) {
        auto p = bases.find(*it);
        require(p != std::string::npos, "invalid IUPAC nucleotide");
        rev.push_back(complement[p]);
    }
    const auto &canonical = std::min(s, rev);
    Digest d;
    SHA256(reinterpret_cast<const unsigned char *>(canonical.data()), canonical.size(), d.data());
    return d;
}
template <class F> void fasta(const fs::path &f, F take) {
    std::ifstream in(f);
    require(in.is_open(), "cannot open " + f.string());
    std::string line, id, seq;
    auto finish = [&] {
        if (id.empty())
            return;
        require(!seq.empty() && seq.size() <= std::numeric_limits<int>::max(),
                "invalid FASTA sequence " + id);
        take(id, seq);
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        if (line.front() == '>') {
            finish();
            seq.clear();
            id = line.substr(1, line.find_first_of(" \t", 1) - 1);
            require(!id.empty(), "empty FASTA identifier");
        } else {
            require(!id.empty(), "sequence before FASTA header");
            for (unsigned char c : line)
                seq.push_back(static_cast<char>(std::toupper(c)));
        }
    }
    require(in.eof(), "error reading FASTA");
    finish();
}
Intervals merged(Intervals values) {
    std::sort(values.begin(), values.end());
    Intervals out;
    for (auto v : values) {
        if (!out.empty() && out.back().second >= v.first)
            out.back().second = std::max(out.back().second, v.second);
        else
            out.push_back(v);
    }
    return out;
}
void append(Intervals &a, const Intervals &b) { a.insert(a.end(), b.begin(), b.end()); }
int breadth(const Intervals &xs) {
    int n = 0;
    for (auto v : xs)
        n += v.second - v.first;
    return n;
}
int novel(const Intervals &resident, const Intervals &query) {
    int covered = 0;
    size_t j = 0;
    for (auto q : query) {
        while (j < resident.size() && resident[j].second <= q.first)
            ++j;
        for (size_t i = j; i < resident.size() && resident[i].first < q.second; ++i)
            covered +=
                std::max(0, std::min(q.second, resident[i].second) - std::max(q.first, resident[i].first));
    }
    return breadth(query) - covered;
}
struct Hit {
    std::string ref;
    char strand;
    int start, end, mapq, matches, block, query_span, query_length;
    Intervals xs;
};
using Hits = std::unordered_map<std::string, std::vector<Hit>>;
struct Reference {
    int length;
    std::string bin;
};
using References = std::unordered_map<std::string, Reference>;
int fraction(int a, int b, int c, int d) {
    int64_t x = int64_t(a) * d - int64_t(c) * b;
    return (x > 0) - (x < 0);
}
int quality(const Hit &a, const Hit &b) {
    if (a.mapq != b.mapq)
        return a.mapq - b.mapq;
    int id = fraction(a.matches, a.block, b.matches, b.block);
    return id ? id : fraction(a.query_span, a.query_length, b.query_span, b.query_length);
}
const Hit *unique_locus(const std::vector<Hit> &hits, const References &refs) {
    const Hit *best = nullptr;
    for (const auto &v : hits) {
        if (int64_t(v.query_span) * 10 < int64_t(v.query_length) * 9)
            continue;
        if (best && std::tie(v.ref, v.start, v.end, v.strand) !=
                        std::tie(best->ref, best->start, best->end, best->strand))
            return nullptr;
        int order = best ? quality(v, *best) : 1;
        if (!best || order > 0 ||
            (order == 0 && std::make_pair(breadth(v.xs), v.xs) > std::make_pair(breadth(best->xs), best->xs)))
            best = &v;
    }
    return best && refs.at(best->ref).bin != "." ? best : nullptr;
}
Intervals cigar_blocks(const std::string &s, int start, int end, int query_span) {
    int64_t pos = start, qpos = 0;
    Intervals out;
    for (size_t i = 0; i < s.size();) {
        auto first = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9')
            ++i;
        require(i > first && i < s.size(), "invalid cg tag");
        int n = number(s.substr(first, i - first));
        char op = s[i++];
        require(n > 0 && std::string("MIDN=X").find(op) != std::string::npos, "invalid cg operation");
        if (op != 'I') {
            require(pos + n <= end, "cg exceeds reference span");
            if (op != 'D' && op != 'N')
                out.emplace_back(int(pos), int(pos + n));
            pos += n;
        }
        if (op != 'D' && op != 'N')
            qpos += n;
    }
    require(pos == end && qpos == query_span, "cg disagrees with PAF spans");
    return merged(std::move(out));
}
Hits load_paf(const fs::path &f, const std::unordered_map<std::string, int> &lengths,
              const References &refs) {
    std::ifstream in(f);
    require(in.is_open(), "cannot open PAF");
    Hits out;
    std::string line;
    size_t n = 0;
    while (std::getline(in, line)) {
        ++n;
        auto a = split(line, '\t');
        require(a.size() >= 12, "short PAF row " + std::to_string(n));
        auto qi = lengths.find(a[0]);
        auto ri = refs.find(a[5]);
        require(qi != lengths.end() && ri != refs.end(),
                "unbound PAF query or reference: " + a[0] + " " + a[5]);
        int ql = number(a[1]), qs = number(a[2]), qe = number(a[3]), rl = number(a[6]), rs = number(a[7]),
            re = number(a[8]);
        int matches = number(a[9]), block = number(a[10]), mapq = number(a[11]);
        require(qi->second == ql && ri->second.length == rl && qs < qe && qe <= ql && rs < re && re <= rl &&
                    matches <= block && mapq <= 255 && (a[4] == "+" || a[4] == "-"),
                "PAF bounds/identity error");
        if (block < 500 || 100LL * matches < 95LL * block || mapq < 30)
            continue;
        if (std::find(a.begin() + 12, a.end(), "tp:A:P") == a.end())
            continue;
        auto tag = std::find_if(a.begin() + 12, a.end(), [](auto &x) { return x.rfind("cg:Z:", 0) == 0; });
        require(tag != a.end(), "qualifying primary record lacks cg tag");
        out[a[0]].push_back({a[5], a[4][0], rs, re, mapq, matches, block, qe - qs, ql,
                             cigar_blocks(tag->substr(5), rs, re, qe - qs)});
    }
    require(in.eof(), "error reading PAF");
    return out;
}
template <class K> bool unique_best(const std::map<K, int64_t> &scores, K &winner) {
    int64_t maximum = -1;
    bool unique = false;
    for (const auto &v : scores) {
        if (v.second > maximum) {
            maximum = v.second;
            winner = v.first;
            unique = true;
        } else if (v.second == maximum)
            unique = false;
    }
    return unique;
}
struct Candidate {
    std::string id;
    const Hit *hit;
    int cluster, novel_bp;
};
struct LowerPriority {
    bool operator()(const Candidate &a, const Candidate &b) const {
        int q = quality(*a.hit, *b.hit);
        if (q)
            return q < 0;
        if (a.novel_bp != b.novel_bp)
            return a.novel_bp < b.novel_bp;
        return a.id > b.id;
    }
};
} // namespace

struct ShortUnitigPlacement::State {
    std::map<std::string, std::pair<fs::path, std::string>> files;
    References refs;
    std::unordered_map<std::string, std::string> short_seqs;
    std::unordered_set<std::string> excluded;
    Hits core_hits, short_hits;
    std::map<int, std::vector<AssignedUnitig>> assigned;
    std::map<std::string, std::pair<int, int64_t>> partners;
};
ShortUnitigPlacement::~ShortUnitigPlacement() = default;
ShortUnitigPlacement::ShortUnitigPlacement(const fs::path &manifest, const fs::path &core_fasta)
    : state_(std::make_unique<State>()) {
    auto &s = *state_;
    std::ifstream in(manifest);
    std::string line;
    require(std::getline(in, line) && line == "AMBER_SHORT_UNITIGS_V1", "invalid manifest header");
    while (std::getline(in, line)) {
        auto a = split(line, '\t');
        require(a.size() == 3 && a[1].size() == 64, "invalid manifest row");
        fs::path path = fs::canonical(manifest.parent_path() / a[2]);
        require(s.files.emplace(a[0], std::make_pair(path, a[1])).second, "duplicate manifest key " + a[0]);
    }
    const std::set<std::string> keys = {"core_fasta", "unitigs", "core_paf", "unitig_paf",
                                        "reference_labels"};
    require(in.eof() && s.files.size() == keys.size(), "wrong manifest keys");
    for (auto &k : keys) {
        require(s.files.count(k), "missing manifest key " + k);
        require(file_hash(s.files[k].first) == s.files[k].second, "checksum mismatch for " + k);
    }
    require(fs::equivalent(core_fasta, s.files["core_fasta"].first) ||
                file_hash(core_fasta) == s.files["core_fasta"].second,
            "core input differs from manifest");
    std::ifstream labels(s.files["reference_labels"].first);
    require(std::getline(labels, line) && line == "reference_id\tlength\tbin",
            "invalid reference labels header");
    while (std::getline(labels, line)) {
        auto a = split(line, '\t');
        require(a.size() == 3 && !a[0].empty() && !a[2].empty(), "invalid reference labels row");
        int len = number(a[1]);
        require(len > 0 && s.refs.emplace(a[0], Reference{len, a[2]}).second,
                "invalid or duplicate reference ID");
    }
    require(labels.eof(), "reference labels read error");
    std::unordered_map<std::string, int> core_lengths, short_lengths;
    std::set<Digest> core_hashes;
    std::map<Digest, int> short_hashes;
    std::unordered_map<std::string, Digest> ids;
    fasta(s.files["core_fasta"].first, [&](auto &id, auto &seq) {
        require(core_lengths.emplace(id, seq.size()).second, "duplicate core identifier " + id);
        core_hashes.insert(canonical_hash(seq));
    });
    fasta(s.files["unitigs"].first, [&](auto &id, auto &seq) {
        require(seq.size() < 1000 && short_lengths.emplace(id, seq.size()).second,
                "invalid auxiliary length or duplicate ID " + id);
        require(!core_lengths.count("short141__" + id), "stable auxiliary ID collides with core ID " + id);
        auto h = canonical_hash(seq);
        ids[id] = h;
        ++short_hashes[h];
        s.short_seqs.emplace(id, seq);
    });
    for (auto &kv : ids)
        if (core_hashes.count(kv.second) || short_hashes.at(kv.second) > 1)
            s.excluded.insert(kv.first);
    s.core_hits = load_paf(s.files["core_paf"].first, core_lengths, s.refs);
    s.short_hits = load_paf(s.files["unitig_paf"].first, short_lengths, s.refs);
}
void ShortUnitigPlacement::assign(const std::vector<std::pair<std::string, std::string>> &core,
                                  const std::map<int, std::vector<size_t>> &clusters, size_t min_bp) {
    auto &s = *state_;
    std::map<Key, Intervals> occupied;
    std::map<std::pair<int, std::string>, Intervals> support;
    for (const auto &cl : clusters) {
        size_t bp = 0;
        for (auto i : cl.second)
            bp += core.at(i).second.size();
        if (bp < min_bp)
            continue;
        for (auto i : cl.second) {
            auto hits = s.core_hits.find(core[i].first);
            if (hits == s.core_hits.end())
                continue;
            for (const auto &h : hits->second)
                append(occupied[{cl.first, h.ref}], h.xs);
            if (const auto *h = unique_locus(hits->second, s.refs))
                append(support[{cl.first, h->ref}], h->xs);
        }
    }
    for (auto &kv : occupied)
        kv.second = merged(std::move(kv.second));
    std::map<int, std::map<std::string, int64_t>> forward;
    std::map<std::string, std::map<int, int64_t>> reverse;
    for (auto &kv : support) {
        int cluster = kv.first.first;
        const auto &bin = s.refs.at(kv.first.second).bin;
        int n = breadth(merged(std::move(kv.second)));
        forward[cluster][bin] += n;
        reverse[bin][cluster] += n;
    }
    for (const auto &kv : reverse) {
        int c;
        std::string ref;
        if (unique_best(kv.second, c) && unique_best(forward[c], ref) && ref == kv.first)
            s.partners[ref] = {c, kv.second.at(c)};
    }
    std::priority_queue<Candidate, std::vector<Candidate>, LowerPriority> queue;
    for (const auto &kv : s.short_hits) {
        if (s.excluded.count(kv.first))
            continue;
        const Hit *h = unique_locus(kv.second, s.refs);
        if (!h)
            continue;
        auto p = s.partners.find(s.refs.at(h->ref).bin);
        if (p == s.partners.end())
            continue;
        int c = p->second.first;
        int n = novel(occupied[{c, h->ref}], h->xs);
        if (5LL * n >= 4LL * breadth(h->xs))
            queue.push({kv.first, h, c, n});
    }
    while (!queue.empty()) {
        auto q = queue.top();
        queue.pop();
        const auto &h = *q.hit;
        auto &existing = occupied[{q.cluster, h.ref}];
        int n = novel(existing, h.xs);
        int aligned = breadth(h.xs);
        if (5LL * n < 4LL * aligned)
            continue;
        if (n != q.novel_bp) {
            q.novel_bp = n;
            queue.push(q);
            continue;
        }
        append(existing, h.xs);
        existing = merged(std::move(existing));
        s.assigned[q.cluster].push_back({q.id, s.short_seqs.at(q.id), s.refs.at(h.ref).bin, h.ref, h.strand,
                                         h.start, h.end, h.mapq, h.matches, h.block, h.query_span, aligned,
                                         n});
    }
    for (auto &kv : s.assigned)
        std::sort(kv.second.begin(), kv.second.end(), [](auto &a, auto &b) { return a.id < b.id; });
}
const std::vector<AssignedUnitig> &ShortUnitigPlacement::members(int cluster) const {
    static const std::vector<AssignedUnitig> empty;
    auto it = state_->assigned.find(cluster);
    return it == state_->assigned.end() ? empty : it->second;
}
void ShortUnitigPlacement::write_provenance(const fs::path &out,
                                            const std::map<int, std::string> &names) const {
    auto output = [&](const char *name) {
        std::ofstream f;
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.open(out / name);
        return f;
    };
    auto p = output("auxiliary_inputs.tsv");
    p << "input\tsha256\tpath\n";
    for (auto &kv : state_->files)
        p << kv.first << '\t' << kv.second.second << '\t' << kv.second.first.string() << '\n';
    p.close();
    auto bands = output("auxiliary_pairs.tsv");
    bands << "reference_bin\tcore_cluster\tbin\tmatched_unique_bp\n";
    for (auto &kv : state_->partners)
        bands << kv.first << '\t' << kv.second.first << '\t' << names.at(kv.second.first) << '\t'
              << kv.second.second << '\n';
    bands.close();
    auto f = output("auxiliary_membership.tsv");
    f << "bin\tcore_cluster\traw_short\temitted_id\tlength\tcoverage\treference_bin\treference_"
         "locus\tstrand\tstart\tend\tmapq\tmatches\tblock\tquery_span\taligned_ref_bp\tnovel_ref_bp\n";
    for (const auto &kv : state_->assigned)
        for (const auto &v : kv.second)
            f << names.at(kv.first) << '\t' << kv.first << '\t' << v.id << "\tshort141__" << v.id << '\t'
              << v.sequence.size() << "\tNA\t" << v.reference_bin << '\t' << v.reference << '\t' << v.strand
              << '\t' << v.start << '\t' << v.end << '\t' << v.mapq << '\t' << v.matches << '\t' << v.block
              << '\t' << v.query_span << '\t' << v.aligned << '\t' << v.novel << '\n';
    f.close();
}
} // namespace amber
