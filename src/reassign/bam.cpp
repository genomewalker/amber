#include "bam.h"
#include "em.h"

#include <htslib/sam.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace amber::reassign {
namespace {
struct Quality {
    double correct[94], error[94];
    Quality() {
        for (int q = 0; q <= 93; ++q) {
            double p = std::exp(-q * 0.23025850929940458);
            correct[q] = std::log(std::clamp(1 - p, 0.0001, 0.9999));
            error[q] = std::log(std::max(p, 1e-10) / 3);
        }
    }
};

int phred(int q) { return q == 255 ? 20 : std::min(q, 93); }

// Match fragem's PMD-disabled fast path. The MD cursor indexes qualities
// directly, without a second pass over soft clips or insertions in CIGAR.
std::optional<float> score(const bam1_t* b, float cutoff) {
    static const Quality table;
    auto tag = bam_aux_get(b, "MD");
    if (!tag || *tag != 'Z')
        return {};
    auto md = bam_aux2Z(tag);
    if (!md)
        return {};
    auto q = bam_get_qual(b);
    const int n = b->core.l_qseq;
    int pos = 0, matched = 0, aligned = 0, deletions = 0;
    double sum = 0;
    auto upper = [](char c) { return c >= 'A' && c <= 'Z'; };
    while (*md && pos < n) {
        if (*md >= '0' && *md <= '9') {
            int run = 0;
            do {
                run = run * 10 + (*md++ - '0');
                if (run > 65535 - aligned)
                    return {};
            } while (*md >= '0' && *md <= '9');
            matched += run;
            aligned += run;
            const int end = std::min(n, pos + run);
            double subtotal = 0;
            while (pos < end) {
                int first = pos++;
                while (pos < end && q[pos] == q[first])
                    ++pos;
                subtotal += (pos - first) * table.correct[phred(q[first])];
            }
            sum += subtotal;
        } else if (*md == '^') {
            ++md;
            while (upper(*md)) {
                ++md;
                ++deletions;
            }
        } else if (upper(*md++)) {
            sum += table.error[phred(q[pos++])];
            ++aligned;
        }
    }
    if (!aligned || float(double(float(matched) / float(aligned)) * 100.) < cutoff)
        return {};
    return float(sum - deletions * 6.907755279);
}

using File = std::unique_ptr<samFile, decltype(&hts_close)>;
using Header = std::unique_ptr<sam_hdr_t, decltype(&sam_hdr_destroy)>;

struct Input {
    File file;
    Header header;
    std::unique_ptr<hts_idx_t, decltype(&hts_idx_destroy)> index;
    explicit Input(const std::string& path)
        : file(sam_open(path.c_str(), "rb"), hts_close),
          header(file ? sam_hdr_read(file.get()) : nullptr, sam_hdr_destroy),
          index(header ? sam_index_load(file.get(), path.c_str()) : nullptr, hts_idx_destroy) {
        if (!index || hts_get_format(file.get())->format != bam)
            throw std::runtime_error("Expected indexed BAM: " + path);
    }
    template <typename Callback> void visit(int tid, Callback consume) {
        std::unique_ptr<hts_itr_t, decltype(&hts_itr_destroy)> it(
            sam_itr_queryi(index.get(), tid, 0, HTS_POS_MAX), hts_itr_destroy);
        std::unique_ptr<bam1_t, decltype(&bam_destroy1)> rec(bam_init1(), bam_destroy1);
        if (!it || !rec)
            throw std::runtime_error("Cannot read indexed reference");
        int status;
        uint64_t row = 0;
        while ((status = sam_itr_next(file.get(), it.get(), rec.get())) >= 0)
            consume(rec.get(), row++);
        if (status < -1)
            throw std::runtime_error("BAM read failed");
    }
};

struct Raw {
    std::string name;
    int32_t tid, mtid;
    hts_pos_t pos, mpos;
    uint64_t row;
    float score;
    bool paired, second, used = false;
};
enum class Kind { Single, Pair, Orphan };
struct Record {
    int32_t tid;
    uint64_t row;
    size_t unit;
    float score;
    Kind kind;
};
struct Data {
    Pool pool;
    std::vector<Record> records;
    size_t seen = 0, length = 0, identity = 0, unpaired = 0, empty = 0, rescued = 0;
};

// One read name is one fragment. Do not mix single-mate fallbacks with
// complete pair scores, even if the pair maps to a different contig.
void group(Data& data, Raw* begin, Raw* end, bool orphans) {
    struct Unit {
        Raw* first;
        Raw* mate;
    };
    std::vector<Unit> units;
    bool has_first = false;
    for (auto r = begin; r != end; ++r) {
        if (!r->paired) {
            units.push_back({r, nullptr});
            continue;
        }
        if (r->second)
            continue;
        has_first = true;
        if (r->mtid != r->tid)
            continue;
        for (auto m = begin; m != end; ++m) {
            if (m->paired && m->second && !m->used && m->tid == r->tid && m->mtid == r->tid &&
                m->pos == r->mpos && m->mpos == r->pos) {
                r->used = m->used = true;
                units.push_back({r, m});
                break;
            }
        }
    }
    const bool rescue = orphans && units.empty();
    for (auto r = begin; r != end; ++r) {
        if (r->paired && !r->used)
            ++data.unpaired;
        if (rescue && r->second != has_first) {
            units.push_back({r, nullptr});
            ++data.rescued;
        }
    }
    if (units.empty()) {
        ++data.empty;
        return;
    }
    auto key = [](Unit u) {
        return std::make_pair(u.first->tid,
                              u.mate ? std::min(u.first->row, u.mate->row) : u.first->row);
    };
    std::sort(units.begin(), units.end(), [&](Unit a, Unit b) { return key(a) < key(b); });
    auto& pool = data.pool;
    for (auto u : units) {
        auto keep = [&](Raw* r, Kind kind) {
            data.records.push_back({r->tid, r->row, pool.refs.size(), r->score, kind});
        };
        keep(u.first, u.mate ? Kind::Pair : rescue ? Kind::Orphan : Kind::Single);
        if (u.mate)
            keep(u.mate, Kind::Pair);
        pool.refs.push_back(u.first->tid);
        pool.scores.push_back(u.mate ? u.first->score + u.mate->score : u.first->score);
    }
    pool.read_starts.push_back(pool.refs.size());
}

Data load(Input& in, const Options& opt) {
    Data data;
    std::vector<Raw> raw;
    const int targets = sam_hdr_nref(in.header.get());
    for (int tid = 0; tid < targets; ++tid) {
        uint64_t mapped, unmapped;
        if (hts_idx_get_stat(in.index.get(), tid, &mapped, &unmapped) || !mapped)
            continue;
        in.visit(tid, [&](bam1_t* b, uint64_t row) {
            ++data.seen;
            const auto& c = b->core;
            if (c.l_qseq < opt.min_length || c.l_qseq > opt.max_length) {
                ++data.length;
                return;
            }
            auto s = score(b, opt.identity);
            if (!s) {
                ++data.identity;
                return;
            }
            raw.push_back({bam_get_qname(b), tid, c.mtid, c.pos, c.mpos, row, *s,
                           bool(c.flag & BAM_FPAIRED), bool(c.flag & BAM_FREAD2)});
        });
    }
    std::sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) {
        return std::tie(a.name, a.tid, a.row) < std::tie(b.name, b.tid, b.row);
    });
    for (size_t i = 0, j; i < raw.size(); i = j) {
        j = i + 1;
        while (j < raw.size() && raw[j].name == raw[i].name)
            ++j;
        group(data, raw.data() + i, raw.data() + j, opt.orphans);
    }
    std::vector<int> compact(targets, -1);
    for (auto id : data.pool.refs)
        compact[id] = 0;
    for (auto& id : compact)
        if (id >= 0)
            id = data.pool.n_refs++;
    for (auto& id : data.pool.refs)
        id = compact[id];
    return data;
}

Header prune(sam_hdr_t* header, const std::vector<int>& ids) {
    std::istringstream input(sam_hdr_str(header));
    std::string line, text;
    size_t n = 0;
    while (std::getline(input, line)) {
        if (line.empty())
            continue;
        if (line.compare(0, 4, "@SQ\t") == 0 && ids.at(n++) < 0)
            continue;
        text += line + '\n';
    }
    if (n != ids.size())
        throw std::runtime_error("Reference dictionary disagrees with @SQ");
    Header result(sam_hdr_parse(text.size(), text.c_str()), sam_hdr_destroy);
    if (!result)
        throw std::runtime_error("Cannot build output header");
    return result;
}

void annotate(bam1_t* b, const Record& r, float zp, float unit_score, const std::vector<int>& ids,
              bool label) {
    auto& c = b->core;
    c.tid = ids.at(r.tid);
    const bool had_mate = c.mtid >= 0;
    if (had_mate)
        c.mtid = ids.at(c.mtid);
    const bool orphan = r.kind == Kind::Orphan;
    if (orphan || (had_mate && c.mtid < 0)) {
        c.mtid = c.mpos = -1;
        c.flag = (c.flag | BAM_FMUNMAP) & ~BAM_FPROPER_PAIR;
    }
    if (orphan)
        c.isize = 0;
    auto remove = [&](const char* tag) {
        auto old = bam_aux_get(b, tag);
        if (old && bam_aux_del(b, old) < 0)
            throw std::runtime_error("Cannot remove BAM tag");
    };
    remove("ZP");
    remove("ZS");
    remove("ZF");
    if (bam_aux_update_float(b, "ZP", zp) < 0 || bam_aux_update_float(b, "ZS", r.score) < 0 ||
        bam_aux_update_float(b, "ZF", unit_score) < 0)
        throw std::runtime_error("Cannot add scores");
    if (label) {
        remove("ZU");
        const char* type = orphan ? "single-mate" : r.kind == Kind::Pair ? "pair" : "single-end";
        if (bam_aux_update_str(b, "ZU", -1, type) < 0)
            throw std::runtime_error("Cannot add unit type");
    }
}

struct Pending {
    std::string path;
    explicit Pending(const std::string& output) : path(output + ".part.XXXXXX") {
        int fd = mkstemp(path.data());
        if (fd < 0)
            throw std::runtime_error("Cannot stage BAM at " + output);
        close(fd);
    }
    ~Pending() { unlink(path.c_str()); }
};

void write(Input& in, Data& data, const Fit& fit, const Options& opt) {
    auto& records = data.records;
    records.erase(std::remove_if(records.begin(), records.end(),
                                 [&](const Record& r) { return fit.zp[r.unit] == 0; }),
                  records.end());
    if (records.empty())
        throw std::runtime_error("No placements passed probability threshold");
    std::sort(records.begin(), records.end(), [](const Record& a, const Record& b) {
        return std::tie(a.tid, a.row) < std::tie(b.tid, b.row);
    });
    std::vector<int> ids(sam_hdr_nref(in.header.get()), -1);
    int next = 0;
    for (auto& r : records)
        if (ids[r.tid] < 0)
            ids[r.tid] = next++;
    auto h = prune(in.header.get(), ids);
    Pending tmp(opt.output);
    File out(sam_open(tmp.path.c_str(), "wb1"), hts_close);
    if (!out || hts_set_threads(out.get(), opt.threads) < 0 ||
        sam_hdr_write(out.get(), h.get()) < 0)
        throw std::runtime_error("Cannot initialise BAM writer");
    size_t i = 0;
    while (i < records.size()) {
        const int tid = records[i].tid;
        in.visit(tid, [&](bam1_t* b, uint64_t row) {
            if (i == records.size() || records[i].tid != tid || records[i].row != row)
                return;
            auto& r = records[i++];
            annotate(b, r, fit.zp[r.unit], data.pool.scores[r.unit], ids, opt.orphans);
            if (sam_write1(out.get(), h.get(), b) < 0)
                throw std::runtime_error("BAM write failed");
        });
        if (i < records.size() && records[i].tid == tid)
            throw std::runtime_error("BAM changed between passes");
    }
    if (hts_close(out.release()) < 0)
        throw std::runtime_error("Cannot finish BAM");
    // Atomically publish without replacing an existing file or the input.
    std::filesystem::create_hard_link(tmp.path, opt.output);
}
} // namespace

void run(const Options& opt) {
    if (std::filesystem::exists(opt.output))
        throw std::runtime_error("Output already exists: " + opt.output);
    Input in(opt.input);
    auto data = load(in, opt);
    std::cerr << "records_seen=" << data.seen << " fail_length=" << data.length
              << " fail_ani=" << data.identity << " orphan_mates=" << data.unpaired
              << " reads_without_units=" << data.empty << " orphan_units_kept=" << data.rescued
              << " fragments=" << data.pool.n_reads() << " placements=" << data.pool.refs.size()
              << '\n';
    auto result = fit(data.pool, opt.threads);
    write(in, data, result, opt);
    std::cerr << "iterations=" << result.iterations << " converged=" << std::boolalpha
              << result.converged << " written=" << data.records.size() << '\n';
}
} // namespace amber::reassign
