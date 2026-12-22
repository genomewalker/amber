// AMBER bin2 - COMEBin-style Contrastive Binner
// Uses self-supervised contrastive learning with substring augmentation
// Requires LibTorch for GPU acceleration

#include <amber/config.hpp>
#include "algorithms/kmer_features.h"
#include "algorithms/fractal_features.h"
#include "algorithms/sequence_utils.h"
#include "algorithms/damage_profile.h"
#include "algorithms/coverage_features.h"
#include "binner/internal/types.h"

#ifndef USE_LIBTORCH
#error "bin2 requires LibTorch. Build with -DAMBER_USE_TORCH=ON"
#endif

// COMEBin-style encoder
#include "bin2/encoder/encoder_types.h"
#include "bin2/encoder/amber_encoder.h"
#include "bin2/encoder/substring_augmenter.h"
#include "bin2/encoder/damage_aware_infonce.h"
#include "bin2/encoder/multiscale_cgr.h"
#include "bin2/encoder/scg_hard_negatives.h"
#include "algorithms/damage_likelihood.h"
#include "bin2/io/abin.h"

#include "bin2/clustering/clustering_types.h"
#include "bin2/clustering/consensus_knn.h"
#include "bin2/clustering/hnsw_knn_index.h"
#include "bin2/clustering/edge_weighter.h"
#include "bin2/clustering/edge_mismatch.h"
#include "bin2/damage_mask.h"
#include "bin2/clustering/leiden_backend.h"
#include "bin2/clustering/marker_index.h"
#include "bin2/clustering/quality_leiden_backend.h"
#include "bin2/clustering/partition_consensus.h"
#include "bin2/clustering/bin_confidence.h"
#include "seeds/seed_generator.h"

#include <iostream>
#include <fstream>
#include <cstdlib>
#include <sstream>
#include <iomanip>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <filesystem>
#include <chrono>
#include <omp.h>
#include <set>
#include <atomic>
#include <cctype>
#include <htslib/sam.h>
#include <htslib/faidx.h>

#include "bin2_config.h"
#include "bin2/io/graph_archive.h"
#include "bin2/io/short_unitig_placement.h"

namespace amber {

// Resolve a relative data path: check CWD first (backward-compat), then
// look relative to the executable directory (e.g., bin/../auxiliary/).
// Returns the first path that exists, or the original if neither does.
static std::string find_amber_data(const std::string& rel_path) {
    if (std::filesystem::exists(rel_path)) return rel_path;
    try {
        auto exe_dir = std::filesystem::canonical("/proc/self/exe").parent_path();
        auto from_exe = exe_dir.parent_path() / rel_path;
        if (std::filesystem::exists(from_exe)) return from_exe.string();
    } catch (...) {}
    return rel_path;
}

// Bin2Config defined in bin2_config.h

// Load seed marker contig names from TSV (contig\tcluster) or one-per-line format
std::vector<std::string> load_seed_markers(const std::string& path) {
    std::vector<std::string> seeds;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        while (!line.empty() && std::isspace(line.back())) line.pop_back();
        if (line.empty()) continue;
        // Handle TSV format: extract first column (contig name)
        auto tab_pos = line.find('\t');
        if (tab_pos != std::string::npos) {
            seeds.push_back(line.substr(0, tab_pos));
        } else {
            seeds.push_back(line);
        }
    }
    return seeds;
}


class Bin2Logger {
    bool verbose_;
    std::chrono::steady_clock::time_point start_;
public:
    Bin2Logger(bool v) : verbose_(v), start_(std::chrono::steady_clock::now()) {}

    void info(const std::string& msg) {
        auto now = std::chrono::steady_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_).count();
        std::cerr << "[" << ms << "ms] " << msg << std::endl;
    }
};

std::vector<std::pair<std::string, std::string>> load_contigs_simple(
    const std::string& path, int min_length) {

    std::vector<std::pair<std::string, std::string>> contigs;
    std::ifstream file(path);
    std::string line, name, seq;

    while (std::getline(file, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!name.empty() && static_cast<int>(seq.length()) >= min_length) {
                contigs.emplace_back(name, seq);
            }
            name = line.substr(1);
            auto space = name.find(' ');
            if (space != std::string::npos) name = name.substr(0, space);
            seq.clear();
        } else {
            seq += line;
        }
    }
    if (!name.empty() && static_cast<int>(seq.length()) >= min_length) {
        contigs.emplace_back(name, seq);
    }

    return contigs;
}

// Coverage result with mean, variance, and optional per-position depth
struct CoverageWithVariance {
    double mean = 0.0;
    double variance = 0.0;  // Population variance (sqrt used for COMEBin features)
    std::vector<uint32_t> per_position_depth;  // Per-position depth for substring views
    std::vector<float> per_position_wdepth;    // ZP-weighted per-position depth (--coverage-weight zp only)
};

// COMEBin-style coverage extraction (like bedtools genomecov -bga)
// NO identity filter, NO edge exclusion - counts ALL aligned reads
// Much faster than MetaBAT2-style and matches COMEBin exactly
std::unordered_map<std::string, CoverageWithVariance> load_coverage_comebin_style(
    const std::string& bam_path,
    const std::vector<std::pair<std::string, std::string>>& contigs,
    int threads, double min_identity = 0.0, int cov_mode = 0, const amber::bin2::DamageCurve* curve = nullptr) {
    // cov_mode 0: every placement counts 1 (legacy); 1: weight by ZP tag (placement posterior; missing ZP -> 1 for
    // primary, 0 for secondary, counted and logged); 2: primary placements only.
    // min_identity > 0: skip placements with 1 - (NM - damage)/aligned query length < min_identity, where damage is the
    // 5-nt fixed-window count, or with `curve` the sum of per-position damage posteriors (bin2/damage_mask.h).
    long n_missing_zp = 0, n_bad_zp = 0, n_id_seen = 0, n_id_drop = 0;

    std::unordered_map<std::string, CoverageWithVariance> coverage;
    coverage.reserve(contigs.size());

    // Pre-allocate results
    std::vector<CoverageWithVariance> results(contigs.size());

    // Each thread needs its own BAM handle for thread safety
    #pragma omp parallel num_threads(threads)
    {
        htsFile* bam = hts_open(bam_path.c_str(), "r");
        bam_hdr_t* header = bam ? sam_hdr_read(bam) : nullptr;
        hts_idx_t* idx = bam ? sam_index_load(bam, bam_path.c_str()) : nullptr;
        bam1_t* aln = bam_init1();

        if (bam && header && idx) {
            #pragma omp for schedule(static)
            for (size_t ci = 0; ci < contigs.size(); ci++) {
                const auto& [name, seq] = contigs[ci];
                uint32_t contig_length = static_cast<uint32_t>(seq.length());

                int tid = bam_name2id(header, name.c_str());
                if (tid < 0) continue;

                // Allocate full depth array (like bedtools genomecov)
                std::vector<uint32_t> depth(contig_length, 0);
                std::vector<float> wdepth;
                if (cov_mode == 1) wdepth.assign(contig_length, 0.0f);
                long miss = 0, bad = 0, id_seen = 0, id_drop = 0;

                hts_itr_t* iter = sam_itr_queryi(idx, tid, 0, contig_length);
                if (!iter) continue;

                while (sam_itr_next(bam, iter, aln) >= 0) {
                    // bedtools genomecov INCLUDES secondary alignments!
                    // Only skip unmapped and supplementary (chimeric splits)
                    // NO identity filter, NO MAPQ filter - matches bedtools genomecov -bga
                    if (aln->core.flag & (BAM_FUNMAP | BAM_FSUPPLEMENTARY))
                        continue;
                    const bool secondary = aln->core.flag & BAM_FSECONDARY;
                    if (cov_mode == 2 && secondary) continue;
                    float w = 1.0f;
                    if (cov_mode == 1) {
                        const uint8_t* zp = bam_aux_get(aln, "ZP");
                        if (zp) {
                            // A present ZP must be a numeric placement posterior in [0,1]; anything else aborts the run
                            const char t = static_cast<char>(*zp);
                            const bool numeric = t == 'f' || t == 'd' || t == 'c' || t == 'C' || t == 's' || t == 'S' || t == 'i' || t == 'I';
                            w = numeric ? static_cast<float>(bam_aux2f(zp)) : -1.0f;
                            if (!(w >= 0.0f && w <= 1.0f)) ++bad;
                        }
                        else { w = secondary ? 0.0f : 1.0f; ++miss; }
                    }

                    // Parse CIGAR, accumulate coverage
                    uint32_t* cigar = bam_get_cigar(aln);
                    uint32_t n_cigar = aln->core.n_cigar;
                    // Damage-aware identity: NM minus terminal C>T/G>A, fixed 5-nt window or per-position posteriors
                    // ceiling: one global curve per BAM (not per contig or per library); upgrade: per-sample curves
                    if (min_identity > 0.0) {
                        uint8_t* nm = bam_aux_get(aln, "NM");
                        double qal = 0.0;
                        for (uint32_t i = 0; i < n_cigar; ++i) {
                            int op = bam_cigar_op(cigar[i]);
                            if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF || op == BAM_CINS)
                                qal += bam_cigar_oplen(cigar[i]);
                        }
                        ++id_seen;
                        const double dmg = curve ? amber::bin2::damage_posterior_mismatches(aln, *curve)
                                                 : amber::bin2::damage_mismatches(aln, 5);
                        if (!nm || qal == 0.0 || 1.0 - (bam_aux2i(nm) - dmg) / qal < min_identity) { ++id_drop; continue; }
                    }
                    uint32_t ref_pos = aln->core.pos;

                    for (uint32_t i = 0; i < n_cigar; ++i) {
                        int op = bam_cigar_op(cigar[i]);
                        uint32_t len = bam_cigar_oplen(cigar[i]);

                        if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF) {
                            uint32_t cov_end = std::min(ref_pos + len, contig_length);
                            for (uint32_t pos = ref_pos; pos < cov_end; ++pos) {
                                depth[pos]++;
                            }
                            if (cov_mode == 1)
                                for (uint32_t pos = ref_pos; pos < cov_end; ++pos) wdepth[pos] += w;
                            ref_pos += len;
                        } else if (op == BAM_CDEL || op == BAM_CREF_SKIP) {
                            ref_pos += len;
                        }
                    }
                }
                hts_itr_destroy(iter);

                // Compute mean and variance (population variance, N divisor)
                double sum = 0.0, sum_sq = 0.0;
                if (cov_mode == 1) {
                    // ZP-weighted depth; substring views use the same fractional depth (per_position_wdepth)
                    for (uint32_t pos = 0; pos < contig_length; ++pos) {
                        double d = wdepth[pos];
                        sum += d;
                        sum_sq += d * d;
                    }
                    #pragma omp atomic
                    n_missing_zp += miss;
                    #pragma omp atomic
                    n_bad_zp += bad;
                } else {
                    for (uint32_t d : depth) {
                        sum += d;
                        sum_sq += static_cast<double>(d) * d;
                    }
                }
                #pragma omp atomic
                n_id_seen += id_seen;
                #pragma omp atomic
                n_id_drop += id_drop;
                double mean = sum / contig_length;
                double variance = (sum_sq / contig_length) - (mean * mean);

                results[ci].mean = mean;
                results[ci].variance = variance;
                results[ci].per_position_depth = std::move(depth);
                results[ci].per_position_wdepth = std::move(wdepth);
            }
        }

        bam_destroy1(aln);
        if (idx) hts_idx_destroy(idx);
        if (header) bam_hdr_destroy(header);
        if (bam) hts_close(bam);
    }

    // Build map from results
    for (size_t ci = 0; ci < contigs.size(); ci++) {
        if (!results[ci].per_position_depth.empty()) {
            coverage[contigs[ci].first] = std::move(results[ci]);
        }
    }
    if (cov_mode == 1) {
        std::cerr << "[coverage] ZP-weighted coverage: " << n_missing_zp << " placements without ZP in " << bam_path << "\n";
        if (n_bad_zp > 0) {
            std::cerr << "[coverage] ERROR: " << n_bad_zp << " placements with ZP not a finite number in [0,1] in " << bam_path << "\n";
            std::exit(3);
        }
    }
    if (min_identity > 0.0)
        std::cerr << "[coverage] identity filter (" << (curve ? "damage posteriors" : "5-nt damage mask") << ", >= "
                  << min_identity << "): dropped " << n_id_drop << " of " << n_id_seen << " placements in " << bam_path << "\n";

    return coverage;
}

// --damage-curve value: comma list of curve paths, one per --bam, same order
std::vector<std::string> split_curve_list(const std::string& v) {
    std::vector<std::string> out;
    for (size_t a = 0, b; a <= v.size(); a = b + 1) {
        b = v.find(',', a);
        if (b == std::string::npos) b = v.size();
        out.push_back(v.substr(a, b - a));
    }
    return out;
}

// Coverage of sample s: BAM s with curve s (no curves: 5-nt mask when min_identity > 0)
std::unordered_map<std::string, CoverageWithVariance> load_sample_coverage(
    const std::vector<std::string>& bams, const std::vector<amber::bin2::DamageCurve>& curves, int s,
    const std::vector<std::pair<std::string, std::string>>& contigs, int threads, double min_identity, int cov_mode) {
    return load_coverage_comebin_style(bams[s], contigs, threads, min_identity, cov_mode, curves.empty() ? nullptr : &curves[s]);
}

// aDNA feature accumulator for per-contig statistics
struct ADNAAccumulator {
    // Fragment length accumulator
    double frag_sum = 0.0;
    double frag_sum_sq = 0.0;
    std::vector<int> frag_lengths;  // For median

    // Damage-stratified coverage
    double cov_damaged = 0.0;      // Reads with p_anc > 0.6
    double cov_undamaged = 0.0;    // Reads with p_anc < 0.4

    // Mismatch spectrum counts at 5' end.
    // mm_5p_tc (T in ref, C in read) = proxy for assembly-baked damage:
    //   when the assembler incorporated C→T damage into the consensus (called T
    //   at a position that is truly C), undamaged reads see a T→C mismatch here.
    //   High mm_5p_tc with low ct_rate_5p indicates heavy assembly suppression.
    // NOTE: ct_rate_5p (C in ref, T in read) measures RESIDUAL damage only — it
    //   underestimates true ancient signal when f_ancient is high (>50%).
    //   The combined signal ct_rate_5p + mm_5p_tc ≈ total terminal mismatch rate.
    int mm_5p_tc = 0, mm_5p_ag = 0, mm_5p_other = 0, mm_5p_total = 0;
    // Mismatch spectrum counts at 3' end.
    // mm_3p_ct (C in ref, T in read) is the residual 3' G→A complement.
    // mm_3p_tc (T in ref, C in read) is the baked-in 3' G→A proxy (symmetric to mm_5p_tc).
    int mm_3p_ct = 0, mm_3p_tc = 0, mm_3p_other = 0, mm_3p_total = 0;

    // Read counts
    int n_reads = 0;
    int n_damaged = 0;
    int n_undamaged = 0;

    // p_ancient-weighted aligned bases (co-assembly per-sample features only)
    double p_anc_bp = 0.0;
    double p_mod_bp = 0.0;

    void merge(const ADNAAccumulator& o) {
        frag_sum += o.frag_sum;
        frag_sum_sq += o.frag_sum_sq;
        frag_lengths.insert(frag_lengths.end(), o.frag_lengths.begin(), o.frag_lengths.end());
        cov_damaged += o.cov_damaged;
        cov_undamaged += o.cov_undamaged;
        mm_5p_tc += o.mm_5p_tc; mm_5p_ag += o.mm_5p_ag; mm_5p_other += o.mm_5p_other; mm_5p_total += o.mm_5p_total;
        mm_3p_ct += o.mm_3p_ct; mm_3p_tc += o.mm_3p_tc; mm_3p_other += o.mm_3p_other; mm_3p_total += o.mm_3p_total;
        n_reads += o.n_reads;
        n_damaged += o.n_damaged;
        n_undamaged += o.n_undamaged;
        p_anc_bp += o.p_anc_bp;
        p_mod_bp += o.p_mod_bp;
    }

    void add_read(int read_len, float p_damaged) {
        n_reads++;
        frag_sum += read_len;
        frag_sum_sq += (double)read_len * read_len;
        frag_lengths.push_back(read_len);

        if (p_damaged > 0.6f) {
            cov_damaged += read_len;
            n_damaged++;
        } else if (p_damaged < 0.4f) {
            cov_undamaged += read_len;
            n_undamaged++;
        }
    }

    void add_5p_mismatch(char ref, char read) {
        mm_5p_total++;
        if (ref == 'T' && read == 'C') mm_5p_tc++;
        else if (ref == 'A' && read == 'G') mm_5p_ag++;
        else if (ref != read) mm_5p_other++;
    }

    void add_3p_mismatch(char ref, char read) {
        mm_3p_total++;
        if (ref == 'C' && read == 'T') mm_3p_ct++;
        else if (ref == 'T' && read == 'C') mm_3p_tc++;
        else if (ref != read) mm_3p_other++;
    }

    void finalize(bin2::DamageProfile& profile, float contig_len) {
        if (n_reads > 0) {
            profile.frag_len_mean = (float)(frag_sum / n_reads);
            double var = (frag_sum_sq / n_reads) - (profile.frag_len_mean * profile.frag_len_mean);
            profile.frag_len_std = (float)std::sqrt(std::max(0.0, var));

            // Compute median
            if (!frag_lengths.empty()) {
                std::sort(frag_lengths.begin(), frag_lengths.end());
                profile.frag_len_median = (float)frag_lengths[frag_lengths.size() / 2];
            }
        }

        profile.cov_damaged_reads = (float)(cov_damaged / std::max(1.0f, contig_len));
        profile.cov_undamaged_reads = (float)(cov_undamaged / std::max(1.0f, contig_len));
        profile.damage_cov_ratio = (profile.cov_damaged_reads + 0.01f) / (profile.cov_undamaged_reads + 0.01f);

        // Mismatch spectrum (normalized rates)
        if (mm_5p_total > 10) {
            profile.mm_5p_tc = (float)mm_5p_tc / mm_5p_total;
            profile.mm_5p_ag = (float)mm_5p_ag / mm_5p_total;
            profile.mm_5p_other = (float)mm_5p_other / mm_5p_total;
        }
        if (mm_3p_total > 10) {
            profile.mm_3p_ct = (float)mm_3p_ct / mm_3p_total;
            profile.mm_3p_tc = (float)mm_3p_tc / mm_3p_total;
            profile.mm_3p_other = (float)mm_3p_other / mm_3p_total;
        }

        profile.n_reads = n_reads;
        profile.n_damaged_reads = n_damaged;
        profile.n_undamaged_reads = n_undamaged;
    }
};

// Fit exponential decay to damage rates: rate[i] = amp * exp(-lambda * i) + baseline
// Returns (lambda, amplitude) using simple linear regression on log(rate - baseline)
std::pair<float, float> fit_damage_decay(const float* rates, int n_positions, float baseline = 0.01f) {
    // Use first 5 positions for fitting
    int n = std::min(5, n_positions);
    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_xx = 0;
    int valid = 0;

    for (int i = 0; i < n; i++) {
        float r = rates[i] - baseline;
        if (r > 0.001f) {
            double x = i;
            double y = std::log(r);
            sum_x += x;
            sum_y += y;
            sum_xy += x * y;
            sum_xx += x * x;
            valid++;
        }
    }

    if (valid < 2) return {0.5f, 0.1f};  // Default values

    double n_d = valid;
    double denom = n_d * sum_xx - sum_x * sum_x;
    if (std::fabs(denom) < 1e-10) return {0.5f, 0.1f};

    double slope = (n_d * sum_xy - sum_x * sum_y) / denom;
    double intercept = (sum_y - slope * sum_x) / n_d;

    float lambda = (float)(-slope);  // Negative because decay
    float amplitude = (float)std::exp(intercept);

    // Clamp to reasonable values
    lambda = std::clamp(lambda, 0.1f, 2.0f);
    amplitude = std::clamp(amplitude, 0.01f, 0.5f);

    return {lambda, amplitude};
}

// Raw per-contig damage counts from one BAM (or several, merged); finalized into a DamageProfile.
struct ContigDamageCounts {
    bin2::DamageAccumulator acc;
    ADNAAccumulator adna;
    // Per-position counts (smiley plot): [position][0=C_total, 1=C_to_T, 2=G_total, 3=G_to_A]
    // MAX_SMILEY_POS slots per contig; only first n_terminal are populated
    std::array<int, bin2::DamageProfile::MAX_SMILEY_POS * 4> pos{};

    void merge(const ContigDamageCounts& o) {
        acc.sw += o.acc.sw;
        acc.sw2 += o.acc.sw2;
        acc.s_anc += o.acc.s_anc;
        acc.s_mod += o.acc.s_mod;
        acc.s_unc += o.acc.s_unc;
        adna.merge(o.adna);
        for (size_t k = 0; k < pos.size(); k++) pos[k] += o.pos[k];
    }
};

// Accumulate per-read damage statistics of one BAM into counts[contig index].
// Each contig is owned by exactly one OpenMP iteration, so counts need no atomics.
// Returns false if the BAM, its header or its index could not be opened.
bool accumulate_damage_counts(
    const std::string& bam_path,
    const std::vector<std::pair<std::string, std::string>>& contigs,
    int threads,
    int n_terminal,
    int min_insert_size,
    std::vector<ContigDamageCounts>& counts) {

    // Damage model parameters (calibrated for ancient DNA)
    const DamageModelParams params = {
        .amplitude_5p = 0.3,
        .amplitude_3p = 0.3,
        .lambda = 0.5,
        .baseline = 0.01
    };
    std::atomic<bool> opened{true};

    #pragma omp parallel num_threads(threads)
    {
        htsFile* bam = hts_open(bam_path.c_str(), "r");
        bam_hdr_t* header = bam ? sam_hdr_read(bam) : nullptr;
        hts_idx_t* idx = bam ? sam_index_load(bam, bam_path.c_str()) : nullptr;
        bam1_t* aln = bam_init1();
        if (!(bam && header && idx)) opened = false;

        if (bam && header && idx) {
            #pragma omp for schedule(static)
            for (size_t ci = 0; ci < contigs.size(); ci++) {
                const auto& [name, seq] = contigs[ci];
                uint32_t contig_length = seq.length();

                int tid = bam_name2id(header, name.c_str());
                if (tid < 0) continue;

                hts_itr_t* iter = sam_itr_queryi(idx, tid, 0, contig_length);
                if (!iter) continue;

                bin2::DamageAccumulator& acc = counts[ci].acc;
                ADNAAccumulator& adna = counts[ci].adna;
                auto& pos_stats = counts[ci].pos;

                while (sam_itr_next(bam, iter, aln) >= 0) {
                    if (aln->core.flag & (BAM_FUNMAP | BAM_FSUPPLEMENTARY | BAM_FSECONDARY))
                        continue;

                    int read_len = aln->core.l_qseq;
                    if (read_len < 10) continue;

                    if (min_insert_size > 0 && (aln->core.flag & BAM_FPAIRED)) {
                        int isize = std::abs(aln->core.isize);
                        if (isize > 0 && isize < min_insert_size) continue;
                    }

                    // Soft-clip offsets: avoid comparing adapter/clipped bases against reference
                    uint32_t* cigar = bam_get_cigar(aln);
                    int n_cigar = aln->core.n_cigar;
                    int sc5 = (n_cigar > 0 && bam_cigar_op(cigar[0]) == BAM_CSOFT_CLIP)
                              ? (int)bam_cigar_oplen(cigar[0]) : 0;
                    int sc3 = (n_cigar > 0 && bam_cigar_op(cigar[n_cigar-1]) == BAM_CSOFT_CLIP)
                              ? (int)bam_cigar_oplen(cigar[n_cigar-1]) : 0;
                    int aln_rlen = bam_cigar2rlen(n_cigar, cigar);
                    int aln_qlen = read_len - sc5 - sc3;
                    if (aln_qlen < 10) continue;

                    // n_lik: positions used for per-read likelihood (p_anc) — fixed at 5
                    //        keeps InfoNCE weights identical to the validated baseline
                    // n_smiley: positions tracked for smiley plot — up to n_terminal
                    //           capped at aln_qlen/2 to avoid 5'/3' overlap
                    const int n_lik = std::min(5, aln_qlen / 2);
                    int eff_n = std::min(n_terminal, aln_qlen / 2);

                    uint8_t* bam_seq = bam_get_seq(aln);
                    uint8_t* bam_qual = bam_get_qual(aln);
                    uint32_t ref_pos = aln->core.pos;

                    // Compute per-read damage probability using likelihood model
                    double log_lik_ancient = 0.0;
                    double log_lik_modern = 0.0;
                    int informative_positions = 0;

                    // Only molecule ends count (bin2/damage_mask.h terminal_walk): both ends of a merged or
                    // single-end read, the 5' end of a paired mate; positions are distances from the read end.
                    const uint16_t flag = aln->core.flag;
                    // 5' terminal: smiley tracking (eff_n positions) + likelihood (n_lik positions)
                    for (const auto& tb : bin2::terminal_walk(cigar, n_cigar, read_len, flag, true, n_terminal,
                                                              eff_n)) {
                        const int i = tb.p;
                        if (ref_pos + tb.r >= contig_length) break;
                        char ref_base = std::toupper(seq[ref_pos + tb.r]);
                        char read_base = seq_nt16_str[bam_seqi(bam_seq, tb.q)];
                        double q_err = phred_to_error_prob(bam_qual[tb.q]);

                        // Smiley plot: track all eff_n positions
                        if (ref_base == 'C') {
                            ++pos_stats[i * 4 + 0];
                            if (read_base == 'T') ++pos_stats[i * 4 + 1];
                        }
                        if (i == 0 && ref_base != 'N' && read_base != 'N') {
                            adna.add_5p_mismatch(ref_base, read_base);
                        }

                        // Likelihood: only first n_lik positions (preserves baseline p_anc)
                        if (i < n_lik && ref_base == 'C') {
                            int dist = i + 1;
                            double d = damage_rate_at_distance(dist, params.amplitude_5p, params.lambda, params.baseline);
                            informative_positions++;
                            if (read_base == 'T') {
                                log_lik_ancient += std::log(d * (1.0 - q_err) + (1.0 - d) * q_err / 3.0);
                                log_lik_modern += std::log(q_err / 3.0);
                            } else if (read_base == 'C') {
                                log_lik_ancient += std::log((1.0 - d) * (1.0 - q_err));
                                log_lik_modern += std::log(1.0 - q_err);
                            }
                        }
                    }

                    // 3' terminal: smiley tracking (eff_n positions) + likelihood (n_lik positions)
                    for (const auto& tb : bin2::terminal_walk(cigar, n_cigar, read_len, flag, false, n_terminal,
                                                              eff_n)) {
                        const int i = tb.p;
                        int read_idx = tb.q;
                        int ref_idx = ref_pos + aln_rlen - 1 - tb.r;
                        if (ref_idx >= (int)contig_length || ref_idx < 0) continue;
                        char ref_base = std::toupper(seq[ref_idx]);
                        char read_base = seq_nt16_str[bam_seqi(bam_seq, read_idx)];
                        double q_err = phred_to_error_prob(bam_qual[read_idx]);

                        // Smiley plot: track all eff_n positions
                        if (ref_base == 'G') {
                            ++pos_stats[i * 4 + 2];
                            if (read_base == 'A') ++pos_stats[i * 4 + 3];
                        }
                        if (i == 0 && ref_base != 'N' && read_base != 'N') {
                            adna.add_3p_mismatch(ref_base, read_base);
                        }

                        // Likelihood: only first n_lik positions
                        if (i < n_lik && ref_base == 'G') {
                            int dist = i + 1;
                            double d = damage_rate_at_distance(dist, params.amplitude_3p, params.lambda, params.baseline);
                            informative_positions++;
                            if (read_base == 'A') {
                                log_lik_ancient += std::log(d * (1.0 - q_err) + (1.0 - d) * q_err / 3.0);
                                log_lik_modern += std::log(q_err / 3.0);
                            } else if (read_base == 'G') {
                                log_lik_ancient += std::log((1.0 - d) * (1.0 - q_err));
                                log_lik_modern += std::log(1.0 - q_err);
                            }
                        }
                    }

                    // Convert log likelihood ratio to probability
                    float p_damaged = 0.5f;
                    if (informative_positions > 0) {
                        double log_diff = log_lik_ancient - log_lik_modern;
                        log_diff = std::max(-20.0, std::min(20.0, log_diff));
                        p_damaged = static_cast<float>(1.0 / (1.0 + std::exp(-log_diff)));
                    }

                    // Accumulate damage statistics
                    float weight = std::sqrt(static_cast<float>(informative_positions));
                    acc.add_read(p_damaged, weight);

                    // Accumulate aDNA-specific features (thread-exclusive per ci)
                    // For paired-end reads use insert size (TLEN) on read1 only to avoid
                    // double-counting; fall back to read length for SE or invalid isize.
                    int frag_len = read_len;
                    if ((aln->core.flag & BAM_FPAIRED) &&
                        !(aln->core.flag & BAM_FREAD2) &&
                        aln->core.isize > 0 && aln->core.isize < 10000)
                        frag_len = aln->core.isize;
                    adna.add_read(frag_len, p_damaged);
                    adna.p_anc_bp += p_damaged * aln_rlen;
                    adna.p_mod_bp += (1.0 - p_damaged) * aln_rlen;
                }
                hts_itr_destroy(iter);
            }
        }

        bam_destroy1(aln);
        if (idx) hts_idx_destroy(idx);
        if (header) bam_hdr_destroy(header);
        if (bam) hts_close(bam);
    }
    return opened;
}

// Turn raw counts into a DamageProfile (rates, decay fit, aDNA features).
// Mutates counts (sorts the fragment-length list for the median).
bin2::DamageProfile finalize_damage_counts(ContigDamageCounts& c, float contig_len, int n_terminal) {
        auto profile = c.acc.finalize(contig_len);

        // Compute per-position damage rates (smiley plot data)
        const auto& ps = c.pos;
        // Initialize unfilled positions to 0.5 (uninformative prior)
        for (int i = 0; i < bin2::DamageProfile::MAX_SMILEY_POS; i++) {
            profile.ct_rate_5p[i] = 0.5f;
            profile.ga_rate_3p[i] = 0.5f;
        }
        for (int i = 0; i < n_terminal; i++) {
            int c_total = ps[i * 4 + 0];
            int ct_count = ps[i * 4 + 1];
            int g_total = ps[i * 4 + 2];
            int ga_count = ps[i * 4 + 3];

            profile.ct_rate_5p[i] = (ct_count + 0.5f) / (c_total + 1.0f);
            profile.ga_rate_3p[i] = (ga_count + 0.5f) / (g_total + 1.0f);

            profile.n_opp_5p[i] = static_cast<uint64_t>(c_total);
            profile.n_ct_5p[i]  = static_cast<uint64_t>(ct_count);
            profile.n_opp_3p[i] = static_cast<uint64_t>(g_total);
            profile.n_ga_3p[i]  = static_cast<uint64_t>(ga_count);
        }

        // Fit exponential decay to estimate lambda (use all populated positions)
        auto [lambda_5p, amp_5p] = fit_damage_decay(profile.ct_rate_5p, n_terminal);
        auto [lambda_3p, amp_3p] = fit_damage_decay(profile.ga_rate_3p, n_terminal);
        profile.lambda_5p = lambda_5p;
        profile.lambda_3p = lambda_3p;
        profile.amplitude_5p = amp_5p;
        profile.amplitude_3p = amp_3p;

        // Add aDNA-specific features
        c.adna.finalize(profile, contig_len);
        return profile;
}

// Extract comprehensive aDNA damage profiles from BAM
// AMBER-specific: includes fragment length, damage-stratified coverage, mismatch spectrum
std::unordered_map<std::string, bin2::DamageProfile> extract_damage_profiles(
    const std::string& bam_path,
    const std::vector<std::pair<std::string, std::string>>& contigs,
    int threads,
    int n_terminal = 15,
    int min_insert_size = 0) {

    std::vector<ContigDamageCounts> counts(contigs.size());
    accumulate_damage_counts(bam_path, contigs, threads, n_terminal, min_insert_size, counts);

    std::unordered_map<std::string, bin2::DamageProfile> profiles;
    profiles.reserve(contigs.size());
    for (size_t ci = 0; ci < contigs.size(); ci++) {
        profiles[contigs[ci].first] =
            finalize_damage_counts(counts[ci], (float)contigs[ci].second.length(), n_terminal);
    }
    return profiles;
}

// ---------------------------------------------------------------------------
// Co-assembly (multi-BAM) support
// ---------------------------------------------------------------------------

// Fail loudly if a BAM cannot be opened/indexed or does not contain every contig
// with the right length (all samples must be mapped to the same contig set).
static double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Diagnostic (amber_dump_20261125): write contig -> label per stage when AMBER_DUMP_DIR is set.
static void dump_labels(const std::string& stage,
                        const std::vector<std::pair<std::string, std::string>>& contigs,
                        const std::vector<int>& lab) {
    const char* d = std::getenv("AMBER_DUMP_DIR");
    if (!d) return;
    std::ofstream o(std::string(d) + "/" + stage + ".tsv");
    for (size_t i = 0; i < lab.size(); i++) o << contigs[i].first << '\t' << lab[i] << '\n';
}

// Diagnostic: when AMBER_DUMP_DIR is set, write one encoder run's clustering embedding (emb_run<r>.f32: u32 n, u32 dim,
// float32[n*dim], contig order as the dumps) and the exact edges given to its Leiden (edges_run<r>.bin: u32 m, then m
// records of i32 u, i32 v, f32 w). One file pair per run, so concurrent runs never share a stream.
static void dump_run_graph(int run, const std::vector<std::vector<float>>& emb,
                           const std::vector<bin2::WeightedEdge>& edges) {
    const char* d = std::getenv("AMBER_DUMP_DIR");
    if (!d) return;
    std::string tag = std::to_string(run + 1);
    std::ofstream e(std::string(d) + "/emb_run" + tag + ".f32", std::ios::binary);
    uint32_t n = static_cast<uint32_t>(emb.size()), dim = n ? static_cast<uint32_t>(emb[0].size()) : 0;
    e.write(reinterpret_cast<const char*>(&n), 4);
    e.write(reinterpret_cast<const char*>(&dim), 4);
    for (const auto& r : emb) e.write(reinterpret_cast<const char*>(r.data()), 4 * r.size());
    std::ofstream g(std::string(d) + "/edges_run" + tag + ".bin", std::ios::binary);
    uint32_t m = static_cast<uint32_t>(edges.size());
    g.write(reinterpret_cast<const char*>(&m), 4);
    for (const auto& x : edges) {
        g.write(reinterpret_cast<const char*>(&x.u), 4);
        g.write(reinterpret_cast<const char*>(&x.v), 4);
        g.write(reinterpret_cast<const char*>(&x.w), 4);
    }
}

// Diagnostic for --edge-mismatch-penalty, written only when AMBER_DUMP_DIR is set: the per-contig inputs of the rule
// (mismatch_inputs.bin: u32 n, u32 has_terminal, [n x {u64 k, u64 n}] if has_terminal, u32 has_tnf, [n x 136 f32] if
// has_tnf) and, per encoder run, one flag byte per dumped edge in edges_run<r>.bin order (mismatch_flags_run<r>.bin:
// u32 m, m x u8, bits edge_mismatch::Flag).
static void dump_mismatch_inputs(size_t n, const std::vector<bin2::edge_mismatch::Terminal>& term,
                                 const std::vector<std::array<float, 136>>& tnf) {
    const char* d = std::getenv("AMBER_DUMP_DIR");
    if (!d) return;
    std::ofstream o(std::string(d) + "/mismatch_inputs.bin", std::ios::binary);
    uint32_t nn = static_cast<uint32_t>(n), ht = term.size() == n, hf = tnf.size() == n;
    o.write(reinterpret_cast<const char*>(&nn), 4);
    o.write(reinterpret_cast<const char*>(&ht), 4);
    if (ht)
        for (const auto& t : term) {
            o.write(reinterpret_cast<const char*>(&t.k), 8);
            o.write(reinterpret_cast<const char*>(&t.n), 8);
        }
    o.write(reinterpret_cast<const char*>(&hf), 4);
    if (hf)
        for (const auto& t : tnf) o.write(reinterpret_cast<const char*>(t.data()), 4 * 136);
}

static void dump_run_flags(int run, const std::vector<uint8_t>& flags) {
    const char* d = std::getenv("AMBER_DUMP_DIR");
    if (!d) return;
    std::ofstream o(std::string(d) + "/mismatch_flags_run" + std::to_string(run + 1) + ".bin", std::ios::binary);
    uint32_t m = static_cast<uint32_t>(flags.size());
    o.write(reinterpret_cast<const char*>(&m), 4);
    o.write(reinterpret_cast<const char*>(flags.data()), m);
}

static std::string mismatch_summary(const bin2::edge_mismatch::Stats& s) {
    return "[edge-mismatch] edges " + std::to_string(s.edges) + ", damage " + std::to_string(s.damage) +
           (s.damage_used ? "" : " (term off)") + ", tnf " + std::to_string(s.tnf) + (s.tnf_used ? "" : " (term off)") +
           ", both " + std::to_string(s.both) + ", damage abstain " + std::to_string(s.damage_abstain) +
           ", tnf median " + std::to_string(s.tnf_median) + " MAD " + std::to_string(s.tnf_mad);
}

std::string check_bam_matches_contigs(
    const std::string& bam_path,
    const std::vector<std::pair<std::string, std::string>>& contigs) {
    htsFile* bam = hts_open(bam_path.c_str(), "r");
    if (!bam) return "cannot open " + bam_path;
    bam_hdr_t* header = sam_hdr_read(bam);
    hts_idx_t* idx = header ? sam_index_load(bam, bam_path.c_str()) : nullptr;
    std::string err;
    if (!header) err = "cannot read header of " + bam_path;
    else if (!idx) err = "no index for " + bam_path + " (run samtools index)";
    else {
        for (const auto& [name, seq] : contigs) {
            int tid = bam_name2id(header, name.c_str());
            if (tid < 0) { err = bam_path + " lacks contig " + name; break; }
            if (sam_hdr_tid2len(header, tid) != (hts_pos_t)seq.size()) {
                err = bam_path + ": length mismatch for contig " + name; break;
            }
        }
    }
    if (idx) hts_idx_destroy(idx);
    if (header) bam_hdr_destroy(header);
    hts_close(bam);
    return err;
}

// Per-sample, per-contig damage/length summary kept from the raw counts.
struct SampleDamageStats {
    int n_reads = 0;
    int opp_5p[2] = {0, 0}, ct_5p[2] = {0, 0};   // C opportunities / C→T at 5' positions 1-2
    int opp_3p[2] = {0, 0}, ga_3p[2] = {0, 0};   // G opportunities / G→A at 3' positions 1-2
    double frag_sum = 0.0;
    double p_anc_bp = 0.0, p_mod_bp = 0.0;
};

// Pseudo-counts for shrinking sparse per-sample estimates toward the contig's pooled value.
// A sample with no reads on a contig then carries the pooled value, not a 0.5 / default artefact.
constexpr double kSampleRatePseudoOpp = 10.0;   // C/G opportunities
constexpr double kSampleFragPseudoReads = 5.0;  // reads
constexpr int kSampleFeatDim = 7;

// One BAM pass per sample: per-sample stats + pooled profile (sum of all samples' counts,
// i.e. the profile a merged BAM would give, up to floating-point summation order).
std::vector<bin2::DamageProfile> extract_damage_profiles_multi(
    const std::vector<std::string>& bam_paths,
    const std::vector<std::pair<std::string, std::string>>& contigs,
    int threads,
    int n_terminal,
    std::vector<std::vector<SampleDamageStats>>& sample_stats) {  // [contig][sample]

    const size_t N = contigs.size(), S = bam_paths.size();
    std::vector<ContigDamageCounts> pooled(N);
    sample_stats.assign(N, std::vector<SampleDamageStats>(S));
    for (size_t s = 0; s < S; s++) {
        std::vector<ContigDamageCounts> counts(N);
        accumulate_damage_counts(bam_paths[s], contigs, threads, n_terminal, 0, counts);
        for (size_t ci = 0; ci < N; ci++) {
            const auto& c = counts[ci];
            auto& st = sample_stats[ci][s];
            st.n_reads = c.adna.n_reads;
            for (int p = 0; p < 2 && p < n_terminal; p++) {
                st.opp_5p[p] = c.pos[p * 4 + 0];
                st.ct_5p[p]  = c.pos[p * 4 + 1];
                st.opp_3p[p] = c.pos[p * 4 + 2];
                st.ga_3p[p]  = c.pos[p * 4 + 3];
            }
            st.frag_sum = c.adna.frag_sum;
            st.p_anc_bp = c.adna.p_anc_bp;
            st.p_mod_bp = c.adna.p_mod_bp;
            pooled[ci].merge(c);
        }
    }
    std::vector<bin2::DamageProfile> profiles(N);
    for (size_t ci = 0; ci < N; ci++)
        profiles[ci] = finalize_damage_counts(pooled[ci], (float)contigs[ci].second.length(), n_terminal);
    return profiles;
}

// Per-sample feature vector (kSampleFeatDim values per sample):
//   C→T 5' pos1, pos2; G→A 3' pos1, pos2 (shrunk toward the contig's pooled raw rate);
//   log1p(p_anc-weighted depth)/5, log1p((1-p_anc)-weighted depth)/5;
//   mean fragment length/150 (shrunk toward the pooled mean).
std::vector<float> sample_damage_features(const SampleDamageStats& st,
                                          const bin2::DamageProfile& pooled,
                                          float contig_len) {
    auto pooled_rate = [](uint64_t k, uint64_t n) { return n > 0 ? double(k) / double(n) : 0.0; };
    auto shrunk = [&](int k, int n, double prior) {
        return float((k + kSampleRatePseudoOpp * prior) / (n + kSampleRatePseudoOpp));
    };
    std::vector<float> f;
    f.reserve(kSampleFeatDim);
    for (int p = 0; p < 2; p++)
        f.push_back(shrunk(st.ct_5p[p], st.opp_5p[p], pooled_rate(pooled.n_ct_5p[p], pooled.n_opp_5p[p])));
    for (int p = 0; p < 2; p++)
        f.push_back(shrunk(st.ga_3p[p], st.opp_3p[p], pooled_rate(pooled.n_ga_3p[p], pooled.n_opp_3p[p])));
    const double L = std::max(1.0f, contig_len);
    f.push_back(float(std::log1p(st.p_anc_bp / L) / 5.0));
    f.push_back(float(std::log1p(st.p_mod_bp / L) / 5.0));
    const double frag = (st.frag_sum + kSampleFragPseudoReads * pooled.frag_len_mean) /
                        (st.n_reads + kSampleFragPseudoReads);
    f.push_back(float(frag / 150.0));
    return f;
}

// Compute mean and variance from depth array for a given range [start, end)
template <typename T>
std::pair<double, double> compute_range_coverage(
    const std::vector<T>& depth, int start, int end) {

    if (start < 0 || end <= start || end > static_cast<int>(depth.size())) {
        // Invalid range, return zeros
        return {0.0, 0.0};
    }

    int n = end - start;
    if (n == 0) return {0.0, 0.0};

    // Compute mean
    double sum = 0.0;
    for (int i = start; i < end; i++) {
        sum += depth[i];
    }
    double mean = sum / n;

    // Compute population variance (N divisor, matches COMEBin/numpy)
    double var_sum = 0.0;
    for (int i = start; i < end; i++) {
        double diff = depth[i] - mean;
        var_sum += diff * diff;
    }
    double variance = var_sum / n;

    return {mean, variance};
}


// Load pre-computed embeddings from TSV (COMEBin format: contig\tdim0\tdim1\t...)
std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
load_embeddings_tsv(const std::string& path) {
    std::vector<std::string> names;
    std::vector<std::vector<float>> embeddings;

    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open embeddings file: " + path);
    }

    std::string line;
    bool first_line = true;
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        // Skip header row
        if (first_line) {
            first_line = false;
            // Check if this looks like a header (starts with tab, digit, or "contig")
            if (line[0] == '\t' || std::isdigit(line[0]) ||
                line.substr(0, 6) == "contig" || line.substr(0, 6) == "Contig") {
                continue;  // Skip header
            }
        }

        std::istringstream iss(line);
        std::string name;
        iss >> name;

        // Skip if name is empty or a number (header row)
        if (name.empty() || (name[0] >= '0' && name[0] <= '9' && name.find('_') == std::string::npos)) {
            continue;
        }

        names.push_back(name);

        std::vector<float> emb;
        float val;
        while (iss >> val) {
            emb.push_back(val);
        }
        embeddings.push_back(emb);
    }

    return {names, embeddings};
}

// Load contig lengths from FASTA file using htslib faidx
std::unordered_map<std::string, int64_t> load_contig_lengths(const std::string& fasta_path) {
    std::unordered_map<std::string, int64_t> lengths;

    faidx_t* fai = fai_load(fasta_path.c_str());
    if (!fai) {
        throw std::runtime_error("Cannot open FASTA index for: " + fasta_path);
    }

    int n_seqs = faidx_nseq(fai);
    for (int i = 0; i < n_seqs; i++) {
        const char* name = faidx_iseq(fai, i);
        int64_t len = faidx_seq_len(fai, name);
        lengths[name] = len;
    }

    fai_destroy(fai);
    return lengths;
}

int run_bin2(const Bin2Config& config, GraphArchive* archive, ShortUnitigPlacement* auxiliary) {
    std::cerr << "[DEBUG] run_bin2 started\n" << std::flush;
    Bin2Logger log(config.verbose);
    std::cerr << "[DEBUG] logger created\n" << std::flush;

    // Device selection with --cpu override
    bool use_gpu = !config.force_cpu && torch::cuda::is_available();
    auto device = use_gpu ? torch::kCUDA : torch::kCPU;

    log.info("AMBER bin2 v" + std::string(VERSION));
    if (config.force_cpu) {
        log.info("Forced CPU mode (--cpu)");
    } else if (use_gpu) {
        log.info("CUDA available, using GPU");
    } else {
        log.info("CUDA not available, using CPU");
    }

    std::filesystem::create_directories(config.output_dir);

    // Remove only bin_*.fa files from previous runs (not other user data in the directory).
    // Collect + sort first to make deletion order deterministic across filesystems.
    std::vector<std::filesystem::path> stale_bin_files;
    for (const auto& entry : std::filesystem::directory_iterator(config.output_dir)) {
        const auto& p = entry.path();
        const auto stem = p.stem().string();
        if ((p.extension() == ".fa" || p.extension() == ".fasta") &&
            stem.rfind("bin_", 0) == 0) {
            stale_bin_files.push_back(p);
        }
    }
    // A new run owns these provenance files just as it owns bin_*.fa.
    // Avoid leaving an earlier auxiliary assignment attached to a core-only run.
    for (const char* name : {"auxiliary_inputs.tsv", "auxiliary_pairs.tsv", "auxiliary_membership.tsv"}) {
        const auto path = std::filesystem::path(config.output_dir) / name;
        if (std::filesystem::is_regular_file(path)) stale_bin_files.push_back(path);
    }
    std::sort(stale_bin_files.begin(), stale_bin_files.end(),
              [](const std::filesystem::path& a, const std::filesystem::path& b) {
                  return a.filename().string() < b.filename().string();
              });
    for (const auto& p : stale_bin_files) {
        std::filesystem::remove(p);
    }

    // ========================================
    // CLUSTERING-ONLY MODE (pre-computed embeddings)
    // ========================================
    if (!config.embeddings_file.empty()) {
        log.info("Loading pre-computed embeddings from " + config.embeddings_file);
        if (config.edge_mismatch_penalty)
            log.info("--edge-mismatch-penalty is not applied with pre-computed embeddings (no damage/TNF inputs here)");
        auto [emb_names, embeddings] = load_embeddings_tsv(config.embeddings_file);
        if (embeddings.empty() || embeddings[0].empty()) {
            std::cerr << "Error: No embeddings loaded or empty dimensions\n";
            return 1;
        }
        log.info("Loaded " + std::to_string(emb_names.size()) + " embeddings with " +
                 std::to_string(embeddings[0].size()) + " dimensions");

        // Build name-to-index map
        std::unordered_map<std::string, size_t> name_to_idx;
        for (size_t i = 0; i < emb_names.size(); i++) {
            name_to_idx[emb_names[i]] = i;
        }

        // L2 normalize if requested
        if (config.l2_normalize) {
            log.info("L2 normalizing embeddings");
            for (auto& emb : embeddings) {
                float norm = 0.0f;
                for (float v : emb) norm += v * v;
                norm = std::sqrt(norm);
                if (norm > 1e-10f) {
                    for (float& v : emb) v /= norm;
                }
            }
        }

        // Load contig lengths from FASTA if provided (for COMEBin-style node weighting)
        std::vector<double> contig_lengths(emb_names.size(), 1.0);
        bool use_node_sizes = false;
        if (!config.contigs_path.empty() && std::filesystem::exists(config.contigs_path)) {
            auto lengths_map = load_contig_lengths(config.contigs_path);
            int found = 0;
            for (size_t i = 0; i < emb_names.size(); i++) {
                auto it = lengths_map.find(emb_names[i]);
                if (it != lengths_map.end()) {
                    contig_lengths[i] = static_cast<double>(it->second);
                    found++;
                }
            }
            log.info("Loaded lengths for " + std::to_string(found) + "/" + std::to_string(emb_names.size()) +
                     " contigs from " + config.contigs_path);
            use_node_sizes = (found > 0);
        }

        // Load or auto-generate seed markers
        std::unordered_set<std::string> seed_set;
        std::string seed_path = config.seed_file;
        if (seed_path.empty()) {
            // Auto-generate seeds using SCG markers
            seed_path = config.output_dir + "/auto_seeds.txt";
            std::string hmm_path = config.hmm_file.empty() ? find_amber_data("auxiliary/checkm_markers_only.hmm") : config.hmm_file;
            std::string hmmsearch = config.hmmsearch_path.empty() ? "hmmsearch" : config.hmmsearch_path;
            std::string fgs = config.fraggenescan_path.empty() ? "FragGeneScan" : config.fraggenescan_path;
            log.info("Auto-generating seeds using " + hmm_path);
            SeedGenerator gen(config.threads, hmm_path, 1001, hmmsearch, fgs);
            auto seeds = gen.generate(config.contigs_path, seed_path);
            if (seeds.empty()) {
                log.info("WARNING: Failed to auto-generate seeds, continuing without seeds");
            } else {
                seed_set.insert(seeds.begin(), seeds.end());
                log.info("Auto-generated " + std::to_string(seed_set.size()) + " seed marker contigs");
            }
        } else if (std::filesystem::exists(seed_path)) {
            auto seeds = load_seed_markers(seed_path);
            seed_set.insert(seeds.begin(), seeds.end());
            log.info("Loaded " + std::to_string(seed_set.size()) + " seed marker contigs");
        }

        // Build initial membership (COMEBin style: each node in own cluster, seeds are fixed)
        // COMEBin: initial_list = list(np.arange(len(namelist)))  # [0, 1, 2, ...]
        //          is_membership_fixed = [i in seed_idx for i in initial_list]
        std::vector<int> initial_membership(emb_names.size());
        std::vector<bool> is_membership_fixed(emb_names.size(), false);
        int n_seeds = 0;
        for (size_t i = 0; i < emb_names.size(); i++) {
            initial_membership[i] = static_cast<int>(i);  // Each node starts in own cluster
            if (seed_set.count(emb_names[i]) > 0) {
                is_membership_fixed[i] = true;
                n_seeds++;
            }
        }
        log.info("AMBER kNN init: " + std::to_string(emb_names.size()) + " nodes, " +
                 std::to_string(n_seeds) + " fixed seeds");

        // Build kNN index
        std::cerr << "[DEBUG] Building kNN index k=" << config.k << "\n" << std::flush;
        log.info("Building kNN index (k=" + std::to_string(config.k) + ")");
        bin2::KnnConfig knn_config;
        knn_config.k = std::min(config.k, static_cast<int>(embeddings.size()) - 1);  // k can't exceed n-1
        knn_config.ef_search = 1000;
        knn_config.ef_construction = 1000;
        knn_config.random_seed = config.random_seed;
        std::cerr << "[DEBUG] k adjusted to " << knn_config.k << "\n" << std::flush;

        bin2::HnswKnnIndex knn_index(knn_config);
        std::cerr << "[DEBUG] Index created, building...\n" << std::flush;
        knn_index.build(embeddings);
        std::cerr << "[DEBUG] Built, querying...\n" << std::flush;
        auto neighbors = knn_index.query_all();
        std::cerr << "[DEBUG] Queried\n" << std::flush;
        log.info("Built index, queried neighbors");

        // Debug: Print first 10 nodes' kNN neighbors and distances for validation
        std::cerr << "\n=== kNN Distance Validation (first 10 nodes) ===\n";
        for (size_t i = 0; i < std::min(size_t(10), neighbors.size()); i++) {
            std::cerr << "Node " << i << " (" << emb_names[i] << "): neighbors=[";
            for (size_t j = 0; j < std::min(size_t(5), neighbors.ids[i].size()); j++) {
                if (j > 0) std::cerr << ", ";
                std::cerr << neighbors.ids[i][j];
            }
            std::cerr << "], dists=[";
            for (size_t j = 0; j < std::min(size_t(5), neighbors.dists[i].size()); j++) {
                if (j > 0) std::cerr << ", ";
                std::cerr << std::fixed << std::setprecision(6) << neighbors.dists[i][j];
            }
            std::cerr << "]\n";
        }
        std::cerr << "=== End kNN Validation ===\n\n" << std::flush;

        // Compute edges (COMEBin method)
        bin2::GraphConfig graph_config;
        graph_config.bandwidth = config.bandwidth;
        graph_config.partgraph_ratio = config.partgraph_ratio;
        bin2::DamageAwareEdgeWeighter weighter(graph_config);
        auto edges = weighter.compute_edges(neighbors, config.partgraph_ratio);
        log.info("Computed " + std::to_string(edges.size()) + " edges (partgraph_ratio=" +
                 std::to_string(config.partgraph_ratio) + ")");

        // Run Leiden clustering
        bin2::LeidenConfig leiden_config;
        leiden_config.resolution = config.resolution;
        leiden_config.max_iterations = -1;  // COMEBin: run until convergence
        leiden_config.random_seed = config.random_seed;
        leiden_config.null_model = bin2::NullModel::ErdosRenyi;
        leiden_config.use_node_sizes = use_node_sizes;
        if (use_node_sizes) {
            leiden_config.node_sizes = contig_lengths;
            log.info("Using contig lengths as node sizes for Leiden clustering");
        }

        // Always use initial membership (COMEBin style)
        leiden_config.use_initial_membership = true;
        leiden_config.initial_membership = initial_membership;
        if (n_seeds > 0) {
            leiden_config.use_fixed_membership = true;
            leiden_config.is_membership_fixed = is_membership_fixed;
        }

        auto leiden = bin2::create_leiden_backend(true);  // Use libleidenalg if available
        bin2::ClusteringResult result = leiden->cluster(edges, static_cast<int>(embeddings.size()), leiden_config);
        log.info("Leiden found " + std::to_string(result.num_clusters) + " clusters, modularity=" +
                 std::to_string(result.modularity));

        // Write clustering result
        std::ofstream out(config.output_dir + "/clustering.tsv");
        out << "contig\tcluster\n";
        for (size_t i = 0; i < emb_names.size(); i++) {
            out << emb_names[i] << "\t" << result.labels[i] << "\n";
        }
        out.close();
        log.info("Wrote clustering to " + config.output_dir + "/clustering.tsv");

        // Group contigs by cluster and compute bin sizes
        std::map<int, std::vector<size_t>> cluster_members;
        std::map<int, int64_t> cluster_bp;
        for (size_t i = 0; i < result.labels.size(); i++) {
            int label = result.labels[i];
            if (label >= 0) {
                cluster_members[label].push_back(i);
                cluster_bp[label] += static_cast<int64_t>(contig_lengths[i]);
            }
        }

        // Load contig sequences for bin writing
        auto contigs_seqs = load_contigs_simple(config.contigs_path, 0);  // Load all
        std::unordered_map<std::string, std::string> name_to_seq;
        for (const auto& [name, seq] : contigs_seqs) {
            name_to_seq[name] = seq;
        }

        // Write bins meeting min_bin_size threshold
        int bin_idx = 0;
        size_t total_binned = 0;
        for (auto& [cid, members] : cluster_members) {
            int64_t bp = cluster_bp[cid];
            if (bp < config.min_bin_size) continue;

            std::string bin_name = "bin_" + std::to_string(bin_idx);
            std::ofstream fout(config.output_dir + "/" + bin_name + ".fa");
            for (size_t idx : members) {
                const std::string& name = emb_names[idx];
                auto it = name_to_seq.find(name);
                if (it != name_to_seq.end()) {
                    fout << ">" << name << "\n" << it->second << "\n";
                    total_binned++;
                }
            }
            fout.close();
            bin_idx++;
        }

        log.info("Wrote " + std::to_string(bin_idx) + " bins (" +
                 std::to_string(total_binned) + " contigs)");
        log.info("Unbinned: " + std::to_string(emb_names.size() - total_binned) + " contigs");

        return 0;
    }
    // ========================================
    // END CLUSTERING-ONLY MODE
    // ========================================

    // Load contigs
    auto contigs = load_contigs_simple(config.contigs_path, config.min_length);
    log.info("Loaded " + std::to_string(contigs.size()) + " contigs >= " +
             std::to_string(config.min_length) + " bp");

    if (contigs.empty()) {
        std::cerr << "Error: No contigs pass length filter\n";
        return 1;
    }

    if (archive) {
        if (archive->ordered_names.size() != contigs.size()) throw std::runtime_error("archive contig count mismatch");
        for (size_t i = 0; i < contigs.size(); ++i)
            if (archive->ordered_names[i] != contigs[i].first) throw std::runtime_error("archive contig order mismatch");
    }

    // Extract features
    log.info("Extracting features (TNF + CGR + complexity)");

    std::vector<std::array<float, 136>> tnf_features(contigs.size());
    std::vector<CGRFeatures> cgr_features(contigs.size());
    std::vector<ComplexityFeatures> complexity_features(contigs.size());
    std::vector<double> coverages(contigs.size(), 1.0);
    std::vector<double> variances(contigs.size(), 0.0);  // COMEBin: coverage variance

    omp_set_num_threads(config.threads);

    #pragma omp parallel for
    for (size_t i = 0; i < contigs.size(); i++) {
        extract_tnf_l2(contigs[i].second, tnf_features[i]);

        if (contigs[i].second.length() >= 500) {
            cgr_features[i] = FractalFeatures::extract_cgr_features(contigs[i].second);
        }

        if (contigs[i].second.length() >= 1000) {
            complexity_features[i] = FractalFeatures::extract_complexity_features(contigs[i].second);
        }
    }

    // Co-assembly mode: one BAM per sample, all mapped to the same contigs.
    const int S = std::max<int>(1, static_cast<int>(config.bam_paths.size()));
    const bool multi = S > 1;
    // --damage-curve: comma list, one curve per --bam in the same order
    std::vector<amber::bin2::DamageCurve> dcurves;
    if (!config.damage_curve.empty()) {
        const std::vector<std::string> paths = split_curve_list(config.damage_curve);
        if (static_cast<int>(paths.size()) != S || config.min_read_identity <= 0.0) {
            std::cerr << "Error: --damage-curve needs one curve per BAM (" << S << ") and --min-read-identity > 0\n";
            return 1;
        }
        for (int s = 0; s < S; s++) {
            try { dcurves.push_back(amber::bin2::load_damage_curve(paths[s])); }
            catch (const std::exception& e) { std::cerr << "Error: " << e.what() << "\n"; return 1; }
            log.info("Damage-posterior identity: curve " + paths[s] + " for BAM " + std::to_string(s) + " (" +
                     std::to_string(dcurves[s].p5.size()) + " 5' / " + std::to_string(dcurves[s].p3.size()) + " 3' positions)");
        }
    }
    const amber::bin2::DamageCurve* dcp = dcurves.empty() ? nullptr : &dcurves[0];
    if (multi) {
        log.info("Co-assembly mode: " + std::to_string(S) + " samples");
        for (int s = 0; s < S; s++) {
            std::string err = check_bam_matches_contigs(config.bam_paths[s], contigs);
            if (!err.empty()) {
                std::cerr << "Error: " << err << "\n";
                return 1;
            }
            log.info("  sample " + config.sample_labels[s] + ": " + config.bam_paths[s]);
        }
    }

    // Load coverage and variance using COMEBin-style (no identity filter, like bedtools genomecov)
    // Co-assembly mode loads per-sample coverage later, one BAM at a time (needs substring views).
    std::unordered_map<std::string, CoverageWithVariance> cov_map;
    if (!multi && !config.bam_path.empty() && std::filesystem::exists(config.bam_path)) {
        log.info(config.min_read_identity > 0.0
                     ? "Loading coverage from BAM (damage-masked read identity >= " + std::to_string(config.min_read_identity) + ")"
                     : std::string("Loading coverage from BAM (AMBER BAM loading: no identity filter, all reads)"));
        cov_map = load_coverage_comebin_style(config.bam_path, contigs, config.threads, config.min_read_identity, config.coverage_mode, dcp);
        for (size_t i = 0; i < contigs.size(); i++) {
            auto it = cov_map.find(contigs[i].first);
            if (it != cov_map.end()) {
                coverages[i] = it->second.mean;
                variances[i] = it->second.variance;
            }
        }
    }

    // Extract aDNA damage profiles (AMBER-specific features)
    // Always extract for aDNA features; use_damage_infonce controls InfoNCE weighting
    std::vector<bin2::DamageProfile> damage_profiles;
    std::vector<std::vector<SampleDamageStats>> sample_dmg_stats;  // co-assembly only: [contig][sample]
    if (!config.bam_path.empty() && std::filesystem::exists(config.bam_path)) {
        log.info("Extracting aDNA damage profiles from BAM (C→T at 5', G→A at 3', fragment length, mismatch spectrum)");
        std::unordered_map<std::string, bin2::DamageProfile> damage_map;
        if (multi) {
            auto pooled = extract_damage_profiles_multi(config.bam_paths, contigs, config.threads,
                                                        config.damage_positions, sample_dmg_stats);
            for (size_t i = 0; i < contigs.size(); i++) damage_map[contigs[i].first] = pooled[i];
            log.info("Pooled damage profiles over " + std::to_string(S) + " samples");
        } else {
            damage_map = extract_damage_profiles(config.bam_path, contigs, config.threads,
                                                 config.damage_positions);
        }
        damage_profiles.resize(contigs.size());
        float total_neff = 0.0f;
        int n_informative = 0;
        float min_panc = 1.0f, max_panc = 0.0f, sum_panc = 0.0f, sum_panc_sq = 0.0f;
        std::array<int, 10> hist_bins = {0};  // p_anc histogram [0-0.1), [0.1-0.2), ..., [0.9-1.0]

        for (size_t i = 0; i < contigs.size(); i++) {
            auto it = damage_map.find(contigs[i].first);
            if (it != damage_map.end()) {
                damage_profiles[i] = it->second;
                total_neff += it->second.n_eff;
                if (it->second.n_eff > 20.0f) n_informative++;

                float p = it->second.p_anc;
                min_panc = std::min(min_panc, p);
                max_panc = std::max(max_panc, p);
                sum_panc += p;
                sum_panc_sq += p * p;
                int bin = std::min(9, static_cast<int>(p * 10));
                hist_bins[bin]++;
            }
        }

        float mean_panc = sum_panc / contigs.size();
        float var_panc = (sum_panc_sq / contigs.size()) - (mean_panc * mean_panc);
        float std_panc = std::sqrt(var_panc);

        log.info("Extracted damage profiles: " + std::to_string(n_informative) + "/" +
                 std::to_string(contigs.size()) + " contigs with n_eff > 20, " +
                 "mean n_eff = " + std::to_string(total_neff / contigs.size()));
        log.info("Damage p_anc distribution: min=" + std::to_string(min_panc) +
                 ", max=" + std::to_string(max_panc) + ", mean=" + std::to_string(mean_panc) +
                 ", std=" + std::to_string(std_panc));

        // Log histogram
        std::string hist_str = "p_anc histogram: ";
        for (int b = 0; b < 10; b++) {
            hist_str += "[" + std::to_string(b*10) + "-" + std::to_string((b+1)*10) + "%]=" +
                       std::to_string(hist_bins[b]) + " ";
        }
        log.info(hist_str);

        // Dump damage profiles to file with per-position rates
        std::ofstream dmg_out(config.output_dir + "/damage_profiles.tsv");
        dmg_out << "contig\tp_anc\tvar_anc\tn_eff\tcov_ancient\tcov_modern\tlog_ratio\tmean_5p\tmean_3p\n";
        for (size_t i = 0; i < contigs.size(); i++) {
            const auto& d = damage_profiles[i];
            dmg_out << contigs[i].first << "\t" << d.p_anc << "\t" << d.var_anc << "\t"
                    << d.n_eff << "\t" << d.cov_ancient << "\t" << d.cov_modern << "\t"
                    << d.log_ratio << "\t" << d.mean_5p_damage() << "\t" << d.mean_3p_damage() << "\n";
        }
        dmg_out.close();

        // Dump smiley plot data (position-specific damage rates)
        std::ofstream smiley_out(config.output_dir + "/smiley_plot_rates.tsv");
        smiley_out << "contig";
        for (int p = 0; p < config.damage_positions; p++) smiley_out << "\tct_5p_" << p;
        for (int p = 0; p < config.damage_positions; p++) smiley_out << "\tga_3p_" << p;
        smiley_out << "\n";
        for (size_t i = 0; i < contigs.size(); i++) {
            const auto& d = damage_profiles[i];
            smiley_out << contigs[i].first;
            for (int p = 0; p < config.damage_positions; p++) smiley_out << "\t" << d.ct_rate_5p[p];
            for (int p = 0; p < config.damage_positions; p++) smiley_out << "\t" << d.ga_rate_3p[p];
            smiley_out << "\n";
        }
        smiley_out.close();

        // Log summary of position-specific damage rates (average across all contigs)
        std::array<double, 10> avg_ct = {0}, avg_ga = {0};
        for (const auto& d : damage_profiles) {
            for (int p = 0; p < 10; p++) {
                avg_ct[p] += d.ct_rate_5p[p];
                avg_ga[p] += d.ga_rate_3p[p];
            }
        }
        for (int p = 0; p < 10; p++) {
            avg_ct[p] /= damage_profiles.size();
            avg_ga[p] /= damage_profiles.size();
        }
        std::ostringstream ct_str, ga_str;
        ct_str << std::fixed << std::setprecision(3);
        ga_str << std::fixed << std::setprecision(3);
        for (int p = 0; p < 5; p++) ct_str << avg_ct[p] << " ";
        for (int p = 0; p < 5; p++) ga_str << avg_ga[p] << " ";
        log.info("Avg C→T at 5' (pos 1-5): " + ct_str.str());
        log.info("Avg G→A at 3' (pos 1-5): " + ga_str.str());

        log.info("Saved damage profiles to " + config.output_dir + "/damage_profiles.tsv");
        log.info("Saved smiley plot data to " + config.output_dir + "/smiley_plot_rates.tsv");
    }

    // Co-assembly: per-sample damage/length block appended after encoding (like the pooled
    // aDNA block). Scaled by 1/sqrt(S) so its share of the L2-normalised vector does not grow
    // with the number of samples.
    std::vector<std::vector<float>> sample_feats;  // [contig][S * kSampleFeatDim]
    if (multi && !sample_dmg_stats.empty()) {
        const float w = 1.0f / std::sqrt(static_cast<float>(S));
        sample_feats.resize(contigs.size());
        std::ofstream out(config.output_dir + "/damage_per_sample.tsv");
        out << "contig\tsample\tn_reads\topp_5p_1\tct_5p_1\topp_5p_2\tct_5p_2\topp_3p_1\tga_3p_1"
               "\topp_3p_2\tga_3p_2\tp_anc_depth\tp_mod_depth\tf_ct1\tf_ct2\tf_ga1\tf_ga2"
               "\tf_log_anc_depth\tf_log_mod_depth\tf_frag_mean\n";
        for (size_t i = 0; i < contigs.size(); i++) {
            const float len = static_cast<float>(contigs[i].second.length());
            for (int s = 0; s < S; s++) {
                const auto& st = sample_dmg_stats[i][s];
                auto f = sample_damage_features(st, damage_profiles[i], len);
                out << contigs[i].first << "\t" << config.sample_labels[s] << "\t" << st.n_reads;
                for (int p = 0; p < 2; p++) out << "\t" << st.opp_5p[p] << "\t" << st.ct_5p[p];
                for (int p = 0; p < 2; p++) out << "\t" << st.opp_3p[p] << "\t" << st.ga_3p[p];
                out << "\t" << st.p_anc_bp / len << "\t" << st.p_mod_bp / len;
                for (float v : f) out << "\t" << v;
                out << "\n";
                for (float v : f) sample_feats[i].push_back(v * w);
            }
        }
        log.info("Per-sample damage features: " + std::to_string(S) + " x " +
                 std::to_string(kSampleFeatDim) + " dims (weight 1/sqrt(S)); wrote damage_per_sample.tsv");
    }

    // --logcov-weight: per sample, x = ln((n + 0.5) / L) from the damage-pass read count n, robust z over all contigs
    // ((x - median) / (1.4826 MAD)), damped by n / (n + 10), scaled by W / sqrt(S). Appended after the L2-normalised
    // clustering embedding, which is then renormalised. Off by default; needs per-sample counts (co-assembly).
    std::vector<std::vector<float>> logcov_feats;  // [contig][S]
    if (config.logcov_weight > 0.0f) {
        if (multi && !sample_dmg_stats.empty()) {
            const size_t n = contigs.size();
            const double w = config.logcov_weight / std::sqrt(static_cast<double>(S));
            auto median = [](std::vector<double> v) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                return v[v.size() / 2];
            };
            logcov_feats.assign(n, std::vector<float>(S));
            for (int s = 0; s < S; s++) {
                std::vector<double> x(n), dev(n);
                for (size_t i = 0; i < n; i++)
                    x[i] = std::log((sample_dmg_stats[i][s].n_reads + 0.5) /
                                    std::max<double>(1.0, contigs[i].second.length()));
                const double m = median(x);
                for (size_t i = 0; i < n; i++) dev[i] = std::abs(x[i] - m);
                const double sd = std::max(1.4826 * median(dev), 1e-9);
                for (size_t i = 0; i < n; i++) {
                    const double c = sample_dmg_stats[i][s].n_reads;
                    logcov_feats[i][s] = static_cast<float>(w * (x[i] - m) / sd * c / (c + 10.0));
                }
            }
            log.info("Log-coverage block: " + std::to_string(S) + " dims, weight " +
                     std::to_string(config.logcov_weight) + " / sqrt(S)");
        } else {
            log.info("--logcov-weight ignored: needs >= 2 BAMs (per-sample counts)");
        }
    }
    auto append_logcov = [&](std::vector<std::vector<float>>& embs) {
        if (logcov_feats.empty()) return;
        for (size_t i = 0; i < embs.size(); i++) {
            embs[i].insert(embs[i].end(), logcov_feats[i].begin(), logcov_feats[i].end());
            if (!config.l2_normalize) continue;
            float norm = 0.0f;
            for (float v : embs[i]) norm += v * v;
            norm = std::sqrt(norm);
            if (norm > 1e-10f)
                for (float& v : embs[i]) v /= norm;
        }
    };

    // Early SCG marker scan — provides marker_hits_by_contig for InfoNCE training.
    // Moved before the training block so contig-marker pairs are available for
    // SCG hard negative mining. Runs once; original post-training location is guarded.
    std::unordered_map<std::string, std::vector<std::string>> marker_hits_by_contig;
    std::vector<std::string> early_seeds;
    if (archive) {
        SeedGenerator reader(config.threads, config.hmm_file);
        reader.load_marker_hits(archive->paths.at("hits"));
        marker_hits_by_contig = reader.get_hits_by_contig();
        if (marker_hits_by_contig.empty()) throw std::runtime_error("archive has no marker calls");
    } else if (config.seed_file.empty()) {
        std::string hmm_path = config.hmm_file.empty() ? find_amber_data("auxiliary/checkm_markers_only.hmm") : config.hmm_file;
        std::string hmmsearch = config.hmmsearch_path.empty() ? "hmmsearch" : config.hmmsearch_path;
        std::string fgs = config.fraggenescan_path.empty() ? "FragGeneScan" : config.fraggenescan_path;
        log.info("Pre-scan: Auto-generating seeds using " + hmm_path);
        SeedGenerator early_gen(config.threads, hmm_path, 1001, hmmsearch, fgs);
        early_seeds = early_gen.generate(config.contigs_path, config.output_dir + "/auto_seeds.txt");
        if (!early_seeds.empty())
            marker_hits_by_contig = early_gen.get_hits_by_contig();
    }

    // Build SCG marker lookup for hard negative mining, quality-weighted consensus,
    // and post-processing confidence scoring.
    bin2::ContigMarkerLookup scg_lookup;
    if (!marker_hits_by_contig.empty())
        scg_lookup = bin2::build_contig_marker_lookup(marker_hits_by_contig, contigs);

    // COMEBin-style encoding
    std::vector<std::vector<float>> embeddings;
    std::vector<std::vector<float>> raw_features;  // n_contigs × (2S + 136), saved to .abin
    auto train_start = std::chrono::steady_clock::now();

    // Compute N50 for temperature selection (COMEBin: 0.07 if N50>10kb, else 0.15)
    std::vector<int64_t> contig_lengths(contigs.size());
    for (size_t i = 0; i < contigs.size(); i++) {
        contig_lengths[i] = static_cast<int64_t>(contigs[i].second.length());
    }
    std::sort(contig_lengths.begin(), contig_lengths.end(), std::greater<int64_t>());
    int64_t total_len = std::accumulate(contig_lengths.begin(), contig_lengths.end(), 0LL);
    int64_t cumsum = 0;
    int64_t n50 = contig_lengths.back();
    for (int64_t len : contig_lengths) {
        cumsum += len;
        if (cumsum >= total_len / 2) {
            n50 = len;
            break;
        }
    }
    log.info("Assembly N50: " + std::to_string(n50) + " bp");

    // COMEBin-compatible encoder with substring augmentation
    log.info("Training AMBER contrastive encoder with substring augmentation");

        float encoder_temperature = config.temperature;
        log.info("  temperature=" + std::to_string(encoder_temperature));
        log.info("  epochs=" + std::to_string(config.epochs) +
                 ", hidden=" + std::to_string(config.hidden_dim) +
                 ", layers=" + std::to_string(config.n_layer));

        // Number of augmented views (COMEBin default: 6; 2 is better for SupCon)
        const int n_views = config.n_views;
        log.info("Generating " + std::to_string(n_views) + " views with substring augmentation...");

        // Extract sequences for augmentation
        std::vector<std::string> sequences(contigs.size());
        for (size_t i = 0; i < contigs.size(); i++) {
            sequences[i] = contigs[i].second;
        }

        // Generate multi-view TNF features using substring augmentation
        // This uses COMEBin normalization: (raw + 1) / sum
        bin2::SubstringAugmenter::Config aug_config;
        aug_config.n_views = n_views;
        aug_config.min_length = 1000;  // COMEBin default
        aug_config.seed = config.random_seed;
        bin2::SubstringAugmenter augmenter(aug_config);

        auto tnf_views = augmenter.generate_all_views(sequences);
        log.info("Generated " + std::to_string(tnf_views.size()) + " TNF views");

        // Get substring boundaries for each view (same RNG as TNF generation)
        auto substring_info = augmenter.generate_substring_info(sequences);

        int N = contigs.size();

        // Compute per-view coverage/variance for all contigs, per sample
        // view_coverages[s][v][i] = coverage of contig i in view v from sample s
        std::vector<std::vector<std::vector<double>>> view_coverages(
            S, std::vector<std::vector<double>>(n_views, std::vector<double>(N)));
        std::vector<std::vector<std::vector<double>>> view_variances = view_coverages;

        auto fill_views = [&](int s, const std::unordered_map<std::string, CoverageWithVariance>& cm,
                              const std::vector<double>& full_cov, const std::vector<double>& full_var) {
            auto& vc = view_coverages[s];
            auto& vv = view_variances[s];
            // View 0: Use full-contig coverage (same as original)
            for (int i = 0; i < N; i++) {
                vc[0][i] = full_cov[i];
                vv[0][i] = full_var[i];
            }
            // Views 1+: Compute from substring region using pre-loaded per-position depth
            for (int v = 1; v < n_views; v++) {
                for (int i = 0; i < N; i++) {
                    const auto& info = substring_info[v][i];
                    if (info.start < 0) {
                        // Full contig (sequence too short for substring)
                        vc[v][i] = full_cov[i];
                        vv[v][i] = full_var[i];
                    } else {
                        auto it = cm.find(contigs[i].first);
                        if (it != cm.end() && !it->second.per_position_depth.empty()) {
                            const auto& c = it->second;
                            auto [mean, var] = c.per_position_wdepth.empty()
                                ? compute_range_coverage(c.per_position_depth, info.start, info.end)
                                : compute_range_coverage(c.per_position_wdepth, info.start, info.end);
                            vc[v][i] = mean;
                            vv[v][i] = var;
                        } else {
                            // Fallback if no depth data
                            vc[v][i] = full_cov[i];
                            vv[v][i] = full_var[i];
                        }
                    }
                }
            }
        };

        if (!multi) {
            // Per-position depth already loaded during coverage extraction (single BAM pass)
            log.info("Computing per-view coverage from pre-loaded depth arrays...");
            fill_views(0, cov_map, coverages, variances);
        } else {
            // One BAM at a time: depth arrays of a single sample in memory, reduced to views, freed.
            std::vector<std::vector<double>> mean_s(S), var_s(S);
            for (int s = 0; s < S; s++) {
                log.info("Coverage for sample " + config.sample_labels[s]);
                auto cm = load_sample_coverage(config.bam_paths, dcurves, s, contigs, config.threads, config.min_read_identity,
                                               config.coverage_mode);
                if (cm.size() != contigs.size()) {
                    std::cerr << "Error: coverage missing for " << (contigs.size() - cm.size())
                              << " contigs in " << config.bam_paths[s] << "\n";
                    return 1;
                }
                mean_s[s].resize(N);
                var_s[s].resize(N);
                for (int i = 0; i < N; i++) {
                    const auto& c = cm.at(contigs[i].first);
                    mean_s[s][i] = c.mean;
                    var_s[s][i] = c.variance;
                }
                fill_views(s, cm, mean_s[s], var_s[s]);
            }
            // Summed depth over samples: used for bin_stats mean_coverage
            for (int i = 0; i < N; i++) {
                coverages[i] = 0.0;
                for (int s = 0; s < S; s++) coverages[i] += mean_s[s][i];
            }
            std::ofstream cov_out(config.output_dir + "/coverage_per_sample.tsv");
            cov_out << "contig";
            for (int s = 0; s < S; s++)
                cov_out << "\t" << config.sample_labels[s] << "_mean\t" << config.sample_labels[s] << "_var";
            cov_out << "\n";
            for (int i = 0; i < N; i++) {
                cov_out << contigs[i].first;
                for (int s = 0; s < S; s++) cov_out << "\t" << mean_s[s][i] << "\t" << var_s[s][i];
                cov_out << "\n";
            }
            log.info("Wrote coverage_per_sample.tsv");
        }

        // Compute GLOBAL normalization across ALL views (COMEBin stacks all views first)
        // CRITICAL FIX: COMEBin stacks all n_views*N samples, then normalizes by SINGLE global max
        // Previous code was wrong - used per-view max which breaks contrastive learning signal
        // Multi-sample: one max per sample column (COMEBin get_augfeature.py: covMats.max(axis=0))
        std::vector<double> global_cov_max(S, 1e-10);
        std::vector<double> global_var_max(S, 1e-10);
        for (int s = 0; s < S; s++) {
            for (int v = 0; v < n_views; v++) {
                for (int i = 0; i < N; i++) {
                    global_cov_max[s] = std::max(global_cov_max[s], view_coverages[s][v][i] + 1e-5);
                    global_var_max[s] = std::max(global_var_max[s], std::sqrt(view_variances[s][v][i]) + 1e-5);
                }
            }
            log.info("Global coverage normalization (all views) - cov_max=" + std::to_string(global_cov_max[s]) +
                     ", var_max=" + std::to_string(global_var_max[s]));
        }

        // Convert to tensors - ONLY view-specific features for contrastive learning
        // COMEBin feature order: [sqrt(var) x S, cov x S, TNF] = 2S + 136 dims (138 for one BAM)
        // NOTE: aDNA features are contig-level (same across views) so they break contrastive learning
        // They will be added to embeddings AFTER encoding, before clustering
        std::vector<torch::Tensor> view_tensors;
        bool has_adna = !damage_profiles.empty() && damage_profiles.size() == static_cast<size_t>(N);
        const int D = 2 * S + 136;  // View-specific features only

        if (has_adna) {
            log.info("aDNA features will be concatenated to embeddings after encoding (not used in contrastive training)");
        }

        const auto t_views = std::chrono::steady_clock::now();
        for (int v = 0; v < n_views; v++) {
            torch::Tensor view_data = torch::zeros({N, D});
            auto acc = view_data.accessor<float, 2>();
            for (int i = 0; i < N; i++) {
                for (int s = 0; s < S; s++) {
                    // sqrt(variance) FIRST (indices 0..S-1) - GLOBAL normalization
                    acc[i][s] = static_cast<float>((std::sqrt(view_variances[s][v][i]) + 1e-5) / global_var_max[s]);
                    // Coverage (indices S..2S-1) - GLOBAL normalization
                    acc[i][S + s] = static_cast<float>((view_coverages[s][v][i] + 1e-5) / global_cov_max[s]);
                }
                // TNF features (indices 2S..2S+135) - varies per view (substring augmentation)
                for (int j = 0; j < 136; j++) acc[i][j + 2 * S] = tnf_views[v][i][j];
            }
            view_tensors.push_back(view_data);
        }
        log.info("Timer: view tensors " + std::to_string(secs_since(t_views)) + " s");
        const auto t_dump = std::chrono::steady_clock::now();

        // Dump view 0 features for comparison with COMEBin
        {
            std::string feature_file = config.output_dir + "/amber_features_view0.tsv";
            std::ofstream fout(feature_file);
            fout << "contig";
            for (int d = 0; d < D; d++) {
                fout << "\tf" << d;
            }
            fout << "\n";
            auto view0_acc = view_tensors[0].accessor<float, 2>();
            for (int i = 0; i < N; i++) {
                fout << contigs[i].first;
                for (int d = 0; d < D; d++) {
                    fout << "\t" << view0_acc[i][d];
                }
                fout << "\n";
            }
            fout.close();
            log.info("Dumped view 0 features to " + feature_file);
        }
        log.info("Timer: view 0 TSV dump " + std::to_string(secs_since(t_dump)) + " s");

        bin2::AmberEncoder amber_encoder{nullptr};
        if (!archive) {
            // P0a: seed Torch before the encoder is constructed (Linear layers draw their initial weights here);
            // --legacy-encoder-init restores the old order (seed set later in the AmberTrainer constructor only)
            if (!config.legacy_encoder_init) torch::manual_seed(config.encoder_seed);
            amber_encoder = bin2::AmberEncoder(
                D,                        // input: var(1) + cov(1) + TNF(136) = 138 (COMEBin order)
                config.embedding_dim,     // output: 128
                config.hidden_dim,        // hidden: 2048
                config.n_layer,           // layers: 3
                config.dropout,           // dropout: 0.2
                true                      // use BatchNorm
            );

            // Train with multi-view COMEBin trainer
            bin2::AmberTrainer::Config trainer_config;
            trainer_config.epochs = config.epochs;
            trainer_config.batch_size = config.batch_size;
            trainer_config.lr = config.learning_rate;
            trainer_config.temperature = encoder_temperature;  // N50-dependent
            trainer_config.hidden_sz = config.hidden_dim;
            trainer_config.n_layer = config.n_layer;
            trainer_config.out_dim = config.embedding_dim;
            trainer_config.dropout = config.dropout;
            trainer_config.n_views = n_views;
            trainer_config.use_substring_aug = true;
            trainer_config.earlystop = false;      // Disabled - early stopping at epoch 57 caused regression
            trainer_config.use_scheduler = true;   // COMEBin default (cosine annealing)
            trainer_config.warmup_epochs = 10;     // COMEBin default
            // Damage-aware InfoNCE settings
            trainer_config.use_damage_infonce = config.use_damage_infonce;
            trainer_config.damage_lambda = config.damage_lambda;
            trainer_config.damage_wmin = config.damage_wmin;
            trainer_config.damage_push = config.damage_push;
            // SCG hard negative mining settings
            trainer_config.use_scg_infonce = config.use_scg_infonce;
            trainer_config.scg_boost       = config.scg_boost;
            trainer_config.use_scg_supcon  = config.use_scg_supcon;
            // Encoder seed for reproducibility
            trainer_config.seed = config.encoder_seed;
            // Gradient clipping and EMA
            trainer_config.grad_clip = config.grad_clip;
            trainer_config.use_ema   = config.use_ema;
            trainer_config.ema_decay = config.ema_decay;

            bin2::AmberTrainer trainer(trainer_config);
            if (config.use_scg_supcon && !scg_lookup.empty()) {
                log.info("Using SCG-SupCon training (co-genomic pairs as positives)" +
                         std::string(config.use_damage_infonce && !damage_profiles.empty() ? " + damage weights" : ""));
                trainer.train_multiview(amber_encoder, view_tensors, damage_profiles, scg_lookup);
            } else if (config.use_damage_infonce && !damage_profiles.empty()) {
                log.info("Using damage-aware InfoNCE training" +
                         std::string(config.use_scg_infonce && !scg_lookup.empty() ? " + SCG hard negatives" : ""));
                trainer.train_multiview(amber_encoder, view_tensors, damage_profiles, scg_lookup);
            } else if (config.use_scg_infonce && !scg_lookup.empty()) {
                log.info("Using SCG hard negative InfoNCE training");
                trainer.train_multiview(amber_encoder, view_tensors, scg_lookup);
            } else {
                trainer.train_multiview(amber_encoder, view_tensors);
            }

        }

        // COMEBin-style coverage normalization of full-contig values: (cov + 1e-5) / max(cov + 1e-5)
        // Also compute variance max for sqrt(var) normalization (one max per sample)
        std::vector<double> cov_max(S, 1e-5);
        std::vector<double> var_max(S, 1e-5);
        for (int s = 0; s < S; s++) {
            for (int i = 0; i < N; i++) {
                cov_max[s] = std::max(cov_max[s], view_coverages[s][0][i] + 1e-5);
                var_max[s] = std::max(var_max[s], std::sqrt(view_variances[s][0][i] + 1e-5));
            }
            log.info("Coverage normalization: cov_max=" + std::to_string(cov_max[s]) +
                     ", var_max=" + std::to_string(var_max[s]));
        }

        // Encode using original features (view 0) - D = 2S + 136 dims
        // P0b: by default the encoder sees exactly the training-normalised view-0 tensor (global all-view maxima, epsilon
        // outside sqrt); --legacy-encode-scaler restores the old view-0-only maxima with epsilon inside sqrt.
        std::vector<std::vector<float>> encode_features(N);
        if (!config.legacy_encode_scaler) {
            auto v0 = view_tensors[0].accessor<float, 2>();
            for (int i = 0; i < N; i++) {
                encode_features[i].resize(D);
                for (int d = 0; d < D; d++) encode_features[i][d] = v0[i][d];
            }
        }
        for (int i = 0; config.legacy_encode_scaler && i < N; i++) {
            encode_features[i].resize(D);
            for (int s = 0; s < S; s++) {
                // sqrt(variance) FIRST (indices 0..S-1) - MetaBAT2-style
                encode_features[i][s] = static_cast<float>((std::sqrt(view_variances[s][0][i]) + 1e-5) / var_max[s]);
                // Coverage (indices S..2S-1) - MetaBAT2-style
                encode_features[i][S + s] = static_cast<float>((view_coverages[s][0][i] + 1e-5) / cov_max[s]);
            }
            // TNF features (indices 2S..2S+135)
            for (int j = 0; j < 136; j++) {
                encode_features[i][j + 2 * S] = tnf_views[0][i][j];
            }
        }
        if (std::getenv("AMBER_DUMP_ENCODE_INPUT")) {  // P0b check: same format as amber_features_view0.tsv
            std::ofstream fout(config.output_dir + "/amber_encode_input.tsv");
            fout << "contig";
            for (int d = 0; d < D; d++) fout << "\tf" << d;
            fout << "\n";
            for (int i = 0; i < N; i++) {
                fout << contigs[i].first;
                for (int d = 0; d < D; d++) fout << "\t" << encode_features[i][d];
                fout << "\n";
            }
        }
        raw_features = encode_features;
    if (archive) {
        embeddings = std::move(archive->embeddings[0]);
        log.info("Graph archive: loaded final embeddings; encoder training skipped");
    } else {
            embeddings = amber_encoder->encode(encode_features);

            // AMBER-specific: Concatenate aDNA features to embeddings AFTER encoding
            // This preserves contrastive learning while adding aDNA signal for clustering
            if (has_adna) {
                log.info("Concatenating 20 aDNA features to 128-dim embeddings (total 148 dims for clustering)");
                for (int i = 0; i < N; i++) {
                    const auto& dmg = damage_profiles[i];
                    // Append 20 aDNA features to embedding
                    // Damage profile (10 dims)
                    for (int j = 0; j < 5; j++) embeddings[i].push_back(dmg.ct_rate_5p[j]);
                    for (int j = 0; j < 5; j++) embeddings[i].push_back(dmg.ga_rate_3p[j]);
                    // Damage decay (2 dims)
                    embeddings[i].push_back(dmg.lambda_5p / 2.0f);
                    embeddings[i].push_back(dmg.lambda_3p / 2.0f);
                    // Fragment length (2 dims)
                    embeddings[i].push_back(dmg.frag_len_mean / 150.0f);
                    embeddings[i].push_back(dmg.frag_len_std / 50.0f);
                    // Damage-stratified coverage (2 dims)
                    embeddings[i].push_back(std::log1p(dmg.cov_damaged_reads) / 5.0f);
                    embeddings[i].push_back(std::log1p(dmg.cov_undamaged_reads) / 5.0f);
                    // Mismatch spectrum (4 dims)
                    embeddings[i].push_back(dmg.mm_5p_tc);
                    embeddings[i].push_back(dmg.mm_3p_ct);
                    embeddings[i].push_back(dmg.mm_5p_other);
                    embeddings[i].push_back(dmg.mm_3p_other);
                }
            }
            if (!sample_feats.empty()) {
                log.info("Concatenating " + std::to_string(sample_feats[0].size()) + " per-sample damage features");
                for (int i = 0; i < N; i++)
                    embeddings[i].insert(embeddings[i].end(), sample_feats[i].begin(), sample_feats[i].end());
            }

            // Append 9 multi-scale CGR features (scale-transition entropy/occupancy/lacunarity)
            // Captures sequence complexity at multiple scales, orthogonal to damage features
            {
                int total_dims = (int)embeddings[0].size() + bin2::MultiScaleCGRFeatures::num_features();
                log.info("Concatenating 9 CGR features to embeddings (total " +
                         std::to_string(total_dims) + " dims for clustering)");
                std::vector<bin2::MultiScaleCGRFeatures> cgr_features(N);
                #pragma omp parallel for num_threads(config.threads) schedule(dynamic)
                for (int i = 0; i < N; i++) {
                    cgr_features[i] = bin2::MultiScaleCGRExtractor::extract(sequences[i], 500);
                }
                for (int i = 0; i < N; i++) {
                    float w = bin2::MultiScaleCGRExtractor::length_weight(sequences[i].size());
                    for (float f : cgr_features[i].to_vector())
                        embeddings[i].push_back(f * w);
                }
            }

        auto train_end = std::chrono::steady_clock::now();
        auto train_s = std::chrono::duration_cast<std::chrono::seconds>(train_end - train_start).count();
        log.info("Training completed in " + std::to_string(train_s) + " s");
        log.info("Encoded " + std::to_string(embeddings.size()) + " contigs to " +
                 std::to_string(config.embedding_dim) + " dimensions");

        // L2 normalize embeddings (AMBER default)
        if (config.l2_normalize) {
            log.info("L2 normalizing embeddings");
            for (auto& emb : embeddings) {
                float norm = 0.0f;
                for (float v : emb) norm += v * v;
                norm = std::sqrt(norm);
                if (norm > 1e-10f) {
                    for (float& v : emb) v /= norm;
                }
            }
        }
        append_logcov(embeddings);
    }

    // Load or auto-generate seed markers (marker_hits_by_contig pre-populated by early scan above)
    std::unordered_set<std::string> seed_set;
    std::string seed_path = config.seed_file;
    if (seed_path.empty()) {
        seed_path = config.output_dir + "/auto_seeds.txt";
        if (marker_hits_by_contig.empty()) {
            std::string hmm_path = config.hmm_file.empty() ? find_amber_data("auxiliary/checkm_markers_only.hmm") : config.hmm_file;
            std::string hmmsearch = config.hmmsearch_path.empty() ? "hmmsearch" : config.hmmsearch_path;
            std::string fgs = config.fraggenescan_path.empty() ? "FragGeneScan" : config.fraggenescan_path;
            log.info("Auto-generating seeds using " + hmm_path);
            SeedGenerator gen(config.threads, hmm_path, 1001, hmmsearch, fgs);
            auto seeds = gen.generate(config.contigs_path, seed_path);
            if (seeds.empty()) {
                log.info("WARNING: Failed to auto-generate seeds, continuing without seeds");
            } else {
                seed_set.insert(seeds.begin(), seeds.end());
                log.info("Auto-generated " + std::to_string(seed_set.size()) + " seed marker contigs");
                marker_hits_by_contig = gen.get_hits_by_contig();
            }
        } else {
            seed_set.insert(early_seeds.begin(), early_seeds.end());
            log.info("Using pre-scanned " + std::to_string(seed_set.size()) + " seed marker contigs");
        }
    } else if (std::filesystem::exists(seed_path)) {
        auto seeds = load_seed_markers(seed_path);
        seed_set.insert(seeds.begin(), seeds.end());
        log.info("Loaded " + std::to_string(seed_set.size()) + " seed marker contigs");
    }

    // Build initial membership from seeds (contigs containing marker genes get their own cluster)
    std::vector<int> initial_membership(contigs.size(), -1);
    std::vector<bool> is_membership_fixed(contigs.size(), false);
    int seed_cluster_id = 0;
    for (size_t i = 0; i < contigs.size(); i++) {
        if (seed_set.count(contigs[i].first) > 0) {
            initial_membership[i] = seed_cluster_id++;
            is_membership_fixed[i] = true;
        }
    }
    if (seed_cluster_id > 0) {
        log.info("Assigned " + std::to_string(seed_cluster_id) + " seed contigs to fixed clusters");
    }

    // Colocation-guided marker contig pre-assignment (uses run-0 embeddings).
    if (seed_cluster_id > 0 && !marker_hits_by_contig.empty() && !embeddings.empty()) {
        std::string bacteria_ms = config.bacteria_ms_file.empty()
                                ? find_amber_data("scripts/checkm_ms/bacteria.ms")
                                : config.bacteria_ms_file;
        if (std::filesystem::exists(bacteria_ms)) {
            const auto& contig_to_markers = marker_hits_by_contig;

            std::unordered_set<std::string> valid_markers;
            {
                bin2::CheckMMarkerParser ms_parser;
                ms_parser.load(bacteria_ms, "");
                for (const auto& ms : ms_parser.bacteria().sets)
                    for (const auto& m : ms)
                        valid_markers.insert(m);
            }

            std::vector<std::unordered_map<std::string, int>> seed_marker_counts(seed_cluster_id);
            std::vector<int> seed_emb_idx(seed_cluster_id, -1);
            for (size_t i = 0; i < contigs.size(); i++) {
                if (!is_membership_fixed[i]) continue;
                int sc = initial_membership[i];
                seed_emb_idx[sc] = static_cast<int>(i);
                auto sit = contig_to_markers.find(contigs[i].first);
                if (sit != contig_to_markers.end())
                    for (const auto& m : sit->second)
                        if (valid_markers.count(m))
                            seed_marker_counts[sc][m]++;
            }

            auto get_valid_markers = [&](const std::vector<std::string>& all_markers) {
                std::vector<std::string> result;
                for (const auto& m : all_markers)
                    if (valid_markers.count(m))
                        result.push_back(m);
                return result;
            };

            struct Candidate { int idx; int n_compatible; std::vector<std::string> vmarkers; };
            std::vector<Candidate> candidates;
            for (size_t i = 0; i < contigs.size(); i++) {
                if (is_membership_fixed[i]) continue;
                const auto it = contig_to_markers.find(contigs[i].first);
                if (it == contig_to_markers.end()) continue;
                auto vmarkers = get_valid_markers(it->second);
                if (vmarkers.empty()) continue;
                int n_compat = 0;
                for (int sc = 0; sc < seed_cluster_id; sc++) {
                    bool ok = true;
                    for (const auto& m : vmarkers) {
                        auto jt = seed_marker_counts[sc].find(m);
                        if (jt != seed_marker_counts[sc].end() && jt->second > 0) { ok = false; break; }
                    }
                    if (ok) n_compat++;
                }
                if (n_compat > 0)
                    candidates.push_back({static_cast<int>(i), n_compat, std::move(vmarkers)});
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const Candidate& a, const Candidate& b) {
                          return a.n_compatible < b.n_compatible; });

            int n_preassigned = 0;
            const int emb_D = static_cast<int>(embeddings[0].size());
            for (const auto& cand : candidates) {
                int ci = cand.idx;
                const auto& vmarkers = cand.vmarkers;

                int best_sc = -1;
                float best_dist = std::numeric_limits<float>::max();
                for (int sc = 0; sc < seed_cluster_id; sc++) {
                    bool ok = true;
                    for (const auto& m : vmarkers) {
                        auto jt = seed_marker_counts[sc].find(m);
                        if (jt != seed_marker_counts[sc].end() && jt->second > 0) { ok = false; break; }
                    }
                    if (!ok) continue;
                    int si = seed_emb_idx[sc];
                    if (si < 0) continue;
                    float dist = 0.0f;
                    for (int d = 0; d < emb_D; d++) {
                        float diff = embeddings[ci][d] - embeddings[si][d];
                        dist += diff * diff;
                    }
                    if (dist < best_dist) { best_dist = dist; best_sc = sc; }
                }
                if (best_sc < 0) continue;

                initial_membership[ci] = best_sc;
                for (const auto& m : vmarkers)
                    seed_marker_counts[best_sc][m]++;
                n_preassigned++;
            }
            log.info("Colocation pre-assignment: fixed " + std::to_string(n_preassigned) +
                     " non-seed marker contigs (" +
                     std::to_string(seed_cluster_id + n_preassigned) +
                     " total fixed, theoretical max HQ=" + std::to_string(seed_cluster_id) + ")");
        }
    }

    // Leiden config: constructed once, shared across all encoder runs.
    bin2::LeidenConfig leiden_config;
    leiden_config.resolution = config.resolution;
    leiden_config.max_iterations = -1;
    leiden_config.random_seed = config.random_seed;
    leiden_config.null_model = bin2::NullModel::ErdosRenyi;
    leiden_config.use_node_sizes = true;
    leiden_config.node_sizes.resize(contigs.size());
    for (size_t i = 0; i < contigs.size(); i++) {
        leiden_config.node_sizes[i] = static_cast<double>(contigs[i].second.length());
    }

    if (seed_cluster_id > 0) {
        int next_singleton = seed_cluster_id;
        for (size_t i = 0; i < contigs.size(); i++)
            if (initial_membership[i] < 0)
                initial_membership[i] = next_singleton++;

        leiden_config.use_initial_membership = true;
        leiden_config.initial_membership = initial_membership;
        leiden_config.use_fixed_membership = true;
        leiden_config.is_membership_fixed = is_membership_fixed;
        if (archive && archive->initial != initial_membership)
            throw std::runtime_error("archive initialization differs from recomputed marker-based membership");
        dump_labels("s0_init", contigs, initial_membership);
    }

    // MarkerIndex and CheckM estimator: built once, shared across all runs.
    bin2::MarkerIndex marker_index;
    std::vector<std::string> bin2_contig_names;
    bin2::CheckMQualityEstimator bin2_checkm_est;

    const bool need_marker_index = (config.n_leiden_restarts > 1);
    if (need_marker_index && !marker_hits_by_contig.empty()) {
        bin2_contig_names.reserve(contigs.size());
        for (const auto& [name, seq] : contigs)
            bin2_contig_names.push_back(name);

        std::string bacteria_ms = config.bacteria_ms_file.empty() ? find_amber_data("scripts/checkm_ms/bacteria.ms") : config.bacteria_ms_file;
        std::string archaea_ms  = config.archaea_ms_file.empty()  ? find_amber_data("scripts/checkm_ms/archaea.ms")  : config.archaea_ms_file;

        if (std::filesystem::exists(bacteria_ms)) {
            bin2::CheckMMarkerParser ms_parser;
            ms_parser.load(bacteria_ms, archaea_ms);
            marker_index.build(ms_parser.bacteria(), marker_hits_by_contig, bin2_contig_names);
            log.info("MarkerIndex (CheckM colocation weights): " +
                     std::to_string(marker_index.num_marker_contigs()) +
                     " contigs, " + std::to_string(marker_index.num_markers()) +
                     " markers, " + std::to_string(marker_index.num_sets()) + " sets");

            bin2_checkm_est.load_marker_sets(bacteria_ms, archaea_ms);
            bin2_checkm_est.set_hits(marker_hits_by_contig);
            log.info("CheckMQualityEstimator ready for colocation-based scoring");
        } else {
            log.info("CheckM marker sets not found at " + bacteria_ms + ", using uniform weights");
            marker_index.build_from_hits(marker_hits_by_contig, bin2_contig_names);
            log.info("MarkerIndex (uniform weights): " +
                     std::to_string(marker_index.num_marker_contigs()) +
                     " contigs, " + std::to_string(marker_index.num_markers()) + " markers");
        }
    }

    // Helper 1: Build kNN graph and compute edges (THREAD-SAFE, expensive O(N log N))
    // Can be called in parallel for different embedding sets.
    std::vector<bin2::edge_mismatch::Terminal> mm_term;
    if (config.edge_mismatch_penalty) {
        if (damage_profiles.size() == contigs.size())
            for (const auto& d : damage_profiles)
                mm_term.push_back({d.n_ct_5p[0] + d.n_ga_3p[0], d.n_opp_5p[0] + d.n_opp_3p[0]});
        log.info(std::string("Edge mismatch penalty on: damage term ") + (mm_term.empty() ? "off (no damage profiles)" : "on") +
                 ", TNF term on; z > 3 per term multiplies the edge weight by exp(-3)");
        dump_mismatch_inputs(contigs.size(), mm_term, tnf_features);
    }

    // raw_edges, when given, receives the edges before the SCG and mismatch reweighting: the same graph the
    // post-clustering confidence scorer builds from the same embeddings, so it can be reused there.
    auto build_knn_and_edges = [&](const std::vector<std::vector<float>>& run_emb,
                                   std::vector<uint8_t>* mm_flags = nullptr,
                                   std::vector<bin2::WeightedEdge>* raw_edges = nullptr,
                                   const std::string& tag = "")
        -> std::vector<bin2::WeightedEdge> {
        // Build kNN
        bin2::KnnConfig knn_config;
        knn_config.k = config.k;
        knn_config.ef_search = 1000;
        knn_config.M = 16;
        knn_config.random_seed = config.random_seed;
        auto t0 = std::chrono::steady_clock::now();
        bin2::HnswKnnIndex knn_index(knn_config);
        knn_index.build(run_emb);
        const double t_build = secs_since(t0);
        t0 = std::chrono::steady_clock::now();
        auto run_neighbors = knn_index.query_all();
        const double t_query = secs_since(t0);

        // Compute edges
        t0 = std::chrono::steady_clock::now();
        bin2::GraphConfig graph_config;
        graph_config.bandwidth = config.bandwidth;
        graph_config.partgraph_ratio = config.partgraph_ratio;
        bin2::DamageAwareEdgeWeighter weighter(graph_config);
        auto run_edges = weighter.compute_edges(run_neighbors, config.partgraph_ratio);
        if (raw_edges) *raw_edges = run_edges;
        std::cerr << ("[timer] " + tag + " hnsw_build_s=" + std::to_string(t_build) + " hnsw_query_s=" +
                      std::to_string(t_query) + " edges_s=" + std::to_string(secs_since(t0)) + "\n");

        // SCG complement edge bonus
        if (!scg_lookup.empty()) {
            constexpr float kComplementBonus = 0.3f;
            constexpr float kSharedPenalty   = 3.0f;
            for (auto& e : run_edges) {
                const auto& m_u = scg_lookup.contig_marker_ids[e.u];
                const auto& m_v = scg_lookup.contig_marker_ids[e.v];
                if (m_u.empty() || m_v.empty()) continue;
                int n_shared = 0;
                {
                    size_t a = 0, b = 0;
                    while (a < m_u.size() && b < m_v.size()) {
                        if      (m_u[a] < m_v[b]) ++a;
                        else if (m_v[b] < m_u[a]) ++b;
                        else { ++n_shared; ++a; ++b; }
                    }
                }
                if (n_shared == 0)
                    e.w *= (1.0f + kComplementBonus);
                else
                    e.w *= std::exp(-kSharedPenalty * n_shared);
            }
        }
        if (config.edge_mismatch_penalty)
            std::cerr << mismatch_summary(bin2::edge_mismatch::apply(run_edges, contigs.size(), mm_term, tnf_features,
                                                                     mm_flags)) + "\n";
        return run_edges;
    };

    // Helper 2: Run Leiden clustering on pre-built edges. Each call owns its igraph objects (igraph is built
    // thread-safe), so concurrent calls are independent; restart_workers runs seed-sweep candidates concurrently.
    auto run_leiden_on_edges = [&](const std::vector<bin2::WeightedEdge>& run_edges,
                                   const std::vector<std::vector<float>>& run_emb,
                                   const std::string& run_label, int restart_workers) -> std::vector<int> {
        const auto t_leiden = std::chrono::steady_clock::now();
        // Build backend and cluster
        std::unique_ptr<bin2::ILeidenBackend> run_backend;
        bin2::QualityLeidenBackend* run_qb = nullptr;
        if (config.n_leiden_restarts > 1 && marker_index.num_marker_contigs() > 0) {
            auto qb = std::make_unique<bin2::QualityLeidenBackend>();
            qb->set_marker_index(&marker_index);
            if (bin2_checkm_est.has_marker_sets())
                qb->set_checkm_estimator(&bin2_checkm_est, &bin2_contig_names);
            bin2::QualityLeidenConfig qcfg;
            qcfg.n_leiden_restarts   = config.n_leiden_restarts;
            qcfg.original_bandwidth  = config.bandwidth;
            qcfg.n_threads           = config.threads;
            qcfg.phase4e_entry_contamination = config.phase4e_entry_contamination;
            qcfg.phase4e_sigma_threshold     = config.phase4e_sigma_threshold;
            qcfg.skip_phase2         = true;
            qcfg.restart_workers     = restart_workers;
            qb->set_quality_config(qcfg);
            run_qb = qb.get();
            run_backend = std::move(qb);
        } else {
            run_backend = bin2::create_leiden_backend(true);
        }

        auto run_result = run_backend->cluster(run_edges, static_cast<int>(contigs.size()), leiden_config);
        std::vector<int> run_labels = run_result.labels;
        std::string tag = run_label.substr(run_label.size() - 3, 1);  // "Leiden run k/R" -> k
        dump_labels("s1_restart_run" + tag, contigs, run_labels);
        const double t_cluster = secs_since(t_leiden);

        // Phase 4 decontamination per run
        const auto t_decon = std::chrono::steady_clock::now();
        if (run_qb && bin2_checkm_est.has_marker_sets()) {
            run_qb->set_embeddings(&run_emb);
            run_qb->decontaminate(run_labels, leiden_config, 0.0f, tag);
            run_qb->retain_fine_children(run_labels, run_edges, leiden_config);
        }
        dump_labels("s2_decontam_run" + tag, contigs, run_labels);
        std::cerr << ("[timer] " + run_label + " leiden_s=" + std::to_string(t_cluster) + " decontam_s=" +
                      std::to_string(secs_since(t_decon)) + "\n");

        log.info(run_label + ": " + std::to_string(run_result.num_clusters) + " clusters (modularity=" +
                 std::to_string(run_result.modularity) + ")");
        return run_labels;
    };

    // Helper: append aDNA + CGR features and L2-normalize an embedding set.
    // Pre-computed CGR features used when R > 1.
    std::vector<bin2::MultiScaleCGRFeatures> cgr_feats_cached;
    if (config.n_encoder_restarts > 1) {
        cgr_feats_cached.resize(N);
        #pragma omp parallel for num_threads(config.threads) schedule(dynamic)
        for (int i = 0; i < N; i++)
            cgr_feats_cached[i] = bin2::MultiScaleCGRExtractor::extract(sequences[i], 500);
    }

    auto append_features_and_normalize = [&](std::vector<std::vector<float>>& embs) {
        if (has_adna) {
            for (int i = 0; i < N; i++) {
                const auto& dmg = damage_profiles[i];
                for (int j = 0; j < 5; j++) embs[i].push_back(dmg.ct_rate_5p[j]);
                for (int j = 0; j < 5; j++) embs[i].push_back(dmg.ga_rate_3p[j]);
                embs[i].push_back(dmg.lambda_5p / 2.0f);
                embs[i].push_back(dmg.lambda_3p / 2.0f);
                embs[i].push_back(dmg.frag_len_mean / 150.0f);
                embs[i].push_back(dmg.frag_len_std / 50.0f);
                embs[i].push_back(std::log1p(dmg.cov_damaged_reads) / 5.0f);
                embs[i].push_back(std::log1p(dmg.cov_undamaged_reads) / 5.0f);
                embs[i].push_back(dmg.mm_5p_tc);
                embs[i].push_back(dmg.mm_3p_ct);
                embs[i].push_back(dmg.mm_5p_other);
                embs[i].push_back(dmg.mm_3p_other);
            }
        }
        if (!sample_feats.empty())
            for (int i = 0; i < N; i++)
                embs[i].insert(embs[i].end(), sample_feats[i].begin(), sample_feats[i].end());
        for (int i = 0; i < N; i++) {
            float w = bin2::MultiScaleCGRExtractor::length_weight(sequences[i].size());
            for (float f : cgr_feats_cached[i].to_vector())
                embs[i].push_back(f * w);
        }
        if (config.l2_normalize) {
            for (auto& emb : embs) {
                float norm = 0.0f;
                for (float v : emb) norm += v * v;
                norm = std::sqrt(norm);
                if (norm > 1e-10f)
                    for (float& v : emb) v /= norm;
            }
        }
        append_logcov(embs);
    };

    // Per-encoder partition consensus: each encoder run produces its own
    // kNN → edges → Leiden → Phase4 labels. When R>1, merge via co-binning vote.
    std::vector<int> labels;
    std::vector<bin2::WeightedEdge> conf_edges;  // filled from Phase 2 when R > 1, else rebuilt below

    if (config.n_encoder_restarts > 1) {
        const int R = config.n_encoder_restarts;
        log.info("Partition consensus: " + std::to_string(R) +
                 " encoder runs (base seed=" + std::to_string(config.encoder_seed) +
                 ", threshold=" + std::to_string(config.consensus_threshold) + ")");

        auto spread_seed = [](int base, int i) -> int {
            uint32_t h = static_cast<uint32_t>(base) ^ (static_cast<uint32_t>(i) * 2654435761u);
            h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
            return static_cast<int>(h & 0x7fffffffu);
        };

        // Phase 1: Train all encoders sequentially (GPU bound), collect embeddings
        if (!archive) log.info("Phase 1: Training " + std::to_string(R) + " encoders (sequential, GPU)");
        std::vector<std::vector<std::vector<float>>> all_embeddings(R);
        all_embeddings[0] = embeddings;  // Run 0 already trained

        for (int run = 1; run < R; ++run) {
            if (archive) {
                all_embeddings[run] = std::move(archive->embeddings[run]);
                continue;
            }
            const int run_seed = spread_seed(config.encoder_seed, run);
            log.info("  Encoder " + std::to_string(run + 1) + "/" + std::to_string(R) +
                     " (seed=" + std::to_string(run_seed) + ")");

            if (!config.legacy_encoder_init) torch::manual_seed(run_seed);  // P0a, per restart
            bin2::AmberEncoder run_encoder(D, config.embedding_dim, config.hidden_dim,
                                           config.n_layer, config.dropout, true);
            bin2::AmberTrainer::Config run_tcfg;
            run_tcfg.epochs          = config.epochs;
            run_tcfg.batch_size      = config.batch_size;
            run_tcfg.lr              = config.learning_rate;
            run_tcfg.temperature     = config.temperature;
            run_tcfg.hidden_sz       = config.hidden_dim;
            run_tcfg.n_layer         = config.n_layer;
            run_tcfg.out_dim         = config.embedding_dim;
            run_tcfg.dropout         = config.dropout;
            run_tcfg.n_views         = n_views;
            run_tcfg.use_substring_aug = true;
            run_tcfg.earlystop       = false;
            run_tcfg.use_scheduler   = true;
            run_tcfg.warmup_epochs   = 10;
            run_tcfg.use_damage_infonce = config.use_damage_infonce;
            run_tcfg.damage_lambda   = config.damage_lambda;
            run_tcfg.damage_wmin     = config.damage_wmin;
            run_tcfg.damage_push     = config.damage_push;
            run_tcfg.use_scg_infonce = config.use_scg_infonce;
            run_tcfg.scg_boost       = config.scg_boost;
            run_tcfg.use_scg_supcon  = config.use_scg_supcon;
            run_tcfg.seed            = run_seed;
            run_tcfg.grad_clip       = config.grad_clip;
            run_tcfg.use_ema         = config.use_ema;
            run_tcfg.ema_decay       = config.ema_decay;

            bin2::AmberTrainer run_trainer(run_tcfg);
            if (config.use_scg_supcon && !scg_lookup.empty())
                run_trainer.train_multiview(run_encoder, view_tensors, damage_profiles, scg_lookup);
            else if (config.use_damage_infonce && !damage_profiles.empty())
                run_trainer.train_multiview(run_encoder, view_tensors, damage_profiles, scg_lookup);
            else if (config.use_scg_infonce && !scg_lookup.empty())
                run_trainer.train_multiview(run_encoder, view_tensors, scg_lookup);
            else
                run_trainer.train_multiview(run_encoder, view_tensors);

            all_embeddings[run] = run_encoder->encode(encode_features);
            append_features_and_normalize(all_embeddings[run]);
        }

        // Phase 2: Run R Leiden pipelines in PARALLEL
        // Run R pipelines in parallel with nested OMP disabled per thread for determinism.
        // Each thread runs its own Leiden with full thread budget; no nested parallelism.
        // The thread budget is shared: each pipeline runs its seed-sweep candidates on threads / R workers.
        const int restart_workers = std::max(1, config.threads / R);
        log.info("Phase 2: Running " + std::to_string(R) + " Leiden pipelines (parallel, deterministic, " +
                 std::to_string(restart_workers) + " restart workers each)");
        const auto t_phase2 = std::chrono::steady_clock::now();
        std::vector<std::vector<int>> all_partitions(R);
        std::vector<std::vector<bin2::WeightedEdge>> raw_edges(R);
        omp_set_max_active_levels(1);
        #pragma omp parallel for num_threads(R) schedule(static)
        for (int run = 0; run < R; ++run) {
            const std::string run_label = "Leiden run " + std::to_string(run + 1) + "/" + std::to_string(R);
            std::vector<uint8_t> mm_flags;
            auto edges = archive ? std::move(archive->edges[run])
                                 : build_knn_and_edges(all_embeddings[run], &mm_flags, &raw_edges[run], run_label);
            dump_run_graph(run, all_embeddings[run], edges);
            if (!archive && config.edge_mismatch_penalty) dump_run_flags(run, mm_flags);
            all_partitions[run] = run_leiden_on_edges(edges, all_embeddings[run], run_label, restart_workers);
        }
        log.info("Timer: Phase 2 " + std::to_string(secs_since(t_phase2)) + " s");

        // Log partition sizes
        for (int run = 0; run < R; ++run) {
            int nc = *std::max_element(all_partitions[run].begin(), all_partitions[run].end()) + 1;
            log.info("  Run " + std::to_string(run + 1) + ": " + std::to_string(nc) + " clusters");
        }

        // Phase 3: Leiden consensus on co-binning affinity graph
        log.info("Phase 3: Leiden consensus (threshold=" + std::to_string(config.consensus_threshold) + ")");
        const auto t_phase3 = std::chrono::steady_clock::now();
        labels = bin2::partition_consensus(all_partitions, N, config.consensus_threshold, config.resolution);
        dump_labels("s3_consensus", contigs, labels);
        int n_consensus = *std::max_element(labels.begin(), labels.end()) + 1;
        log.info("  Consensus: " + std::to_string(n_consensus) + " clusters");
        log.info("Timer: Phase 3 " + std::to_string(secs_since(t_phase3)) + " s");

        // Track best embeddings by SCG score for downstream use
        const auto t_select = std::chrono::steady_clock::now();
        float best_scg_score = -1e30f;
        int best_run_idx = 0;
        for (int run = 0; run < R; ++run) {
            if (!scg_lookup.empty()) {
                bin2::KnnConfig score_knn_cfg;
                score_knn_cfg.k = config.k;
                score_knn_cfg.ef_search = 200;
                score_knn_cfg.M = 16;
                score_knn_cfg.ef_construction = 200;
                score_knn_cfg.random_seed = 42 + run;
                bin2::HnswKnnIndex score_index(score_knn_cfg);
                score_index.build(all_embeddings[run]);
                auto score_neighbors = score_index.query_all();
                float s = bin2::compute_scg_separation_score(
                    score_neighbors.ids, scg_lookup.contig_marker_ids);
                if (s > best_scg_score) {
                    best_scg_score = s;
                    best_run_idx = run;
                }
            }
        }
        embeddings = std::move(all_embeddings[best_run_idx]);
        conf_edges = std::move(raw_edges[best_run_idx]);
        log.info("Using embeddings from run " + std::to_string(best_run_idx + 1) +
                 " (SCG=" + std::to_string(best_scg_score) + ")");
        log.info("Timer: embedding-run selection " + std::to_string(secs_since(t_select)) + " s");
    } else {
        // Single encoder run (R=1): original flow, no consensus needed.
        // Build kNN
        log.info("Building HNSW kNN index (k=" + std::to_string(config.k) + ")");
        bin2::KnnConfig knn_config;
        knn_config.k = config.k;
        knn_config.ef_search = 1000;
        knn_config.M = 16;
        knn_config.random_seed = config.random_seed;
        bin2::HnswKnnIndex knn_index(knn_config);
        knn_index.build(embeddings);
        auto neighbors = knn_index.query_all();
        log.info("Built kNN graph with " + std::to_string(neighbors.size()) + " nodes");

        // Compute edges
        bin2::GraphConfig graph_config;
        graph_config.bandwidth = config.bandwidth;
        graph_config.partgraph_ratio = config.partgraph_ratio;
        bin2::DamageAwareEdgeWeighter weighter(graph_config);
        auto edges = weighter.compute_edges(neighbors, config.partgraph_ratio);
        log.info("Computed " + std::to_string(edges.size()) + " edges (pgr=" +
                 std::to_string(config.partgraph_ratio) + ")");

        // SCG complement edge bonus
        if (!scg_lookup.empty()) {
            constexpr float kComplementBonus = 0.3f;
            constexpr float kSharedPenalty   = 3.0f;
            int n_boosted = 0, n_penalised = 0;
            for (auto& e : edges) {
                const auto& m_u = scg_lookup.contig_marker_ids[e.u];
                const auto& m_v = scg_lookup.contig_marker_ids[e.v];
                if (m_u.empty() || m_v.empty()) continue;
                int n_shared = 0;
                {
                    size_t a = 0, b = 0;
                    while (a < m_u.size() && b < m_v.size()) {
                        if      (m_u[a] < m_v[b]) ++a;
                        else if (m_v[b] < m_u[a]) ++b;
                        else { ++n_shared; ++a; ++b; }
                    }
                }
                if (n_shared == 0) {
                    e.w *= (1.0f + kComplementBonus);
                    ++n_boosted;
                } else {
                    e.w *= std::exp(-kSharedPenalty * n_shared);
                    ++n_penalised;
                }
            }
            log.info("SCG edge bonus: boosted " + std::to_string(n_boosted) +
                     " complementary, penalised " + std::to_string(n_penalised) + " shared-marker edges");
        }
        if (config.edge_mismatch_penalty)
            log.info(mismatch_summary(bin2::edge_mismatch::apply(edges, contigs.size(), mm_term, tnf_features)));

        // Leiden clustering
        std::unique_ptr<bin2::ILeidenBackend> backend;
        bin2::QualityLeidenBackend* qb_ptr = nullptr;
        if (config.n_leiden_restarts > 1 && marker_index.num_marker_contigs() > 0) {
            log.info("Using seed sweep over plain Leiden (K="
                     + std::to_string(config.n_leiden_restarts)
                     + ", bw=" + std::to_string(config.bandwidth)
                     + ", CheckM lexicographic scoring)");

            auto qb = std::make_unique<bin2::QualityLeidenBackend>();
            qb->set_marker_index(&marker_index);
            if (bin2_checkm_est.has_marker_sets())
                qb->set_checkm_estimator(&bin2_checkm_est, &bin2_contig_names);
            bin2::QualityLeidenConfig qcfg;
            qcfg.n_leiden_restarts   = config.n_leiden_restarts;
            qcfg.original_bandwidth  = config.bandwidth;
            qcfg.n_threads           = config.threads;
            qcfg.phase4e_entry_contamination = config.phase4e_entry_contamination;
            qcfg.phase4e_sigma_threshold     = config.phase4e_sigma_threshold;
            qcfg.skip_phase2         = true;
            qb->set_quality_config(qcfg);
            qb_ptr = qb.get();
            backend = std::move(qb);
        } else {
            backend = bin2::create_leiden_backend(true);
        }
        auto result = backend->cluster(edges, static_cast<int>(contigs.size()), leiden_config);
        labels = result.labels;

        // Phase 4 decontamination
        if (qb_ptr && bin2_checkm_est.has_marker_sets()) {
            log.info("Phase 4: chimeric decontamination (iterative, no completeness floor)");
            qb_ptr->set_embeddings(&embeddings);
            qb_ptr->decontaminate(labels, leiden_config, 0.0f);
            int n_after = qb_ptr->retain_fine_children(labels, edges, leiden_config);
            log.info("Phase 4 done: " + std::to_string(n_after) + " clusters");
        }
        log.info("Leiden found " + std::to_string(result.num_clusters) + " clusters (modularity=" +
                 std::to_string(result.modularity) + ")");
    }

    // Count clusters
    std::map<int, std::vector<size_t>> clusters;
    for (size_t i = 0; i < labels.size(); i++) {
        clusters[labels[i]].push_back(i);
    }
    log.info("Found " + std::to_string(clusters.size()) + " clusters");

    // Post-processing confidence scoring on the unreweighted kNN graph of the final embeddings. With R > 1 that
    // graph was already built in Phase 2 (same embeddings, kNN and edge settings); otherwise build it here.
    const auto t_conf = std::chrono::steady_clock::now();
    const bool conf_reused = !conf_edges.empty();
    if (!conf_reused) {
        bin2::KnnConfig conf_knn_cfg;
        conf_knn_cfg.k = config.k;
        conf_knn_cfg.ef_search = 1000;
        conf_knn_cfg.M = 16;
        conf_knn_cfg.random_seed = config.random_seed;
        bin2::HnswKnnIndex conf_knn_index(conf_knn_cfg);
        conf_knn_index.build(embeddings);
        auto conf_neighbors = conf_knn_index.query_all();
        bin2::GraphConfig conf_graph_cfg;
        conf_graph_cfg.bandwidth = config.bandwidth;
        conf_graph_cfg.partgraph_ratio = config.partgraph_ratio;
        bin2::DamageAwareEdgeWeighter conf_weighter(conf_graph_cfg);
        conf_edges = conf_weighter.compute_edges(conf_neighbors, config.partgraph_ratio);
    }

    bin2::BinConfidenceScorer confidence_scorer;
    auto bin_conf = confidence_scorer.score(labels, embeddings, damage_profiles,
                                            scg_lookup, conf_edges);
    log.info("Bin confidence scoring done");
    log.info(std::string("Timer: confidence (graph ") + (conf_reused ? "reused" : "rebuilt") + ") " +
             std::to_string(secs_since(t_conf)) + " s");

    // Per-bin damage summary: pool raw counts, re-fit damage model, classify
    if (!damage_profiles.empty()) {
        std::ofstream dmg_out(config.output_dir + "/damage_per_bin.tsv");
        dmg_out << "bin\tp_ancient\tlambda5\tlambda3\tamplitude_5p\tamplitude_3p\tct_1p\tga_1p\tdamage_class\n";
        int dmg_bin_idx = 0;
        for (auto& [cluster_id, members] : clusters) {
            size_t bin_bp = 0;
            for (size_t idx : members) bin_bp += contigs[idx].second.length();
            if (static_cast<int>(bin_bp) < config.min_bin_size) continue;

            const int n_pos = config.damage_positions;
            std::vector<uint64_t> pool_n5(n_pos, 0), pool_k5(n_pos, 0),
                                   pool_n3(n_pos, 0), pool_k3(n_pos, 0);
            double sum_panc = 0.0;
            int total_reads = 0;
            for (size_t idx : members) {
                const auto& dp = damage_profiles[idx];
                sum_panc   += static_cast<double>(dp.p_anc) * dp.n_reads;
                total_reads += dp.n_reads;
                for (int p = 0; p < n_pos; ++p) {
                    pool_n5[p] += dp.n_opp_5p[p];
                    pool_k5[p] += dp.n_ct_5p[p];
                    pool_n3[p] += dp.n_opp_3p[p];
                    pool_k3[p] += dp.n_ga_3p[p];
                }
            }
            float p_anc = (total_reads > 0)
                        ? static_cast<float>(sum_panc / total_reads) : 0.5f;

            auto model = fit_damage_model(pool_n5, pool_k5, pool_n3, pool_k3, 0.5);

            float ct1 = (pool_n5[0] > 0)
                      ? static_cast<float>(pool_k5[0]) / pool_n5[0] : 0.0f;
            float ga1 = (pool_n3[0] > 0)
                      ? static_cast<float>(pool_k3[0]) / pool_n3[0] : 0.0f;

            const char* cls = (p_anc > 0.5f && ct1 > 0.02f) ? "ancient"
                            : (p_anc < 0.2f)                 ? "modern"
                                                              : "mixed";

            dmg_out << "bin_" << dmg_bin_idx << "\t"
                    << std::fixed << std::setprecision(6) << p_anc << "\t"
                    << model.curve_5p.lambda << "\t" << model.curve_3p.lambda << "\t"
                    << model.curve_5p.amplitude << "\t" << model.curve_3p.amplitude << "\t"
                    << ct1 << "\t" << ga1 << "\t" << cls << "\n";
            dmg_bin_idx++;
        }
        log.info("Wrote damage_per_bin.tsv (" + std::to_string(dmg_bin_idx) + " bins)");
    }

    // Pre-calculate bin sizes to filter small bins
    std::vector<std::pair<int, size_t>> bin_sizes;  // cluster_id, total_bp
    for (auto& [cluster_id, members] : clusters) {
        size_t total_bp = 0;
        for (size_t idx : members) {
            total_bp += contigs[idx].second.length();
        }
        bin_sizes.emplace_back(cluster_id, total_bp);
    }

    // Mark contigs from small bins as unbinned
    for (auto& [cluster_id, total_bp] : bin_sizes) {
        if (static_cast<int>(total_bp) < config.min_bin_size) {
            for (size_t idx : clusters[cluster_id]) {
                labels[idx] = -1;  // Mark as unbinned
            }
        }
    }

    // Place auxiliary units while core clusters are still in memory. Core
    // eligibility is frozen before placement, including the native size cutoff.
    std::map<int,std::string> auxiliary_bin_names;
    if (auxiliary) {
        auxiliary->assign(contigs, clusters, config.min_bin_size);
        for (const auto& bin : bin_sizes) {
            if (bin.second >= static_cast<size_t>(config.min_bin_size)) {
                auto name = "bin_" + std::to_string(auxiliary_bin_names.size());
                auxiliary_bin_names.emplace(bin.first, std::move(name));
            }
        }
        auxiliary->write_provenance(config.output_dir, auxiliary_bin_names);
    }

    // Write bins (only those meeting min_bin_size)
    int bin_idx = 0;
    size_t total_binned = 0;
    std::unordered_map<int, std::string> label_to_name;  // cluster_id → display name
    std::ofstream stats(config.output_dir + "/bin_stats.tsv");
    stats << "bin\tcontigs\ttotal_bp\tmean_coverage\tmean_gc";
    if (auxiliary) stats << "\tcore_contigs\tauxiliary_contigs\tcore_mean_coverage";
    stats << "\n";

    for (auto& [cluster_id, members] : clusters) {
        // Calculate total_bp
        size_t total_bp = 0;
        for (size_t idx : members) {
            total_bp += contigs[idx].second.length();
        }

        // Skip small bins
        if (static_cast<int>(total_bp) < config.min_bin_size) {
            continue;
        }

        std::string bin_name = "bin_" + std::to_string(bin_idx);
        label_to_name[cluster_id] = bin_name;
        std::ofstream out(config.output_dir + "/" + bin_name + ".fa");

        double sum_cov = 0, sum_gc = 0;

        for (size_t idx : members) {
            out << ">" << contigs[idx].first << "\n";
            const auto& seq = contigs[idx].second;
            for (size_t i = 0; i < seq.length(); i += 80) {
                out << seq.substr(i, 80) << "\n";
            }
            sum_cov += coverages[idx];

            int gc = 0;
            for (char c : seq) {
                if (c == 'G' || c == 'g' || c == 'C' || c == 'c') gc++;
            }
            sum_gc += static_cast<double>(gc) / seq.length();
        }

        size_t auxiliary_count = 0;
        if (auxiliary) {
            if (auxiliary_bin_names.at(cluster_id) != bin_name)
                throw std::logic_error("inconsistent native bin numbering");
            for (const auto& unit : auxiliary->members(cluster_id)) {
                out << ">short141__" << unit.id << '\n';
                const auto& seq = unit.sequence;
                for (size_t i = 0; i < seq.size(); i += 80)
                    out << seq.substr(i, 80) << '\n';
                size_t gc = std::count(seq.begin(), seq.end(), 'G') + std::count(seq.begin(), seq.end(), 'C');
                sum_gc += static_cast<double>(gc) / seq.size();
                total_bp += seq.size();
                ++auxiliary_count;
            }
        }
        const size_t count = members.size() + auxiliary_count;
        stats << bin_name << "\t" << count << "\t" << total_bp << "\t" << std::fixed;
        if (auxiliary_count) stats << "NA";
        else stats << std::setprecision(2) << sum_cov / members.size();
        stats << "\t" << std::setprecision(4) << sum_gc / count;
        if (auxiliary) stats << "\t" << members.size() << "\t" << auxiliary_count
                             << "\t" << std::setprecision(2) << sum_cov / members.size();
        stats << "\n";
        total_binned += count;
        bin_idx++;
    }

    // Write unbinned (including contigs from small bins)
    std::ofstream unbinned(config.output_dir + "/unbinned.fa");
    size_t n_unbinned = 0;
    for (size_t i = 0; i < contigs.size(); i++) {
        if (labels[i] < 0) {
            unbinned << ">" << contigs[i].first << "\n";
            const auto& seq = contigs[i].second;
            for (size_t j = 0; j < seq.length(); j += 80) {
                unbinned << seq.substr(j, 80) << "\n";
            }
            n_unbinned++;
        }
    }

    log.info("Wrote " + std::to_string(bin_idx) + " bins (" +
             std::to_string(total_binned) + " contigs)");
    log.info("Unbinned: " + std::to_string(n_unbinned) + " contigs");

    // Write per-contig confidence scores
    confidence_scorer.write_tsv(config.output_dir + "/bin_confidence.tsv",
                                contigs, labels, bin_conf, label_to_name);
    log.info("Wrote bin_confidence.tsv");

    // Write .abin — embeddings, raw features, damage profiles, bin labels.
    {
        amber::AbinData abin;
        abin.n_contigs = static_cast<uint32_t>(contigs.size());

        abin.names.resize(contigs.size());
        abin.lengths.resize(contigs.size());
        for (size_t i = 0; i < contigs.size(); i++) {
            abin.names[i]   = contigs[i].first;
            abin.lengths[i] = static_cast<int32_t>(contigs[i].second.size());
        }

        if (!embeddings.empty()) {
            abin.emb_dim = static_cast<uint16_t>(embeddings[0].size());
            abin.embeddings.reserve(contigs.size() * abin.emb_dim);
            for (const auto& e : embeddings)
                abin.embeddings.insert(abin.embeddings.end(), e.begin(), e.end());
        }

        if (!raw_features.empty()) {
            abin.feat_dim = static_cast<uint16_t>(raw_features[0].size());
            abin.features.reserve(contigs.size() * abin.feat_dim);
            for (const auto& f : raw_features)
                abin.features.insert(abin.features.end(), f.begin(), f.end());
        }

        // Damage: 6 basic stats + 25 CT rates + 25 GA rates + 4 decay + 3 frag = 63 dims
        if (!damage_profiles.empty() && damage_profiles.size() == contigs.size()) {
            constexpr uint16_t DMG_DIM = 63;
            abin.dmg_dim = DMG_DIM;
            abin.damage.reserve(contigs.size() * DMG_DIM);
            for (const auto& d : damage_profiles) {
                abin.damage.push_back(d.p_anc);
                abin.damage.push_back(d.var_anc);
                abin.damage.push_back(d.n_eff);
                abin.damage.push_back(d.cov_ancient);
                abin.damage.push_back(d.cov_modern);
                abin.damage.push_back(d.log_ratio);
                for (int p = 0; p < 25; p++) abin.damage.push_back(d.ct_rate_5p[p]);
                for (int p = 0; p < 25; p++) abin.damage.push_back(d.ga_rate_3p[p]);
                abin.damage.push_back(d.lambda_5p);
                abin.damage.push_back(d.lambda_3p);
                abin.damage.push_back(d.amplitude_5p);
                abin.damage.push_back(d.amplitude_3p);
                abin.damage.push_back(d.frag_len_mean);
                abin.damage.push_back(d.frag_len_std);
                abin.damage.push_back(d.frag_len_median);
            }
        }

        abin.bin_labels.resize(contigs.size(), -1);
        for (size_t i = 0; i < labels.size(); i++)
            abin.bin_labels[i] = labels[i];

        if (!scg_lookup.empty()) {
            abin.total_markers = static_cast<uint32_t>(scg_lookup.total_markers);
            abin.scg_markers   = scg_lookup.contig_marker_ids;
        }

        amber::abin_save(config.output_dir + "/run.abin", abin);
        log.info("Wrote run.abin (" + std::to_string(contigs.size()) + " contigs, "
                 + std::to_string(abin.emb_dim) + "-dim embeddings, "
                 + std::to_string(abin.dmg_dim) + "-dim damage)");
    }

    return 0;
}

}  // namespace amber
