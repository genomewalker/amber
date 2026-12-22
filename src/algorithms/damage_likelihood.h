#pragma once

#include <vector>
#include <array>
#include "damage_profile.h"
#include "oxidation_rate.h"
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <htslib/sam.h>  // For bam_seqi, seq_nt16_str
#include "../binner/internal/constants.h"  // For kSeqErrorDenom

namespace amber {

// Shared read observation struct for damage likelihood calculations
struct DamageReadObs {
    char base;
    uint8_t baseq;
    int dist_from_5p;
    int dist_from_3p;
    int read_len;
    bool is_reverse;
};

// Pre-computed Phred to error probability lookup table
// Avoids expensive std::pow() calls in hot loops
namespace detail {
    struct PhredLUT {
        double table[256];
        PhredLUT() {
            for (int q = 0; q < 256; q++) {
                table[q] = std::pow(10.0, -static_cast<double>(q) / 10.0);
            }
        }
    };
    inline const PhredLUT& get_phred_lut() {
        static const PhredLUT lut;
        return lut;
    }
}

// Convert Phred quality score to error probability: P(error) = 10^(-Q/10)
inline double phred_to_error_prob(uint8_t baseq) {
    return detail::get_phred_lut().table[baseq];
}

// Damage rate at distance from read end using exponential decay model
// D(z) = amplitude * exp(-lambda * (z - 1)) + baseline
inline double damage_rate_at_distance(int dist_from_end, double amplitude, double lambda, double baseline) {
    double rate = amplitude * std::exp(-lambda * (dist_from_end - 1)) + baseline;
    return std::max(0.001, std::min(0.999, rate));
}

inline bool genotype_background_ok(const DamageModelResult& m, bool five) {
    return five ? m.genotype_background_ok_5p : m.genotype_background_ok_3p;
}
inline double genotype_background(const DamageModelResult& m, bool five) {
    return five ? m.genotype_background_5p : m.genotype_background_3p;
}
inline bool genotype_uses_exact_rate(const DamageModelResult& model,
                                     bool five_prime, int rank) {
    // A sparse reverse-class background invalidates the entire end's exact
    // and tail calibration. Use that end's fitted curve, never an exact rank
    // minus an unsupported background estimate (recorded in the rate policy).
    const auto& stats = five_prime ? model.stats_5p : model.stats_3p;
    return model.genotype_exact_rank_rates && genotype_background_ok(model,five_prime) &&
        rank >= 1 && rank <= genotype_exact_ranks && size_t(rank) <= stats.size() &&
        stats[rank - 1].n_opportunities >= genotype_exact_rank_min_n;
}
inline bool genotype_uses_tail(const DamageModelResult& model, bool five) {
    const auto& s=five?model.stats_5p:model.stats_3p;
    if(!model.genotype_exact_rank_rates || !genotype_background_ok(model,five) || s.size()<25)return false;
    uint64_t n=0;
    for(size_t i=15;i<25;++i) {
        if(s[i].n_opportunities<genotype_exact_rank_min_n)return false;
        n+=s[i].n_opportunities;
    }
    return n>=genotype_exact_rank_min_n;
}
inline double genotype_damage_rate(const DamageModelResult& model,
                                    bool five_prime, int rank) {
    const auto& stats = five_prime ? model.stats_5p : model.stats_3p;
    const double b=genotype_background(model,five_prime);
    if (genotype_uses_exact_rate(model, five_prime, rank)) {
        const auto& s = stats[rank - 1];
        return std::max(double(s.n_mismatches) / double(s.n_opportunities)-b,.001);
    }
    if(rank>15 && genotype_uses_tail(model,five_prime)) {
        double rate=0;
        for(size_t i=15;i<25;++i)rate+=std::max(double(stats[i].n_mismatches)/stats[i].n_opportunities-b,.001);
        return rate/10;
    }
    const auto& curve = five_prime ? model.curve_5p : model.curve_3p;
    // The sparse tail remains flat: average the fitted curve over 16..25.
    if(model.genotype_exact_rank_rates && rank>15) {
        double rate=0;
        for(int r=16;r<=25;++r)rate+=damage_rate_at_distance(r,curve.amplitude,curve.lambda,curve.baseline);
        return rate/10;
    }
    return damage_rate_at_distance(rank, curve.amplitude, curve.lambda, curve.baseline);
}

// Four-genotype emission for the opt-in all-molecule likelihood caller.
// Crossfit models use background-subtracted ranks 1..15 and one flat tail beyond rank 15.
// Distances are already molecule-oriented; reverse complements the genomic
// hypothesis and observation (R1 molecule orientation for paired units).
inline std::array<double,4> genotype_emission_probabilities(
    const DamageReadObs& obs,const DamageModelResult& model) {
    const char* bases="ACGT";
    auto complement=[](char b){return b=='A'?'T':b=='T'?'A':b=='C'?'G':'C';};
    const char seen=obs.is_reverse?complement(obs.base):obs.base;
    const double error=std::clamp(phred_to_error_prob(obs.baseq),1e-12,.999999);
    const double d5=genotype_damage_rate(model,true,obs.dist_from_5p);
    const double d3=genotype_damage_rate(model,false,obs.dist_from_3p);
    std::array<double,4> result{};
    for(int g=0;g<4;++g) {
        const char truth=obs.is_reverse?complement(bases[g]):bases[g];
        const double damage=truth=='C'?d5:truth=='G'?d3:0.0;
        const char product=truth=='C'?'T':truth=='G'?'A':truth;
        const auto sequencing=[&](char b){return seen==b?1-error:error/3.0;};
        result[g]=(1-damage)*sequencing(truth)+damage*sequencing(product);
        const int cell = oxidation_cell(truth, obs.dist_from_5p, obs.dist_from_3p);
        if (cell >= 0 && model.oxidation_rates[cell] > 0) {
            const char oxidized = truth == 'C' ? 'A' : 'T';
            const double ox = model.oxidation_rates[cell];
            result[g] = damage * sequencing(product) + (1-damage) *
                ((1-ox)*sequencing(truth) + ox*sequencing(oxidized));
        }
    }
    return result;
}

// Compute log likelihood ratio for C→T correction using per-read evidence
// Uses each read's distance from 5' end for position-specific damage rate
// H1: True base is C (was damaged to T, needs correction)
// H0: True base is T (no correction needed)
template<typename ReadObs>
double compute_ct_log_lr(
    const std::vector<ReadObs>& observations,
    double amplitude, double lambda, double baseline) {

    double log_lik_C = 0.0;
    double log_lik_T = 0.0;

    for (const auto& obs : observations) {
        if (obs.base != 'C' && obs.base != 'T') continue;

        double q_err = std::max(0.001, std::min(0.999, phred_to_error_prob(obs.baseq)));
        double d = damage_rate_at_distance(obs.dist_from_5p, amplitude, lambda, baseline);

        if (obs.base == 'T') {
            // H1 (true=C): T from damage OR sequencing error (C→T specifically)
            double p_T_given_C = d * (1.0 - q_err) + (1.0 - d) * (q_err / kSeqErrorDenom);
            log_lik_C += std::log(std::max(0.001, p_T_given_C));

            // H0 (true=T): T observed correctly
            log_lik_T += std::log(1.0 - q_err);
        } else {
            // H1 (true=C): C observed correctly, or damaged then error back (T→C)
            double p_C_given_C = (1.0 - d) * (1.0 - q_err) + d * (q_err / kSeqErrorDenom);
            log_lik_C += std::log(std::max(0.001, p_C_given_C));

            // H0 (true=T): C from sequencing error (T→C specifically)
            log_lik_T += std::log(q_err / kSeqErrorDenom);
        }
    }

    return log_lik_C - log_lik_T;
}

// Compute log likelihood ratio for G→A correction using per-read evidence
// Uses each read's distance from 3' end for position-specific damage rate
// H1: True base is G (was damaged to A, needs correction)
// H0: True base is A (no correction needed)
template<typename ReadObs>
double compute_ga_log_lr(
    const std::vector<ReadObs>& observations,
    double amplitude, double lambda, double baseline) {

    double log_lik_G = 0.0;
    double log_lik_A = 0.0;

    for (const auto& obs : observations) {
        if (obs.base != 'G' && obs.base != 'A') continue;

        double q_err = std::max(0.001, std::min(0.999, phred_to_error_prob(obs.baseq)));
        double d = damage_rate_at_distance(obs.dist_from_3p, amplitude, lambda, baseline);

        if (obs.base == 'A') {
            // H1 (true=G): A from damage OR sequencing error (G→A specifically)
            double p_A_given_G = d * (1.0 - q_err) + (1.0 - d) * (q_err / kSeqErrorDenom);
            log_lik_G += std::log(std::max(0.001, p_A_given_G));

            // H0 (true=A): A observed correctly
            log_lik_A += std::log(1.0 - q_err);
        } else {
            // H1 (true=G): G observed correctly, or damaged then error back (A→G)
            double p_G_given_G = (1.0 - d) * (1.0 - q_err) + d * (q_err / kSeqErrorDenom);
            log_lik_G += std::log(std::max(0.001, p_G_given_G));

            // H0 (true=A): G from sequencing error (A→G specifically)
            log_lik_A += std::log(q_err / kSeqErrorDenom);
        }
    }

    return log_lik_G - log_lik_A;
}

// Default damage model parameters (calibrated for ancient DNA)
struct DamageModelParams {
    double amplitude_5p = 0.3;   // C→T damage amplitude at 5' end
    double amplitude_3p = 0.3;   // G→A damage amplitude at 3' end
    double lambda = 0.5;         // Exponential decay rate
    double baseline = 0.01;      // Background damage rate
};

// Compute per-read probability of being damaged (ancient)
// Uses terminal mismatches as evidence
// Returns p(ancient | observations) using Bayes with flat prior
inline double compute_read_damage_probability(
    const uint8_t* seq,        // BAM sequence (4-bit encoded)
    const uint8_t* qual,       // Base qualities
    const uint8_t* ref_seq,    // Reference sequence at this position
    int read_len,
    int n_terminal = 5,        // Number of terminal positions to check
    const DamageModelParams& params = {}) {

    if (read_len < 2 * n_terminal) {
        return 0.5;  // Too short, uninformative
    }

    double log_lik_ancient = 0.0;
    double log_lik_modern = 0.0;

    // Check 5' terminal positions for C→T
    for (int i = 0; i < std::min(n_terminal, read_len); i++) {
        uint8_t base = bam_seqi(seq, i);
        char base_char = seq_nt16_str[base];
        uint8_t ref_base = ref_seq[i];

        if (ref_base == 'C' || ref_base == 'c') {
            double q_err = phred_to_error_prob(qual[i]);
            double d = damage_rate_at_distance(i + 1, params.amplitude_5p, params.lambda, params.baseline);

            if (base_char == 'T') {
                // C→T observed: consistent with damage
                log_lik_ancient += std::log(d * (1.0 - q_err) + (1.0 - d) * q_err / 3.0);
                log_lik_modern += std::log(q_err / 3.0);  // Only sequencing error
            } else if (base_char == 'C') {
                // C→C observed: no damage at this position
                log_lik_ancient += std::log((1.0 - d) * (1.0 - q_err));
                log_lik_modern += std::log(1.0 - q_err);
            }
        }
    }

    // Check 3' terminal positions for G→A
    for (int i = 0; i < std::min(n_terminal, read_len); i++) {
        int pos = read_len - 1 - i;
        uint8_t base = bam_seqi(seq, pos);
        char base_char = seq_nt16_str[base];
        uint8_t ref_base = ref_seq[pos];

        if (ref_base == 'G' || ref_base == 'g') {
            double q_err = phred_to_error_prob(qual[pos]);
            double d = damage_rate_at_distance(i + 1, params.amplitude_3p, params.lambda, params.baseline);

            if (base_char == 'A') {
                // G→A observed: consistent with damage
                log_lik_ancient += std::log(d * (1.0 - q_err) + (1.0 - d) * q_err / 3.0);
                log_lik_modern += std::log(q_err / 3.0);
            } else if (base_char == 'G') {
                // G→G observed: no damage
                log_lik_ancient += std::log((1.0 - d) * (1.0 - q_err));
                log_lik_modern += std::log(1.0 - q_err);
            }
        }
    }

    // Convert to probability with flat prior
    double log_diff = log_lik_ancient - log_lik_modern;
    // Clip to avoid overflow
    log_diff = std::max(-20.0, std::min(20.0, log_diff));
    double p_ancient = 1.0 / (1.0 + std::exp(-log_diff));

    return p_ancient;
}

}  // namespace amber
