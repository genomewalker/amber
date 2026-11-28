#pragma once
// AMBER bin2 configuration — single source of truth for Bin2Config.
// Included by both bin2.cpp (the implementation) and cmd_bin2.cpp (the CLI).

#include <string>
#include <vector>

namespace amber {

struct Bin2Config {
    // I/O
    std::string contigs_path;
    std::string bam_path;                    // first BAM (single-sample mode uses only this)
    std::vector<std::string> bam_paths;      // all BAMs; size() > 1 enables co-assembly mode
    std::vector<std::string> sample_labels;  // one per entry of bam_paths
    std::string output_dir;
    std::string seed_file;
    std::string hmm_file;
    std::string hmmsearch_path;
    std::string fraggenescan_path;
    std::string embeddings_file;

    // Resources
    int threads = 16;

    // Contig filtering
    int min_length = 1001;
    int min_bin_size = 200000;

    // Encoder architecture
    int epochs = 100;
    int batch_size = 1024;
    int embedding_dim = 128;
    int hidden_dim = 2048;
    int n_layer = 3;
    float dropout = 0.2f;
    float learning_rate = 0.001f;
    float temperature = 0.1f;
    bool l2_normalize = true;

    // Clustering
    int k = 100;
    int partgraph_ratio = 50;
    float resolution = 5.0f;
    float bandwidth = 0.2f;

    // Seeds
    int random_seed = 1006;
    int encoder_seed = 42;
    bool legacy_encoder_init = false;   // P0a off: Torch seeded only after encoder construction (pre-fix behaviour)
    bool legacy_encode_scaler = false;  // P0b off: inference view-0 maxima differ from training (pre-fix behaviour)
    bool edge_mismatch_penalty = false; // opt-in damage/TNF mismatch edge penalty (bin2/clustering/edge_mismatch.h)
    float logcov_weight = 0.0f;         // opt-in per-sample log-coverage block after encoding (co-assembly only)

    // Misc flags
    bool verbose = false;
    bool force_cpu = false;

    // Damage-aware InfoNCE
    bool use_damage_infonce = true;
    float damage_lambda = 0.5f;
    float damage_wmin = 0.5f;
    bool damage_push = false;
    double min_read_identity = 0.0;  // coverage: skip reads with 1 - NM/aligned_query_len below this (double end to end)
    int coverage_mode = 0;           // coverage: 0 all placements, 1 ZP-weighted, 2 primary only
    std::string damage_curve;        // coverage identity: per-position damage posteriors (comma list, one per BAM; empty = 5-nt mask)

    // Leiden restarts (seed sweep)
    int n_leiden_restarts = 25;

    // Consensus kNN (encoder restarts)
    int n_encoder_restarts = 3;
    float consensus_threshold = 0.5f;  // min fraction of encoder runs co-binning a pair

    // Number of augmented views per contig (default: 6)
    int n_views = 6;

    // CheckM marker files
    std::string checkm_hmm_file;
    std::string bacteria_ms_file;
    std::string archaea_ms_file;

    // SCG hard negative mining
    bool use_scg_infonce = true;
    float scg_boost = 2.0f;
    bool use_scg_supcon = false;   // SupCon: move co-genomic pairs to positive set

    // Phase 4E decontamination
    float phase4e_entry_contamination = 3.0f;
    float phase4e_sigma_threshold = 1.0f;

    // Encoder regularization
    float grad_clip = 1.0f;
    bool use_ema = false;
    float ema_decay = 0.999f;

    // Damage position tracking (smiley plot + likelihood, max 25)
    int damage_positions = 15;

};

} // namespace amber
