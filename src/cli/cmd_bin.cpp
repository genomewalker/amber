// AMBER - cmd_bin2.cpp
// CLI handler for the 'bin2' subcommand (self-contrastive binner)

#include "cli_common.h"
#include "../bin2_config.h"
#include "../bin2/io/graph_archive.h"
#include "../bin2/io/short_unitig_placement.h"
#include <iostream>
#include <string>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <set>

namespace amber {

extern int run_bin2(const Bin2Config& config, GraphArchive* archive = nullptr, ShortUnitigPlacement* auxiliary = nullptr);

static std::string default_sample_label(const std::string& path) {
    std::string stem = std::filesystem::path(path).filename().string();
    if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".bam") == 0) stem.resize(stem.size() - 4);
    return stem;
}

int cmd_bin(int argc, char** argv) {
    Bin2Config config;
    std::string auxiliary_manifest;

    if (argc > 2 && std::string(argv[2]) == "--graph-archive") {
        if (argc != 6 || std::string(argv[4]) != "--output") {
            std::cerr << "Usage: amber bin --graph-archive MANIFEST --output NEW_DIRECTORY\n";
            return 1;
        }
        try {
            GraphArchive archive(argv[3]);
            const std::filesystem::path destination(argv[5]);
            if (destination.has_parent_path()) std::filesystem::create_directories(destination.parent_path());
            if (!std::filesystem::create_directory(destination))
                throw std::runtime_error("replay output must be a new directory");
            return run_bin2(archive.configuration(argv[5]), &archive);
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
            return 1;
        }
    }
    // Parse arguments
    try {
    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: amber bin2 [options]\n\n"
                      << "AMBER contrastive binner (ancient DNA-aware metagenomic binner)\n\n"
                      << "Required:\n"
                      << "  --short-unitig-placement FILE  Place auxiliary short unitigs using a checked competitive-reference manifest\n"
                      << "  --contigs FILE         Input contigs FASTA\n"
                      << "  --bam FILE             BAM file (reads mapped to contigs)\n"
                      << "  --output DIR           Output directory\n\n"
                      << "Co-assembly (multi-sample):\n"
                      << "  --bam FILE             Repeat once per sample (all mapped to the same contigs)\n"
                      << "  --bams FILE            List of BAMs, one per line: path[<TAB>label]\n"
                      << "                         Two or more BAMs enable per-sample coverage and\n"
                      << "                         per-sample damage/length features\n\n"
                      << "Training:\n"
                      << "  --epochs N             Training epochs (default: 100)\n"
                      << "  --batch-size N         Batch size (default: 1024)\n"
                      << "  --lr FLOAT             Learning rate (default: 0.001)\n"
                      << "  --temperature FLOAT    Temperature for InfoNCE (default: 0.1)\n\n"
                      << "Clustering:\n"
                      << "  --k N                  kNN neighbors (default: 100)\n"
                      << "  --partgraph-ratio N    Percentile cutoff for edge pruning (default: 50)\n"
                      << "  --resolution FLOAT     Leiden resolution (default: 5.0)\n"
                      << "  --bandwidth FLOAT      Edge weighting bandwidth (default: 0.2)\n"
                      << "  --seeds FILE           SCG marker seed file (auto-generated if not provided)\n"
                      << "  --random-seed N        Random seed for Leiden clustering (default: 1006)\n"
                      << "  --encoder-seed N       Random seed for encoder initialisation and training (default: 42)\n"
                      << "  --legacy-encoder-init  Pre-fix order: seed Torch only after encoder construction\n"
                      << "  --legacy-encode-scaler Pre-fix inference scaling (view-0 maxima, epsilon inside sqrt)\n"
                      << "  --edge-mismatch-penalty Down-weight clustering edges whose endpoints differ in terminal damage\n"
                      << "                         or TNF (fixed rule, z > 3 per term -> weight x exp(-3); experimental)\n"
                      << "  --logcov-weight W      Append W x per-sample robust log-coverage z / sqrt(S) to the clustering\n"
                      << "                         embedding (>= 2 BAMs; default 0 = off; experimental)\n"
                      << "  --no-l2norm            Disable L2 normalization of embeddings\n\n"
                      << "Encoder:\n"
                      << "  --hidden-dim N         Encoder hidden layer size (default: 2048)\n"
                      << "  --n-layer N            Number of encoder hidden layers (default: 3)\n"
                      << "  --dropout FLOAT        Encoder dropout rate (default: 0.2)\n\n"
                      << "Seed Generation:\n"
                      << "  --hmm FILE             HMM file for seed generation (default: auxiliary/checkm_markers_only.hmm)\n"
                      << "  --hmmsearch PATH       Path to hmmsearch binary (default: hmmsearch)\n"
                      << "  --fraggenescan PATH    Path to FragGeneScan binary (default: FragGeneScan)\n\n"
                      << "Other:\n"
                      << "  --min-length N         Minimum contig length (default: 1001)\n"
                      << "  --min-bin-size N       Minimum bin size in bp (default: 200000)\n"
                      << "  --threads N            Number of threads (default: 16)\n"
                      << "  --cpu                  Force CPU mode (auto-detects GPU by default)\n"
                      << "  -v, --verbose          Verbose output\n\n"
                      << "Graph archive replay: amber bin --graph-archive MANIFEST --output NEW_DIRECTORY\n\n"
                      << "Clustering-only Mode:\n"
                      << "  --embeddings FILE      Load pre-computed embeddings TSV (skip training)\n"
                      << "                         Format: contig_name\\tdim0\\tdim1\\t...\\tdimN\n\n"
                      << "Damage-Aware:\n"
                      << "  --no-damage-infonce    Disable damage-weighted InfoNCE loss (on by default)\n"
                      << "  --damage-lambda FLOAT  Attenuation strength (default: 0.5)\n"
                      << "  --damage-wmin FLOAT    Minimum negative weight (default: 0.5)\n"
                      << "  --damage-push          Damage-mismatched negatives repelled harder (weight 1..1+lambda)\n"
                      << "  --min-read-identity F  Coverage: skip reads with damage-masked identity < F (default: 0 = off)\n"
                      << "  --coverage-weight M    Coverage per placement: all (default), zp (ZP tag weight), primary\n"
                      << "  --damage-curve F[,F]   With --min-read-identity: subtract per-position damage posteriors\n"
                      << "                         (damage_curve.py) instead of the 5-nt mask; one file per --bam, same order\n"
                      << "\n"
                      << "Leiden Restarts:\n"
                      << "  --leiden-restarts N    Seed sweep: run N Leiden restarts, take best SCG score\n"
                      << "                         (default: 25)\n"
                      << "  --stage1-res N         Resolution grid size in Stage 1 (default: 1 = pinned).\n"
                      << "  --encoder-restarts N   Consensus kNN: train N encoders independently,\n"
                      << "                         aggregate kNN edges. (default: 3)\n"
                      << "  --consensus-threshold F  Min co-binning fraction for consensus (default: 0.5)\n"
                      << "  --checkm-hmm FILE      CheckM HMM for seed+quality markers\n"
                      << "                         (default: auxiliary/checkm_markers_only.hmm)\n"
                      << "  --bacteria-ms FILE     CheckM bacteria marker sets (default: scripts/checkm_ms/bacteria.ms)\n"
                      << "  --archaea-ms FILE      CheckM archaea marker sets (default: scripts/checkm_ms/archaea.ms)\n"
                      << "SCG Hard Negative Mining:\n"
                      << "  --no-scg-infonce       Disable SCG hard negative mining in InfoNCE (on by default)\n"
                      << "  --scg-boost FLOAT      Amplification factor for shared-marker pairs (default: 2.0)\n"
                      << "                         2.0 = safe (exp(10) vs exp(5) partition denominator).\n"
                      << "                         >=3.0 can dominate log_Z; not recommended.\n"
                      << "  --scg-supcon           SCG-SupCon: move co-genomic pairs to positive set instead\n"
                      << "                         of treating them as hard negatives (implies --no-scg-infonce)\n"
                      << "Phase 4E Tuning (embedding-outlier contamination eviction):\n"
                      << "  --phase4e-entry-cont F Internal contamination % threshold to attempt Phase 4E\n"
                      << "                         (default: 3.0; ~3% internal ≈ ~6% CheckM2)\n"
                      << "  --phase4e-sigma F      Outlier sigma: contigs with belonging_score <\n"
                      << "                         mean - sigma*std AND dup markers are candidates\n"
                      << "                         (default: 1.0)\n"
                      << "Encoder Regularization:\n"
                      << "  --grad-clip FLOAT      Global gradient norm clip (default: 1.0, 0=disabled)\n"
                      << "  --encoder-ema          Enable EMA of encoder weights for final embeddings\n"
                      << "  --ema-decay FLOAT      EMA decay rate (default: 0.999)\n"
                      << "Damage Profile:\n"
                      << "  --damage-positions N   Terminal positions for smiley plot and likelihood (default: 15, max: 25)\n";
            return 0;
        }
        else if (arg == "--short-unitig-placement" && i + 1 < argc) {
            if (!auxiliary_manifest.empty()) throw std::invalid_argument("duplicate --short-unitig-placement");
            auxiliary_manifest = argv[++i];
        }
        else if (arg == "--contigs" && i + 1 < argc) {
            config.contigs_path = argv[++i];
        }
        else if (arg == "--bam" && i + 1 < argc) {
            config.bam_paths.push_back(argv[++i]);
            config.sample_labels.push_back(default_sample_label(config.bam_paths.back()));
        }
        else if (arg == "--bams" && i + 1 < argc) {
            std::ifstream list(argv[++i]);
            if (!list) {
                std::cerr << "Error: cannot read --bams file " << argv[i] << "\n";
                return 1;
            }
            std::string line;
            while (std::getline(list, line)) {
                while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                auto tab = line.find('\t');
                std::string path = line.substr(0, tab);
                config.bam_paths.push_back(path);
                config.sample_labels.push_back(tab == std::string::npos ? default_sample_label(path)
                                                                        : line.substr(tab + 1));
            }
        }
        else if (arg == "--output" && i + 1 < argc) {
            config.output_dir = argv[++i];
        }
        else if (arg == "--threads" && i + 1 < argc) {
            config.threads = std::stoi(argv[++i]);
        }
        else if (arg == "--min-length" && i + 1 < argc) {
            config.min_length = std::stoi(argv[++i]);
        }
        else if (arg == "--min-bin-size" && i + 1 < argc) {
            config.min_bin_size = std::stoi(argv[++i]);
        }
        else if (arg == "--epochs" && i + 1 < argc) {
            config.epochs = std::stoi(argv[++i]);
        }
        else if (arg == "--batch-size" && i + 1 < argc) {
            config.batch_size = std::stoi(argv[++i]);
        }
        else if (arg == "--lr" && i + 1 < argc) {
            config.learning_rate = std::stof(argv[++i]);
        }
        else if (arg == "--temperature" && i + 1 < argc) {
            config.temperature = std::stof(argv[++i]);
        }
        else if (arg == "--k" && i + 1 < argc) {
            config.k = std::stoi(argv[++i]);
        }
        else if (arg == "--resolution" && i + 1 < argc) {
            config.resolution = std::stof(argv[++i]);
        }
        else if (arg == "--bandwidth" && i + 1 < argc) {
            config.bandwidth = std::stof(argv[++i]);
        }
        else if (arg == "--partgraph-ratio" && i + 1 < argc) {
            config.partgraph_ratio = std::stoi(argv[++i]);
        }
        else if (arg == "--seeds" && i + 1 < argc) {
            config.seed_file = argv[++i];
        }
        else if (arg == "--hmm" && i + 1 < argc) {
            config.hmm_file = argv[++i];
        }
        else if (arg == "--hmmsearch" && i + 1 < argc) {
            config.hmmsearch_path = argv[++i];
        }
        else if (arg == "--fraggenescan" && i + 1 < argc) {
            config.fraggenescan_path = argv[++i];
        }
        else if (arg == "--random-seed" && i + 1 < argc) {
            config.random_seed = std::stoi(argv[++i]);
        }
        else if (arg == "--encoder-seed" && i + 1 < argc) {
            config.encoder_seed = std::stoi(argv[++i]);
        }
        else if (arg == "--legacy-encoder-init") {
            config.legacy_encoder_init = true;
        }
        else if (arg == "--legacy-encode-scaler") {
            config.legacy_encode_scaler = true;
        }
        else if (arg == "--edge-mismatch-penalty") {
            config.edge_mismatch_penalty = true;
        }
        else if (arg == "--logcov-weight" && i + 1 < argc) {
            config.logcov_weight = std::stof(argv[++i]);
        }
        else if (arg == "--no-l2norm") {
            config.l2_normalize = false;
        }
        else if (arg == "-v" || arg == "--verbose") {
            config.verbose = true;
        }
        else if (arg == "--cpu") {
            config.force_cpu = true;
        }
        else if (arg == "--hidden-dim" && i + 1 < argc) {
            config.hidden_dim = std::stoi(argv[++i]);
        }
        else if (arg == "--n-layer" && i + 1 < argc) {
            config.n_layer = std::stoi(argv[++i]);
        }
        else if (arg == "--dropout" && i + 1 < argc) {
            config.dropout = std::stof(argv[++i]);
        }
        else if (arg == "--embeddings" && i + 1 < argc) {
            config.embeddings_file = argv[++i];
        }
        else if (arg == "--no-damage-infonce") {
            config.use_damage_infonce = false;
        }
        else if (arg == "--damage-lambda" && i + 1 < argc) {
            config.damage_lambda = std::stof(argv[++i]);
        }
        else if (arg == "--damage-wmin" && i + 1 < argc) {
            config.damage_wmin = std::stof(argv[++i]);
        }
        else if (arg == "--damage-push") {
            config.damage_push = true;
        }
        else if (arg == "--coverage-weight" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "all") config.coverage_mode = 0;
            else if (m == "zp") config.coverage_mode = 1;
            else if (m == "primary") config.coverage_mode = 2;
            else { std::cerr << "--coverage-weight must be all, zp or primary\n"; return 1; }
        }
        else if (arg == "--min-read-identity" && i + 1 < argc) {
            config.min_read_identity = std::stod(argv[++i]);
        }
        else if (arg == "--damage-curve" && i + 1 < argc) {
            config.damage_curve = argv[++i];
        }
        else if (arg == "--leiden-restarts" && i + 1 < argc) {
            config.n_leiden_restarts = std::stoi(argv[++i]);
        }
        else if (arg == "--encoder-restarts" && i + 1 < argc) {
            config.n_encoder_restarts = std::stoi(argv[++i]);
        }
        else if (arg == "--consensus-threshold" && i + 1 < argc) {
            config.consensus_threshold = std::stof(argv[++i]);
        }
        else if (arg == "--n-views" && i + 1 < argc) {
            config.n_views = std::stoi(argv[++i]);
            if (config.n_views < 2) {
                std::cerr << "Error: --n-views must be >= 2 (got " << config.n_views << ")\n";
                return 1;
            }
        }
        else if (arg == "--checkm-hmm" && i + 1 < argc) {
            config.checkm_hmm_file = argv[++i];
        }
        else if (arg == "--bacteria-ms" && i + 1 < argc) {
            config.bacteria_ms_file = argv[++i];
        }
        else if (arg == "--archaea-ms" && i + 1 < argc) {
            config.archaea_ms_file = argv[++i];
        }
        else if (arg == "--no-scg-infonce") {
            config.use_scg_infonce = false;
        }
        else if (arg == "--scg-boost" && i + 1 < argc) {
            config.scg_boost = std::stof(argv[++i]);
        }
        else if (arg == "--scg-supcon") {
            config.use_scg_supcon = true;
            config.use_scg_infonce = false;  // mutually exclusive
        }
        else if (arg == "--phase4e-entry-cont" && i + 1 < argc) {
            config.phase4e_entry_contamination = std::stof(argv[++i]);
        }
        else if (arg == "--phase4e-sigma" && i + 1 < argc) {
            config.phase4e_sigma_threshold = std::stof(argv[++i]);
        }
        else if (arg == "--grad-clip" && i + 1 < argc) {
            config.grad_clip = std::stof(argv[++i]);
        }
        else if (arg == "--encoder-ema") {
            config.use_ema = true;
        }
        else if (arg == "--ema-decay" && i + 1 < argc) {
            config.ema_decay = std::stof(argv[++i]);
        }
        else if (arg == "--damage-positions" && i + 1 < argc) {
            config.damage_positions = std::stoi(argv[++i]);
            if (config.damage_positions < 1 || config.damage_positions > 25) {
                std::cerr << "ERROR: --damage-positions must be 1..25\n";
                return 1;
            }
        }
        else if (arg.rfind("--", 0) == 0) {
            std::cerr << "Error: unknown flag '" << arg << "'. Run with --help for usage.\n";
            return 1;
        }
    }
    } catch (const std::invalid_argument& e) {
        std::cerr << "Error: invalid numeric argument: " << e.what() << "\n";
        return 1;
    } catch (const std::out_of_range& e) {
        std::cerr << "Error: numeric argument out of range: " << e.what() << "\n";
        return 1;
    }

    // Validate required arguments
    if (config.contigs_path.empty()) {
        std::cerr << "Error: --contigs is required\n";
        return 1;
    }
    if (config.embeddings_file.empty() && config.bam_paths.empty()) {
        std::cerr << "Error: --bam is required (or use --embeddings to skip training)\n";
        return 1;
    }
    if (!config.bam_paths.empty()) config.bam_path = config.bam_paths[0];
    if (config.bam_paths.size() > 1) {
        std::set<std::string> seen;
        for (size_t s = 0; s < config.bam_paths.size(); s++) {
            if (!std::filesystem::exists(config.bam_paths[s])) {
                std::cerr << "Error: BAM not found: " << config.bam_paths[s] << "\n";
                return 1;
            }
            if (!seen.insert(config.sample_labels[s]).second) {
                std::cerr << "Error: duplicate sample label '" << config.sample_labels[s]
                          << "' (give unique labels in the --bams file: path<TAB>label)\n";
                return 1;
            }
        }
    }
    if (config.output_dir.empty()) {
        std::cerr << "Error: --output is required\n";
        return 1;
    }

    if (auxiliary_manifest.empty()) return run_bin2(config);
    if (!config.embeddings_file.empty()) {
        std::cerr << "Short-unitig placement requires the full core binning pipeline.\n";
        return 1;
    }
    try {
        ShortUnitigPlacement auxiliary(auxiliary_manifest, config.contigs_path);
        return run_bin2(config, nullptr, &auxiliary);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}

}  // namespace amber
