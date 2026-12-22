// AMBER - deconvolve.cpp
// Deconvolution command: separates ancient and modern DNA populations

#include "algorithms/genotype_crossfit.h"
#include "algorithms/genotype_calibration.h"
#include "algorithms/damage_likelihood.h"
#include "algorithms/damage_profile.h"
#include "algorithms/strain_deconvolution.h"
#include "algorithms/sequence_utils.h"
#include "util/logger.h"
#include "algorithms/assignment_inputs.h"
#include <amber/config.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <vector>
#include <numeric>
#include <exception>
#include <string>
#include <filesystem>
#include <cmath>
#include <set>
#include <unordered_set>
#include <algorithm>
#include <omp.h>
#include <htslib/hts.h>
#include <htslib/sam.h>
#include <htslib/faidx.h>

namespace amber {

struct DeconvolveConfig {
    std::string contigs_file;
    std::string bam_file;
    std::string output_dir = ".";
    std::string library_type = "ds";
    int min_length = 0;
    int min_mapq = 30;
    int min_baseq = 20;
    int damage_positions = DEFAULT_DAMAGE_POSITIONS;
    int threads = 1;
    int em_iterations = 10;
    double min_ancient_depth = 3.0;
    double min_modern_depth = 2.0;
    bool use_full_likelihood = true;
    bool polish_ancient = true;
    bool verbose = false;

    // Length model options
    bool use_length_model = true;
    double length_weight = 0.5;
    double mode_length_ancient = 0.0;
    double std_length_ancient = 0.0;
    double mode_length_modern = 0.0;
    double std_length_modern = 0.0;

    // Identity model options
    bool use_identity_model = false;
    double identity_weight = 1.0;
    double mode_identity_ancient = 100.0;
    double std_identity_ancient = 2.0;
    double mode_identity_modern = 99.0;
    double std_identity_modern = 0.5;

    // Auto-estimation
    bool auto_estimate_params = true;

    // Prior probability
    double prior_ancient = 0.5;

    // Per-position uncertainty output
    bool write_position_stats = false;

    // Modern read BAM output
    bool write_modern_bam = false;
    double modern_bam_threshold = 0.2;

    // Both read pools (ancient_reads.bam, modern_reads.bam) and strict channels
    bool write_read_pools = false;
    double ancient_bam_threshold = 0.8;
    bool strict_channels = false;
    int consensus_min_depth = 0;
    bool consensus_channel_all = false;
    bool no_harmonize = false;
    bool damage_genotype = false;
    bool joint_genotype = false, independent_damage = false;
    bool oxidation = false;
    int genotype_folds = 10;
    double genotype_posterior = .99;
    std::string interior_veto="off";
    int consensus_mask_ends = 0;
    bool write_consensus_table = false;
    double divergence = 0.0;
    bool shared_background = false;
    bool leave_one_site_out = false;
    bool em_unweighted = false;
    bool fixed_damage = false;
    bool fix_damage_refit = false;
    bool fix_damage_fit = false;
    bool fix_classifier_strand = false;
    bool pair_molecule = false;
    bool pair_ends = false;
    bool loo_prior_fallback = false;
    bool report_loglik = false;
};

static void write_damage_profile(const std::string &filename, const DamageAnalysis &analysis) {
    std::ofstream out(filename);
    out << "contig\tposition\tc_to_t\tg_to_a\ttotal_obs\n";
    for (const auto &[contig, entries] : analysis.profile.per_contig) {
        for (const auto &e : entries) {
            out << contig << "\t" << e.pos << "\t"
                << std::fixed << std::setprecision(4) << e.c_to_t << "\t"
                << e.g_to_a << "\t" << e.total << "\n";
        }
    }
}

static void write_model_summary(const std::string &filename, const DamageAnalysis &analysis) {
    std::ofstream out(filename);
    const auto &gm = analysis.global_model;

    out << "# Bayesian damage model (AMBER)\n";
    out << "library_type\t" << analysis.library_type << "\n";
    out << "p_ancient\t" << std::fixed << std::setprecision(4) << gm.p_ancient << "\n";
    out << "log_bayes_factor\t" << gm.log_bf << "\n";
    out << "evidence_strength\t" << gm.evidence_strength << "\n";
    out << "is_ancient\t" << (gm.is_significant ? "yes" : "no") << "\n";
    out << "classification\t" << gm.significance_reason << "\n";
    out << "total_observations\t" << gm.total_obs << "\n";
    out << "effective_coverage\t" << gm.effective_coverage << "\n";

    out << "\n# Calibrated sequencing error rate (from interior positions)\n";
    out << "error_rate\t" << analysis.calibrated_error_rate << "\n";
    out << "error_rate_ci_lower\t" << (analysis.calibrated_error_rate - 1.96 * analysis.error_rate_se) << "\n";
    out << "error_rate_ci_upper\t" << (analysis.calibrated_error_rate + 1.96 * analysis.error_rate_se) << "\n";

    out << "\n# 5' end curve parameters (C->T deamination)\n";
    out << "amplitude_5p\t" << gm.curve_5p.amplitude << "\n";
    out << "amplitude_5p_ci_lower\t" << std::max(0.0, gm.curve_5p.amplitude - 1.96 * gm.curve_5p.amplitude_se) << "\n";
    out << "amplitude_5p_ci_upper\t" << std::min(1.0, gm.curve_5p.amplitude + 1.96 * gm.curve_5p.amplitude_se) << "\n";
    out << "lambda_5p\t" << gm.curve_5p.lambda << "\n";
    out << "baseline_5p\t" << gm.curve_5p.baseline << "\n";
    out << "concentration_5p\t" << gm.curve_5p.concentration << "\n";

    out << "\n# 3' end curve parameters (G->A deamination)\n";
    out << "amplitude_3p\t" << gm.curve_3p.amplitude << "\n";
    out << "amplitude_3p_ci_lower\t" << std::max(0.0, gm.curve_3p.amplitude - 1.96 * gm.curve_3p.amplitude_se) << "\n";
    out << "amplitude_3p_ci_upper\t" << std::min(1.0, gm.curve_3p.amplitude + 1.96 * gm.curve_3p.amplitude_se) << "\n";
    out << "lambda_3p\t" << gm.curve_3p.lambda << "\n";
    out << "baseline_3p\t" << gm.curve_3p.baseline << "\n";
    out << "concentration_3p\t" << gm.curve_3p.concentration << "\n";

    out << "\n# Per-position posterior statistics (5' end C->T)\n";
    out << "position\tn_opportunities\tn_mismatches\trate\tci_lower\tci_upper\n";
    for (const auto &s : gm.stats_5p) {
        out << s.position << "\t" << s.n_opportunities << "\t" << s.n_mismatches << "\t"
            << std::fixed << std::setprecision(6) << s.rate << "\t" << s.ci_lower << "\t" << s.ci_upper << "\n";
    }

    out << "\n# Per-position posterior statistics (3' end G->A)\n";
    out << "position\tn_opportunities\tn_mismatches\trate\tci_lower\tci_upper\n";
    for (const auto &s : gm.stats_3p) {
        out << s.position << "\t" << s.n_opportunities << "\t" << s.n_mismatches << "\t"
            << std::fixed << std::setprecision(6) << s.rate << "\t" << s.ci_lower << "\t" << s.ci_upper << "\n";
    }
}

static int run_deconvolver_legacy(int argc, char** argv,const profiles::Request* profile_request=nullptr) {
    DeconvolveConfig config;

    // Parse arguments
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--contigs" && i + 1 < argc) {
            config.contigs_file = argv[++i];
        } else if (arg == "--bam" && i + 1 < argc) {
            config.bam_file = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            config.output_dir = argv[++i];
        } else if (arg == "--library-type" && i + 1 < argc) {
            config.library_type = argv[++i];
        } else if (arg == "--min-length" && i + 1 < argc) {
            config.min_length = std::stoi(argv[++i]);
        } else if (arg == "--min-mapq" && i + 1 < argc) {
            config.min_mapq = std::stoi(argv[++i]);
        } else if (arg == "--min-baseq" && i + 1 < argc) {
            config.min_baseq = std::stoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            config.threads = std::stoi(argv[++i]);
        } else if (arg == "-v" || arg == "--verbose") {
            config.verbose = true;
        } else if (arg == "--damage-positions" && i + 1 < argc) {
            config.damage_positions = std::stoi(argv[++i]);
        } else if (arg == "--em-iterations" && i + 1 < argc) {
            config.em_iterations = std::stoi(argv[++i]);
        } else if (arg == "--min-ancient-depth" && i + 1 < argc) {
            config.min_ancient_depth = std::stod(argv[++i]);
        } else if (arg == "--min-modern-depth" && i + 1 < argc) {
            config.min_modern_depth = std::stod(argv[++i]);
        } else if (arg == "--no-full-likelihood") {
            config.use_full_likelihood = false;
        } else if (arg == "--no-polish") {
            config.polish_ancient = false;
        } else if (arg == "--no-length-model") {
            config.use_length_model = false;
        } else if (arg == "--length-weight" && i + 1 < argc) {
            config.length_weight = std::stod(argv[++i]);
        } else if (arg == "--mode-length-ancient" && i + 1 < argc) {
            config.mode_length_ancient = std::stod(argv[++i]);
        } else if (arg == "--std-length-ancient" && i + 1 < argc) {
            config.std_length_ancient = std::stod(argv[++i]);
        } else if (arg == "--mode-length-modern" && i + 1 < argc) {
            config.mode_length_modern = std::stod(argv[++i]);
        } else if (arg == "--std-length-modern" && i + 1 < argc) {
            config.std_length_modern = std::stod(argv[++i]);
        } else if (arg == "--use-identity-model") {
            config.use_identity_model = true;
        } else if (arg == "--identity-weight" && i + 1 < argc) {
            config.identity_weight = std::stod(argv[++i]);
        } else if (arg == "--mode-identity-ancient" && i + 1 < argc) {
            config.mode_identity_ancient = std::stod(argv[++i]);
        } else if (arg == "--std-identity-ancient" && i + 1 < argc) {
            config.std_identity_ancient = std::stod(argv[++i]);
        } else if (arg == "--mode-identity-modern" && i + 1 < argc) {
            config.mode_identity_modern = std::stod(argv[++i]);
        } else if (arg == "--std-identity-modern" && i + 1 < argc) {
            config.std_identity_modern = std::stod(argv[++i]);
        } else if (arg == "--auto-estimate") {
            config.auto_estimate_params = true;
        } else if (arg == "--prior" && i + 1 < argc) {
            config.prior_ancient = std::stod(argv[++i]);
        } else if (arg == "--write-position-stats") {
            config.write_position_stats = true;
        } else if (arg == "--write-consensus-table") {
            config.write_consensus_table=true;
        } else if (arg == "--write-modern-bam") {
            config.write_modern_bam = true;
        } else if (arg == "--modern-bam-threshold" && i + 1 < argc) {
            config.modern_bam_threshold = std::stod(argv[++i]);
        } else if (arg == "--write-read-pools") {
            config.write_read_pools = true;
        } else if (arg == "--ancient-bam-threshold" && i + 1 < argc) {
            config.ancient_bam_threshold = std::stod(argv[++i]);
        } else if (arg == "--strict-channels") {
            config.strict_channels = true;
        } else if (arg == "--consensus-min-depth" && i+1<argc) {
            config.consensus_min_depth=std::stoi(argv[++i]);
            if(config.consensus_min_depth<1){std::cerr<<"Error: --consensus-min-depth must be >=1\n";return 1;}
        } else if (arg == "--consensus-channel" && i+1<argc) {
            if(std::string(argv[++i])!="all"){std::cerr<<"Error: supported opt-in --consensus-channel value is all\n";return 1;}
            config.consensus_channel_all=true;
        } else if (arg == "--consensus-min-post") {
            std::cerr<<"Error: posterior-only C1 calling is not implemented; use the declared strict-majority policy\n";return 1;
        } else if (arg == "--no-harmonize") {
            config.no_harmonize=true;
        } else if (arg == "--independent-damage") {
            config.independent_damage=true;
        } else if (arg == "--joint-genotype") {
            config.joint_genotype=true;
        } else if (arg == "--genotype-oxidation") {
            config.oxidation=true;
        } else if (arg == "--interior-veto" && i+1<argc) {
            config.interior_veto=argv[++i];
            if(config.interior_veto!="off"&&config.interior_veto!="ta"&&config.interior_veto!="raw-ctga")throw std::runtime_error("invalid interior veto scope");
        } else if (arg == "--damage-genotype") {
            config.damage_genotype=true;
        } else if (arg == "--genotype-folds"&&i+1<argc) {
            {std::string value=argv[++i];size_t n=0;config.genotype_folds=std::stoi(value,&n);if(n!=value.size())throw std::runtime_error("invalid genotype folds");}
        } else if (arg == "--genotype-posterior"&&i+1<argc) {
            {std::string value=argv[++i];size_t n=0;config.genotype_posterior=std::stod(value,&n);if(n!=value.size())throw std::runtime_error("invalid genotype posterior");}
        } else if (arg == "--consensus-mask-ends"&&i+1<argc) {
            config.consensus_mask_ends=std::stoi(argv[++i]);
            if(config.consensus_mask_ends<0){std::cerr<<"Error: consensus mask must be >=0\n";return 1;}
        } else if (arg == "--divergence" && i + 1 < argc) {
            config.divergence = std::stod(argv[++i]);
        } else if (arg == "--leave-one-site-out") {
            config.leave_one_site_out = true;
        } else if (arg == "--em-unweighted") {
            config.em_unweighted = true;
        } else if (arg == "--shared-background") {
            config.shared_background = true;
        } else if (arg == "--fixed-damage") {
            config.fixed_damage = true;
        } else if (arg == "--fix-damage-refit") {
            config.fix_damage_refit = true;
        } else if (arg == "--fix-damage-fit") {
            config.fix_damage_fit = true;
        } else if (arg == "--fix-classifier-strand") {
            config.fix_classifier_strand = true;
        } else if (arg == "--pair-molecule") {
            config.pair_molecule = true;
        } else if (arg == "--pair-ends") {
            config.pair_ends = true;config.pair_molecule = true;
        } else if (arg == "--loo-prior-fallback") {
            config.loo_prior_fallback = true;
        } else if (arg == "--report-loglik") {
            config.report_loglik = true;
        } else {
            throw std::runtime_error("unknown option or missing value: " + arg);
        }
    }

    // Validate inputs
    if (config.contigs_file.empty() || config.bam_file.empty()) {
        std::cerr << "Error: --contigs and --bam are required\n";
        return 1;
    }

    if((config.consensus_min_depth>0||config.consensus_channel_all)&&config.leave_one_site_out&&(!config.use_full_likelihood||config.use_identity_model)) {
        std::cerr<<"Error: final channel site exclusion requires full likelihood and identity model disabled\n";return 1;
    }

    // Without an index every contig query returns nothing and all reads go unclassified: refuse to run.
    {
        samFile* sf = sam_open(config.bam_file.c_str(), "r");
        hts_idx_t* idx = sf ? sam_index_load(sf, config.bam_file.c_str()) : nullptr;
        if (!sf || !idx) {
            std::cerr << "Error: cannot open " << config.bam_file << (sf ? " index (.bai/.csi next to the BAM path as given; symlinks need their own index)" : "") << "\n";
            if (idx) hts_idx_destroy(idx);
            if (sf) sam_close(sf);
            return 1;
        }
        hts_idx_destroy(idx);
        sam_close(sf);
    }

    if(config.independent_damage&&!config.damage_genotype)throw std::runtime_error("--independent-damage requires --damage-genotype");
    if(config.joint_genotype&&!config.damage_genotype)throw std::runtime_error("--joint-genotype requires --damage-genotype");
    if(config.interior_veto!="off"&&!config.damage_genotype)throw std::runtime_error("interior veto requires --damage-genotype");
    if(!config.damage_genotype)for(int i=1;i<argc;++i)if(std::string(argv[i])=="--genotype-folds"||std::string(argv[i])=="--genotype-posterior")throw std::runtime_error("genotype options require --damage-genotype");
    if(config.damage_genotype && (!profile_request || !config.pair_ends || !config.fixed_damage ||
       !config.consensus_channel_all || config.consensus_min_depth<3 || config.consensus_mask_ends>0 ||
       !std::isfinite(config.genotype_posterior) || config.genotype_posterior<.99 || config.genotype_posterior>1 ||
       config.genotype_folds<2 || config.genotype_folds>100 || config.library_type!="ds"))
        throw std::runtime_error("--damage-genotype requires assignment mode, --pair-ends, --fixed-damage, ds library, all channel, depth >=3, posterior >=.99, folds 2..100 and no positive end mask");
    if(config.consensus_mask_ends>0&&!config.pair_ends) {
        std::cerr<<"Error: consensus masking requires explicit --pair-ends; it does not implicitly change classification\n";return 1;
    }
    if(config.write_consensus_table&&config.consensus_min_depth==0&&!config.consensus_channel_all) {
        std::cerr<<"Error: --write-consensus-table requires an explicit --consensus-min-depth or --consensus-channel all policy\n";return 1;
    }
    // Validate library type
    if (config.library_type != "ds" && config.library_type != "ss") {
        std::cerr << "Error: --library-type must be 'ds' or 'ss'\n";
        return 1;
    }

    // Create output directory
    std::filesystem::create_directories(config.output_dir);
    omp_set_num_threads(config.threads);

    // Set up logging
    Logger log("deconvolve", VERSION);
    log.console_level = config.verbose ? Verbosity::Verbose : Verbosity::Normal;
    log.open_trace(config.output_dir + "/deconvolve_trace.log");
    log.info("AMBER deconvolve v" + std::string(VERSION) + " starting");

    // Load contigs
    log.info("Loading contigs: " + config.contigs_file);
    std::vector<FASTASequence> contigs;
    FASTAReader reader(config.contigs_file);
    FASTASequence seq;
    std::unordered_set<std::string> contig_filter;

    while (reader.next(seq)) {
        if ((int)seq.sequence.length() >= config.min_length) {
            contigs.push_back(seq);
            contig_filter.insert(seq.id);
        }
    }
    log.info("Loaded " + std::to_string(contigs.size()) + " contigs");

    // Compute damage profile from BAM
    timing::Phase damage_phase("damage_profile");
    DamageAnalysis analysis;
    std::string err;

    log.info("Computing damage profile from BAM");
    DamageComputeConfig dc_config;
    dc_config.min_mapq = config.min_mapq;
    dc_config.min_baseq = config.min_baseq;
    dc_config.max_position = config.damage_positions;
    dc_config.threads = config.threads;
    dc_config.refine_fit = config.fix_damage_fit;
    dc_config.pair_ends = config.pair_ends;
    dc_config.genotype_extraction = config.damage_genotype;
    if(config.damage_genotype && profile_request) {
        dc_config.min_zp = std::stod(profile_request->context.filters.at("min_zp"));
        dc_config.require_zp = true;
    }

    if(profile_request) {
        profiles::Context context=profile_request->context;
        if(context.reference_sha!=sha256_file(config.contigs_file)||context.pool_sha!=sha256_file(config.bam_file))
            throw std::runtime_error("profile reference or filtered pool changed before fitting");
        context.filters["min_mapq"]=std::to_string(config.min_mapq);context.filters["min_baseq"]=std::to_string(config.min_baseq);
        context.filters["min_length"]=std::to_string(config.min_length);context.filters["damage_positions"]=std::to_string(config.damage_positions);
        if(config.damage_genotype) {
            context.filters["genotype_read_filter"]=evidence_filter_identity;
            context.filters["genotype_missing_zp"]=dc_config.require_zp?"reject":"accept";
        }
        context.filters["pair_ends"]=std::to_string(config.pair_ends);context.filters["refine_fit"]=std::to_string(config.fix_damage_fit);context.filters["library_type"]=config.library_type;
        const bool loaded=!profile_request->input.empty();
        if((loaded||profile_request->write)&&!config.fixed_damage)throw std::runtime_error("bound/written library profiles require explicit --fixed-damage");
        if(profile_request->shared_model) {
            analysis=*profile_request->shared_model;
        } else if(loaded) {
            analysis=profiles::load(profile_request->input,profile_request->expected_sha,context);
            log.info("Loaded library damage profile: "+profile_request->expected_sha);
        } else {
            std::map<std::string,const std::string*> refs;for(const auto& contig:contigs)refs.emplace(contig.id,&contig.sequence);
            profiles::validate_md(config.bam_file,refs,config.use_identity_model);
            if(!compute_damage_analysis(config.bam_file,analysis,err,dc_config,&contig_filter))throw std::runtime_error("damage estimation failed: "+err);
        }
        if(profile_request->write)profiles::write(std::filesystem::path(config.output_dir)/"library_damage_profile.tsv",context,analysis,config.damage_genotype);
        std::ofstream origin(std::filesystem::path(config.output_dir)/"model_origin.tsv");origin.exceptions(std::ios::badbit|std::ios::failbit);
        origin<<"origin\t"<<(profile_request->shared_model?"shared_primary:conditional_on_shared_estimation":loaded?"loaded:"+profile_request->expected_sha:"estimated")<<"\nlibrary\t"<<context.library<<"\nsample\t"<<context.sample<<"\nfiltered_pool_sha256\t"<<context.pool_sha<<'\n';origin.close();
    } else if (!compute_damage_analysis(config.bam_file, analysis, err, dc_config, &contig_filter)) {
        log.error("Failed to compute damage profile: " + err);
        return 1;
    }

    damage_phase.stop();
    if(config.oxidation && !config.damage_genotype)throw std::runtime_error("--genotype-oxidation requires --damage-genotype");
    genotypes::Crossfit genotype_fit;
    std::string genotype_rate_policy_sha;
    if(config.damage_genotype) {
        std::set<std::string> names;for(const auto& c:contigs)names.insert(c.id);
        if(profile_request->genotype_fit) {
            genotype_fit=*profile_request->genotype_fit;
            if(config.independent_damage) std::filesystem::copy_file(profile_request->genotype_artifacts/"interior_damage.tsv",std::filesystem::path(config.output_dir)/"interior_damage.tsv",std::filesystem::copy_options::overwrite_existing);
            if(config.oxidation) std::filesystem::copy_file(profile_request->genotype_artifacts/"genotype_oxidation.tsv",std::filesystem::path(config.output_dir)/"genotype_oxidation.tsv",std::filesystem::copy_options::overwrite_existing);
            for(const auto* name:{"genotype_folds.tsv","genotype_training_counts.tsv","genotype_models.tsv","genotype_rank_rates.tsv","genotype_excluded_sites.tsv"})
                std::filesystem::copy_file(profile_request->genotype_artifacts/name,std::filesystem::path(config.output_dir)/name,std::filesystem::copy_options::overwrite_existing);
        } else {
            const auto seed_dir=std::filesystem::path(config.output_dir)/"genotype_seed";
            std::filesystem::create_directories(seed_dir);
            timing::Phase seed_phase("fold_fit");
            const auto seed=genotypes::crossfit(analysis,names,config.genotype_folds,config.fix_damage_fit,seed_dir);
            seed_phase.stop();
            const genotypes::Policy policy{config.consensus_min_depth,config.genotype_posterior,profile_request->genotype_mixed,profile_request->genotype_mixed_depth,profile_request->genotype_minor,config.interior_veto};
            std::map<std::string,OxidationCounts> oxidation;
            auto calibration=config.independent_damage
              ? genotypes::interior_calibration(config.bam_file,seed,dc_config,contig_filter,config.output_dir,config.oxidation?&oxidation:nullptr)
              : genotypes::extract_calibration(config.bam_file,seed,policy,dc_config,contig_filter,config.output_dir,!profile_request->serial_calibration,config.oxidation?&oxidation:nullptr);
            timing::Phase fold_phase("fold_fit");
            genotype_fit=genotypes::crossfit(calibration,names,config.genotype_folds,config.fix_damage_fit,config.output_dir);
            if(config.oxidation) {
                std::ofstream out(std::filesystem::path(config.output_dir)/"genotype_oxidation.tsv");
                out.exceptions(std::ios::badbit|std::ios::failbit);
                out<<"fold\tcell\topportunities\tmismatches\texpected_errors\tsensitivity\trate\n"<<std::setprecision(17);
                for(auto& [fold,model]:genotype_fit.models) {
                    OxidationCounts train{};
                    for(const auto& [name,cells]:oxidation)
                        if(genotype_fit.assignments.at(name)!=fold)
                            for(size_t j=0;j<6;++j) train[j].add(cells[j]);
                    for(size_t j=0;j<6;++j) {
                        auto& c=train[j];model.oxidation_rates[j]=c.rate();
                        out<<fold<<'\t'<<j<<'\t'<<c.opportunities<<'\t'<<c.mismatches<<'\t'<<c.expected_errors<<'\t'<<c.sensitivity<<'\t'<<c.rate()<<'\n';
                    }
                }
            }
            profile_request->genotype_fit=std::make_shared<genotypes::Crossfit>(genotype_fit);
            profile_request->genotype_artifacts=std::filesystem::absolute(config.output_dir);
        }
        const auto rate_sha=sha256_file((std::filesystem::path(config.output_dir)/"genotype_rank_rates.tsv").string());
        std::ostringstream rate_policy;
        rate_policy << std::setprecision(17) << "AMBER_genotype_background_rank25_v2\nmax_exact_rank\t" << genotype_exact_ranks
          << "\nfilter_identity\t" << evidence_filter_identity
          << "\nmin_zp\t" << dc_config.min_zp << "\nmissing_zp\t" << (dc_config.require_zp?"reject":"accept")
          << "\nmin_mapq\t" << config.min_mapq << "\nmin_baseq\t" << config.min_baseq
          << "\nmin_length\t" << config.min_length << "\npair_ends\t" << config.pair_ends
          << "\nbackground_fallback_scope\twhole_end_curve_if_background_n_lt_1000"
          << "\nmin_exact_n\t" << genotype_exact_rank_min_n
          << "\nexclusion_policy\t" << (config.independent_damage?"other_endpoint_families_q30_gt15_min3_80_v1":"frozen_seed_ACGT_changed_or_G5_mixed_keep_N_v2")
          << "\nexcluded_sites_sha256\t" << sha256_file((std::filesystem::path(config.output_dir)/"genotype_excluded_sites.tsv").string())
          << "\nrank_rates_sha256\t" << rate_sha
          << "\nmodels_sha256\t" << sha256_file((std::filesystem::path(config.output_dir)/"genotype_models.tsv").string())
          << "\nfolds\t" << config.genotype_folds << "\nmin_depth\t" << config.consensus_min_depth
          << "\nmin_posterior\t" << config.genotype_posterior << "\ninterior_veto\t" << config.interior_veto
          << "\nmixed\t" << profile_request->genotype_mixed << "\nmixed_depth\t" << profile_request->genotype_mixed_depth
          << "\nminor\t" << profile_request->genotype_minor << '\n';
        if(config.independent_damage)rate_policy<<"interior_counts_sha256\t"<<sha256_file((std::filesystem::path(config.output_dir)/"interior_damage.tsv").string())<<'\n';
        if(config.oxidation)rate_policy<<"oxidation_ct_competing_v1\t"<<sha256_file((std::filesystem::path(config.output_dir)/"genotype_oxidation.tsv").string())<<'\n';
        if (config.joint_genotype)
            rate_policy << "placement_emission\tzp_uniform_background_v1\n"
                        << "library_guard\tindependent_vs_shared_BF_"
                        << genotypes::independent_odds << "\n";
        genotype_rate_policy_sha=sha256_text(rate_policy.str());
        std::filesystem::create_directories(std::filesystem::path(config.output_dir)/"genotype_spool");
        std::ofstream provenance(std::filesystem::path(config.output_dir)/"genotype_provenance.tsv");provenance.exceptions(std::ios::badbit|std::ios::failbit);
        provenance<<"library\t"<<profile_request->context.library<<"\nsample\t"<<profile_request->context.sample
          <<"\nrank_rate_policy_sha256\t"<<genotype_rate_policy_sha<<'\n'<<rate_policy.str()
          <<"\nsource_bam_sha256\t"<<profile_request->context.source_bam_sha<<"\nreference_sha256\t"<<profile_request->context.reference_sha
          <<"\ntraining_pool_sha256\t"<<(profile_request->training_pool_sha.empty()?profile_request->context.pool_sha:profile_request->training_pool_sha)
          <<"\nheldout_training_counts_sha256\t"<<sha256_file((std::filesystem::path(config.output_dir)/"genotype_training_counts.tsv").string())<<"\nprofile_origin\t"<<(profile_request->shared_model?"shared_primary_contig_holdout":profile_request->input.empty()?"estimated_exact_counts":profile_request->expected_sha)<<"\n";
        provenance.close();
    }
    genotypes::binary::Header genotype_header;
    const bool capture_genotype=config.damage_genotype && profile_request->genotype_evidence;
    if(capture_genotype){
      genotype_header.reference_sha=profile_request->context.reference_sha;genotype_header.bam_sha=profile_request->context.pool_sha;
      genotype_header.provenance="library="+profile_request->context.library+";sample="+profile_request->context.sample+";source_bam="+profile_request->context.source_bam_sha+";min_zp="+profile_request->context.filters.at("min_zp");
      genotype_header.provenance+=";rank_rate_policy_sha256="+genotype_rate_policy_sha;
      genotype_header.policy={config.consensus_min_depth,config.genotype_posterior,profile_request->genotype_mixed,profile_request->genotype_mixed_depth,profile_request->genotype_minor,config.interior_veto};
      for(const auto& c:contigs)genotype_header.contigs.push_back({c.id,c.sequence.size()});
    }
    // Fit global Bayesian model
    const auto& gm = analysis.global_model;

    // Determine damage positions to use
    int damage_positions = config.damage_positions;
    if (config.library_type == "ss") {
        damage_positions = std::min(damage_positions, 3);
    }

    // Log damage model
    log.info("Profile: " + std::to_string(analysis.profile.total_positions()) +
             " positions across " + std::to_string(analysis.profile.per_contig.size()) + " contigs");
    log.info("Library type: " + config.library_type);
    if (config.verbose) {
        log.info("Ancient: P=" + std::to_string(gm.p_ancient) +
                 ", amp=" + std::to_string(gm.curve_5p.amplitude * 100) +
                 "%, λ=" + std::to_string(gm.curve_5p.lambda) +
                 ", score=" + std::to_string(gm.log_bf));
    }

    // Write damage profile
    write_damage_profile(config.output_dir + "/damage_profile.tsv", analysis);
    write_model_summary(config.output_dir + "/damage_model.tsv", analysis);

    log.info("Damage-based deconvolution: separating damaged vs undamaged reads");
    log.info("  Full read likelihood: " + std::string(config.use_full_likelihood ? "yes" : "no"));
    log.info("  EM iterations: " + std::to_string(config.em_iterations));
    log.info("  Prior P(ancient): " + std::to_string(config.prior_ancient));
    log.info("  Polish ancient: " + std::string(config.polish_ancient ? "yes" : "no"));

    struct DeconvContigResult {
        DeconvolutionResult deconv;
        std::string contig_name;
    };
    std::vector<DeconvContigResult> results(contigs.size());
    std::vector<std::exception_ptr> contig_errors(contigs.size());
    const auto batch=profile_request?profile_request->batch:nullptr;
    const int batch_half=profile_request?profile_request->batch_half:-1;
    if(batch && batch_half<0)for(auto& halves:batch->results)halves.resize(contigs.size());

    // Initialize output names
    for (size_t ci = 0; ci < contigs.size(); ci++) {
        results[ci].contig_name = contigs[ci].id;
    }

    std::vector<size_t> contig_work(contigs.size());
    std::iota(contig_work.begin(),contig_work.end(),0);
    std::stable_sort(contig_work.begin(),contig_work.end(),[&](size_t a,size_t b){return contigs[a].sequence.size()>contigs[b].sequence.size();});

    // Parallel deconvolution
    #pragma omp parallel num_threads(config.threads)
    {
        samFile *t_sf = sam_open(config.bam_file.c_str(), "r");
        bam_hdr_t *t_hdr = sam_hdr_read(t_sf);
        hts_idx_t *t_idx = sam_index_load(t_sf, config.bam_file.c_str());

        DeconvolutionConfig worker_config;
        worker_config.min_ancient_depth = config.min_ancient_depth;
        worker_config.min_modern_depth = config.min_modern_depth;
        worker_config.min_zp = dc_config.min_zp;
        worker_config.require_zp = dc_config.require_zp;
        worker_config.min_mapq = config.min_mapq;
        worker_config.min_baseq = config.min_baseq;
        worker_config.polish_ancient = config.polish_ancient;
        worker_config.em_iterations = config.em_iterations;
        worker_config.use_full_likelihood = config.use_full_likelihood;
        worker_config.use_length_model = config.use_length_model;
        worker_config.length_weight = config.length_weight;
        worker_config.mode_length_ancient = config.mode_length_ancient;
        worker_config.std_length_ancient = config.std_length_ancient;
        worker_config.mode_length_modern = config.mode_length_modern;
        worker_config.std_length_modern = config.std_length_modern;

        worker_config.use_identity_model = config.use_identity_model;
        worker_config.identity_weight = config.identity_weight;
        worker_config.mode_identity_ancient = config.mode_identity_ancient;
        worker_config.std_identity_ancient = config.std_identity_ancient;
        worker_config.mode_identity_modern = config.mode_identity_modern;
        worker_config.std_identity_modern = config.std_identity_modern;
        worker_config.auto_estimate_params = config.auto_estimate_params;
        worker_config.prior_ancient = config.prior_ancient;
        worker_config.write_position_stats = config.write_position_stats;
        worker_config.write_read_classifications = config.write_modern_bam || config.write_read_pools;
        worker_config.p_modern_hard = config.modern_bam_threshold;
        worker_config.p_ancient_hard = config.ancient_bam_threshold;
        worker_config.strict_channels = config.strict_channels;
        worker_config.consensus_min_depth = config.consensus_min_depth;
        worker_config.consensus_channel_all = config.consensus_channel_all;
        worker_config.no_harmonize = config.no_harmonize;
        worker_config.genotype_policy.interior_veto=config.interior_veto;
        worker_config.genotype_policy.min_depth=config.consensus_min_depth;
        worker_config.genotype_policy.min_posterior=config.genotype_posterior;
        if(profile_request){worker_config.genotype_policy.mixed=profile_request->genotype_mixed;worker_config.genotype_policy.minor=profile_request->genotype_minor;worker_config.genotype_policy.mixed_depth=profile_request->genotype_mixed_depth;}
        worker_config.consensus_mask_ends = config.consensus_mask_ends;
        worker_config.write_consensus_table = config.write_consensus_table;
        worker_config.divergence = config.divergence;
        worker_config.shared_background = config.shared_background;
        worker_config.leave_one_site_out = config.leave_one_site_out;
        worker_config.em_unweighted = config.em_unweighted;
        worker_config.fixed_damage = config.fixed_damage;
        worker_config.fix_damage_refit = config.fix_damage_refit;
        worker_config.fix_damage_fit = config.fix_damage_fit;
        worker_config.fix_classifier_strand = config.fix_classifier_strand;
        worker_config.pair_molecule = config.pair_molecule;
        worker_config.pair_ends = config.pair_ends;
        worker_config.loo_prior_fallback = config.loo_prior_fallback;
        worker_config.report_loglik = config.report_loglik;

        #pragma omp for schedule(dynamic, 1)
        for (size_t work = 0; work < contig_work.size(); work++) {
            const size_t ci=contig_work[work];
            try {
            if(batch && batch_half>=0) {
                if(!batch->results[batch_half].at(ci))throw std::runtime_error("missing batched half contig");
                results[ci].deconv=std::move(*batch->results[batch_half][ci]);
                batch->results[batch_half][ci].reset();
                continue;
            }
            auto deconv_config=worker_config;
            if(config.damage_genotype) {
                deconv_config.genotype_binary_header=capture_genotype?&genotype_header:nullptr;deconv_config.genotype_contig_index=ci;
                deconv_config.joint_genotype=config.joint_genotype;
                deconv_config.genotype_model=&genotype_fit.models.at(genotype_fit.assignments.at(contigs[ci].id));
                deconv_config.genotype_spool=(std::filesystem::path(config.output_dir)/"genotype_spool"/(sha256_text(contigs[ci].id)+".tsv")).string();
            }
            auto fanout=[&](const std::vector<bam1_t*>& reads) {
              if(!batch)return;
              timing::Phase phase("g7_halves");
              std::array<std::vector<bam1_t*>,2> partition;
              for(auto* read:reads)partition[halves::rank(batch->seed,batch->library,halves::molecule_id(bam_get_qname(read)))&1].push_back(read);
              for(int h=0;h<2;++h) {
                auto half_config=deconv_config;
                auto header=genotype_header;header.bam_sha=batch->pool_sha[h];
                half_config.genotype_binary_header=capture_genotype?&header:nullptr;
                std::filesystem::create_directories(batch->directories[h]/"genotype_spool");
                half_config.genotype_spool=(batch->directories[h]/"genotype_spool"/(sha256_text(contigs[ci].id)+".tsv")).string();
                batch->results[h][ci]=std::make_shared<DeconvolutionResult>(deconvolve_contig(
                  contigs[ci].sequence,contigs[ci].id,t_sf,t_hdr,t_idx,gm,half_config,&partition[h]));
              }
            };
            results[ci].deconv = deconvolve_contig(
                contigs[ci].sequence,
                contigs[ci].id,
                t_sf, t_hdr, t_idx,
                gm,
                deconv_config,nullptr,batch?std::function<void(const std::vector<bam1_t*>&)>(fanout):std::function<void(const std::vector<bam1_t*>&)>{}
            );
            } catch(...) {contig_errors[ci]=std::current_exception();}
        }

        hts_idx_destroy(t_idx);
        bam_hdr_destroy(t_hdr);
        sam_close(t_sf);
    }

    timing::Phase output_phase("reports");
    for(size_t ci=0;ci<contigs.size();++ci) {
        if(contig_errors[ci])std::rethrow_exception(contig_errors[ci]);
        std::cerr<<results[ci].deconv.diagnostic_trace;
    }

    // Write read pools (second pass over the input): modern_reads.bam (p_ancient <= modern threshold) with
    // --write-modern-bam or --write-read-pools; ancient_reads.bam (p_ancient >= ancient threshold) with --write-read-pools.
    // A name classified on any processed contig selects all of that read's records.
    if (config.write_modern_bam || config.write_read_pools) {
        std::unordered_set<std::string> modern_qnames, ancient_qnames;
        for (size_t ci = 0; ci < results.size(); ci++) {
            for (const auto& qn : results[ci].deconv.modern_read_names) modern_qnames.insert(qn);
            for (const auto& qn : results[ci].deconv.ancient_read_names) ancient_qnames.insert(qn);
        }
        log.info("Read pools: modern (p_ancient <= " + std::to_string(config.modern_bam_threshold) + ") " +
                 std::to_string(modern_qnames.size()) + " names, ancient (p_ancient >= " +
                 std::to_string(config.ancient_bam_threshold) + ") " + std::to_string(ancient_qnames.size()) + " names");

        samFile *in_sf = sam_open(config.bam_file.c_str(), "r");
        if (!in_sf) {
          std::cerr << "Error: cannot open read pool input\n";
          return 1;
        }
        bam_hdr_t *in_hdr = sam_hdr_read(in_sf);
        if (!in_hdr) {
          sam_close(in_sf);
          std::cerr << "Error: cannot read pool header\n";
          return 1;
        }
        samFile *mod_sf =
            sam_open((config.output_dir + "/modern_reads.bam").c_str(), "wb");
        samFile *anc_sf =
            config.write_read_pools
                ? sam_open((config.output_dir + "/ancient_reads.bam").c_str(),
                           "wb")
                : nullptr;
        if (!mod_sf || (config.write_read_pools && !anc_sf)) {
          std::cerr << "Error: cannot open read pool output\n";
          return 1;
        }
        if (sam_hdr_write(mod_sf, in_hdr) < 0 ||
            (anc_sf && sam_hdr_write(anc_sf, in_hdr) < 0)) {
          std::cerr << "Error: cannot write read pool BAMs in "
                    << config.output_dir << "\n";
          return 1;
        }
        bam1_t *b2 = bam_init1();
        size_t n_mod = 0, n_anc = 0;
        int pool_read_status;
        while ((pool_read_status = sam_read1(in_sf, in_hdr, b2)) >= 0) {
          const std::string qn(bam_get_qname(b2));
          if (modern_qnames.count(qn)) {
            if (sam_write1(mod_sf, in_hdr, b2) < 0) {
              std::cerr << "Error: cannot write modern read pool\n";
              return 1;
            }
            n_mod++;
          } else if (anc_sf && ancient_qnames.count(qn)) {
            if (sam_write1(anc_sf, in_hdr, b2) < 0) {
              std::cerr << "Error: cannot write ancient read pool\n";
              return 1;
            }
            n_anc++;
          }
        }
        bam_destroy1(b2);
        bam_hdr_destroy(in_hdr);
        const int input_close = sam_close(in_sf),
                  modern_close = sam_close(mod_sf);
        const int ancient_close = anc_sf ? sam_close(anc_sf) : 0;
        if (pool_read_status < -1 || input_close < 0 || modern_close < 0 ||
            ancient_close < 0) {
          std::cerr << "Error: cannot finish read pool BAM I/O\n";
          return 1;
        }
        log.metric("Modern pool records written", (int)n_mod);
        if (config.write_read_pools)
          log.metric("Ancient pool records written", (int)n_anc);
    }

    // Write results
    std::ofstream ancient_out(config.output_dir + "/ancient_consensus.fa");
    std::ofstream modern_out(config.output_dir + "/modern_consensus.fa");
    std::ofstream stats_out(config.output_dir + "/deconvolution_stats.tsv");
    std::ofstream all_out,policy_out,harmonization_out;
    std::ofstream consensus_table_out;
    std::unique_ptr<genotypes::binary::Writer> genotype_output;
    if(capture_genotype)genotype_output=std::make_unique<genotypes::binary::Writer>(std::filesystem::path(config.output_dir)/"genotype_evidence.bin",genotype_header);
    if(config.write_consensus_table) {
        consensus_table_out.open(config.output_dir+"/consensus_table.tsv");
        if(!consensus_table_out){std::cerr<<"Error: cannot write consensus_table.tsv\n";return 1;}
        if(capture_genotype)genotypes::write_locator(consensus_table_out,std::filesystem::path(config.output_dir)/"consensus_table.tsv",std::filesystem::path(config.output_dir)/"genotype_evidence.bin",genotype_header);
        if(config.damage_genotype){genotypes::write_policy(consensus_table_out,{config.consensus_min_depth,config.genotype_posterior,profile_request->genotype_mixed,profile_request->genotype_mixed_depth,profile_request->genotype_minor,config.interior_veto});genotypes::write_header(consensus_table_out);}
        else write_consensus_table_header(consensus_table_out);
        consensus_table_out<<"# min_depth="<<(config.consensus_min_depth>0?config.consensus_min_depth:3)
            <<" min_baseq="<<config.min_baseq<<" ancient_threshold="<<config.ancient_bam_threshold
            <<" modern_threshold="<<config.modern_bam_threshold<<" mask_K="<<config.consensus_mask_ends<<"\n";
        if(!config.shared_background)consensus_table_out<<"# WARNING: ancient/modern channel selection without shared background may be genotype-dependent; all-library counts are separate\n";
    }
    std::ofstream mask_stats;
    if(config.consensus_mask_ends>0) {
        mask_stats.open(config.output_dir+"/consensus_mask_stats.tsv");
        mask_stats<<"contig\tmask_K\tmasked_only_positions\n";
    }
    if(config.no_harmonize) {
        harmonization_out.open(config.output_dir+"/harmonization_skipped.tsv");
        harmonization_out<<"contig\tpos\tancient_base\tmodern_base\n";
    }
    if(config.consensus_channel_all)all_out.open(config.output_dir+"/all_consensus.fa");
    if(config.consensus_min_depth>0||config.consensus_channel_all) {
        policy_out.open(config.output_dir+"/consensus_policy.tsv");
        policy_out<<"# confidence-conditioned channel depth; all-library votes unweighted; no fallback\n";
        if(!config.shared_background)policy_out<<"# WARNING: channel selection without shared background can be genotype-dependent\n";
        policy_out<<"contig\tmin_molecule_depth\tancient_N\tmodern_N\tall_N\tall_enabled\n";
    }

    std::ofstream pos_stats_out, mask_out;
    if (config.write_position_stats) {
        pos_stats_out.open(config.output_dir + "/position_stats.tsv");
        if(config.consensus_min_depth>0||config.consensus_channel_all)
            pos_stats_out<<"# C1 majority calls: genotype posteriors unavailable (NaN); depths are weighted eligible support\n";
        pos_stats_out << "contig\tpos\tancient_base\tmodern_base\t"
                         "post_anc\tpost_mod\teff_depth_anc\teff_depth_mod\t"
                         "p_diff\tflags\n";
        mask_out.open(config.output_dir + "/high_confidence_mask.bed");
    }

    stats_out << "contig\tlength\ttotal_reads\tancient_reads\tmodern_reads\t"
              << "ancient_fraction\tmean_p_ancient\tclassification_confidence\t"
              << "positions_both\tpositions_ancient_only\tpositions_modern_only\t"
              << "ancient_modern_diffs\tancient_ct_corr\tancient_ga_corr\t"
              << "f_undamaged\tf_damaged\tf_undamaged_se\tf_undamaged_ci_lower\tf_undamaged_ci_upper\t"
              << "f_expected\tf_observed\tf_undamaged_moment";
    if(config.pair_ends)stats_out << "\tmerged_molecules\tpair_molecules\tsingle_molecules\t"
        "merged_ancient\tpair_ancient\tsingle_ancient\tmerged_modern\tpair_modern\tsingle_modern\t"
        "dropped_alignment_records\tsingle_nolen_ancient\tsingle_nolen_modern\tsingle_nolen_ambiguous";
    stats_out << "\n";

    size_t total_ancient = 0, total_modern = 0, total_diffs = 0;
    size_t total_ct_corr = 0, total_ga_corr = 0;

    // Smiley plot data accumulators
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_anc_t_5p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_anc_tc_5p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_anc_a_3p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_anc_ag_3p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_mod_t_5p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_mod_tc_5p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_mod_a_3p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_mod_ag_3p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_amb_t_5p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_amb_tc_5p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_amb_a_3p = {};
    std::array<int64_t, DeconvolutionResult::SMILEY_MAX_POS> smiley_amb_ag_3p = {};

    // Probability histogram accumulators
    std::array<int64_t, DeconvolutionResult::HIST_BINS> p_ancient_hist = {};
    std::array<int64_t, DeconvolutionResult::HIST_BINS> p_damaged_hist = {};
    std::array<int64_t, DeconvolutionResult::HIST_BINS> p_length_hist = {};

    // Read length histogram accumulators by classification
    std::array<int64_t, DeconvolutionResult::LENGTH_BINS> length_hist_ancient = {};
    std::array<int64_t, DeconvolutionResult::LENGTH_BINS> length_hist_modern = {};
    std::array<int64_t, DeconvolutionResult::LENGTH_BINS> length_hist_ambiguous = {};

    for (size_t ci = 0; ci < contigs.size(); ci++) {
        const auto& dr = results[ci].deconv;
        const auto& name = results[ci].contig_name;

        // Write ancient consensus
        ancient_out << ">" << name << "\n";
        for (size_t i = 0; i < dr.ancient_consensus.length(); i += 80) {
            ancient_out << dr.ancient_consensus.substr(i, 80) << "\n";
        }

        // Write modern consensus
        modern_out << ">" << name << "\n";
        for (size_t i = 0; i < dr.modern_consensus.length(); i += 80) {
            modern_out << dr.modern_consensus.substr(i, 80) << "\n";
        }

        // Write stats
        if(genotype_output){
          if(!dr.genotype_binary_spool.empty()){timing::Phase phase("evidence_write");genotypes::binary::Reader input(dr.genotype_binary_spool);if(genotypes::binary::encode(input.metadata())!=genotypes::binary::encode(genotype_header))throw std::runtime_error("binary spool metadata mismatch");for(size_t i=0;i<input.index().size();++i)genotype_output->copy(input.index()[i],input.raw(i));std::filesystem::remove(dr.genotype_binary_spool);}
          else for(uint32_t pos=0;pos<contigs[ci].sequence.size();++pos)genotype_output->append({uint32_t(ci),pos,{}});
        }
        if(config.write_consensus_table) {
            std::ifstream evidence(dr.genotype_spool);
            for(const auto& row:dr.consensus_table) {
                if(!config.damage_genotype){write_consensus_table_row(consensus_table_out,name,row);continue;}
                std::string extra=".\t.\t.\t.\t.\t.\t.\t.\t.\t.\t.\t.\t.\t.\t.";
                if(row.channel==2) {
                    if(!dr.genotype_spool.empty()) {if(!std::getline(evidence,extra))throw std::runtime_error("truncated genotype spool");}
                    else {genotypes::Evidence e;e.enabled=true;e.reference=contigs[ci].sequence[row.pos];extra=genotypes::extra(e,genotypes::call_site(e,genotypes::Policy{}));}
                }
                genotypes::write_row(consensus_table_out,name,row,extra);
            }
            if(!dr.genotype_spool.empty()){std::string surplus;if(std::getline(evidence,surplus))throw std::runtime_error("extra genotype spool rows");evidence.close();std::filesystem::remove(dr.genotype_spool);}
        }
        if(config.consensus_mask_ends>0)mask_stats<<name<<"\t"<<config.consensus_mask_ends<<"\t"<<dr.consensus_masked_only<<"\n";
        if(config.no_harmonize)for(const auto&s:dr.harmonization_skipped)
            harmonization_out<<name<<"\t"<<s.pos+1<<"\t"<<s.ancient<<"\t"<<s.modern<<"\n";
        if(config.consensus_channel_all) {
            all_out<<">"<<name<<"\n";
            for(size_t i=0;i<dr.all_consensus.size();i+=80)all_out<<dr.all_consensus.substr(i,80)<<"\n";
        }
        if(config.consensus_min_depth>0||config.consensus_channel_all)
            policy_out<<name<<"\t"<<(config.consensus_min_depth>0?config.consensus_min_depth:3)<<"\t"
                <<dr.consensus_n[0]<<"\t"<<dr.consensus_n[1]<<"\t"<<dr.consensus_n[2]<<"\t"<<config.consensus_channel_all<<"\n";
        stats_out << name << "\t" << contigs[ci].sequence.length() << "\t"
                  << dr.total_reads << "\t" << dr.ancient_reads_hard << "\t"
                  << dr.modern_reads_hard << "\t"
                  << std::fixed << std::setprecision(4) << dr.ancient_fraction << "\t"
                  << dr.mean_p_ancient << "\t" << dr.classification_confidence << "\t"
                  << dr.positions_both_called << "\t" << dr.positions_ancient_only << "\t"
                  << dr.positions_modern_only << "\t" << dr.ancient_modern_differences << "\t"
                  << dr.ancient_ct_corrections << "\t" << dr.ancient_ga_corrections << "\t"
                  << dr.f_undamaged << "\t" << dr.f_damaged << "\t" << dr.f_undamaged_se << "\t"
                  << dr.f_undamaged_ci_lower << "\t" << dr.f_undamaged_ci_upper << "\t"
                  << dr.f_expected_detection << "\t" << dr.f_observed_detection << "\t"
                  << dr.f_undamaged_moment;
        if(config.pair_ends) {
            for(auto n:dr.route_molecules)stats_out<<"\t"<<n;
            for(auto n:dr.route_ancient)stats_out<<"\t"<<n;
            for(auto n:dr.route_modern)stats_out<<"\t"<<n;
            stats_out<<"\t"<<dr.dropped_placements;
            for(auto n:dr.single_nolen)stats_out<<"\t"<<n;
        }
        stats_out<<"\n";

        total_ancient += dr.ancient_reads_hard;
        total_modern += dr.modern_reads_hard;
        total_diffs += dr.ancient_modern_differences;
        total_ct_corr += dr.ancient_ct_corrections;
        total_ga_corr += dr.ancient_ga_corrections;

        if (config.write_position_stats) {
            for (const auto& ps : dr.position_stats) {
                bool anc_fb = ps.flags & 1, mod_fb = (ps.flags >> 1) & 1;
                pos_stats_out << name << "\t" << (ps.pos + 1) << "\t"
                              << ps.ancient_base << "\t" << ps.modern_base << "\t"
                              << std::fixed << std::setprecision(4)
                              << ps.post_anc << "\t" << ps.post_mod << "\t"
                              << ps.eff_depth_anc << "\t" << ps.eff_depth_mod << "\t"
                              << ps.p_diff << "\t"
                              << (int)ps.flags << "\n";
                if (ps.ancient_base != ps.modern_base && (anc_fb || mod_fb || ps.p_diff < 0.5f)) {
                    mask_out << name << "\t" << ps.pos << "\t" << (ps.pos + 1) << "\n";
                }
            }
        }

        // Accumulate smiley data
        for (int d = 0; d < DeconvolutionResult::SMILEY_MAX_POS; d++) {
            smiley_anc_t_5p[d] += dr.anc_t_5p[d];
            smiley_anc_tc_5p[d] += dr.anc_tc_5p[d];
            smiley_anc_a_3p[d] += dr.anc_a_3p[d];
            smiley_anc_ag_3p[d] += dr.anc_ag_3p[d];
            smiley_mod_t_5p[d] += dr.mod_t_5p[d];
            smiley_mod_tc_5p[d] += dr.mod_tc_5p[d];
            smiley_mod_a_3p[d] += dr.mod_a_3p[d];
            smiley_mod_ag_3p[d] += dr.mod_ag_3p[d];
            smiley_amb_t_5p[d] += dr.amb_t_5p[d];
            smiley_amb_tc_5p[d] += dr.amb_tc_5p[d];
            smiley_amb_a_3p[d] += dr.amb_a_3p[d];
            smiley_amb_ag_3p[d] += dr.amb_ag_3p[d];
        }

        // Accumulate probability histograms
        for (int b = 0; b < DeconvolutionResult::HIST_BINS; b++) {
            p_ancient_hist[b] += dr.p_ancient_hist[b];
            p_damaged_hist[b] += dr.p_damaged_hist[b];
            p_length_hist[b] += dr.p_length_hist[b];
        }

        // Accumulate read length histograms
        for (int b = 0; b < DeconvolutionResult::LENGTH_BINS; b++) {
            length_hist_ancient[b] += dr.length_hist_ancient[b];
            length_hist_modern[b] += dr.length_hist_modern[b];
            length_hist_ambiguous[b] += dr.length_hist_ambiguous[b];
        }
    }

    // Compute weighted mean fragment lengths from per-class histograms
    auto hist_mean_std = [](const auto& hist, int n_bins, double bin_width) -> std::pair<double, double> {
        double sum = 0.0, sum_sq = 0.0, count = 0.0;
        for (int b = 0; b < n_bins; b++) {
            double len = (b + 0.5) * bin_width;
            double n = static_cast<double>(hist[b]);
            sum    += n * len;
            sum_sq += n * len * len;
            count  += n;
        }
        if (count < 1.0) return {0.0, 0.0};
        double mean = sum / count;
        double var  = sum_sq / count - mean * mean;
        return {mean, std::sqrt(std::max(0.0, var))};
    };
    auto [frag_mean_ancient, frag_std_ancient] =
        hist_mean_std(length_hist_ancient,   DeconvolutionResult::LENGTH_BINS, 5.0);
    auto [frag_mean_modern,  frag_std_modern] =
        hist_mean_std(length_hist_modern,    DeconvolutionResult::LENGTH_BINS, 5.0);
    auto [frag_mean_ambig,   frag_std_ambig] =
        hist_mean_std(length_hist_ambiguous, DeconvolutionResult::LENGTH_BINS, 5.0);

    // Write smiley plot data
    std::ofstream smiley_out(config.output_dir + "/smiley_data.tsv");
    smiley_out << "pos\tanc_5p\tanc_3p\tmod_5p\tmod_3p\tamb_5p\tamb_3p\t"
               << "anc_t_5p\tanc_tc_5p\tanc_a_3p\tanc_ag_3p\t"
               << "mod_t_5p\tmod_tc_5p\tmod_a_3p\tmod_ag_3p\t"
               << "amb_t_5p\tamb_tc_5p\tamb_a_3p\tamb_ag_3p\n";
    for (int d = 0; d < DeconvolutionResult::SMILEY_MAX_POS; d++) {
        auto ratio = [](int64_t num, int64_t denom) {
            return denom > 0 ? double(num) / denom : 0.5;
        };

        smiley_out << (d + 1) << "\t"
                   << ratio(smiley_anc_t_5p[d], smiley_anc_tc_5p[d]) << "\t"
                   << ratio(smiley_anc_a_3p[d], smiley_anc_ag_3p[d]) << "\t"
                   << ratio(smiley_mod_t_5p[d], smiley_mod_tc_5p[d]) << "\t"
                   << ratio(smiley_mod_a_3p[d], smiley_mod_ag_3p[d]) << "\t"
                   << ratio(smiley_amb_t_5p[d], smiley_amb_tc_5p[d]) << "\t"
                   << ratio(smiley_amb_a_3p[d], smiley_amb_ag_3p[d]) << "\t"
                   << smiley_anc_t_5p[d] << "\t" << smiley_anc_tc_5p[d] << "\t"
                   << smiley_anc_a_3p[d] << "\t" << smiley_anc_ag_3p[d] << "\t"
                   << smiley_mod_t_5p[d] << "\t" << smiley_mod_tc_5p[d] << "\t"
                   << smiley_mod_a_3p[d] << "\t" << smiley_mod_ag_3p[d] << "\t"
                   << smiley_amb_t_5p[d] << "\t" << smiley_amb_tc_5p[d] << "\t"
                   << smiley_amb_a_3p[d] << "\t" << smiley_amb_ag_3p[d] << "\n";
    }
    smiley_out.close();

    // Write probability histograms
    std::ofstream hist_out(config.output_dir + "/p_ancient_histogram.tsv");
    hist_out << "bin_start\tbin_end\tp_combined\tp_damaged\tp_length\n";
    for (int b = 0; b < DeconvolutionResult::HIST_BINS; b++) {
        double bin_start = b * 0.05;
        double bin_end = (b + 1) * 0.05;
        hist_out << std::fixed << std::setprecision(2)
                 << bin_start << "\t" << bin_end << "\t"
                 << p_ancient_hist[b] << "\t"
                 << p_damaged_hist[b] << "\t"
                 << p_length_hist[b] << "\n";
    }
    hist_out.close();

    // Write read length histograms
    std::ofstream len_hist_out(config.output_dir + "/read_length_histogram.tsv");
    len_hist_out << "length_min\tlength_max\tancient\tmodern\tambiguous\n";
    for (int b = 0; b < DeconvolutionResult::LENGTH_BINS; b++) {
        int len_min = b * 5;
        int len_max = (b + 1) * 5;
        len_hist_out << len_min << "\t" << len_max << "\t"
                     << length_hist_ancient[b] << "\t"
                     << length_hist_modern[b] << "\t"
                     << length_hist_ambiguous[b] << "\n";
    }
    len_hist_out.close();

    // Compute dynamic thresholds from p_ancient histogram
    auto [dyn_modern, dyn_ancient] = compute_dynamic_thresholds(p_ancient_hist);

    // Count reads using dynamic thresholds
    int64_t dyn_ancient_count = 0, dyn_modern_count = 0, dyn_ambiguous_count = 0;
    for (int b = 0; b < DeconvolutionResult::HIST_BINS; b++) {
        double bin_mid = (b + 0.5) * 0.05;
        if (bin_mid >= dyn_ancient) {
            dyn_ancient_count += p_ancient_hist[b];
        } else if (bin_mid <= dyn_modern) {
            dyn_modern_count += p_ancient_hist[b];
        } else {
            dyn_ambiguous_count += p_ancient_hist[b];
        }
    }

    if(genotype_output)genotype_output->close();
    // Write dynamic thresholds to file
    std::ofstream thresh_out(config.output_dir + "/dynamic_thresholds.tsv");
    thresh_out << "parameter\tvalue\n";
    thresh_out << "modern_threshold\t" << std::fixed << std::setprecision(3) << dyn_modern << "\n";
    thresh_out << "ancient_threshold\t" << dyn_ancient << "\n";
    thresh_out << "modern_reads\t" << dyn_modern_count << "\n";
    thresh_out << "ancient_reads\t" << dyn_ancient_count << "\n";
    thresh_out << "ambiguous_reads\t" << dyn_ambiguous_count << "\n";
    thresh_out.close();

    // Summary
    log.section("Summary");
    log.metric("Total contigs", (int)contigs.size());
    log.metric("Ancient reads (p >= 0.8)", (int)total_ancient);
    log.metric("Modern reads (p <= 0.2)", (int)total_modern);
    log.info("Dynamic thresholds (from p_ancient distribution):");
    log.metric("  Modern threshold", dyn_modern);
    log.metric("  Ancient threshold", dyn_ancient);
    log.metric("  Ancient reads (dynamic)", (int)dyn_ancient_count);
    log.metric("  Modern reads (dynamic)", (int)dyn_modern_count);
    log.metric("  Ambiguous reads (dynamic)", (int)dyn_ambiguous_count);
    log.metric("Positions where ancient != modern", (int)total_diffs);
    log.info("Fragment length (mean ± std):");
    log.info("  Ancient: " + std::to_string(frag_mean_ancient).substr(0,5)
             + " ± " + std::to_string(frag_std_ancient).substr(0,5) + " bp");
    log.info("  Modern:  " + std::to_string(frag_mean_modern).substr(0,5)
             + " ± " + std::to_string(frag_std_modern).substr(0,5) + " bp");
    log.info("  Ambiguous: " + std::to_string(frag_mean_ambig).substr(0,5)
             + " ± " + std::to_string(frag_std_ambig).substr(0,5) + " bp");
    if (config.polish_ancient) {
        log.metric("Ancient C->T corrections", (int)total_ct_corr);
        log.metric("Ancient G->A corrections", (int)total_ga_corr);
    }
    log.info("Output: " + config.output_dir + "/ancient_consensus.fa");
    log.info("Output: " + config.output_dir + "/modern_consensus.fa");
    log.info("Output: " + config.output_dir + "/smiley_data.tsv");

    return 0;
}

int run_deconvolver(int argc, char **argv) {
  try {
    std::vector<std::string> args;
    bool assignment_mode = false;
    for (int i = 1; i < argc; ++i) {
      args.emplace_back(argv[i]);
      const auto &a = args.back();
      assignment_mode |=
          a == "--bam-list" || a == "--min-zp" || a == "--zp-ladder" ||
          a == "--library-id" || a == "--sample-id" || a == "--mixed-mask" ||
          a == "--replicate-report" || a == "--replicate-min-shared" ||
          a == "--replicate-max-discordance" || a == "--replicate-samples" || a=="--damage-profile" || a=="--damage-profile-sha256" || a=="--write-damage-profile" || a=="--split-halves";
    }
    const std::set<std::string> known = {"--write-damage-profile","--replicate-report",
                                         "--ancient-bam-threshold",
                                         "--auto-estimate",
                                         "--bam",
                                         "--bam-list",
                                         "--consensus-channel",
                                         "--joint-genotype", "--independent-damage", "--terminal-recovery", "--genotype-oxidation", "--damage-genotype", "--genotype-folds", "--genotype-posterior", "--interior-veto",
                                         "--consensus-mask-ends",
                                         "--consensus-min-depth",
                                         "--consensus-min-post",
                                         "--contigs",
                                         "--damage-positions",
                                         "--divergence",
                                         "--em-iterations",
                                         "--em-unweighted",
                                         "--fix-classifier-strand",
                                         "--fix-damage-fit",
                                         "--fix-damage-refit",
                                         "--fixed-damage",
                                         "--identity-weight",
                                         "--leave-one-site-out",
                                         "--length-weight",
                                         "--library-id",
                                         "--library-type",
                                         "--loo-prior-fallback",
                                         "--min-ancient-depth",
                                         "--min-baseq",
                                         "--min-length",
                                         "--min-mapq",
                                         "--min-modern-depth",
                                         "--min-zp", "--split-halves", "--damage-profile", "--damage-profile-sha256",
                                         "--mixed-mask",
                                         "--replicate-max-discordance",
                                         "--replicate-min-shared",
                                         "--replicate-samples",
                                         "--mode-identity-ancient",
                                         "--mode-identity-modern",
                                         "--mode-length-ancient",
                                         "--mode-length-modern",
                                         "--modern-bam-threshold",
                                         "--no-full-likelihood",
                                         "--no-harmonize",
                                         "--no-length-model",
                                         "--no-polish",
                                         "--output",
                                         "--pair-ends",
                                         "--pair-molecule",
                                         "--prior",
                                         "--report-loglik",
                                         "--sample-id",
                                         "--shared-background",
                                         "--std-identity-ancient",
                                         "--std-identity-modern",
                                         "--std-length-ancient",
                                         "--std-length-modern",
                                         "--strict-channels",
                                         "--g1-separate-pass",
                                         "--phase-timers",
                                         "--threads",
                                         "--use-identity-model",
                                         "--verbose",
                                         "--write-consensus-table",
                                         "--write-modern-bam",
                                         "--write-position-stats",
                                         "--write-read-pools",
                                         "--zp-ladder",
                                         "-v"};
    const std::set<std::string> takes_value = {"--ancient-bam-threshold",
                                               "--bam",
                                               "--bam-list",
                                               "--consensus-channel",
                                               "--genotype-folds", "--genotype-posterior", "--interior-veto",
                                               "--consensus-mask-ends",
                                               "--consensus-min-depth",
                                               "--contigs",
                                               "--damage-positions",
                                               "--divergence",
                                               "--em-iterations",
                                               "--identity-weight",
                                               "--length-weight",
                                               "--library-id",
                                               "--library-type",
                                               "--min-ancient-depth",
                                               "--min-baseq",
                                               "--min-length",
                                               "--min-mapq",
                                               "--min-modern-depth",
                                               "--min-zp", "--split-halves", "--damage-profile", "--damage-profile-sha256",
                                               "--mixed-mask",
                                               "--replicate-max-discordance",
                                               "--replicate-min-shared",
                                               "--replicate-samples",
                                               "--mode-identity-ancient",
                                               "--mode-identity-modern",
                                               "--mode-length-ancient",
                                               "--mode-length-modern",
                                               "--modern-bam-threshold",
                                               "--output",
                                               "--prior",
                                               "--sample-id",
                                               "--std-identity-ancient",
                                               "--std-identity-modern",
                                               "--std-length-ancient",
                                               "--std-length-modern",
                                               "--threads",
                                               "--zp-ladder"};
    for (size_t i = 0; i < args.size(); ++i) {
      const auto &a = args[i];
      if (!known.count(a))
        throw std::runtime_error("unknown option: " + a);
      if (takes_value.count(a)) {
        if (++i >= args.size() || args[i].rfind("--", 0) == 0)
          throw std::runtime_error("missing value: " + a);
      }
    }
    auto legacy = [](std::vector<std::string> a,const profiles::Request* request=nullptr) {
      a.insert(a.begin(), "deconvolve");
      std::vector<char *> p;
      for (auto &s : a)
        p.push_back(s.data());
      return run_deconvolver_legacy(p.size(), p.data(),request);
    };
    return assignment_mode ? assignment::workflow(args, legacy) : legacy(args);
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

} // namespace amber
