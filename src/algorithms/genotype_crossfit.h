#pragma once
#include "library_damage_profile.h"
#include "damage_likelihood.h"
#include <set>
namespace amber::genotypes {
inline size_t fold_of(const std::string &contig, size_t folds) {
  return std::stoull(
             sha256_text("AMBER_genotype_fold_v1:" + contig).substr(0, 16),
             nullptr, 16) %
         folds;
}
inline void add_count(uint64_t &n, uint64_t value) {
  if (value > UINT64_MAX - n)
    throw std::runtime_error("holdout count overflow");
  n += value;
}
struct Crossfit {
  std::map<std::string, size_t> assignments;
  std::map<size_t, DamageModelResult> models;
};
inline Crossfit crossfit(const DamageAnalysis &analysis,
                         const std::set<std::string> &contigs, size_t folds,
                         bool refine, const std::filesystem::path &out) {
  if (folds < 2 || folds > 100)
    throw std::runtime_error("genotype folds must be 2..100");
  if (analysis.per_contig_model.empty())
    throw std::runtime_error("damage genotype requires v2 exact per-contig "
                             "counts; no full-profile fallback");
  const size_t positions = analysis.global_model.stats_5p.size();
  if (positions < 3)
    throw std::runtime_error(
        "genotype calibration requires >=3 endpoint positions");
  Crossfit result;
  std::set<size_t> used;
  for (const auto &name : contigs) {
    auto fold = fold_of(name, folds);
    result.assignments[name] = fold;
    used.insert(fold);
  }
  std::ofstream info(out / "genotype_folds.tsv");
  info.exceptions(std::ios::badbit | std::ios::failbit);
  info << "contig\tfold\tfolds\tpolicy\n";
  for (const auto &[name, fold] : result.assignments)
    info << name << '\t' << fold << '\t' << folds
         << "\tcontig_name_SHA256_v1\n";
  info.close();
  std::ofstream counts(out / "genotype_training_counts.tsv");
  counts.exceptions(std::ios::badbit | std::ios::failbit);
  counts << "fold\tposition\tn5\tk5\tn3\tk3\treverse_n5\treverse_k5\treverse_n3\treverse_k3\n";
  std::ofstream models(out / "genotype_models.tsv");
  models.exceptions(std::ios::badbit | std::ios::failbit);
  models << std::setprecision(17)
         << "fold\ttraining_contigs\ttraining_n5\ttraining_"
            "n3\tamp5\tlambda5\tfloor5\tamp3\tlambda3\tfloor3\n";
  std::ofstream rates(out / "genotype_rank_rates.tsv");
  rates.exceptions(std::ios::badbit | std::ios::failbit);
  rates << std::setprecision(17)
        << "fold\tend\trank\tk\tn\tb\trate\tsource\tbackground_k\tbackground_n\n";
  for (auto held : used) {
    std::vector<uint64_t> n5(positions), k5(positions), n3(positions),
        k3(positions), rn5(positions), rk5(positions), rn3(positions), rk3(positions);
    size_t training = 0;
    for (const auto &[name, model] : analysis.per_contig_model) {
      if (fold_of(name, folds) == held)
        continue;
      ++training;
      if (model.stats_5p.size() != positions ||
          model.stats_3p.size() != positions)
        throw std::runtime_error("inconsistent calibration positions");
      for (size_t i = 0; i < positions; ++i) {
        add_count(n5[i], model.stats_5p[i].n_opportunities);
        add_count(k5[i], model.stats_5p[i].n_mismatches);
        add_count(n3[i], model.stats_3p[i].n_opportunities);
        add_count(k3[i], model.stats_3p[i].n_mismatches);
        if(model.reverse_5p.size()==positions && model.reverse_3p.size()==positions) {
          add_count(rn5[i],model.reverse_5p[i].n_opportunities);add_count(rk5[i],model.reverse_5p[i].n_mismatches);
          add_count(rn3[i],model.reverse_3p[i].n_opportunities);add_count(rk3[i],model.reverse_3p[i].n_mismatches);
        }
      }
    }
    uint64_t total5 = 0, total3 = 0;
    size_t supported5 = 0, supported3 = 0;
    for (size_t i = 0; i < positions; ++i) {
      add_count(total5, n5[i]);
      add_count(total3, n3[i]);
      supported5 += n5[i] > 0;
      supported3 += n3[i] > 0;
    }
    if (!training || total5 < 100 || total3 < 100 || supported5 < 3 ||
        supported3 < 3)
      throw std::runtime_error(
          "held-out fold failed calibration (need >=100 opportunities/end and "
          ">=3 positions); no fallback");
    for (size_t i = 0; i < positions; ++i)
      counts << held << '\t' << i + 1 << '\t' << n5[i] << '\t' << k5[i] << '\t'
             << n3[i] << '\t' << k3[i] << '\t' << rn5[i] << '\t' << rk5[i] << '\t' << rn3[i] << '\t' << rk3[i] << '\n';
    auto model = fit_damage_model(n5, k5, n3, k3, .5, refine);
    model.genotype_exact_rank_rates = true;
    profiles::valid_curve(model.curve_5p);
    profiles::valid_curve(model.curve_3p);
    for (bool five : {true, false}) {
      const auto& n = five ? n5 : n3;
      const auto& k = five ? k5 : k3;
      const auto& rn = five ? rn5 : rn3;
      const auto& rk = five ? rk5 : rk3;
      uint64_t bn=0,bk=0,tn=0,tk=0;
      if(positions>=25)for(size_t i=15;i<25;++i) {
        add_count(bn,rn[i]);add_count(bk,rk[i]);add_count(tn,n[i]);add_count(tk,k[i]);
      }
      const bool ok=positions>=25 && bn>=genotype_exact_rank_min_n;
      const double background=ok?double(bk)/bn:(five?model.curve_5p.baseline:model.curve_3p.baseline);
      (five?model.genotype_background_5p:model.genotype_background_3p)=background;
      (five?model.genotype_background_ok_5p:model.genotype_background_ok_3p)=ok;
      for(size_t i=0;i<16;++i) {
        const bool tail=i==15;
        const bool exact=genotype_uses_exact_rate(model,five,i+1);
        rates << held << '\t' << (five?"5p":"3p") << '\t'
              << (tail?"tail":std::to_string(i+1)) << '\t'
              << (tail?tk:i<positions?k[i]:0) << '\t'
              << (tail?tn:i<positions?n[i]:0) << '\t' << background << '\t'
              << genotype_damage_rate(model,five,i+1) << '\t'
              << (tail?(genotype_uses_tail(model,five)?"tail":"fit"):exact?"exact":"fit")
              << '\t' << bk << '\t' << bn << '\n';
      }
    }
    result.models.emplace(held, model);
    models << held << '\t' << training << '\t' << total5 << '\t' << total3
           << '\t' << model.curve_5p.amplitude << '\t' << model.curve_5p.lambda
           << '\t' << model.curve_5p.baseline << '\t'
           << model.curve_3p.amplitude << '\t' << model.curve_3p.lambda << '\t'
           << model.curve_3p.baseline << '\n';
  }
  models.close();
  counts.close();
  rates.close();
  return result;
}
} // namespace amber::genotypes
