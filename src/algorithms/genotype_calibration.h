#pragma once
#include "genotype_crossfit.h"
#include "genotype_evidence.h"
#include "interior_support.h"
#include "../util/phase_timer.h"
namespace amber::genotypes {
// Freeze exclusions under a preliminary globally held-out fit. Never iterate
// exclusions against the rates they generate. Memory is bounded to one contig's
// observations plus the sparse excluded coordinates for the library.
inline DamageAnalysis extract_calibration(const std::string& bam,
    const Crossfit& seed, const Policy& policy, DamageComputeConfig config,
    const std::unordered_set<std::string>& contigs,
    const std::filesystem::path& out,bool parallel=true, std::map<std::string,OxidationCounts>* oxidation=nullptr) {
  std::map<std::string,std::unordered_set<int>> excluded;
  std::string current;
  std::map<int,Evidence> sites;
  std::map<int,OxidationCounts> ox_sites;
  std::ofstream audit(out/"genotype_excluded_sites.tsv");
  audit.exceptions(std::ios::badbit|std::ios::failbit);
  audit << "contig\tpos\traw\tseed_call\treason\n";
  auto flush=[&]() {
    std::vector<std::pair<int,const Evidence*>> ordered;for(const auto& [pos,e]:sites)ordered.emplace_back(pos,&e);
    std::vector<Site> calls(ordered.size());std::vector<std::exception_ptr> errors(ordered.size());
    const int threads=parallel?config.threads:1;
    #pragma omp parallel for num_threads(threads) if(threads>1) schedule(dynamic,64)
    for(size_t i=0;i<ordered.size();++i)try{calls[i]=call_site(*ordered[i].second,policy);}catch(...){errors[i]=std::current_exception();}
    for(size_t i=0;i<ordered.size();++i) {
      if(errors[i])std::rethrow_exception(errors[i]);
      const auto pos=ordered[i].first;const auto& e=*ordered[i].second;const auto& call=calls[i];
      if (oxidation && call.base==e.reference && call.base!='N' && !call.full.mixed &&
          call.full.depth>=10 && call.full.posterior[std::string("ACGT").find(call.base)]>=.999) {
        auto it=ox_sites.find(pos);
        if(it!=ox_sites.end())
          for(size_t j=0;j<6;++j) (*oxidation)[current][j].add(it->second[j]);
      }
      const bool changed=std::string("ACGT").find(call.full.base)!=std::string::npos && call.full.base!=e.reference;
      if(call.full.mixed || changed) {
        excluded[current].insert(pos);
        audit << current << '\t' << pos+1 << '\t' << e.reference << '\t'
              << call.full.base << '\t' << (call.full.mixed?"likelihood_mixed":"changed") << '\n';
      } else if(call.base=='N') {
        audit << current << '\t' << pos+1 << '\t' << e.reference << "\tN\tretained_uncallable:" << call.reason << '\n';
      }
    }
    sites.clear();
    ox_sites.clear();
  };
  config.max_position=25;config.pair_ends=true;config.genotype_extraction=true;
  config.observe_site=[&](const std::string& name,int pos,char raw,char seen,
      int q,int d5,int d3,bool reverse,bool interior) {
    if(name!=current){flush();current=name;}
    const auto index=std::string("ACGT").find(seen);
    if(index==std::string::npos)return;
    auto& e=sites[pos];e.enabled=true;e.reference=raw;
    DamageReadObs o{seen,static_cast<uint8_t>(q),d5,d3,0,reverse};
    const auto& model=seed.models.at(seed.assignments.at(name));
    if (oxidation && q>=30 && pos%16==0) {
      auto orient=[reverse](char b){if(!reverse)return b;return b=='C'?'G':b=='G'?'C':b=='A'?'T':b=='T'?'A':'N';};
      const char truth=orient(raw);
      const int cell=oxidation_cell(truth,d5,d3);
      if(cell>=0) ox_sites[pos][cell].observe(orient(seen)==(truth=='C'?'A':'T'),
          phred_to_error_prob(o.baseq),genotype_damage_rate(model,truth=='C',truth=='C'?d5:d3));
    }
    e.observations.push_back({quantize(genotype_emission_probabilities(o,model)),1,int(index),interior});
  };
  DamageAnalysis ignored, result;std::string error;
  timing::Phase exclusion_phase("calibration_exclusion");
  if(!compute_damage_analysis(bam,ignored,error,config,&contigs))
    throw std::runtime_error("genotype exclusion pass: "+error);
  flush();audit.close();
  exclusion_phase.stop();
  config.observe_site={};
  config.include_site=[&](const std::string& name,int pos) {
    const auto it=excluded.find(name);
    return it==excluded.end() || !it->second.count(pos);
  };
  timing::Phase rank_phase("calibration_rank25");
  if(!compute_damage_analysis(bam,result,error,config,&contigs))
    throw std::runtime_error("genotype rank25 extraction: "+error);
  return result;
}
// The scored endpoint family supplies no votes for its own reference. The
// resulting counts are independent of any subsequent consensus mask.
inline DamageAnalysis interior_calibration(
    const std::string& bam, const Crossfit& seed, DamageComputeConfig config,
    const std::unordered_set<std::string>& contigs, const std::filesystem::path& out,
    std::map<std::string,OxidationCounts>* oxidation) {
  config.max_position=25;
  config.pair_ends=config.genotype_extraction=config.independent_calibration=true;
  if(oxidation) {
    config.observe_site=[&](const std::string& name,int pos,char truth,char seen,
                            int q,int five,int three,bool reverse,bool) {
      if(q<30 || pos%16) return;
      auto orient=[](char b){return b=='C'?'G':b=='G'?'C':b=='T'?'A':'T';};
      if(reverse){truth=orient(truth);seen=orient(seen);}
      int cell=oxidation_cell(truth,five,three);
      if(cell<0) return;
      const auto& model=seed.models.at(seed.assignments.at(name));
      (*oxidation)[name][cell].observe(seen==(truth=='C'?'A':'T'),
          phred_to_error_prob(q),genotype_damage_rate(model,truth=='C',truth=='C'?five:three));
    };
  }
  DamageAnalysis result;std::string error;
  if(!compute_damage_analysis(bam,result,error,config,&contigs))
    throw std::runtime_error("independent calibration: "+error);
  std::ofstream counts(out/"interior_damage.tsv");
  counts.exceptions(std::ios::badbit|std::ios::failbit);
  counts<<"end\trank\tmismatches\topportunities\n";
  for(bool five:{true,false}) {
    const auto& stats=five?result.global_model.stats_5p:result.global_model.stats_3p;
    for(const auto& row:stats)
      counts<<(five?"5p":"3p")<<'\t'<<row.position<<'\t'<<row.n_mismatches<<'\t'<<row.n_opportunities<<'\n';
  }
  counts.close();
  // No global site blacklist under observation-specific leave-one-family-out.
  std::ofstream audit(out/"genotype_excluded_sites.tsv");
  audit.exceptions(std::ios::badbit|std::ios::failbit);
  audit<<"contig\tpos\traw\tseed_call\treason\n";
  audit.close();
  return result;
}
} // namespace amber::genotypes
