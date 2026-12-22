// Policy boundaries for automatic recovery in genotype-aware pooled polishing.
#include "algorithms/sample_consensus.h"
#include <iostream>

using namespace amber::samples;

static Decision strong(char base = 'C') {
  Decision d;
  d.masked = d.unmasked = d.interior = d.row.called = base;
  d.genotype_reason = "PASS";
  d.fixed = true;
  d.row.depth = 10;
  d.row.raw = base == 'C' ? std::array<uint32_t,6>{1,9,0,0,0,0}
                          : std::array<uint32_t,6>{9,1,0,0,0,0};
  d.row.posterior = .99;
  d.row.support_fraction = .90;
  d.interior_depth = 2;
  return d;
}

int main() try {
  int checks = 0;
  auto require = [&](bool ok, const char *why) {
    ++checks;
    if (!ok) throw std::runtime_error(why);
  };
  auto pool = strong();
  pool.row.called = pool.masked = 'N';
  pool.fixed = false;
  pool.library_mixed = true;
  auto mixed = strong();
  mixed.masked = mixed.row.called = 'N';
  mixed.mixed = true;
  mixed.fixed = false;
  mixed.row.depth = 3;
  mixed.row.raw = {1,2,0,0,0,0};
  mixed.genotype_reason = "likelihood_mixed";

  std::vector<Decision> calls{strong(), strong('A'), mixed, strong()};
  std::vector<size_t> subset{0,2,3};
  // Index 1 belongs to a different sample. Check every order of our own three.
  do {
    const auto r = review_mixture(pool,calls,subset);
    require(r.recovered && r.strong == 2, "order or exact thresholds");
  } while (std::next_permutation(subset.begin(),subset.end()));
  auto accepts = [&](const Decision &p, const std::vector<Decision> &libs) {
    return review_mixture(p,libs,subset).recovered;
  };
  require(!review_mixture(pool,calls,{0,3}).recovered, "two libraries");
  require(!review_mixture(pool,calls,{0,1,2,3}).recovered, "ignored fourth member");
  calls.push_back(mixed);
  require(review_mixture(pool,calls,{0,2,3,4}).recovered, "two corroborating residual libraries");
  calls[4].row.depth = 4;
  calls[4].row.raw = {2,2,0,0,0,0};
  require(!review_mixture(pool,calls,{0,2,3,4}).recovered, "fourth library opposes");
  // A dominant recovery retains evidence of mixing, but is no longer an N.
  require(masked_by_mixture(state(pool)), "unresolved mixture counted");
  auto resolved = pool;
  resolved.masked = resolved.row.called = 'C';
  require((state(resolved) & 8) && !(state(resolved) & 16) &&
          !masked_by_mixture(state(resolved)), "recovery counted as masked or fixed");
  require(!masked_by_mixture(0), "unrelated N counted as mixed");
  auto p = pool;
  p.discordant = true; require(!accepts(p,calls),"discordant fixed");
  require(!review_mixture(p,calls,subset).strong, "unevaluated count reported");
  p = pool; p.mixed = true; require(!accepts(p,calls),"pooled mixture");
  p = pool; p.library_mixed = false; require(!accepts(p,calls),"no library veto");
  p = pool; p.genotype_reason = "terminal_unrescued"; require(!accepts(p,calls),"interior veto");
  p = pool; p.interior = 'A'; require(!accepts(p,calls),"pool interior");
  p = pool; p.row.posterior = .989; require(!accepts(p,calls),"pool posterior");
  p = pool; p.row.support_fraction = .899; require(!accepts(p,calls),"pool support");
  p = pool; p.unmasked = p.interior = 'N'; require(!accepts(p,calls),"uncalled pool");
  p = pool; p.masked = 'A'; require(!accepts(p,calls),"altering called base");
  p = pool; p.row.posterior = NAN; require(!accepts(p,calls),"missing posterior");
  auto l = calls;
  l[0].row.depth = 4; require(!accepts(pool,l),"weak library depth");
  l = calls; l[0].interior_depth = 1; require(!accepts(pool,l),"weak interior");
  l = calls; l[0].interior = 'G'; require(!accepts(pool,l),"different interior");
  l = calls; l[0].row.support_fraction = .899; require(!accepts(pool,l),"weak support");
  l = calls; l[0].row.posterior = .98; require(!accepts(pool,l),"weak posterior");
  l = calls; l[0].genotype_reason = "low_posterior"; require(!accepts(pool,l),"library veto");
  l = calls; l[2].row.depth = 2; l[2].row.raw = {0,2,0,0,0,0};
  require(!accepts(pool,l),"residual depth");
  l = calls; l[2].row.raw = {2,1,0,0,0,0}; require(!accepts(pool,l),"opposing library");
  l = calls; l[2].interior = 'G';
  require(!accepts(pool,l),"residual interior contradicts raw majority");
  l = calls; l[2].row.depth = 7; l[2].row.raw = {3,4,0,0,0,0};
  l[2].interior_depth = 4;
  require(!accepts(pool,l),"weak raw and no unanimous interior");
  l[2].unanimous_interior = true;
  require(accepts(pool,l),"two strong members plus unanimous interior in mixed member");
  l[2].row.posterior = .98;
  require(!accepts(pool,l),"weak member posterior");
  l[2].row.posterior = .99; l[2].row.raw = {4,3,0,0,0,0};
  require(!accepts(pool,l),"interior cannot overrule raw minority");
  amber::genotypes::Policy policy;
  amber::genotypes::Observation outside{{.001,.001,.001,.997},100,3,false};
  amber::genotypes::Observation inside{{.001,.997,.001,.001},3,1,true};
  for(char ref: std::string("ACTG")){
    amber::genotypes::Evidence ev{true,ref,{outside,inside}};
    auto answer=amber::genotypes::call_site(ev,policy);
    require(answer.base=='N' && answer.reason=="interior_rescue_conflict",
            "conflict veto must not depend on assembly allele");
  }
  {
    using amber::genotypes::placement_emission;
    std::array<double,4> p{.97,.01,.01,.01};
    require(placement_emission(p,1)==p,"certain placement must preserve emissions");
    auto zero=placement_emission(p,0);
    require(zero[0]==zero[3] && std::abs(zero[0]-.25)<1e-12,"neutral misplaced read");
    auto half=placement_emission(p,.5);
    require(std::abs(half[0]-.61)<1e-12 && std::abs(half[1]-.13)<1e-12,
            "uncertain placement must marginalize likelihoods");
    for (double z : {-0.1,1.1,std::numeric_limits<double>::quiet_NaN()}) {
      bool rejected=false;
      try { (void)placement_emission(p,z); } catch(const std::invalid_argument&) { rejected=true; }
      require(rejected,"invalid placement weight");
    }
    std::vector<Decision> joint(3);
    joint[0].allele_posterior={1,0,0,0};
    joint[1].allele_posterior={1,0,0,0};
    require(std::abs(amber::genotypes::shared_log_bf(joint,{0,1,2})-std::log(4.))<1e-10,
            "empty library must cancel");
    auto safe=strong('A');
    guard_library_likelihood(safe,joint,{0,1,2});
    require(safe.masked=='A' && safe.fixed,"shared genotype");
    joint[2].allele_posterior={0,0,0,1};
    guard_library_likelihood(safe,joint,{0,1});
    require(safe.masked=='A',"other sample must not veto");
    guard_library_likelihood(safe,joint,{2,0,1});
    require(safe.masked=='N' && safe.row.called=='N' && !safe.fixed &&
            (safe.row.flags & library_likelihood_conflict),"independent-allele veto");
    auto veto=pool;
    guard_library_likelihood(veto,joint,{0,1,2});
    require(!review_mixture(veto,joint,{0,1,2}).recovered &&
            (veto.row.flags & library_likelihood_conflict),"mixed recovery must respect veto");

  }
  std::cout << checks << " pooled-recovery checks passed\n";
  return 0;
} catch(const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
