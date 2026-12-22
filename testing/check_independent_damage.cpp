#include "algorithms/interior_calibration.h"
#include "algorithms/sample_consensus.h"
#include <iostream>
using namespace amber;
using namespace amber::samples;
static void check(bool b, const char *why) {
  if (!b)
    throw std::runtime_error(why);
}
int main() try {
  InteriorVotes v;
  for (int i = 0; i < 3; i++)
    v.add('C');
  check(v.held_out('C', true) == 'N', "the scored family voted");
  check(v.held_out('T', false) == 'C', "terminal T altered its reference");
  v.add('T');
  check(v.held_out('T', true) == 'C', "held out alternate");
  check(v.held_out('T', false) == 'N', "weak interior");
  v.add('C');
  check(v.held_out('A', false) == 'C', "80% boundary");
  check(!InteriorVotes::eligible(29, 16, 16, 16, 16) &&
            !InteriorVotes::eligible(255, 16, 16, 16, 16) &&
            !InteriorVotes::eligible(30, 16, 15, 16, 16) &&
            !InteriorVotes::eligible(30, 16, 16, 15, 16) &&
            InteriorVotes::eligible(30, 16, 16, 16, 16),
        "quality or endpoint boundary");
  genotypes::Policy policy;
  policy.interior_veto = "raw-ctga";
  genotypes::Observation outside{{.001, .001, .001, .997}, 100, 3, false};
  genotypes::Observation inside{{.001, .997, .001, .001}, 3, 1, true};
  for (char ref : std::string("ACTG")) {
    genotypes::Evidence e{true, ref, {outside, inside}};
    auto answer = genotypes::call_site(e, policy);
    check(answer.base == 'N' && answer.reason == "interior_rescue_conflict",
          "interior conflict lost");
  }
  Options opt;
  opt.mixed = opt.genotype = opt.joint_genotype = true;
  const std::vector<size_t> members{0, 1, 2};
  for (bool reverse : {false, true})
    for (bool cg : {false, true}) {
      int g = cg ? 1 : 2, a = cg ? 3 : 0;
      auto lib = [&](int n, int k) {
        Cell c;
        c.evidence.enabled = true;
        c.evidence.reference = "ACGT"[g];
        std::array<double, 4> good{.001, .001, .001, .001}, bad = good;
        good[g] = .997;
        bad[g] = .15;
        bad[a] = .997;
        c.raw[g] = n;
        c.raw[a] = k;
        c.evidence.observations.push_back({good, uint64_t(n), g, true});
        if (k)
          c.evidence.observations.push_back(
              {bad, uint64_t(k), a, false,
               uint8_t((reverse ? 16 : 0) | ((cg ^ reverse) ? 4 : 8))});
        return c;
      };
      std::vector<Cell> libs{lib(18, 0), lib(20, 0), lib(4, 4)};
      std::vector<Decision> calls;
      Cell pool;
      for (auto &c : libs) {
        calls.push_back(decide(c, 3, opt));
        pool += c;
      }
      auto d = decide(pool, 3, opt, false, calls.back().mixed);
      guard_library_likelihood(d, calls, members);
      auto test = [&]() {
        return review_terminal(d, calls, members, .2).recovered;
      };
      check(!review_mixture(d, calls, members).recovered && test(),
            "expected new end recovery");
      auto &o = libs.back().evidence.observations.back();
      o.flags ^= 12;
      check(!test(), "wrong end");
      o.flags ^= 12;
      o.flags |= 128;
      check(!test(), "uncertain orientation");
      o.flags &= 127;
      o.interior = true;
      check(!test(), "interior alternate");
      o.interior = false;
      o.observed_base = g == 1 ? 0 : 3;
      check(!test(), "unrelated alternate");
      o.observed_base = a;
      d.row.flags |= library_likelihood_conflict;
      check(!test(), "library conflict");
      d.row.flags &= ~library_likelihood_conflict;
      d.discordant = true;
      check(!test(), "fixed conflict");
      d.discordant = false;
      d.mixed = true;
      check(!test(), "pool mixed");
      d.mixed = false;
      o.probability[g] = 1.e-6;
      check(!test(), "incompatible likelihood");
    }
  std::cout << "Independent reference, reference conflict and terminal "
               "recovery checks passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
