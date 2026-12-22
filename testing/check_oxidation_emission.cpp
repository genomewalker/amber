#include "../src/algorithms/damage_likelihood.h"
#include <cassert>
#include <cmath>

int main() {
    using namespace amber;
    DamageModelResult baseline, candidate;
    candidate.oxidation_rates = {.02,.03,.01,.04,.05,.015};
    for (bool reverse : {false,true}) {
        for (auto distances : {std::pair{2,80},std::pair{70,1},std::pair{12,65}}) {
            double total[4]{};
            for(char seen : std::string("ACGT")) {
                DamageReadObs obs{seen,35,distances.first,distances.second,100,reverse};
                auto original=genotype_emission_probabilities(obs,baseline);
                auto fitted=genotype_emission_probabilities(obs,candidate);
                assert(original[0]==fitted[0] && original[3]==fitted[3]);
                if(seen=='A')assert(fitted[1]>original[1]);
                if(seen=='T')assert(fitted[2]>original[2]);
                for(int g=0;g<4;++g)total[g]+=fitted[g];
            }
            for(double sum:total)assert(std::abs(sum-1)<1e-12);
        }
    }
    assert(oxidation_cell('C',1,20)==0 && oxidation_cell('C',20,1)==1);
    assert(oxidation_cell('G',10,40)==5 && oxidation_cell('G',0,40)==-1);
    OxidationCount low, high;
    for(int i=0;i<999;++i)low.observe(i<10,.001,.1);
    assert(low.rate()==0);
    high.add(low); high.observe(false,.001,.1);
    assert(high.rate()>.01 && high.rate()<.011);
}
