#pragma once
#include <array>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <ostream>
#include <iomanip>
#include <string>
#include <cmath>

namespace amber {
struct ConsensusSupport {
    std::array<double,4> weight{};
    int molecules=0;
    void add(int base,double w) { if(base>=0&&base<4){weight[base]+=w;++molecules;} }
    char majority(int min_depth) const {
        if(molecules<min_depth)return 'N';
        const auto winner=std::max_element(weight.begin(),weight.end());
        double total=0;for(auto w:weight)total+=w;
        // Strict >50% excludes ties and multi-allelic pluralities; no reference
        // or other-channel fallback, even if either would supply a base.
        const double roundoff=16*std::numeric_limits<double>::epsilon()*std::max(1.0,total);
        return total>0&&*winner>total/2+roundoff?"ACGT"[winner-weight.begin()]:'N';
    }
};
enum ConsensusTableFlag : uint16_t {
    table_below_depth=1, table_tie=2, table_masked_only=4,
    table_would_harmonize=8, table_no_strict_majority=16, table_uncalled=32,
    table_channel_ascertainment=64
};
struct ConsensusTableSupport {
    std::array<double,6> weight{}; // A/C/G/T/N/deletion; noncallables never vote
    std::array<uint32_t,6> raw{};
    std::array<double,4> zone_weight{};
    int depth=0,masked_depth=0;
    void add(int base,double w,bool masked,bool zone) {
        if(base<0||base>5)return;
        if(base<4&&masked){++masked_depth;return;}
        weight[base]+=w;++raw[base];
        if(base<4){++depth;if(zone)zone_weight[base]+=w;}
    }
};
struct ConsensusTableRow {
    int pos=0,channel=0,depth=0,masked_depth=0,zone5=-1,zone3=-1;
    std::array<double,6> weight{};
    std::array<uint32_t,6> raw{};
    char called='N';uint16_t flags=0;
    double posterior=std::numeric_limits<double>::quiet_NaN();
    double support_fraction=std::numeric_limits<double>::quiet_NaN();
    double zone_share=std::numeric_limits<double>::quiet_NaN();
};
inline ConsensusTableRow consensus_table_row(const ConsensusTableSupport& s,int pos,int channel,
    char called,int min_depth,int zone5,int zone3,bool would_harmonize,bool ascertainment) {
    ConsensusTableRow r;r.pos=pos;r.channel=channel;r.depth=s.depth;r.masked_depth=s.masked_depth;
    r.weight=s.weight;r.raw=s.raw;r.called=called;r.zone5=zone5;r.zone3=zone3;
    double total=0;for(int j=0;j<4;++j)total+=s.weight[j];
    double best=*std::max_element(s.weight.begin(),s.weight.begin()+4);
    const double eps=16*std::numeric_limits<double>::epsilon()*std::max(1.0,total);
    int winners=0;for(int j=0;j<4;++j)winners+=std::abs(s.weight[j]-best)<=eps;
    if(s.depth<min_depth)r.flags|=table_below_depth;
    if(total>0&&winners>1)r.flags|=table_tie;
    if(s.masked_depth>0&&s.depth==0)r.flags|=table_masked_only;
    if(would_harmonize)r.flags|=table_would_harmonize;
    if(total>0&&best<=total/2+eps)r.flags|=table_no_strict_majority;
    if(called=='N')r.flags|=table_uncalled;
    if(ascertainment&&channel<2)r.flags|=table_channel_ascertainment;
    if(total>0)r.support_fraction=best/total; // explicitly not a genotype posterior
    int base=called=='A'?0:called=='C'?1:called=='G'?2:called=='T'?3:-1;
    if(base>=0&&s.weight[base]>0)r.zone_share=s.zone_weight[base]/s.weight[base];
    return r;
}
inline void write_consensus_table_header(std::ostream& out) {
    out<<"# schema=AMBER_consensus_v1; pos=1-based; ACGT counts are unmasked callable support; N/del are noncallable diagnostics before end-mask\n"
       <<"# posterior=NaN for majority calls; support_fraction is a vote fraction, not a posterior\n"
       <<"# flags=1:below_depth,2:tie,4:masked_only,8:would_harmonize,16:no_strict_majority,32:uncalled,64:channel_ascertainment\n"
       <<"# damage_zone_support_share is endpoint-zone weight / called-allele weight, not an ancient fraction\n"
       <<"contig\tpos\tchannel\tcalled_base\tposterior\tdepth_molecules\tweighted_depth\tmasked_depth\t"
         "A\tC\tG\tT\tN\tdel\traw_A\traw_C\traw_G\traw_T\traw_N\traw_del\t"
         "support_fraction\tflags\tdamage_zone_support_share\tzone_5p\tzone_3p\n";
}
inline void write_consensus_table_row(std::ostream& out,const std::string& contig,const ConsensusTableRow& r) {
    double depth=0;for(int j=0;j<4;++j)depth+=r.weight[j];
    out<<std::setprecision(17)<<contig<<'\t'<<r.pos+1<<'\t'<<(r.channel==0?"ancient":r.channel==1?"modern":"all")
       <<'\t'<<r.called<<'\t'<<r.posterior<<'\t'<<r.depth<<'\t'<<depth<<'\t'<<r.masked_depth;
    for(auto w:r.weight)out<<'\t'<<w;for(auto n:r.raw)out<<'\t'<<n;
    out<<'\t'<<r.support_fraction<<'\t'<<r.flags<<'\t'<<r.zone_share<<'\t'<<r.zone5<<'\t'<<r.zone3<<'\n';
}
} // namespace amber
