#pragma once
#include <htslib/sam.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>
#include <limits>
#include <cctype>

namespace amber {
enum class MoleculeRoute : unsigned char { merged, pair, single };
// Keep per-base storage at legacy widths. An endpoint farther away than this
// is outside the fitted terminal window, not a negative wrapped distance.
constexpr int unknown_end_distance = std::numeric_limits<int16_t>::max();
struct MoleculePlacement {
    int mate=-1;
    bool selected=true, leader=true, reverse=false;
    MoleculeRoute route=MoleculeRoute::merged;
    int end5=0, end3=0, length=0;
};
inline bool rescued_single(const bam1_t* b) {
    auto* p=bam_aux_get(b,"ZU");
    const char* z=p?bam_aux2Z(p):nullptr;
    return z && std::strcmp(z,"single-mate")==0;
}
inline int outer_five_prime(const bam1_t* b) {
    const bool reverse=b->core.flag&BAM_FREVERSE;
    const auto* c=bam_get_cigar(b);
    int clip=0;
    for(int j=0;j<b->core.n_cigar;++j) {
        const int i=reverse?b->core.n_cigar-1-j:j, op=bam_cigar_op(c[i]);
        if(op!=BAM_CSOFT_CLIP && op!=BAM_CHARD_CLIP)break;
        clip+=bam_cigar_oplen(c[i]);
    }
    return reverse?bam_endpos(b)-1+clip:b->core.pos-clip;
}
inline bool reciprocal_mates(const bam1_t* a,const bam1_t* b) {
    const int fa=a->core.flag, fb=b->core.flag;
    return !rescued_single(a)&&!rescued_single(b) &&
        (fa&BAM_FPAIRED)&&(fb&BAM_FPAIRED) && !(fa&BAM_FMUNMAP)&&!(fb&BAM_FMUNMAP) &&
        bool(fa&BAM_FREAD1)!=bool(fb&BAM_FREAD1) &&
        bool(fa&BAM_FREVERSE)!=bool(fb&BAM_FREVERSE) &&
        a->core.tid==b->core.tid && a->core.mtid==b->core.tid && b->core.mtid==a->core.tid &&
        a->core.pos==b->core.mpos && b->core.pos==a->core.mpos &&
        a->core.isize!=0 && a->core.isize==-b->core.isize;
}
inline double placement_probability(const bam1_t* b) {
    auto* p=bam_aux_get(b,"ZP");return p?bam_aux2f(p):0.0;
}
inline int query_at_reference(const bam1_t* b,int rp) {
    int ref=b->core.pos,query=0;const auto*c=bam_get_cigar(b);
    for(int i=0;i<b->core.n_cigar;++i) {
        int op=bam_cigar_op(c[i]),n=bam_cigar_oplen(c[i]);
        if((op==BAM_CMATCH||op==BAM_CEQUAL||op==BAM_CDIFF)&&rp>=ref&&rp<ref+n)return query+rp-ref;
        if(bam_cigar_type(op)&1)query+=n;
        if(bam_cigar_type(op)&2)ref+=n;
    }
    return -1;
}
inline bool usable_reference_observation(const bam1_t* b,int rp,int min_baseq) {
    int q=query_at_reference(b,rp);if(q<0||q>=b->core.l_qseq)return false;
    const int base=bam_seqi(bam_get_seq(b),q);
    return (base==1||base==2||base==4||base==8)&&bam_get_qual(b)[q]>=min_baseq;
}
inline bool deletion_at_reference(const bam1_t* b,int rp) {
    int ref=b->core.pos;const auto*c=bam_get_cigar(b);
    for(int i=0;i<b->core.n_cigar;++i) {
        int op=bam_cigar_op(c[i]),n=bam_cigar_oplen(c[i]);
        if(op==BAM_CDEL&&rp>=ref&&rp<ref+n)return true;
        if(bam_cigar_type(op)&2)ref+=n;
    }
    return false; // skips/unsequenced gaps are never deletion evidence
}
struct AlignmentIndel {int reference_position,query_position,operation,length;};
inline void md_mismatch_positions(const bam1_t* b,std::vector<int>& positions) {
    positions.clear();auto* tag=bam_aux_get(b,"MD");const char*md=tag?bam_aux2Z(tag):nullptr;
    if(!md)return;
    int ref=b->core.pos;
    for(size_t i=0;md[i];) {
        if(std::isdigit(static_cast<unsigned char>(md[i]))) {
            int n=0;while(std::isdigit(static_cast<unsigned char>(md[i])))n=n*10+md[i++]-'0';ref+=n;
        } else if(md[i]=='^') {++i;while(std::isalpha(static_cast<unsigned char>(md[i]))){++ref;++i;}}
        else if(std::isalpha(static_cast<unsigned char>(md[i]))){positions.push_back(ref++);++i;}
        else ++i;
    }
}
inline void alignment_indels(const bam1_t* b,int& aligned,std::vector<AlignmentIndel>& events) {
    events.clear();int ref=b->core.pos,query=0;const auto*c=bam_get_cigar(b);aligned=0;
    for(int i=0;i<b->core.n_cigar;++i) {
        int op=bam_cigar_op(c[i]),n=bam_cigar_oplen(c[i]);
        if(op==BAM_CMATCH||op==BAM_CEQUAL||op==BAM_CDIFF||op==BAM_CINS)aligned+=n;
        if(op==BAM_CINS||op==BAM_CDEL)events.push_back({ref,query,op,n});
        if(bam_cigar_type(op)&1)query+=n;if(bam_cigar_type(op)&2)ref+=n;
    }
}
struct IdentityScratch {std::vector<AlignmentIndel> ia,ib;std::vector<int> ma,mb;};
// NM includes mismatches and indels. Subtract the unchosen observation's MD
// mismatch and duplicate insertion/deletion events at overlapping placements.
inline double pair_alignment_identity(const bam1_t* a,const bam1_t* b,int min_baseq,IdentityScratch& scratch) {
    auto* na=bam_aux_get(a,"NM");auto* nb=bam_aux_get(b,"NM");
    if(!na||!nb||!bam_aux_get(a,"MD")||!bam_aux_get(b,"MD"))return -1.0; // unknown, not perfect
    auto&ia=scratch.ia;auto&ib=scratch.ib;auto&ma=scratch.ma;auto&mb=scratch.mb;
    int aa=0,ab=0;alignment_indels(a,aa,ia);alignment_indels(b,ab,ib);
    md_mismatch_positions(a,ma);md_mismatch_positions(b,mb);
    int aligned=aa+ab,errors=bam_aux2i(na)+bam_aux2i(nb);
    for(int rp=std::max(a->core.pos,b->core.pos);rp<std::min(bam_endpos(a),bam_endpos(b));++rp) {
        int qa=query_at_reference(a,rp),qb=query_at_reference(b,rp);if(qa<0||qb<0)continue;
        --aligned;
        const auto& discarded=usable_reference_observation(a,rp,min_baseq)?mb:ma;
        if(std::binary_search(discarded.begin(),discarded.end(),rp))--errors;
    }
    for(const auto& x:ia)for(const auto&y:ib) {
        if(x.reference_position!=y.reference_position||x.operation!=y.operation||x.length!=y.length)continue;
        bool same=true;
        if(x.operation==BAM_CINS)for(int j=0;j<x.length;++j)
            same &= bam_seqi(bam_get_seq(a),x.query_position+j)==bam_seqi(bam_get_seq(b),y.query_position+j);
        if(same){errors-=x.length;if(x.operation==BAM_CINS)aligned-=x.length;}
    }
    return aligned>0?100.0*(aligned-errors)/aligned:-1.0;
}
// One reusable, contiguous sort/index buffer. No string keys or allocation
// inside per-position or EM loops. Resolve routes before molecule MAPQ.
inline std::vector<MoleculePlacement> molecule_placements(const std::vector<bam1_t*>& reads,int min_mapq) {
    std::vector<MoleculePlacement> out(reads.size());
    std::vector<int> order;
    for(size_t i=0;i<reads.size();++i) {
        if((reads[i]->core.flag&BAM_FPAIRED)||rescued_single(reads[i]))order.push_back(i);
        else {
            auto& p=out[i];p.selected=reads[i]->core.qual>=min_mapq;
            p.reverse=reads[i]->core.flag&BAM_FREVERSE;p.end5=outer_five_prime(reads[i]);p.length=reads[i]->core.l_qseq;
        }
    }
    std::sort(order.begin(),order.end(),[&](int a,int b){
        int cmp=std::strcmp(bam_get_qname(reads[a]),bam_get_qname(reads[b]));
        return cmp?cmp<0:a<b;
    });
    for(size_t begin=0;begin<order.size();) {
        size_t end=begin+1;
        while(end<order.size()&&!std::strcmp(bam_get_qname(reads[order[begin]]),bam_get_qname(reads[order[end]])))++end;
        int first=-1,second=-1;double best=-1.0;
        for(size_t x=begin;x<end;++x)for(size_t y=x+1;y<end;++y) {
            int a=order[x],b=order[y];if(!reciprocal_mates(reads[a],reads[b]))continue;
            double p=std::min(placement_probability(reads[a]),placement_probability(reads[b]));
            if(p>best){first=a;second=b;best=p;}
        }
        if(first>=0) {
            if(!(reads[first]->core.flag&BAM_FREAD1))std::swap(first,second);
            const bool pass=std::min(reads[first]->core.qual,reads[second]->core.qual)>=min_mapq;
            const int e5=outer_five_prime(reads[first]),e3=outer_five_prime(reads[second]);
            for(size_t x=begin;x<end;++x)out[order[x]].selected=false;
            for(int i:{first,second}) {
                auto& p=out[i];p.selected=pass;p.mate=i==first?second:first;p.leader=i==first;
                p.route=MoleculeRoute::pair;p.reverse=reads[first]->core.flag&BAM_FREVERSE;
                p.end5=e5;p.end3=e3;p.length=std::abs(reads[first]->core.isize);
            }
        } else {
            int chosen=order[begin];
            for(size_t x=begin;x<end;++x) {
                const int i=order[x];
                if(placement_probability(reads[i])>placement_probability(reads[chosen]))chosen=i;
            }
            for(size_t x=begin;x<end;++x)out[order[x]].selected=false;
            auto& p=out[chosen];p.selected=reads[chosen]->core.qual>=min_mapq;
            p.reverse=reads[chosen]->core.flag&BAM_FREVERSE;
            p.end5=outer_five_prime(reads[chosen]);
            p.route=((reads[chosen]->core.flag&BAM_FPAIRED)||rescued_single(reads[chosen]))?MoleculeRoute::single:MoleculeRoute::merged;
            p.length=p.route==MoleculeRoute::single?0:reads[chosen]->core.l_qseq;
        }
        begin=end;
    }
    return out;
}
inline int molecule_distance5(const MoleculePlacement& p,int reference_position) {
    return std::min(unknown_end_distance,p.reverse?p.end5-reference_position+1:reference_position-p.end5+1);
}
inline int molecule_distance3(const MoleculePlacement& p,int reference_position) {
    if(p.route==MoleculeRoute::single)return unknown_end_distance;
    return std::min(unknown_end_distance,p.reverse?reference_position-p.end3+1:p.end3-reference_position+1);
}
} // namespace amber
