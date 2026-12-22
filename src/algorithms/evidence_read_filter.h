#pragma once
#include <htslib/sam.h>
#include <cmath>
#include <stdexcept>
#include <string>
namespace amber {
inline constexpr const char* evidence_filter_identity =
    "caller_evidence_v1:primary,mapped,nodup;zp_storage_precision;pair_min_mapq;ACGT_baseq;length=contig;pair=molecule_routes";
// Direct BAM calling historically accepts absent ZP; assignment-backed calling
// requires finite floating probabilities, including when the cutoff is zero.
inline bool evidence_read_passes(const bam1_t* b, int min_mapq,
                                 bool pair_ends, double min_zp,
                                 bool require_zp) {
    if(b->core.tid<0 || b->core.flag &
       (BAM_FUNMAP|BAM_FSECONDARY|BAM_FSUPPLEMENTARY|BAM_FDUP)) return false;
    if(!pair_ends && b->core.qual<min_mapq) return false;
    const auto* tag=bam_aux_get(b,"ZP");
    if(!tag) {
        if(require_zp) throw std::runtime_error("missing/non-floating ZP: molecule="+std::string(bam_get_qname(b)));
        return true;
    }
    if(*tag!='f' && *tag!='d') throw std::runtime_error("non-floating ZP");
    const double p=bam_aux2f(tag);
    if(!std::isfinite(p)||p<0||p>1) throw std::runtime_error("nonfinite/out-of-range ZP");
    return p>=(*tag=='f'?double(float(min_zp)):min_zp);
}
inline bool evidence_base_passes(char base, int quality, int min_baseq) {
    return quality>=min_baseq && (base=='A'||base=='C'||base=='G'||base=='T');
}
}
