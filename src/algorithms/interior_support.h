#pragma once
#include <cstdint>
#include <utility>
#include <htslib/sam.h>
namespace amber {
// One-based molecule ranks include soft and encoded hard clips.
inline bool interior_ranks(int64_t left, int64_t right, int end=10) {
    return left > end && right > end;
}
inline std::pair<int64_t,int64_t> query_molecule_ranks(const bam1_t* b, int query) {
    auto cigar=bam_get_cigar(b);
    int64_t left=b->core.n_cigar && bam_cigar_op(cigar[0])==BAM_CHARD_CLIP ? bam_cigar_oplen(cigar[0]):0;
    int64_t right=b->core.n_cigar && bam_cigar_op(cigar[b->core.n_cigar-1])==BAM_CHARD_CLIP ? bam_cigar_oplen(cigar[b->core.n_cigar-1]):0;
    return {left+query+1,right+b->core.l_qseq-query};
}
}
