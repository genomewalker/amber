#pragma once
#include "library_damage_profile.h"
#include "sample_consensus.h"
#include <htslib/sam.h>
#include <random>

namespace amber::halves {
namespace fs = std::filesystem;
inline std::string molecule_id(std::string name) {
  if (name.size() > 2 && name[name.size() - 2] == '/' &&
      (name.back() == '1' || name.back() == '2'))
    name.resize(name.size() - 2);
  return name;
}
inline uint64_t rank(uint64_t seed, const std::string &library,
                     const std::string &name) {
  const auto digest =
      sha256_text("AMBER_split_v1:" + std::to_string(seed) + ":" +
                  std::to_string(library.size()) + ":" + library + ":" + name);
  return std::stoull(digest.substr(0, 16), nullptr, 16);
}
inline void split(const fs::path &bam, const std::string &library,
                  uint64_t seed, const fs::path &dir) {
  fs::create_directories(dir);
  auto close = [](samFile *p) { sam_close(p); };
  std::unique_ptr<samFile, decltype(close)> in(sam_open(bam.c_str(), "rb"),
                                               close);
  if (!in)
    throw std::runtime_error("cannot open split input");
  std::unique_ptr<bam_hdr_t, decltype(&bam_hdr_destroy)> h(
      sam_hdr_read(in.get()), &bam_hdr_destroy);
  if (!h)
    throw std::runtime_error("cannot read split header");
  std::vector<std::unique_ptr<samFile, decltype(close)>> out;
  for (const auto *half : {"A", "B"}) {
    fs::create_directories(dir / half);
    out.emplace_back(sam_open((dir / half / "assigned.bam").c_str(), "wb"),
                     close);
    if (!out.back() || sam_hdr_write(out.back().get(), h.get()) < 0)
      throw std::runtime_error("cannot write split BAM");
  }
  std::unique_ptr<bam1_t, decltype(&bam_destroy1)> b(bam_init1(),
                                                     &bam_destroy1);
  auto audit = samples::output(dir / "molecules.tsv");
  audit << "library\tmolecule\thalf\trecords\n";
  std::map<std::string, std::pair<int, uint64_t>> seen;
  std::map<std::string, bool> paired_kind;
  int rc;
  while ((rc = sam_read1(in.get(), h.get(), b.get())) >= 0) {
    const auto id = molecule_id(bam_get_qname(b.get()));
    const bool paired = b->core.flag & BAM_FPAIRED;
    auto kind = paired_kind.emplace(id, paired);
    if (!kind.second && kind.first->second != paired)
      throw std::runtime_error(
          "merged and paired records share molecule id: library=" + library +
          " molecule=" + id);
    int half = rank(seed, library, id) & 1;
    auto &entry = seen[id];
    entry.first = half;
    ++entry.second;
    if (sam_write1(out[half].get(), h.get(), b.get()) < 0)
      throw std::runtime_error("split BAM write failed");
  }
  if (rc != -1)
    throw std::runtime_error("split BAM read failed");
  for (const auto &[id, v] : seen)
    audit << library << '\t' << id << '\t' << (v.first ? 'B' : 'A') << '\t'
          << v.second << '\n';
  audit.close();
  for (int j = 0; j < 2; ++j) {
    if (sam_close(out[j].release()) < 0)
      throw std::runtime_error("split BAM close failed");
    if (sam_index_build((dir / (j ? "B" : "A") / "assigned.bam").c_str(), 0) <
        0)
      throw std::runtime_error("split BAM index failed");
  }
}
// Deterministic, unbiased draws without replacement from unweighted ACGT
// support. These draws match coverage independently at each library and site;
// they are not claimed to be another physical molecule partition.
inline samples::Cell thin(samples::Cell c, uint64_t n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  samples::Cell result;
  uint64_t remaining = c.depth();
  result.evidence.enabled=c.evidence.enabled;result.evidence.reference=c.evidence.reference;
  if(c.evidence.enabled){
    std::vector<uint64_t> drawn(c.evidence.observations.size());
    for(uint64_t j=0;j<n;++j){uint64_t v,limit=uint64_t(-remaining)%remaining;do{v=rng();}while(v<limit);v%=remaining;
      for(size_t k=0;k<c.evidence.observations.size();++k){auto& o=c.evidence.observations[k];if(v<o.count){++drawn[k];--o.count;++result.raw[o.observed_base];break;}v-=o.count;}--remaining;
    }
    for(size_t k=0;k<drawn.size();++k)if(drawn[k]){auto o=c.evidence.observations[k];o.count=drawn[k];result.evidence.observations.push_back(o);}
    result.zone5=c.zone5;result.zone3=c.zone3;return result;
  }
  for (uint64_t j = 0; j < n; ++j) {
    // Rejection avoids modulo bias and makes the sequence independent of the
    // implementation of std::uniform_int_distribution.
    uint64_t v, limit = uint64_t(-remaining) % remaining;
    do {
      v = rng();
    } while (v < limit);
    v %= remaining;
    for (int k = 0; k < 4; ++k)
      if (v < c.raw[k]) {
        ++result.raw[k];
        --c.raw[k];
        break;
      } else
        v -= c.raw[k];
    --remaining;
  }
  result.zone5 = c.zone5;
  result.zone3 = c.zone3;
  return result;
}
inline void match(const fs::path &left, const fs::path &right,
                  const fs::path &out_a, const fs::path &out_b,
                  const std::string &library, uint64_t seed, int min_depth, const samples::Options& options={},
                  const std::string& only_contig={},const samples::ContigOffsets* offsets=nullptr) {
  samples::TableReader a(left), b(right);
  if(!only_contig.empty()){a.seek_contig(only_contig,offsets->at(0).at(only_contig));b.seek_contig(only_contig,offsets->at(1).at(only_contig));}
  auto oa = samples::output(out_a), ob = samples::output(out_b);
  std::unique_ptr<genotypes::binary::Writer> binary_a,binary_b;std::map<std::string,uint32_t> dictionary;
  if(options.genotype){
    auto ha=a.evidence_header(),hb=b.evidence_header();ha.provenance+="\ncoverage_match_seed="+std::to_string(seed)+";other="+hb.bam_sha;hb.provenance+="\ncoverage_match_seed="+std::to_string(seed)+";other="+a.evidence_header().bam_sha;
    auto pa=out_a;pa.replace_extension(".bin");auto pb=out_b;pb.replace_extension(".bin");
    binary_a=std::make_unique<genotypes::binary::Writer>(pa,ha);binary_b=std::make_unique<genotypes::binary::Writer>(pb,hb);
    genotypes::write_locator(oa,out_a,pa,ha);genotypes::write_locator(ob,out_b,pb,hb);
    for(size_t i=0;i<ha.contigs.size();++i)dictionary[ha.contigs[i].name]=i;
  }
  if(options.genotype){genotypes::Policy p{min_depth,options.genotype_posterior,options.mixed,options.mixed_depth,options.minor,options.interior_veto};genotypes::write_policy(oa,p);genotypes::write_policy(ob,p);}
  if(options.genotype){genotypes::write_header(oa);genotypes::write_header(ob);}else{write_consensus_table_header(oa);write_consensus_table_header(ob);}
  auto audit = samples::output(out_a.parent_path() / "coverage.tsv");
  audit << "contig\tpos\tdepth_A\tdepth_B\tmatched_depth_each\n";
  const bool parallel=options.genotype&&options.contig_parallel&&options.threads>1&&only_contig.empty();
  if(parallel) {
    samples::ContigOffsets index{a.contig_offsets(),b.contig_offsets()};
    const auto& contigs=a.evidence_header().contigs;
    const auto work=out_a.parent_path()/"contig_match_spool";fs::create_directory(work);
    auto local_options=options;local_options.threads=1;
    std::vector<std::exception_ptr> errors(contigs.size());
    #pragma omp parallel for num_threads(options.threads) schedule(dynamic,1)
    for(size_t ci=0;ci<contigs.size();++ci)try {
      auto dir=work/std::to_string(ci);fs::create_directory(dir);
      match(left,right,dir/"A.tsv",dir/"B.tsv",library,seed,min_depth,local_options,contigs[ci].name,&index);
    } catch(...){errors[ci]=std::current_exception();}
    for(size_t ci=0;ci<contigs.size();++ci) {
      if(errors[ci])std::rethrow_exception(errors[ci]);
      const auto dir=work/std::to_string(ci);
      for(const auto* name:{"A.tsv","B.tsv","coverage.tsv"}) {
        std::ifstream in(dir/name);std::string line;
        while(std::getline(in,line))if(!line.empty()&&line[0]!='#')break;
        auto& out=std::string(name)=="A.tsv"?oa:std::string(name)=="B.tsv"?ob:audit;
        std::array<char,65536> buffer;while(in){in.read(buffer.data(),buffer.size());out.write(buffer.data(),in.gcount());}
        if(in.bad())throw std::runtime_error("matched contig merge failed");
      }
      for(int h=0;h<2;++h) {
        genotypes::binary::Reader in(dir/(h?"B.bin":"A.bin"));
        for(size_t k=0;k<in.index().size();++k)(h?binary_b:binary_a)->copy(in.index()[k],in.raw(k));
      }
      fs::remove_all(dir);
    }
    fs::remove(work);
  }
  while (!parallel) {
    auto x=a.next();if(!x)break;
    auto y = b.next();
    if (!y || x->first != y->first)
      throw std::runtime_error("half coordinate mismatch");
    auto n = std::min(x->second.depth(), y->second.depth());
    audit << x->first.first << '\t' << x->first.second << '\t'
          << x->second.depth() << '\t' << y->second.depth() << '\t' << n
          << '\n';
    auto key = x->first.first + ":" + std::to_string(x->first.second);
    for (int h = 0; h < 2; ++h) {
      auto c = thin(h ? y->second : x->second, n,
                    rank(seed, library, key + (h ? ":B" : ":A")));
      auto d = samples::decide(c, min_depth, options.genotype?options:samples::Options{});
      d.row.pos = int(x->first.second - 1);
      if(options.genotype)(h?binary_b:binary_a)->append(genotypes::binary_row(dictionary.at(x->first.first),d.row.pos,c.evidence));
      if(options.genotype)genotypes::write_row(h?ob:oa,x->first.first,d.row,d.genotype_extra);else write_consensus_table_row(h ? ob : oa, x->first.first, d.row);
    }
  }
  if (!parallel && b.next())
    throw std::runtime_error("extra half coordinates");
  if(binary_a)binary_a->close();if(binary_b)binary_b->close();
  oa.close();
  ob.close();
  audit.close();
}
struct Block {
  uint64_t shared = 0, differences = 0;
};
inline std::pair<double, double> bootstrap(const std::vector<Block> &blocks,
                                           uint64_t seed) {
  if (blocks.size() < 2)
    return {NAN, NAN};
  std::mt19937_64 rng(seed);
  std::vector<double> rates;
  for (int replicate = 0; replicate < 1000; ++replicate) {
    uint64_t n = 0, d = 0;
    for (size_t j = 0; j < blocks.size(); ++j) {
      uint64_t r, limit = uint64_t(-uint64_t(blocks.size())) % blocks.size();
      do {
        r = rng();
      } while (r < limit);
      const auto &block = blocks[r % blocks.size()];
      n += block.shared;
      d += block.differences;
    }
    if (n)
      rates.push_back(double(d) / n);
  }
  // Undefined resamples (zero callable denominator) are never imputed as zero.
  // Refuse an interval when fewer than 95% of replicates are assessable.
  if (rates.size() < 950)
    return {NAN, NAN};
  std::sort(rates.begin(), rates.end());
  return {rates[size_t(.025 * (rates.size() - 1))],
          rates[size_t(.975 * (rates.size() - 1))]};
}
inline void report(const fs::path &dir,
                   const std::vector<samples::Input> &inputs,
                   const std::string &reference, int min_depth,
                   const samples::Options &options, uint64_t seed) {
  std::array<std::vector<samples::Input>, 2> matched, original;
  for (const auto &lib : inputs) {
    fs::path base = dir / "libraries" / lib.library;
    fs::create_directories(base / "matched");
    match(base / "A" / "calls" / "consensus_table.tsv",
          base / "B" / "calls" / "consensus_table.tsv",
          base / "matched" / "A.tsv", base / "matched" / "B.tsv", lib.library,
          seed, min_depth, options);
    for (int h = 0; h < 2; ++h) {
      auto label = h ? "B" : "A";
      matched[h].push_back({lib.library, lib.sample,
                            base / "matched" / (std::string(label) + ".tsv")});
      original[h].push_back({lib.library, lib.sample,
                             base / label / "calls" / "consensus_table.tsv"});
    }
  }
  auto opts = options;
  opts.report = false;
  for (int h = 0; h < 2; ++h) {
    samples::write(dir / "matched" / (h ? "B" : "A"), matched[h], reference,
                   min_depth, opts);
    samples::write(dir / "unmatched" / (h ? "B" : "A"), original[h], reference,
                   min_depth, opts);
  }
  std::set<std::string> sample_ids;
  for (const auto &lib : inputs)
    sample_ids.insert(lib.sample);
  auto out = samples::output(dir / "divergence.tsv");
  out << std::setprecision(17);
  out << "sample\tseed\tcallable_A\tcallable_B\tjointly_"
         "callable\tdifferences\trate\twilson95_lower\twilson95_"
         "upper\tblock_bootstrap95_lower\tblock_bootstrap95_upper\tbootstrap_"
         "replicates\tcontig_blocks\tcoverage_policy\tfloor_"
         "scope\tuncertainty\n";
  for (const auto &sample : sample_ids) {
    FASTAReader a(
        (dir / "matched" / "A" / "samples" / sample / (sample + "_masked.fa"))
            .string()),
        b((dir / "matched" / "B" / "samples" / sample / (sample + "_masked.fa"))
              .string());
    FASTASequence x, y;
    uint64_t ca = 0, cb = 0, n = 0, d = 0;
    std::vector<Block> blocks;
    while (a.next(x)) {
      if (!b.next(y) || x.id != y.id || x.sequence.size() != y.sequence.size())
        throw std::runtime_error("half FASTA mismatch");
      Block block;
      for (size_t j = 0; j < x.sequence.size(); ++j) {
        bool va = x.sequence[j] != 'N', vb = y.sequence[j] != 'N';
        ca += va;
        cb += vb;
        if (va && vb) {
          ++n;
          ++block.shared;
          d += x.sequence[j] != y.sequence[j];
          block.differences += x.sequence[j] != y.sequence[j];
        }
      }
      blocks.push_back(block);
    }
    if (b.next(y))
      throw std::runtime_error("extra half FASTA");
    double rate = n ? double(d) / n : NAN, lo = NAN, hi = NAN;
    if (n) {
      double z = 1.959963984540054, z2 = z * z, den = 1 + z2 / n,
             center = (rate + z2 / (2 * n)) / den,
             delta = z * std::sqrt(rate * (1 - rate) / n + z2 / (4.0 * n * n)) /
                     den;
      lo = std::max(0.0, center - delta);
      hi = std::min(1.0, center + delta);
    }
    const auto interval =
        bootstrap(blocks, rank(seed, sample, "contig_bootstrap"));
    out << sample << '\t' << seed << '\t' << ca << '\t' << cb << '\t' << n
        << '\t' << d << '\t' << rate << '\t' << lo << '\t' << hi << '\t'
        << interval.first << '\t' << interval.second << "\t1000\t"
        << blocks.size()
        << "\tper_library_per_site_equal_ACGT_depth\tconditional_on_shared_"
           "estimation\tprimary_contig_block_bootstrap_secondary_descriptive_"
           "site_binomial_Wilson\n";
  }
  out.close();
}
} // namespace amber::halves
