# Co-assembly, placement and joint consensus

Use one reference sequence dictionary per assembly. Keep the libraries separate.
A library is a BAM with its own alignment and error process. A sample is the
set of libraries that you explicitly choose to call together. The same FASTA
can support several samples.

| Step | Evidence | Quantity estimated |
| --- | --- | --- |
| `amber bin` | Per-library depth, pooled and library-specific terminal observations, sequence features | Contig membership |
| `amber reassign` | All supplied placements in **one** library | Fragment placement probability (`ZP`) |
| `amber deconvolve` | Eligible observations within each library and sample | Damage profiles and consensus bases |

Binning and reassignment can start from different views of the same alignments.
Keep the full multi-placement BAM for reassignment. Filtering to one bin or one
primary placement first changes the set of alternatives and thus the probabilities.

## Library features

For `S` libraries, repeat `--bam` or pass `--bams paths.tsv` (one path per line,
optionally followed by a tab and a unique label). Each BAM must be indexed
against the co-assembly. The default labels come from the filenames. With
two or more inputs, AMBER checks the references and lengths and writes
`coverage_per_sample.tsv` and `damage_per_sample.tsv`.

The encoder receives `S` square-root depth variances, `S` mean depths and
136 reverse-complement-collapsed tetranucleotide frequencies. Within a
view each library contributes its own coverage track. The default scaler
uses maxima across views. Keep `--legacy-encode-scaler` for reproducing
the older view-zero scaling.

AMBER pools counts per contig before calculating the 20 [damage
features](aDNA-Features.md). For `S ≥ 2` it also appends a seven-element
vector for each library. For one contig of length B, let k_sh and n_sh
be the observed substitutions and eligible opportunities in library s and
channel h. The four channels are 5′ C→T at positions 1 and 2, then 3′ G→A
at positions 1 and 2. Pooling uses the raw counts across libraries.

```text
f_h = Σ_s k_sh / Σ_s n_sh                   (0 if the denominator is 0)
f̃_sh = (k_sh + 10 f_h) / (n_sh + 10)
m̃_s = (Σ_r m_sr + 5 m_pool) / (N_s + 5)
d_s(w) = Σ_r w_sr b_sr / B
v_s = (f̃_s1, f̃_s2, f̃_s3, f̃_s4, ln(1+d_s(p))/5, ln(1+d_s(1−p))/5, m̃_s/150)
```

N_s counts eligible alignments r. Their length feature m_sr uses positive
`TLEN` below 10,000 for paired records without the second-mate flag and
query length otherwise. The pooled mean m_pool uses that same rule. A
fragment-length distribution requires a separate count of physical pairs.
For the two soft depth features, b_sr is the alignment's reference span
and p_sr the estimated probability of damage. The pooled coverage features
instead use hard thresholds on p_sr and the length feature m_sr.

With the standard damage and CGR blocks enabled, the default clustering input is

```text
x = [encoder output (128), pooled damage (20), v_1/√S, …, v_S/√S, CGR (9)]
embedding = x / ‖x‖₂
```

One library omits the v blocks (157 dimensions). Three libraries give
142 encoder inputs and 178 clustering dimensions. The optional
`--logcov-weight W` adds S robust log-depth coordinates after normalisation
for S ≥ 2. Each uses ln((N_s + 0.5)/B), centred by the library median,
scaled by its robust spread and weighted by `W N_s / ((N_s+10)√S)`.
The augmented vector is normalised again.

Coverage and damage have different record filters. Coverage mode `all`
can include secondary records. `--coverage-weight primary` and
`--coverage-weight zp` change the coverage pass. The damage pass excludes
secondary records independently. The optional `--edge-mismatch-penalty`
uses pooled first-position terminal counts and tetranucleotide composition.
Each discrepancy above its z threshold of 3 multiplies the edge by exp(−3).
Both discrepancies together give exp(−6). The penalty changes graph weights
before clustering. It does not impose a post hoc taxonomic exclusion.

## Native fragment reassignment

```bash
amber reassign --bam lib1.placements.bam --out lib1.weighted.bam \
  --threads 8 --min-length 1 --max-length 10000 \
  --min-identity-pct 92 --keep-orphan-mates
samtools index lib1.weighted.bam
```

Repeat independently for each library. The BAM must be coordinate-sorted,
indexed, and contain `MD:Z` tags and the read sequences. Use distinct query
names for independent fragments, including across lanes within a BAM.
The command uses htslib and OpenMP and runs in a CPU-only build. It does
not invoke Rust, realign reads, deduplicate molecules or fit a damage model.

### Placement scores

The implementation is a port of the Rust program `fragem` (revision `b03a35e`)
and gives the same output on the checks described below. Inclusive length
limits apply to each record's SEQ. Identity is 100 × MD matches divided by
MD matches plus mismatches, excluding deletions. Missing MD, empty sequence
or zero opportunities fail. There is no MAPQ cutoff or primary-only filter.
The MD cursor indexes qualities directly, including on clipped or gapped
alignments. This reproduces the reference fast path and is a limitation
when MD and query positions diverge.

For Phred quality Q, set e = 10^(−Q/10). Missing qualities use Q20 and
values above 93 are capped at Q93. A match contributes ln(clip(1−e,
0.0001, 0.9999)), a mismatch ln(max(e, 10⁻¹⁰)/3) and each deletion
base encountered before the cursor reaches the query end contributes
−6.907755279. The record score is `ZS`. The placement score `ZF` sums
the two mate scores, or equals `ZS` for a single record.

AMBER groups records by exact query name. It pairs each candidate first
mate with the first unused second mate with reciprocal coordinates on the
same contig. A complete placement excludes all orphan alternatives for
that fragment. With `--keep-orphan-mates` and no complete or single-end
placement anywhere in the BAM for that name, it uses alternatives of one
mate, preferring the first. The output clears the orphan's mate coordinates,
proper-pair flag and template length and sets the mate-unmapped flag.
See [output tags](Output-Formats.md#fragment-placements).

### Mixture fit

For fragment i, placement a on contig c(a) has score s_ia. Each contig with
an eligible placement initially has weight 1/K for K such contigs. The
unassigned component u starts with weight 0.05. Its score is the highest
placement score for the fragment minus two. Include it once per fragment
in the following sums, with c(u) = u.

```text
s_iu = max_a s_ia − 2
Z_i = Σ_a θ_c(a) exp(s_ia)
r_ia = θ_c(a) exp(s_ia) / Z_i
θ′_j ∝ 0.01 + Σ_i Σ_{a:c(a)=j} clip(r_ia, 10⁻¹², 0.999)
```

Updates normalise all components together. From iteration three the solver
uses SQUAREM with backtracking. Starting at iteration five it stops when
both |Δℓ|/max(1, |ℓ|) ≤ 10⁻⁶ and ‖Δθ_contigs‖₂ ≤ 10⁻³, where ℓ is the mean
of ln Z_i. At iteration 50 it reports the convergence flag and writes the
current result. Check this flag.

For output, exclude u, set π_j proportional to θ_j^0.7 across contigs and
compute q_ia proportional to max(π_c(a), 10⁻¹²) exp(s_ia) across the
placements of i. A sole candidate gets `ZP=1`. For multiple candidates,
discard q_ia below 10⁻⁶ and cap each retained probability at 0.999.
There is no subsequent renormalisation. Both mates receive the same `ZP`
and `ZF`. A value of one can reflect a lack of supplied alternatives.

## Joint calling

Index the reassigned BAMs and list them in a manifest, one library per row.

### Polishing command

```text
library	sample	bam
lib1	pool	lib1.weighted.bam
lib2	pool	lib2.weighted.bam
lib3	pool	lib3.weighted.bam
```

```bash
amber deconvolve --contigs bin.fa --bam-list manifest.tsv \
  --min-zp .9 --zp-ladder .9 --min-mapq 0 --min-baseq 20 --min-length 30 \
  --pair-ends --consensus-min-depth 3 --consensus-channel all \
  --mixed-mask .2,5 --fixed-damage --write-damage-profile --no-harmonize \
  --strict-channels --leave-one-site-out --no-length-model \
  --fix-classifier-strand --shared-background --damage-genotype \
  --genotype-folds 10 --genotype-posterior .99 --interior-veto raw-ctga \
  --genotype-oxidation --joint-genotype --output polished
```

Output BAMs retain primary and secondary flags. The caller excludes unmapped,
secondary, supplementary and duplicate-flagged records and applies its own
pair, placement, mapping and base quality checks. A secondary placement can
therefore affect `ZP` even when it supplies no consensus base. The reassignment
command does not promote alternative hits to primary.

With `--damage-genotype`, each contig is held out of its own damage training
fold. The library-specific likelihood can include C→A and G→T oxidation
alongside deamination. For an observed base in library s on molecule r,
let P_sr(g) denote the error- and damage-adjusted likelihood under candidate
base g. After mate overlap suppression, `--joint-genotype` mixes each
likelihood with its four-base mean using placement probability z_sr.

```text
e_sr(g) = z_sr P_sr(g) + (1−z_sr) Σ_h P_sr(h)/4
L_s(g) = ∏_r e_sr(g)
P(g | observations) = ∏_s L_s(g) / Σ_h ∏_s L_s(h)
BF_independent/shared = [∏_s (Σ_g L_s(g)/4)] / [Σ_g (∏_s L_s(g))/4]
```

The sums over g and h range over A, C, G and T with uniform priors.
A call must pass the posterior threshold (default 0.99), depth, mixture
and applicable interior checks. A likelihood ratio ≥100 in favour of
independent library alleles masks the site. Empty libraries contribute no
allele preference. With at least three libraries, the mixed-library review
can restore a dominant call only when two strong libraries agree and the
others corroborate it. A likelihood conflict vetoes recovery. Compare the
strict mask and recovery table with the final calls.

## Reproducing the implementation checks

The reference implementation is external and optional. Install `pysam` in
the test environment, set `TMPDIR` to a writable working directory and run

```bash
python testing/reassign_parity.py build/amber
python testing/reassign_parity.py build/amber /path/to/fragem --sample subset.bam
```

The second command compares the header, record order, flags, coordinates,
qualities, scores and tags, allowing absolute error at most 10⁻⁶ in `ZP`.
Use the same indexed subset in both programs. Subsetting changes the global
mixture and cannot reproduce a full-library fit. Exact-name ordering in
C++ differs from the Rust hash order, so floating-point reduction order can
differ. The native command refuses an existing output or an empty eligible
pool and writes a new BAM only after closing the staged file successfully.
