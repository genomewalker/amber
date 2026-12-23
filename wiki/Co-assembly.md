# Co-assembly, placement and joint consensus

In a co-assembly, reads from several sequencing libraries are assembled
together. This page explains how AMBER keeps the libraries apart: during
binning, when deciding where a read that matches several contigs belongs,
and when combining libraries into one consensus.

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
features](aDNA-Features.md). For $S \ge 2$ it also appends a seven-element
vector for each library. For one contig of length $B$, let $k_{sh}$ and $n_{sh}$
be the observed substitutions and eligible opportunities in library $s$ and
channel $h$. The four channels are 5′ C→T at positions 1 and 2, then 3′ G→A
at positions 1 and 2. Pooling uses the raw counts across libraries.

```math
\begin{aligned}
f_h &= \frac{\sum_s k_{sh}}{\sum_s n_{sh}} \quad (0 \text{ if the denominator is } 0) \\
\tilde f_{sh} &= \frac{k_{sh} + 10 f_h}{n_{sh} + 10} \\
\tilde m_s &= \frac{\sum_r m_{sr} + 5  m_\text{pool}}{N_s + 5} \\
d_s(w) &= \frac{1}{B}\sum_r w_{sr}  b_{sr} \\
v_s &= \left(\tilde f_{s1},\ \tilde f_{s2},\ \tilde f_{s3},\ \tilde f_{s4},\ \tfrac{1}{5}\ln\left(1+d_s(p)\right),\ \tfrac{1}{5}\ln\left(1+d_s(1-p)\right),\ \tilde m_s/150\right)
\end{aligned}
```

$N_s$ counts eligible alignments $r$. Their length feature $m_{sr}$ uses positive
`TLEN` below 10,000 for paired records without the second-mate flag and
query length otherwise. The pooled mean $m_\text{pool}$ uses that same rule. A
fragment-length distribution requires a separate count of physical pairs.
For the two soft depth features, $b_{sr}$ is the alignment's reference span
and $p_{sr}$ the estimated probability of damage. The pooled coverage features
instead use hard thresholds on $p_{sr}$ and the length feature $m_{sr}$.

With the standard damage and CGR blocks enabled, the default clustering input is

```math
x = \left[\text{encoder output (128)},\ \text{pooled damage (20)},\ \frac{v_1}{\sqrt S},\ \dots,\ \frac{v_S}{\sqrt S},\ \text{CGR (9)}\right],\qquad \text{embedding} = \frac{x}{\|x\|_2}
```

One library omits the $v$ blocks (157 dimensions). Three libraries give
142 encoder inputs and 178 clustering dimensions. The optional
`--logcov-weight W` adds $S$ robust log-depth coordinates after normalisation
for $S \ge 2$. Each uses $\ln\left((N_s + 0.5)/B\right)$, centred by the library median,
scaled by its robust spread and weighted by $W N_s / \left((N_s+10)\sqrt S\right)$.
The augmented vector is normalised again.

Coverage and damage have different record filters. Coverage mode `all`
can include secondary records. `--coverage-weight primary` and
`--coverage-weight zp` change the coverage pass. The damage pass excludes
secondary records independently. The optional `--edge-mismatch-penalty`
uses pooled first-position terminal counts and tetranucleotide composition.
Each discrepancy above its $z$ threshold of 3 multiplies the edge by $e^{-3}$.
Both discrepancies together give $e^{-6}$. The penalty changes graph weights
before clustering. It does not impose a post hoc taxonomic exclusion.

## Native fragment reassignment

A read can match several contigs almost equally well, for example when
related strains share a gene. `amber reassign` estimates the probability
that each candidate place is the right one. It uses the whole library to
learn which contigs are more abundant.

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

For Phred quality $Q$, set $e = 10^{-Q/10}$. Missing qualities use Q20 and
values above 93 are capped at Q93. A match contributes $\ln \mathrm{clip}(1-e,\ 0.0001,\ 0.9999)$, a mismatch $\ln\left(\max(e, 10^{-10})/3\right)$ and each deletion
base encountered before the cursor reaches the query end contributes
$-6.907755279$. The record score is `ZS`. The placement score `ZF` sums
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

In short, each contig gets an abundance weight. The probability of a
placement is proportional to that weight times how well the read matches
there. The weights are re-estimated until they settle. An extra
"unassigned" option takes reads that fit nowhere well.

For fragment $i$, placement $a$ on contig $c(a)$ has score $s_{ia}$. Each contig with
an eligible placement initially has weight $1/K$ for $K$ such contigs. The
unassigned component $u$ starts with weight 0.05. Its score is the highest
placement score for the fragment minus two. Include it once per fragment
in the following sums, with $c(u) = u$.

```math
\begin{aligned}
s_{iu} &= \max_a s_{ia} - 2 \\
Z_i &= \sum_a \theta_{c(a)} \exp(s_{ia}) \\
r_{ia} &= \frac{\theta_{c(a)} \exp(s_{ia})}{Z_i} \\
\theta'_j &\propto 0.01 + \sum_i \sum_{a: c(a)=j} \mathrm{clip}\left(r_{ia},\ 10^{-12},\ 0.999\right)
\end{aligned}
```

Updates normalise all components together. From iteration three the solver
uses SQUAREM with backtracking. Starting at iteration five it stops when
both $|\Delta\ell|/\max(1, |\ell|) \le 10^{-6}$ and $\|\Delta\theta_\text{contigs}\|_2 \le 10^{-3}$, where $\ell$ is the mean
of $\ln Z_i$. At iteration 50 it reports the convergence flag and writes the
current result. Check this flag.

For output, exclude $u$, set $\pi_j \propto \theta_j^{0.7}$ across contigs and
compute $q_{ia} \propto \max(\pi_{c(a)}, 10^{-12}) \exp(s_{ia})$ across the
placements of $i$. A sole candidate gets `ZP=1`. For multiple candidates,
discard $q_{ia}$ below $10^{-6}$ and cap each retained probability at 0.999.
There is no subsequent renormalisation. Both mates receive the same `ZP`
and `ZF`. A value of one can reflect a lack of supplied alternatives.

## Joint calling

To call one consensus base from several libraries, AMBER multiplies the
evidence from each library. Reads that are probably misplaced count for
less. If the libraries clearly support different bases, the site is masked
instead of being forced to one answer.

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
alongside deamination. For an observed base in library $s$ on molecule $r$,
let $P_{sr}(g)$ denote the error- and damage-adjusted likelihood under candidate
base $g$. After mate overlap suppression, `--joint-genotype` mixes each
likelihood with its four-base mean using placement probability $z_{sr}$.

```math
\begin{aligned}
e_{sr}(g) &= z_{sr} P_{sr}(g) + (1-z_{sr}) \tfrac{1}{4}\sum_h P_{sr}(h) \\
L_s(g) &= \prod_r e_{sr}(g) \\
P(g \mid \text{observations}) &= \frac{\prod_s L_s(g)}{\sum_h \prod_s L_s(h)} \\
\mathrm{BF}_\text{independent/shared} &= \frac{\prod_s \left(\tfrac{1}{4}\sum_g L_s(g)\right)}{\tfrac{1}{4}\sum_g \prod_s L_s(g)}
\end{aligned}
```

The sums over $g$ and $h$ range over A, C, G and T with uniform priors.
A call must pass the posterior threshold (default 0.99), depth, mixture
and applicable interior checks. A likelihood ratio $\ge 100$ in favour of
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
qualities, scores and tags, allowing absolute error at most $10^{-6}$ in `ZP`.
Use the same indexed subset in both programs. Subsetting changes the global
mixture and cannot reproduce a full-library fit. Exact-name ordering in
C++ differs from the Rust hash order, so floating-point reduction order can
differ. The native command refuses an existing output or an empty eligible
pool and writes a new BAM only after closing the staged file successfully.
