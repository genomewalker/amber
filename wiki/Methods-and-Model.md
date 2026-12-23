# Methods and Model

This page explains how each step of AMBER works. Each section starts with
the idea in plain words and then gives the formulas the code uses.

## Damage model

Post-mortem deamination converts cytosine to uracil, which is sequenced as thymine. It occurs mostly in the single-stranded overhangs at fragment ends, giving a gradient of C→T substitutions at 5′ ends and (in double-stranded libraries) complementary G→A substitutions at 3′ ends [Briggs et al. 2007]. The binning decay feature describes the first five positions at each end.
For the substitution rate $r$ at distance $p$ (outermost position zero), the
fitted curve is $r(p) = 0.01 + d e^{-\lambda p}$. The [feature definitions](aDNA-Features.md)
give the smoothing and fit. The consensus caller estimates separate error
profiles for each library.

## Per-read ancient probability

For each read, AMBER asks whether the bases at its ends look more like
damaged DNA or like ordinary sequencing errors. The answer is a weight
between 0 and 1.

The binning damage pass compares two emission models at informative
terminal positions. The damaged model is fixed, with
$d = 0.01 + 0.3 e^{-0.5p}$ at both ends, and does not use the fitted curve of
the contig. If $e$ is the error probability and $d$ the modelled
deamination probability at that distance, the damaged model assigns
$d(1-e) + (1-d) e/3$ to the characteristic substitution and $(1-d)(1-e)$
to a match. The background uses $e/3$ and $1-e$, respectively. Let $A$ and $M$ be
the sums of log likelihoods under these models. The read weight is

```math
p = \frac{1}{1 + \exp\left(-\mathrm{clip}(A - M, -20, 20)\right)}
```

An uninformative alignment receives 0.5. The terminal walk distinguishes
merged molecules from the outer ends of paired reads. Soft clipping
offsets terminal distance and hard-clipped ends supply no terminal
evidence. The weights describe the fitted signal and do not date molecules.

## Co-assembly inputs

AMBER computes depth and depth variance for every library, pools damage
counts by contig and appends the library-specific blocks to the learned
representation. See [library features](Co-assembly.md#library-features) for
the shrinkage estimators, depth channels and normalisation. The per-read
damage weight above and the [placement probability](Co-assembly.md#mixture-fit)
answer different questions.

## Encoder and graph

AMBER trains a small neural network to place contigs from the same genome
close together. The network learns by comparing pieces of one contig with
pieces of other contigs.

Each training example has the complete contig and, by default, five random
contiguous subsequences. AMBER recomputes coverage and tetranucleotide
composition on each view. Contigs at the minimum view length have identical
views. Training drops incomplete batches, so choose a batch size no larger
than the number of eligible contigs.

InfoNCE compares sibling views with negatives from other contigs. For
negative similarity $s$, temperature $\tau$ and weight $w$, the weighted term is
$\exp(w s/\tau)$. The marker weight is `--scg-boost` (2.0) for contigs that share
a marker and 1 otherwise. A genome carries one copy of each single-copy
marker gene, so two contigs with the same marker probably come from different
genomes. The larger weight pushes such pairs further apart.

### Damage weight on negative pairs

Two contigs with clearly different damage are unlikely to share a genome.
This weight can use that difference. With the default options it has no
effect, as explained below.

The damage weight uses the pooled profile of each contig. Let $D$ be the mean
of the smoothed rates at the three outermost positions of both ends, $P$ the
posterior mean ancient fraction with variance $V$, and $n_\text{eff}$ the effective
number of informative reads. The weight is 1 if either contig has
$n_\text{eff} < 20$, if both have $D \le 0.07$, or if both have $D > 0.07$ and differ by
less than 0.1. Otherwise

```math
\begin{aligned}
f_\text{compat} &= \tfrac{1}{2}\left[\exp\left(-\frac{|D_i - D_j|}{0.2}\right) + \exp\left(-\frac{z^2}{2}\right)\right],
\qquad z = \frac{|P_i - P_j|}{\sqrt{V_i + V_j + 0.001}} \\
w_\text{damage} &= \mathrm{clip}\left(1 - \lambda  c_i c_j \left(1 - f_\text{compat}\right),  w_\text{min},  1\right),
\qquad c = \frac{n_\text{eff}}{n_\text{eff} + 60}
\end{aligned}
```

with $\lambda$ = `--damage-lambda` and $w_\text{min}$ = `--damage-wmin`, both 0.5.

The default loss takes the larger of the marker and damage weights. The
marker weight is at least 1 and the damage weight at most 1, so the damage
weight has no effect on training with the default options. It is active
with `--no-scg-infonce` or `--scg-supcon`. With `--damage-push` the marker
weight still multiplies the similarity, and discordant pairs receive a
second weight $1 + \lambda  c_i c_j (1 - f_\text{compat})$, added to the logit as its log.

### Neighbour graph and clustering

Contigs that lie close together in the learned space are linked in a graph,
and the graph is then split into groups. Each group is a bin.

For each encoder restart, AMBER constructs an HNSW neighbour graph
[Malkov and Yashunin 2020] using squared Euclidean distances. On unit
vectors these are twice the cosine distances. The edge
weight is $\exp(-d/b)$, where $d$ is that squared distance and $b$ is
`--bandwidth`. Marker overlap and the
optional [edge mismatch penalty](Co-assembly.md#library-features) modify
the graph before Leiden clustering [Traag et al. 2019].

`--resolution` sets the resolution. AMBER runs Leiden once for each of
`--leiden-restarts` seeds and three more times from the most frequent
assignment of each contig, then keeps the partition with the highest score.
The score ranks partitions first by the number of nearly complete, clean
bins, then by the next tier down, and so on. The last term only breaks ties.


```math
Q = 10^{8} N(90,5) + 10^{6} N(75,5) + 5\cdot10^{5} N(72,5) + 10^{4} N(50,10) + 10^{2} N(30,5) + \sum_i \frac{C_i - 5 T_i}{10^{4}}
```

$N(c,t)$ counts bins of at least 200 kb with internal completeness of at
least $c$% and contamination of at most $t$%, and $C_i$ and $T_i$ are those
estimates for bin $i$. Bins with 75–90% completeness and below 5%
contamination then recruit neighbours that carry missing markers, and
contaminated bins are split or lose outlying contigs. Each encoder restart produces a partition. Internal consensus
uses the fraction of these partitions in which two contigs share a bin,
with `--consensus-threshold` controlling edge retention. Combining archives
from separate invocations uses the different denominator below.

## Combining runs with `amber resolve`

Separate runs can place a few contigs differently. `amber resolve` keeps the
pairs of contigs that most runs put in the same bin and clusters them again.
Given $R$ runs, each with a `run.abin` archive, it builds a graph of how
often contigs were binned together.

### Co-binning affinity

For each pair of contigs $(i, j)$, let:
- $E_{ij}$ = number of runs in which $i$ and $j$ are assigned to the same bin
- $R_i$ = number of runs supplying an embedding for contig $i$, including runs where it was unbinned

The per-pair affinity is:

```math
p_{\text{cobin}}(i,j) = \frac{E_{ij}}{\min(R_i,  R_j)}
```

A contig present in an archive with an embedding counts towards the denominator even when unbinned. Only pairs with a shared non-negative label in a run contribute to the numerator.

### Consensus clustering

AMBER retains pairs at or above `--min-cobin-frac` (default 2/3). For mean embeddings $\bar{x}_i$ and bandwidth $b$, the edge weight is

```math
w_{ij}=p_{\text{cobin}}(i,j)\exp\left(-\|\bar{x}_i-\bar{x}_j\|_2/b\right)
```

If the first archive carries marker assignments, a pair of marker-carrying contigs that share no marker has its weight multiplied by 1.3, and a pair sharing $m$ markers has it multiplied by $e^{-3m}$. Leiden partitions are ranked by an internal marker score. Increasing the number of input runs can change the partition in either direction.

---

## EM deconvolution (`amber deconvolve`)

One sample can hold old and recent DNA from the same organism. `amber
deconvolve` sorts the reads of each contig into two groups, one with the
damage pattern of old DNA and one without, and can build a consensus for
each.

AMBER estimates a mixture of two components using terminal base observations. The optional length model adds fragment-length evidence. The E-step estimates component probabilities given the observations. The M-step updates the mixture fraction and, unless `--fixed-damage` is enabled, the damage parameters.

A high posterior for the component labelled `ancient` indicates support under this model. It does not establish a date. See the [polishing command](Co-assembly.md#polishing-command) for a consensus across all molecules.

## Damage in the assembly sequence

If a reference carries T at a site where the original base was C, a deaminated read carrying T matches the reference. An undamaged C then appears as a T→C mismatch. Genuine variation and mapping errors can also produce this pattern. There is no universal frequency cutoff for an assembly error.

With `--damage-genotype`, AMBER estimates damage profiles from other contigs and evaluates the base evidence at the site. Uncertain positions can remain masked. The separate `--independent-damage` diagnostic uses interior observations as a reference to check terminal mismatches. Inspect the counts and denominators in [the output files](Output-Formats.md).

---

## Internal quality estimation

While clustering, AMBER needs a quick estimate of how complete and how
contaminated each bin is. It counts marker genes that should appear once
per genome.

The binning quality estimator scores bacterial and archaeal marker sets
separately. For each marker set it averages the fractions of markers
present and the excess copy counts per marker across colocation groups.
It uses the lineage with higher estimated completeness. These scores
guide clustering. Report external completeness and contamination estimates
with the tool version, database and selected model.

## Reassignment and joint base calls

[Fragment reassignment](Co-assembly.md#native-fragment-reassignment) estimates
competing placements within a library. [Joint calling](Co-assembly.md#joint-calling)
uses the resulting placement weights in its emissions, combines libraries
within a sample, and tests for conflicting alleles.

## References

- Briggs AW et al. (2007) Patterns of damage in genomic DNA sequences from a Neandertal. *PNAS* 104:14616–21.
- Malkov YA, Yashunin DA (2020) Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE TPAMI* 42:824–36.
- Oord A van den et al. (2018) Representation Learning with Contrastive Predictive Coding. *arXiv* 1807.03748.
- Traag VA et al. (2019) From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9:5233.
- Wang Z et al. (2024) Effective binning of metagenomic contigs using contrastive multi-view representation learning. *Nature Communications* 15:585. doi:[10.1038/s41467-023-44290-z](https://doi.org/10.1038/s41467-023-44290-z)
