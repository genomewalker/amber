# Methods and Model

## Damage model

Post-mortem deamination converts cytosine to uracil, which is sequenced as thymine. It occurs mostly in the single-stranded overhangs at fragment ends, giving a gradient of C→T substitutions at 5′ ends and (in double-stranded libraries) complementary G→A substitutions at 3′ ends [Briggs et al. 2007]. The binning decay feature describes the first five positions at each end.
For the substitution rate r at distance p (outermost position zero), the
fitted curve is r(p) = 0.01 + d exp(−λp). The [feature definitions](aDNA-Features.md)
give the smoothing and fit. The consensus caller estimates separate error
profiles for each library.

## Per-read ancient probability

The binning damage pass compares two emission models at informative
terminal positions. The damaged model is fixed, with
d = 0.01 + 0.3 exp(−0.5p) at both ends, and does not use the fitted curve of
the contig. If e is the error probability and d the modelled
deamination probability at that distance, the damaged model assigns
d(1−e) + (1−d)e/3 to the characteristic substitution and (1−d)(1−e)
to a match. The background uses e/3 and 1−e, respectively. Let A and M be
the sums of log likelihoods under these models. The read weight is

```text
p = 1 / (1 + exp(−clip(A − M, −20, 20)))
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

Each training example has the complete contig and, by default, five random
contiguous subsequences. AMBER recomputes coverage and tetranucleotide
composition on each view. Contigs at the minimum view length have identical
views. Training drops incomplete batches, so choose a batch size no larger
than the number of eligible contigs.

InfoNCE compares sibling views with negatives from other contigs. For
negative similarity s, temperature τ and weight w, the weighted term is
exp(w s/τ). The marker weight is `--scg-boost` (2.0) for contigs that share
a marker and 1 otherwise.

### Damage weight on negative pairs

The damage weight uses the pooled profile of each contig. Let D be the mean
of the smoothed rates at the three outermost positions of both ends, P the
posterior mean ancient fraction with variance V, and n_eff the effective
number of informative reads. The weight is 1 if either contig has
n_eff < 20, if both have D ≤ 0.07, or if both have D > 0.07 and differ by
less than 0.1. Otherwise

```text
f_compat = [exp(−|D_i − D_j| / 0.2) + exp(−z² / 2)] / 2
z = |P_i − P_j| / sqrt(V_i + V_j + 0.001)
w_damage = clip(1 − λ c_i c_j (1 − f_compat), w_min, 1),  c = n_eff / (n_eff + 60)
```

with λ = `--damage-lambda` and w_min = `--damage-wmin`, both 0.5.

The default loss takes the larger of the marker and damage weights. The
marker weight is at least 1 and the damage weight at most 1, so the damage
weight has no effect on training with the default options. It is active
with `--no-scg-infonce` or `--scg-supcon`. With `--damage-push` the marker
weight still multiplies the similarity, and discordant pairs receive a
second weight 1 + λ c_i c_j (1 − f_compat), added to the logit as its log.

### Neighbour graph and clustering

For each encoder restart, AMBER constructs an HNSW neighbour graph
[Malkov and Yashunin 2020] using squared Euclidean distances. On unit
vectors these are twice the cosine distances. The edge
weight is exp(−d/b), where d is that squared distance and b is
`--bandwidth`. Marker overlap and the
optional [edge mismatch penalty](Co-assembly.md#library-features) modify
the graph before Leiden clustering [Traag et al. 2019].

`--resolution` sets the resolution. AMBER runs Leiden once for each of
`--leiden-restarts` seeds and three more times from the most frequent
assignment of each contig, then keeps the partition with the highest score:

```text
Q = 10⁸ N(90,5) + 10⁶ N(75,5) + 5·10⁵ N(72,5) + 10⁴ N(50,10) + 10² N(30,5)
    + Σ_i (C_i − 5 T_i) / 10⁴
```

N(c,t) counts bins of at least 200 kb with internal completeness of at
least c% and contamination of at most t%, and C_i and T_i are those
estimates for bin i. Bins with 75–90% completeness and below 5%
contamination then recruit neighbours that carry missing markers, and
contaminated bins are split or lose outlying contigs. Each encoder restart produces a partition. Internal consensus
uses the fraction of these partitions in which two contigs share a bin,
with `--consensus-threshold` controlling edge retention. Combining archives
from separate invocations uses the different denominator below.

## `amber resolve` — co-binning consensus

Given *R* AMBER runs (each producing a `run.abin` archive), `amber resolve` builds a **co-binning affinity graph** and re-clusters it.

### Co-binning affinity

For each pair of contigs (*i*, *j*), let:
- *E_ij* = number of runs in which *i* and *j* are assigned to the **same bin**
- *R_i* = number of runs supplying an embedding for contig *i*, including runs where it was unbinned

The per-pair affinity is:

$$p_{\text{cobin}}(i,j) = \frac{E_{ij}}{\min(R_i,\, R_j)}$$

A contig present in an archive with an embedding counts towards the denominator even when unbinned. Only pairs with a shared non-negative label in a run contribute to the numerator.

### Consensus clustering

AMBER retains pairs at or above `--min-cobin-frac` (default 2/3). For mean embeddings $\bar{x}_i$ and bandwidth $b$, the edge weight is

$$w_{ij}=p_{\text{cobin}}(i,j)\exp(-\|\bar{x}_i-\bar{x}_j\|_2/b).$$

Leiden partitions are ranked by an internal marker score. Increasing the number of input runs can change the partition in either direction.

---

## EM deconvolution (`amber deconvolve`)

AMBER estimates a mixture of two components using terminal base observations. The optional length model adds fragment-length evidence. The E-step estimates component probabilities given the observations. The M-step updates the mixture fraction and, unless `--fixed-damage` is enabled, the damage parameters.

A high posterior for the component labelled `ancient` indicates support under this model. It does not establish a date. See the [polishing command](Co-assembly.md#polishing-command) for a consensus across all molecules.

## Damage in the assembly sequence

If a reference carries T at a site where the original base was C, a deaminated read carrying T matches the reference. An undamaged C then appears as a T→C mismatch. Genuine variation and mapping errors can also produce this pattern. There is no universal frequency cutoff for an assembly error.

With `--damage-genotype`, AMBER estimates damage profiles from other contigs and evaluates the base evidence at the site. Uncertain positions can remain masked. The separate `--independent-damage` diagnostic uses interior observations as a reference to check terminal mismatches. Inspect the counts and denominators in [the output files](Output-Formats.md).

---

## Internal quality estimation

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
