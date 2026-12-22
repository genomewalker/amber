# AMBER — Ancient Metagenomic BinnER

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![GitHub release](https://img.shields.io/github/v/release/genomewalker/amber)](https://github.com/genomewalker/amber/releases/latest)
[![CI](https://github.com/genomewalker/amber/actions/workflows/ci.yml/badge.svg)](https://github.com/genomewalker/amber/actions/workflows/ci.yml)

AMBER groups metagenomic contigs using sequence composition, coverage and terminal DNA damage. It accepts a single alignment file or multiple libraries mapped to a common assembly.

[Quick start](wiki/Quick-Start-Tutorial.md) · [Command reference](wiki/Command-Reference.md) · [Methods](wiki/Methods-and-Model.md) · [Co-assembly and polishing](wiki/Co-assembly.md)

---

## Binning ancient metagenomes

Metagenomic binners use sequence composition and coverage to group contigs [1–3]. In ancient samples, terminal deamination can cause C→T and G→A mismatches [4–6]. Short fragments can map to multiple loci, and reads with different damage profiles can align to the same contig.

AMBER uses these observations during binning. The separate `amber deconvolve` command estimates mixture components and calls consensus sequences. Damage alone cannot identify a lineage or date a molecule.

## How AMBER works

```mermaid
flowchart LR
  A[Contigs + BAM files] --> B[Composition and coverage]
  A --> C[Damage and length features, 20]
  A --> D[CGR features, 9]
  A --> M[Single-copy markers]
  B --> E[Contrastive encoder, 128]
  M --> E
  E --> F[Concatenate and normalise]
  C --> F
  D --> F
  F --> G[kNN graph and Leiden]
  M --> G
  G --> H[Consensus over encoder restarts]
  H --> I[Bins]
```

### 1. Feature extraction

For a single library with damage profiles, the default layout has **157 dimensions** per contig (minimum 1,001 bp), combining encoder output, aDNA-specific damage features, and multi-scale chaos game representation (CGR) features:

| Feature block | Dims | Description |
|---------------|------|-------------|
| Encoder output | 128 | Contrastive encoder trained on composition and coverage |
| C→T damage profile | 5 | C→T substitution rates at 5′ positions 1–5 |
| G→A damage profile | 5 | G→A substitution rates at 3′ positions 1–5 |
| Decay parameters | 2 | λ₅, λ₃: exponential damage decay constants fitted per contig |
| Fragment length | 2 | Mean and standard deviation of the [length feature](wiki/aDNA-Features.md#fragment-length-2-dims) |
| Damage coverage | 2 | Log-normalised read depth from ancient-classified (p > 0.6) and modern-classified (p < 0.4) reads |
| Mismatch spectrum | 4 | T→C at 5′, C→T at 3′, other mismatches at 5′, other mismatches at 3′ |
| CGR features | 9 | 6 cross-scale slopes (ΔH, ΔO, ΔL at 16→32 and 32→64 grid resolution) + absolute H₃₂, O₃₂, L₃₂ |

**aDNA damage features (20 dimensions).** The damage profile follows an exponential decay model, with terminal substitution rate at distance *p* from the read end (outermost base *p* = 0) modelled as

$$\delta_p = 0.01 + d \cdot e^{-\lambda p}$$

where *d* is the damage amplitude and λ is the per-position decay constant. AMBER fits λ₅ and λ₃ independently for the 5′ and 3′ ends using the observed C→T and G→A rates at the five outermost positions. The length feature can include both template and query lengths.

**Multiple libraries.** With S ≥ 2 BAMs, the encoder receives 136 + 2S features. AMBER pools raw damage counts by contig and appends seven features per library, scaled by 1/√S, before the CGR block. With the default blocks enabled the clustering vector has 157 + 7S dimensions (178 for three libraries). See [co-assembly and joint calling](wiki/Co-assembly.md) for the equations, filters and inputs.

**CGR features (9 dimensions).** The chaos game representation [7] maps a nucleotide sequence onto the unit square by iterating toward one of four corner attractors (A, C, G, T). AMBER computes three metrics (Shannon entropy H, occupancy O as fraction of non-empty cells, and lacunarity L as variance divided by squared mean cell count) at grid resolutions 16×16, 32×32, and 64×64. The nine features are the three absolute values at 32×32 plus the six cross-scale slopes (Δmetric between adjacent resolutions) [8]. A length-dependent weight reduces their contribution on short contigs.

For a single library, the encoder input is a 138-dimensional vector: 136 tetranucleotide frequencies (normalised, reverse-complement collapsed) + 2 coverage features (sqrt-transformed coverage variance and normalised mean depth). The 20 aDNA and 9 CGR dimensions bypass the encoder and are concatenated directly to the 128-dimensional encoder output, forming the 157-dimensional clustering space.

### 2. Marker-guided contrastive learning

AMBER trains a contig encoder using InfoNCE [9] with single-copy marker genes (SCGs) as a source of hard negatives. An optional damage weight on negative pairs is described below. With the default options damage enters the binning through the 20 appended features and, if enabled, the edge mismatch penalty.

**Base encoder.** The default three-hidden-layer MLP follows COMEBin [3] and maps the input through three 2,048-unit layers to 128 features. Training uses the full contig and five random contiguous subsequences, recomputing coverage and composition for each view. The complete clustering vector is L2-normalised after concatenation.

**Standard InfoNCE loss** [9] for a batch of *B* contigs with *V* views each:

$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{BV} \sum_{i=1}^{BV} \frac{1}{V-1} \sum_{p \in P(i)} \log \frac{\exp(\text{sim}(z_i, z_p)/\tau)}{\sum_{k \neq i} \exp(\text{sim}(z_i, z_k)/\tau)}$$

where *z_i* is the L2-normalised embedding of view *i*, *P(i)* holds the V − 1 sibling views of the same contig, and τ is the temperature (default 0.1).

**SCG hard negatives.** Single-copy marker genes are usually present once per genome, so two contigs with the same marker are likely to come from different genomes. AMBER multiplies the similarity of these pairs by `--scg-boost` (default 2.0) before the softmax:

$$w_{ij}^{\text{SCG}} = \begin{cases} \alpha_{\text{boost}} & \text{if } M(i) \cap M(j) \neq \emptyset \\ 1 & \text{otherwise} \end{cases}$$

where *M(i)* is the set of CheckM marker genes detected on contig *i* [10].

**Damage weight.** For negative pairs with discordant damage AMBER also computes

$$w_{ij}^{\text{damage}} = \max\left(w_{\min},\; 1 - \lambda_{\text{att}}\, c_i c_j \left(1 - f_{\text{compat}}(i, j)\right)\right)$$

where *c_i = n_eff,i / (n_eff,i + 60)*, *λ_att* is `--damage-lambda` (0.5), *w_min* is `--damage-wmin` (0.5) and *f_compat* is defined in [Methods and model](wiki/Methods-and-Model.md#damage-weight-on-negative-pairs). The weight is at most 1.

**Combined weight.** The default loss uses

$$w_{ij} = \max(w_{ij}^{\text{SCG}},\; w_{ij}^{\text{damage}})$$

Because the marker weight is never below 1, the maximum always equals the marker weight. **With the default options the damage weight therefore does not change training.** It takes effect with `--no-scg-infonce`, with `--scg-supcon`, or with `--damage-push`, which instead gives discordant pairs a weight between 1 and 1 + λ_att in the denominator.

**Independent restarts.** Each encoder restart has its own HNSW neighbour graph [11] and Leiden partition. The internal consensus combines the resulting partitions by co-binning frequency.

**Marker gene database.** SCG detection uses the 206 universal bacterial and archaeal single-copy marker HMM profiles from CheckM [10], bundled as `auxiliary/checkm_markers_only.hmm`. HMM search is performed with HMMER3 hmmsearch.

### 3. Quality-guided Leiden clustering

AMBER runs Leiden [12] on each neighbour graph. Each shared marker multiplies an edge by exp(−3). Marker-bearing contigs with no marker in common have their edge multiplied by 1.3. The optional mismatch penalty uses pooled terminal damage and tetranucleotide composition. `--resolution` sets the first-stage resolution and `--leiden-restarts` controls the seed sweep. Marker scores guide partition selection and refinement. Assess the final bins independently.

### 4. Partition consensus and `amber resolve`

`amber resolve` combines `run.abin` archives from the same assembly. Let *E_ij* count runs in which both contigs share a non-negative bin label, and *R_i* count runs supplying an embedding for contig *i*, including unbinned contigs. The co-binning fraction is

$$p_{\text{cobin}}(i,j) = \frac{E_{ij}}{\min(R_i,\, R_j)}.$$

AMBER filters pairs by this fraction, weights retained edges by embedding similarity and clusters the graph with Leiden. The [command reference](wiki/Command-Reference.md#amber-resolve) explains the threshold. Compare membership across the input runs before interpreting the consensus.

## Installation

### Requirements

- C++17 compiler (GCC 9+)
- CMake ≥ 3.18
- HTSlib ≥ 1.15
- Eigen3
- OpenMP
- HMMER3 (`hmmsearch` in PATH) and FragGeneScan, for marker detection in `amber bin` and `amber seeds`
- OpenSSL, when building `amber bin`

Clone [AMBER](https://github.com/genomewalker/amber) and enter the repository. Then create the base environment. Install PyTorch separately for binning as shown below.

```bash
conda env create -f environment.yml
conda activate amber
```

### Build (no GPU)

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --parallel
```

All subcommands work **except `amber bin`**, which requires LibTorch for neural network training.

### Enabling `amber bin` (CPU, no GPU required)

```bash
conda install pytorch cpuonly -c pytorch
cmake -DAMBER_USE_TORCH=ON -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --parallel
```

CPU and GPU training can yield different partitions. Record the build and hardware, and compare contig membership when reproducing a run.

### Enabling `amber bin` (GPU, CUDA 12)

```bash
conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia
cmake -DAMBER_USE_TORCH=ON -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --parallel
```

> **Note:** GPU builds must be compiled on a node with CUDA libraries available.

### Install system-wide

```bash
cmake --install build --prefix /usr/local
```

---

## Quick start

### Minimum input

- Contigs FASTA (assembled metagenome, e.g. from MEGAHIT or metaSPAdes)
- BAM file (reads mapped to contigs, sorted and indexed)
- `hmmsearch` (HMMER3) and `FragGeneScan` available in PATH

The checkout includes `auxiliary/checkm_markers_only.hmm` and marker sets under `scripts/checkm_ms/`. When running outside the checkout, pass absolute paths with `--hmm`, `--bacteria-ms` and `--archaea-ms`.

### Binning (3 encoder restarts, 25 Leiden seeds)

```bash
amber bin \
    --contigs contigs.fa \
    --bam alignments.bam \
    --encoder-seed 42 \
    --random-seed 1006 \
    --resolution 5.0 \
    --bandwidth 0.2 \
    --partgraph-ratio 50 \
    --encoder-restarts 3 \
    --leiden-restarts 25 \
    --threads 16 \
    --output bins/
```

For a co-assembly, repeat `--bam` once per library mapped to the same FASTA. The optional `--edge-mismatch-penalty` reduces graph weights between contigs with discordant damage or tetranucleotide composition.

### Combine three runs on the same assembly

Each input is the `run.abin` from an earlier `amber bin` output directory. Supply the original assembly to export sequences.

```bash
amber resolve \
    --runs run1/run.abin run2/run.abin run3/run.abin \
    --contigs contigs.fa \
    --output consensus_bins/
```

### Reassign fragment placements

For an indexed, coordinate-sorted BAM containing alternative placements and MD tags, run

```bash
amber reassign --bam library.placements.bam --out library.weighted.bam \
  --min-length 1 --min-identity-pct 92 --keep-orphan-mates
samtools index library.weighted.bam
```

Run once per library before selecting target contigs. This C++ command
uses the CPU and requires no Rust executable. The example uses explicit
co-assembly filters. See the [command defaults](wiki/Command-Reference.md#amber-reassign)
and [placement model](wiki/Co-assembly.md#mixture-fit).

### Estimate damage-weighted consensus sequences

```bash
amber deconvolve \
    --contigs reference.fa \
    --bam alignments.bam \
    --output deconvolve/ \
    --threads 16
```

### Per-bin damage statistics (post-hoc)

```bash
amber damage \
    --bam alignments.bam \
    --bins bins/ \
    --output damage_stats.tsv \
    --threads 16
```

---

## Subcommands

| Command | Description |
|---------|-------------|
| `amber bin` | Bin contigs from composition, coverage and damage *(requires LibTorch)* |
| `amber reassign` | Fit fragment placement probabilities and write a tagged BAM |
| `amber resolve` | Consensus binning from multiple runs on one assembly |
| `amber deconvolve` | Estimate read mixture weights and call consensus sequences |
| `amber damage` | Compute per-bin aDNA damage statistics from BAM |
| `amber seeds` | Generate SCG marker seeds for binning |
| `amber chimera` | Detect chimeric contigs using multi-signal analysis |

For subcommand help: `amber <command> --help`

---

## Key parameters for `amber bin`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--encoder-seed` | 42 | Random seed for neural network training |
| `--random-seed` | 1006 | Random seed for Leiden clustering |
| `--resolution` | 5.0 | Leiden resolution parameter (higher = more, smaller bins) |
| `--bandwidth` | 0.2 | kNN edge kernel bandwidth |
| `--partgraph-ratio` | 50 | Percentile cutoff for edge pruning |
| `--encoder-restarts` | 3 | Independent encoder restarts for partition consensus |
| `--leiden-restarts` | 25 | Leiden restart budget |
| `--epochs` | 100 | Training epochs |
| `--threads` | 16 | CPU threads |
| `--min-length` | 1001 | Minimum contig length (bp) |
| `--no-damage-infonce` | — | Disable the damage weight on negative pairs (no effect with the default marker weight) |
| `--no-scg-infonce` | — | Disable SCG hard negative mining |

---

## EM deconvolution (`amber deconvolve`)

The EM algorithm [14] estimates the relative contribution of two components from terminal mismatches and, optionally, fragment lengths. The output names `ancient` and `modern` refer to model components. Both can contain reads from the same population.

Use `--fixed-damage` to keep damage estimates fixed during EM, and `--no-length-model` to omit length evidence. For multi-library polishing, use a manifest and keep the alignments separate. See [polishing a co-assembly bin](wiki/Co-assembly.md#polishing-command) for the complete command.

## Output files

| File | Description |
|------|-------------|
| `bins/bin_*.fa` | One FASTA per bin |
| `bins/bin_stats.tsv` | Contig count, total bases, mean coverage and GC content from `bin` |
| `bins/damage_per_bin.tsv` | Per-bin damage profile (C→T, G→A, λ, p_ancient) |
| `bins/run.abin` | Binary run archive for `amber resolve` |
| `deconvolve/ancient_consensus.fa` | Ancient-population consensus FASTA |
| `deconvolve/modern_consensus.fa` | Modern-population consensus FASTA |
| `deconvolve/deconvolution_stats.tsv` | Per-contig deconvolution statistics |
| `deconvolve/position_stats.tsv` | Per-position statistics with `--write-position-stats` |

---

## Validation

Use [CheckM2](https://github.com/chklovski/CheckM2) [15] to assess bin quality:

```bash
checkm2 predict -i bins/ -o bins/checkm2 -x fa --threads 16
awk -F'\t' 'NR>1 && $2>=90 && $3<5' bins/checkm2/quality_report.tsv | wc -l  # HQ count
```

The command counts bins with at least 90% completeness and less than 5% contamination. Full MIMAG quality assessment requires additional checks [13].

---

## Citation

> Fernandez-Guerra A, Wörmer L, Borrel G et al. (2025) Two-million-year-old microbial communities from the Kap København Formation in North Greenland. *bioRxiv* doi: [10.1101/2023.06.10.544454](https://doi.org/10.1101/2023.06.10.544454)

```bibtex
@article{fernandezguerra2025,
  title={Two-million-year-old microbial communities from the {Kap K{\o}benhavn} Formation in North Greenland},
  author={Fernandez-Guerra, Antonio and W{\"o}rmer, Lars and Borrel, Guillaume and others},
  journal={bioRxiv},
  year={2025},
  doi={10.1101/2023.06.10.544454}
}
```

---

## References

1. Kang DD et al. (2019) MetaBAT 2: an adaptive binning algorithm for robust and efficient genome reconstruction from metagenome assemblies. *PeerJ* 7:e7359.
2. Pan S et al. (2022) A deep siamese neural network improves metagenome-assembled genomes in microbiome datasets across different environments. *Nature Communications* 13:2326. doi:[10.1038/s41467-022-29843-y](https://doi.org/10.1038/s41467-022-29843-y)
3. Wang Z et al. (2024) Effective binning of metagenomic contigs using contrastive multi-view representation learning. *Nature Communications* 15:585. doi:[10.1038/s41467-023-44290-z](https://doi.org/10.1038/s41467-023-44290-z)
4. Briggs AW et al. (2007) Patterns of damage in genomic DNA sequences from a Neandertal. *PNAS* 104:14616–21.
5. Jónsson H et al. (2013) mapDamage2.0: fast approximate Bayesian estimates of ancient DNA damage parameters. *Bioinformatics* 29:1682–84.
6. Sawyer S et al. (2012) Temporal patterns of nucleotide misincorporations and DNA fragmentation in ancient DNA. *PLOS ONE* 7:e34131.
7. Jeffrey HJ (1990) Chaos game representation of gene structure. *Nucleic Acids Research* 18:2163–70.
8. Almeida JS et al. (2001) Analysis of genomic sequences by Chaos Game Representation. *Bioinformatics* 17:429–37.
9. van den Oord A et al. (2018) Representation learning with contrastive predictive coding. *arXiv* 1807.03748.
10. Parks DH et al. (2015) CheckM: assessing the quality of microbial genomes recovered from isolates, single cells, and metagenomes. *Genome Research* 25:1043–55.
11. Malkov YA, Yashunin DA (2020) Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE TPAMI* 42:824–36.
12. Traag VA et al. (2019) From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9:5233.
13. Bowers RM et al. (2017) Minimum information about a single amplified genome (MISAG) and a metagenome-assembled genome (MIMAG) of bacteria and archaea. *Nature Biotechnology* 35:725–31.
14. Dempster AP et al. (1977) Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B* 39:1–38.
15. Chklovski A et al. (2023) CheckM2: a rapid, scalable and accurate tool for assessing microbial genome quality using machine learning. *Nature Methods* 20:1203–12.

---

## License

[MIT](LICENSE).
