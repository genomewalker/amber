# aDNA Feature Space

Each contig is described by a list of numbers, and contigs with similar
numbers end up in the same bin. With one library the list has 157 numbers:
128 learned by the neural network, 20 that describe DNA damage and fragment
length, and 9 that describe sequence composition patterns (chaos game
representation, CGR). The last 29 are calculated directly and added after
training, so the network does not change them.

---

## Encoder (128 dims)

The encoder learns from 136 composition coordinates and two coverage
coordinates per library. AMBER appends the following 20 pooled features
to the learned vector. The [co-assembly guide](Co-assembly.md) gives
the additional dimensions for multiple BAMs.

## Damage profile (10 dims)

The binning profile uses eligible terminal observations per contig. With $x$ mismatches in $n$ opportunities, the smoothed rate is $(x + 0.5)/(n + 1)$. At zero opportunities this returns 0.5, which carries no evidence of damage.

**Dimensions 1–5:** C→T rate at 5′ positions 1, 2, 3, 4, 5

At each position $x$ counts reads with T opposite reference C and $n$ counts
eligible observations of reference C. Reverse the strand and use G→A
for the other end.

**Dimensions 6–10:** G→A rate at 3′ positions 1, 2, 3, 4, 5 (analogous, measured from the 3′ end).

**Interpretation.** Look for an excess of terminal mismatches relative to internal positions and check the number of eligible bases. Read clipping, library preparation and reference choice affect the profile. A flat profile alone cannot establish that a contig is modern.

---

## Decay parameters (2 dims)

Damage is highest at the last base and falls off further in. These two
numbers describe how fast it falls.

**Dim 11: $\lambda_{5'}$:** decay constant fitted to the 5′ C→T profile
**Dim 12: $\lambda_{3'}$:** decay constant fitted to the 3′ G→A profile

For positions $p = 0,\dots,4$ with rate $r_p$ above 0.011, AMBER regresses
$\ln(r_p - 0.01)$ on $p$. It clamps the negative slope to [0.1, 2.0]
and the exponentiated intercept to [0.01, 0.5]. An indeterminate fit
uses $\lambda = 0.5$ and amplitude 0.1. The embedding uses $\lambda/2$ for each end.

## Fragment length (2 dims)

**Dim 13:** Mean fragment length (bp) of reads mapped to the contig, normalised by 150
**Dim 14:** Std dev of fragment lengths, normalised by 50

For the binning feature, each eligible alignment contributes a length. AMBER uses positive BAM `TLEN` below 10,000 bp for paired records without the second-mate flag. It uses query length otherwise, including for second mates. The resulting feature mixes query lengths and template lengths. For an insert-size distribution, measure each valid pair once from the source alignments.

---

## Damage-stratified coverage (2 dims)

**Dim 15:** $\ln(1 + \text{coverage from high-damage reads})/5$
**Dim 16:** $\ln(1 + \text{coverage from low-damage reads})/5$

The high-damage channel sums the alignment length feature for reads with
$p > 0.6$ and divides by contig length. The low-damage channel does the same
for $p < 0.4$. Intermediate values contribute to neither channel. By contrast
the library-specific depth features use soft probability weights.

The ratio of high-damage coverage to the sum of both coverage channels describes the classified reads. Its precision depends on coverage. When both channels have zero coverage the ratio is undefined.

---

## Mismatch spectrum (4 dims)

Terminal substitution rates beyond the primary C→T and G→A signals:

**Dim 17:** T→C rate at 5′
**Dim 18:** C→T rate at 3′
**Dim 19:** All other mismatch types at 5′
**Dim 20:** All other mismatch types at 3′

---

## CGR features (9 dims)

Chaos game representation (CGR) draws a sequence as points on a square grid,
and different genomes leave different textures. AMBER computes CGR at three resolutions (k = 4, 5, 6 corresponding to 16×16, 32×32, 64×64 grids) and extracts three metrics at each:

Each scale contributes Shannon entropy divided by log₂ of the number of
occupied cells when more than one cell is occupied, the occupied fraction
of the grid and the variance of cell counts divided by their squared mean.
The nine coordinates comprise six between-scale changes and the three values
at resolution 32. Each is multiplied by a length weight
$1/\left(1 + (4000/L)^{4/\ln 10}\right)$ for a contig of $L$ bp, which is 0.5 at 4 kb.

## Feature normalisation

The default graph uses L2 normalisation of each concatenated vector.
For $S \ge 2$, the seven coordinates per library precede the CGR block.
See the [library feature equations](Co-assembly.md#library-features).

## Summary table for one library

| Range | Dims | Feature group |
|-------|------|---------------|
| 1–128 | 128 | InfoNCE encoder embeddings |
| 129–138 | 10 | Damage profile (C→T 5′ pos 1–5, G→A 3′ pos 1–5) |
| 139–140 | 2 | Decay parameters (λ₅, λ₃) |
| 141–142 | 2 | Fragment length (mean, std) |
| 143–144 | 2 | Damage-stratified coverage (high-damage, low-damage) |
| 145–148 | 4 | Mismatch spectrum (T→C at 5′, C→T at 3′, other at 5′, other at 3′) |
| 149–157 | 9 | CGR: 6 scale-transition slopes (ΔH, ΔO, ΔL at 16→32 and 32→64) + H₃₂, O₃₂, L₃₂ |
| **Total** | **157** | |
