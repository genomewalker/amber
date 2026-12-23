# Quick Start Tutorial

This tutorial walks through binning a metagenomic assembly with AMBER, from a BAM file to quality assessment.

## Prerequisites

- AMBER built with LibTorch (CPU or GPU). See the [README installation section](https://github.com/genomewalker/amber/blob/main/README.md#installation)
- [CheckM2](https://github.com/chklovski/CheckM2) for bin validation
- A sorted, indexed BAM file of reads mapped to assembled contigs

---

## Step 1: Prepare inputs

```bash
# Sort and index BAM if not already done
samtools sort -@ 16 mapped.bam -o mapped.sorted.bam
samtools index mapped.sorted.bam

# Verify
samtools flagstat mapped.sorted.bam
```

**Minimum contig length:** AMBER uses contigs ≥ 1,001 bp by default. Shorter contigs are excluded from binning but remain in the assembly.

---

For a co-assembly, keep one indexed BAM per library. Repeat `--bam` in
the binning command. Save multi-placement alignments for [fragment
reassignment and joint calling](Co-assembly), which use a separate
BAM per library and a sample manifest.

## Step 2: Single run

```bash
amber bin \
    --contigs assembly/final.contigs.fa \
    --bam mapped.sorted.bam \
    --encoder-seed 42 \
    --random-seed 1006 \
    --resolution 5.0 \
    --bandwidth 0.2 \
    --partgraph-ratio 50 \
    --encoder-restarts 3 \
    --leiden-restarts 25 \
    --threads 16 \
    --output run1/

# Expected output:
# run1/        — one FASTA per bin
# run1/run.abin     — binary archive for resolve
# run1/bin_stats.tsv
# run1/damage_per_bin.tsv
```

---

## Step 3: Combine several runs

Runs that start the neural network from different random seeds can bin a few
contigs differently. Run several, keeping the clustering seed fixed, and
combine them with `amber resolve`, which keeps the groupings the runs agree on.

```bash
for seed in 42 7 123; do
    amber bin \
        --contigs assembly/final.contigs.fa \
        --bam mapped.sorted.bam \
        --encoder-seed $seed \
        --random-seed 1006 \
        --resolution 5.0 --bandwidth 0.2 --partgraph-ratio 50 \
        --encoder-restarts 3 --leiden-restarts 25 \
        --threads 16 \
        --output run_seed${seed}/
done

# Aggregate
amber resolve \
    --runs run_seed42/run.abin run_seed7/run.abin run_seed123/run.abin \
    --contigs assembly/final.contigs.fa \
    --output consensus_bins/
```

---

## Step 4: Validate with CheckM2

```bash
conda activate checkm2

checkm2 predict \
    -i consensus_bins/ \
    -o consensus_bins/checkm2 \
    -x fa \
    --threads 16

# Count bins meeting the completeness and contamination thresholds (≥90% complete, <5% contamination)
awk -F'\t' 'NR>1 && $2>=90 && $3<5' \
    consensus_bins/checkm2/quality_report.tsv | wc -l

# View all bins sorted by completeness
awk -F'\t' 'NR>1' consensus_bins/checkm2/quality_report.tsv \
    | sort -t$'\t' -k2 -nr | column -t | head -20
```

---

## Step 5: Check damage profiles

```bash
# Inspect the single-run damage file if produced
if test -f run1/damage_per_bin.tsv; then
    column -t run1/damage_per_bin.tsv | head
fi

# Compute damage on consensus bins:
amber damage \
    --bam mapped.sorted.bam \
    --bins consensus_bins/ \
    --output consensus_bins/damage_stats.tsv \
    --threads 16
```

Compare terminal frequencies with internal positions in the same library.
Check how many eligible bases support each estimate before interpreting a curve.

## Step 6 (optional): call a consensus

```bash
amber deconvolve --contigs assembly/final.contigs.fa --bam mapped.sorted.bam \
    --output calls --write-position-stats --threads 16
```

Read [Output formats](Output-Formats) before interpreting the two mixture
components. For multiple libraries, see the [manifest example](Command-Reference#amber-deconvolve).

## Troubleshooting

### No bins meet the quality thresholds
- Check completeness and contamination in the CheckM2 report.
- Verify that `hmmsearch` and `FragGeneScan` are in PATH (both are needed for marker detection)
- Check that contigs are ≥ 1,001 bp and have sufficient coverage

### `amber bin requires LibTorch support`
- Rebuild with `-DAMBER_USE_TORCH=ON -DCMAKE_PREFIX_PATH=$CONDA_PREFIX`
- See the [README](https://github.com/genomewalker/amber/blob/main/README.md#installation)
