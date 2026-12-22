# AMBER command reference

Use `amber <command> --help` with the binary that produced your results.

## amber bin

```bash
amber bin --contigs assembly.fa --bam reads.bam --output run1
```

Repeat `--bam` for each library mapped to a common co-assembly. All BAMs
must use that assembly's sequence names and coordinates. Alternatively use
`--bams FILE` with one path per line and an optional tab-separated label.
Labels must be unique. See the [co-assembly model](Co-assembly.md).

| Option | Use |
| --- | --- |
| `--encoder-seed`, `--random-seed` | Set base training and clustering seeds. |
| `--encoder-restarts` | Train multiple encoders within one invocation. |
| `--leiden-restarts` | Set the Leiden restart budget. |
| `--edge-mismatch-penalty` | Reduce weights for edges with discordant damage or tetranucleotide composition. |
| `--min-length` | Set the contig length threshold in bp. |
| `--hmm`, `--bacteria-ms`, `--archaea-ms` | Supply marker profiles and marker sets. |
| `--coverage-weight` | Coverage weighting mode (`all`, `primary` or `zp`). |
| `--logcov-weight` | Append weighted log-depth features for multiple libraries. |
| `--threads` | Set the thread count. |

## amber resolve

Combine archives from separate runs on the same assembly. Supply the
original contigs to export the consensus sequences.

```bash
amber resolve --runs run1/run.abin run2/run.abin run3/run.abin \
  --contigs assembly.fa --output resolved --bandwidth 0.2 \
  --min-cobin-frac 0.667 --restarts 25
```

The default minimum fraction is exactly 2/3, inclusive. The example uses
an explicit threshold of 0.667. For contigs
observed in all three runs, two shared assignments pass the default,
whereas the example requires three. The restart budget is shared across the
resolution sweep. Keep each run's membership and quality report.

## amber reassign

```bash
amber reassign --bam library.placements.bam --out weighted.bam
samtools index weighted.bam
```

Supply an indexed coordinate-sorted BAM with MD tags and a new output
path. Retain the alternative placements on the entire assembly. Repeat
per library. The command writes [placement tags](Output-Formats.md#fragment-placements).

| Option | Default | Meaning |
| --- | ---: | --- |
| `--min-length` | 30 | Inclusive minimum query length in bases. |
| `--max-length` | 10000 | Inclusive maximum query length, at most 50000. |
| `--min-identity-pct` | 90 | Minimum MD identity per alignment, 0 to 100. |
| `--threads` | 8 | Positive worker count for EM and BAM compression. |
| `--keep-orphan-mates` | off | Use alternatives of one mate when the fragment has no complete placement. |

## amber deconvolve

```bash
amber deconvolve --contigs assembly.fa --bam reads.bam --output calls
```

This command supports consensus polishing and damage-based mixture
estimation. The installed AMBER binary has no separate `polish` command.

For multiple libraries, replace `--bam` with `--bam-list manifest.tsv`.
The `--bams` list for `bin` has a different format.
Use a tab-separated header and one row per library. Assign a shared
sample identifier only to libraries intended for pooled calling.

```text
library	sample	bam
lib1	pool	lib1.bam
lib2	pool	lib2.bam
```

| Option | Use |
| --- | --- |
| `--pair-ends` | Use the outer ends of reciprocal pairs. A singleton supplies its 5′ end only. |
| `--fixed-damage` | Hold the fitted parameters fixed during EM. |
| `--write-damage-profile` | Export a reusable profile with provenance. Requires `--fixed-damage`. |
| `--damage-genotype` | Estimate genotypes using damage profiles trained on other contigs. |
| `--joint-genotype` | Combine libraries with placement weights and check allele conflicts. |
| `--genotype-oxidation` | Include an oxidation error channel. |
| `--independent-damage` | Export a separate diagnostic based on interior bases from other endpoint families. |
| `--write-position-stats` | Write per-position evidence to `position_stats.tsv`. |

These switches have dependencies. For joint calling, use the complete
[polishing example](Co-assembly.md#polishing-command).

## amber damage

Use an indexed BAM and a directory of bin FASTAs.

```bash
amber damage --bam reads.bam --bins resolved --output damage.tsv
```

## amber seeds

```bash
amber seeds --contigs assembly.fa --hmm auxiliary/checkm_markers_only.hmm --output seeds.txt
```

## amber chimera

```bash
amber chimera --contigs assembly.fa --bam reads.bam --output chimeras
```

See [Output formats](Output-Formats.md) for the corresponding files.
