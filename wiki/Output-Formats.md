# AMBER output files

Paths below are relative to the output directory passed to each command.
Files vary by version, options and input. Read the header of each TSV.

## Binning and consensus

| File | Contents |
| --- | --- |
| `bin_*.fa` | Contig sequences for a bin. Identifiers are local to the run. |
| `bin_stats.tsv` | Per-bin statistics. The bin and resolve commands use different columns. |
| `run.abin` | Archive produced by binning and read by `amber resolve`. |
| `coverage_per_sample.tsv`, `damage_per_sample.tsv` | Library-specific summaries for multi-BAM binning. |
| `damage_per_bin.tsv` | Fitted damage parameters and classification when damage information is available. |
| `smiley_plot_rates.tsv` | `bin` writes one row per contig with `ct_5p_0` and `ga_3p_0` as the outermost positions. `resolve` writes one row per bin and position, starting at 1. |

The `bin` rates include pseudocounts. At zero opportunities the value
is 0.5. Use [the counts and rate definition](aDNA-Features.md) to
distinguish a missing observation from a measured substitution.

A bin identifier is insufficient to join reports from different runs.
Keep the assembly and run identifiers, compare contig membership and
retain a sequence checksum. Use the CheckM2 quality report for external
quality estimates.

## Fragment placements

`amber reassign --out` writes a coordinate-ordered BAM. The output
dictionary contains only references with retained placements. Reference
and mate IDs are remapped, so join files on contig names. Index the new
BAM separately. The command retains the original primary/secondary flags.

| Tag | Type | Meaning |
| --- | --- | --- |
| `ZP` | f | Conditional placement probability after the final adjustment. |
| `ZS` | f | MD and quality score for this record. |
| `ZF` | f | Placement score shared by mates, or `ZS` for one record. |
| `ZU` | Z | With `--keep-orphan-mates`, `pair`, `single-mate` or `single-end`. |

See the [placement model](Co-assembly.md#mixture-fit) before counting records.
An alternative alignment is another candidate for the same fragment.

## Consensus and damage

A single-library `amber deconvolve` call writes to its output directory.
For a manifest run, inspect the per-library calls under
`libraries/<library>/level_<level>/calls/` and the sample-level outputs.
Check `complete.tsv` before consuming a completed manifest run.

| File | Contents |
| --- | --- |
| `ancient_consensus.fa`, `modern_consensus.fa` | Sequences inferred from the fitted mixture components. The labels do not establish ages. |
| `all_consensus.fa` | Consensus for the all-molecule channel when requested. |
| `deconvolution_stats.tsv` | Per-contig statistics. |
| `position_stats.tsv` | Position-level evidence with `--write-position-stats`. |
| `damage_model.tsv` | Fitted curve amplitudes, decay constants, baselines and classification. |
| `damage_profile.tsv` | Per-contig substitution frequencies against the input assembly. |
| `library_damage_profile.tsv` | Reusable profile with provenance and counts when requested. |
| `interior_damage.tsv` | Independent-reference mismatch counts with `--independent-damage`. |

In `interior_damage.tsv`, rank 1 is the outermost base. For a pooled
frequency, sum mismatches and opportunities separately across libraries,
then divide. A position with no opportunities has no estimate. A fitted
amplitude and an observed terminal fraction measure different quantities.
The amplitude limits in `damage_model.tsv` use an approximate normal
interval based on the reported standard error.

See the [command reference](Command-Reference.md) for the relevant options.
