# AMBER — Ancient Metagenomic BinnER

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/genomewalker/amber/blob/main/LICENSE)

AMBER sorts the pieces of an assembled metagenome into draft genomes. This
step is called binning. A metagenome is DNA sequenced from a whole community,
such as the microbes in a sediment core. Assembly joins the reads into longer
sequences called contigs, but it does not say which contigs come from the same
organism.

AMBER groups contigs using three kinds of evidence: the base composition of
each contig, how many reads cover it, and the damage that old DNA collects at
the ends of its molecules. Contigs from one ancient genome tend to agree on
all three. AMBER can also call a consensus sequence from the reads while
allowing for that damage, and it can combine several sequencing libraries.

## Where to start

- To bin one dataset from start to finish, follow the [Quick Start Tutorial](Quick-Start-Tutorial).
- For several libraries from one assembly, read [Co-assembly and joint calling](Co-assembly).
- For how each step works, with the formulas, read [Methods and Model](Methods-and-Model) and [aDNA Features](aDNA-Features).
- To look up an option or an output file, use the [Command Reference](Command-Reference) and [Output Formats](Output-Formats).

---

See the [installation instructions](https://github.com/genomewalker/amber/blob/main/README.md#installation) for the LibTorch build required by `amber bin`.
