# Architecture

The command line and [Python API](../user-guide/python-api/index.md) use the same
Rust engine. GWAS reads genotypes once per phenotype batch across sample sets
and runs quality checks and association tests separately for each set.

[![Software layers, a GWAS across three independent sample sets, and the steps for adding a tool or analysis.](../assets/architecture/overview.svg)](../assets/architecture/overview.svg)

[Open the full-size diagram](../assets/architecture/overview.svg)

## A. From interfaces to computation

The shared Rust interface translates CLI or Python options into a tool
configuration and runs the selected tool. Each tool handles its own inputs,
computation and outputs. For example,
[`gwas`](../user-guide/gwas.md) reads [ROAR genotypes](../user-guide/formats.md#genetic-data-roar-format)
and uses bitmap intersections to select participants. [`pheno-assoc`](../user-guide/pheno-assoc.md)
works directly with phenotype tables, without a genotype dataset.
Both write partitioned Parquet results and [run metadata](../user-guide/run-metadata.md).

## B. One genotype block, three sample sets

Suppose you define three independent [sample sets](../user-guide/formats.md#sample-sets),
A, B and C, in one ROAR dataset. GWAS reads each genotype block once per
[phenotype batch](../user-guide/gwas.md#running-thousands-of-phenotypes), then
uses it for all three sets.

1. **Order samples (optional).** At [conversion](../user-guide/convert.md#layout-optimization),
   placing the members of each sample set together can make its bitmap more compact.
   Sample order does not determine sample-set membership.
2. **Decode the block.** A Roaring container covers a range of sample indices.
   GWAS decodes a container if its range includes a sample from any selected
   set. If every range includes a selected sample, GWAS decodes them all.
3. **Analyze each sample set.** [Variant QC](../user-guide/gwas.md#variant-qc-filters)
   uses the configured sample set. The masks show a few participants from a larger
   study. All three members of A shown here count toward variant QC. Only two
   have a recorded phenotype and can enter the test for that trait.
   If you supply [WGR predictions](../user-guide/wgr.md), GWAS uses
   the leave-one-chromosome-out (LOCO) offsets for that sample set.
4. **Optionally pool results.** Use `gwas --meta-output-dir` during the scan or
   run [`meta`](../user-guide/meta.md) on saved GWAS results. Both combine
   estimates across sample sets by inverse-variance weighting (IVW).

## C. Adding a tool or analysis

Most empiROAR tools perform statistical analyses. Others convert genotypes,
check sample quality or filter variants. Both kinds follow the same pattern.

Start with a statistical method or data operation, then build a processing
pipeline that reads inputs, applies the method or operation and writes outputs.
For example, an association test and a variant filter can share the same
genotype reader. The test writes association statistics, while the filter
writes a ROAR dataset containing only the retained variants.

Expose the pipeline through the shared Rust interface. The CLI argument
definitions also drive [generation of Python configurations](https://github.com/empirico-oss/empiROAR/tree/main/xtask),
so a new option has a single definition for both interfaces.
