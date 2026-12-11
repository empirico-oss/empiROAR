# empiroar

A high-performance genetic analysis toolkit written in Rust, with a Python API and a
command-line interface.

- **Analyses**: REGENIE-style whole-genome regression (WGR) with leave-one-chromosome-out
  (LOCO) offsets, GWAS, variant and sample QC, filtering, PCA, meta-analysis, LD and
  conditional association analysis.
- **ROAR format**: compact genotype storage built on Roaring bitmaps, with several
  ancestries kept together in one dataset.
- **Format conversion**: import PLINK, VCF/BCF, BGEN and PGEN; export to PLINK and VCF/BCF.
- **Cloud paths**: local disk, Google Cloud Storage (`gs://`) and Amazon S3 (`s3://`).

## Install

```bash
pip install empiroar
```

Optional extras add integrations:

```bash
pip install "empiroar[pandas]"      # also: polars, pyspark, viz, all
pip install "empiroar[simulation]"  # tree-sequence to ROAR conversion
```

Wheels are published for Linux (x86_64, aarch64) and macOS (Apple Silicon), Python 3.11+.

## Use

```bash
empiroar --help
empiroar <command> --help
```

## Links

- Documentation: https://docs.empiroar.io
- Source and issues: https://github.com/empirico-oss/empiroar
