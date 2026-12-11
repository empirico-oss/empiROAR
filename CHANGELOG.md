# Changelog

All notable changes to empiROAR are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, minor releases may change command-line options and output schemas;
such changes are listed under "Changed" or "Removed".

## [0.3.0] - Unreleased

First public release. empiROAR is a toolkit for genotype QC, linkage
disequilibrium (LD), relatedness, PCA, whole-genome regression, genome-wide
association studies (GWAS) and meta-analysis, with a Rust core, a command-line
interface (`empiroar`) and a Python API. Earlier internal versions are not
documented here.

### Added

- ROAR genotype format: Roaring bitmaps in Parquet, readable from local paths
  and from `gs://` and `s3://` locations without a local copy.
- `convert`: import and export of PLINK BED, PGEN, BGEN, VCF and BCF.
- Data preparation: `variant-filter`, `variant-qc`, `sample-qc` and the LD
  commands `ld`, `ld-prune` and `ld-clump`.
- Relatedness and structure: `king`, `grm` (dense and sparse, with SAIGE and
  GCTA output formats), and `pca` / `pca-project`.
- Association: `wgr` (REGENIE-style ridge regression with leave-one-chromosome-out
  offsets), `gwas` (score tests with Firth and saddlepoint corrections for binary
  traits, and a Fisher's exact fallback), `gwas-conditional` and `pheno-assoc`.
- `meta`: inverse-variance-weighted fixed-effect and DerSimonian-Laird
  random-effects meta-analysis across sample sets.
- Experimental commands, under `empiroar experimental` and built into the default
  release binary: `finemap-susiex`, `mr`, `multicombo`, `gwas-filter`,
  `hail-filter`, `burden` and `sample`. They carry no stability promise.
- Run metadata: every analysis writes a metadata file recording its
  inputs, parameters and outputs.
- Python API (`empiroar.core`, `empiroar.results`) with optional pandas, Polars,
  PySpark and plotting extras, and the `empiroar-workflows` orchestration package.
- Wheels for Linux x86-64, Linux ARM64 and Apple Silicon macOS, and the
  `empirico/empiroar` Docker image.
- `empiroar citation` and `empiroar.core.citation()` print the citation for the
  installed build.

[0.3.0]: https://github.com/empirico-oss/empiroar/releases/tag/v0.3.0
