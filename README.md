<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-hero-dark.svg">
    <img src="docs/assets/logo-hero.svg" alt="empiROAR" width="260">
  </picture>
</h1>

<p align="center">Statistical genetics at any scale, from one trait to a whole biobank.</p>

<p align="center">
  <a href="https://pypi.org/project/empiroar/"><img src="https://img.shields.io/pypi/v/empiroar" alt="PyPI version"></a>
  <a href="https://pypi.org/project/empiroar/"><img src="https://img.shields.io/pypi/pyversions/empiroar" alt="Supported Python versions"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<div align="center">

[Documentation][docs] · [Quickstart][quickstart] · [ROAR format][format] · [Paper][paper]

</div>

empiROAR is an open-source toolkit for genotype QC, linkage disequilibrium (LD), PCA, whole-genome regression, genome-wide association studies (GWAS) and meta-analysis. A single-phenotype GWAS takes two commands, and the same commands run thousands of phenotypes across ancestry groups. It has a Rust core, a command-line interface and a Python API.

## Why empiROAR

Biobanks link genomic and phenotypic data for hundreds of thousands of participants, and most require that analysis runs inside pay-for-use cloud environments. A GWAS at that scale is usually assembled from several tools, with a conversion step between the formats each one prefers and a separate genotype file for each ancestry group.

empiROAR puts those steps under one architecture:

- **One toolkit, one format.** Conversion, QC, LD, PCA, relatedness, whole-genome regression, association testing and meta-analysis all read the same ROAR dataset.
- **Compact genotype storage.** ROAR (Roaring Optimized Allele Representation) stores only the samples that carry each variant, as [Roaring bitmaps](https://github.com/roaringbitmap/roaringbitmap) in [Parquet](https://github.com/apache/parquet-format/) files.
- **Streaming from cloud storage.** Pass a `gs://` or `s3://` path anywhere a file is expected. Genotypes are read from the bucket without a local copy.
- **Many phenotypes and ancestry groups in one pass.** Each block of variants is read once and reused for every phenotype and every sample set, and the groups can be meta-analyzed in the same run.
- **Native cloud-enabled workflow orchestration** [empiroar-workflows](python/empiroar-workflows/README.md) provides extensive workflow-level state management and enables large-scale fan-out operations commonly performed in biobank-scale analysis. Workflows can be executed locally or in the cloud, including on All-of-Us Researcher Workbench.
- **Works with existing tools.** `convert` imports PLINK BED, PGEN, BGEN, VCF and BCF, and exports back to those formats when another tool needs the data.

Benchmarks against PLINK 2, Hail, REGENIE, SAIGE and fastGWA, with methods and caveats, are in the [paper walkthrough][paper].

empiROAR is in active development, working toward a stable 1.0 release in 2027. Its core features have been validated and used internally for several biobank-scale analyses.

## Install

```bash
# Python 3.11+
pip install empiroar
```
The package installs both the `empiroar` CLI and the Python API. Extras add DataFrame conversion and plotting: `empiroar[pandas]`, `empiroar[polars]`, `empiroar[pyspark]` and `empiroar[viz]`.

Wheels are published for Linux x86-64, Linux ARM64 and Apple Silicon Macs. See [Where it runs](#where-it-runs) for the exact requirements.

### Docker
```bash
docker run --rm empirico/empiroar:latest --help
```

For more information on installation options, see the following:
- [Installation guide](docs/getting-started/standard-install.md)
- [Docker](docs/getting-started/docker.md)
- [Installing from source](docs/getting-started/installing-from-source.md)

## Quick start

Convert genotypes to ROAR once per dataset, then run the association test. Paths and the phenotype name are placeholders.

Command line:

```bash
# Convert PLINK files to ROAR
empiroar convert \
    --bed-glob 'plink/chr*.bed' \
    --output data/genotypes

# Run the GWAS
empiroar gwas \
    --genetic-data data/genotypes \
    --phenotype-data data/pheno.tsv \
    --covariate-data data/covariates.tsv \
    --phenotypes asthma \
    --output results/gwas
```

Python:

```python
from empiroar.core import ConvertConfig, GwasConfig
from empiroar.results import GwasResults

# Convert PLINK files to ROAR
ConvertConfig("data/genotypes", bed_glob="plink/chr*.bed").run()

# Run the GWAS
handle = GwasConfig(
    "data/genotypes",
    "data/pheno.tsv",
    "results/gwas",
    covariate_data="data/covariates.tsv",
    phenotypes=["asthma"],
).run()

# Read the results as a DataFrame (needs empiroar[pandas])
gwas = GwasResults.from_run(handle)
top = gwas.results.sort("p_value").to_pandas(limit=1_000)
```

Phenotypes and covariates are wide tables with one column per variable, as Parquet, CSV or TSV.

To correct for relatedness and population structure, run `empiroar wgr` first and pass its output to `gwas` with `--loco-root`. To analyze several ancestry groups in one run, name each group with `--sample-set`:

```bash
empiroar gwas \
    --genetic-data data/genotypes \
    --phenotype-data data/pheno.parquet \
    --covariate-data data/covariates.parquet \
    --phenotypes asthma \
    --sample-set EUR=eur.fam \
    --sample-set AFR=afr.fam \
    --loco-root results/wgr \
    --meta-output-dir results/meta \
    --output results/gwas
```

The [quickstart][quickstart] walks through the full pipeline, from QC to meta-analysis. The [end-to-end Python example](docs/user-guide/end-to-end-example.md) goes from a VCF to WGR, GWAS and meta-analysis, locally or with Google Cloud Batch.

## If you already use PLINK or REGENIE

Each routine step has a matching command. Each command works on its own, on one cohort and one phenotype.

| Task | What you may run today | In empiROAR |
| --- | --- | --- |
| Variant and sample QC | PLINK 2 frequency, missingness and HWE reports; Hail sample QC | `empiroar variant-qc`, `empiroar sample-qc` |
| LD pruning and clumping | PLINK 2 `--indep-pairwise`, PLINK `--clump` | `empiroar ld-prune`, `empiroar ld-clump` |
| Principal components | PLINK 2 `--pca`, Hail PCA | `empiroar pca` |
| Relatedness | KING, GCTA or SAIGE relationship matrices | `empiroar king`, `empiroar grm` |
| Whole-genome regression | REGENIE step 1 | `empiroar wgr` |
| Association testing | REGENIE step 2, PLINK 2 `--glm` | `empiroar gwas` |
| Meta-analysis | METAL | `empiroar meta`, or inline with `gwas` |

## What is in the toolkit

Every tool exposes a CLI command and a corresponding python interface. The [commands overview](docs/user-guide/commands.md) lists them all, and `empiroar <command> --help` prints the options.

| Area | Commands | What they do |
| --- | --- | --- |
| Data preparation | [`convert`](docs/user-guide/convert.md), [`variant-qc`](docs/user-guide/variant-qc.md), [`sample-qc`](docs/user-guide/sample-qc.md), [`variant-filter`](docs/user-guide/variant-filter.md) | Import and export genotype formats; QC metrics and filtering, for several sample sets in one pass |
| Relatedness and structure | [`king`](docs/user-guide/king.md), [`grm`](docs/user-guide/grm.md), [`pca`, `pca-project`](docs/user-guide/pca.md) | KING-robust kinship; sparse or dense relationship matrices in SAIGE and GCTA formats; principal components, loadings and projection of new samples |
| Association | [`wgr`](docs/user-guide/wgr.md), [`gwas`](docs/user-guide/gwas.md), [`gwas-conditional`](docs/user-guide/gwas-conditional.md), [`pheno-assoc`](docs/user-guide/pheno-assoc.md) | REGENIE-style ridge regression with leave-one-chromosome-out predictions; linear regression for quantitative traits and score tests with Firth, saddlepoint or Fisher's exact correction for binary traits; conditional analysis; phenotype-to-phenotype associations |
| Post-association | [`meta`](docs/user-guide/meta.md), [`ld`, `ld-prune`, `ld-clump`](docs/user-guide/ld.md) | Fixed-effect and DerSimonian–Laird random-effects meta-analysis; windowed r², pruning and clumping |
| Managed distributed analyses | [`empiroar-workflows`](docs/user-guide/python-api/empiroar-workflows/quickstart.md) | Tools for managing large-scale cloud-native analyses that require distributed compute |
| Experimental | `mr`, `finemap-susiex`, `gwas-filter`, `hail-filter`, `multicombo` ([overview](docs/user-guide/commands.md#experimental-tools)) | Run as `empiroar experimental <tool>`. These may change or be removed in any release, and have no tool guide |

Results are written as Parquet. The [Python API guide](docs/user-guide/python-api/core.md) covers running tools and reading results and run metadata.

## The ROAR format

At most variants, nearly every sample is homozygous for the common allele. ROAR (Roaring-Optimized Allele Representation) does not write those genotypes down. For each variant it stores three sets of sample numbers: who is heterozygous, who is homozygous for the rarer allele, and whose call is missing. The sets are compressed as Roaring bitmaps inside Parquet files partitioned by chromosome.

Allele counts, QC filters and cohort subsets become set operations on those lists, so a rare variant costs a few operations however large the cohort is.

The [ROAR format page][format] explains the encoding with interactive figures. The user reference can be found here: [formats](https://docs.empiroar.io/latest/user-guide/formats/).


## Where it runs

| Build | Requirements | Linear algebra |
| --- | --- | --- |
| Wheel, Linux x86-64 | glibc 2.35 or later; a CPU with AVX2 or later | Intel MKL |
| Wheel, Linux ARM64 | glibc 2.35 or later | OpenBLAS |
| Wheel, macOS | Apple Silicon, macOS 11 or later | Apple Accelerate |
| Docker image | `linux/amd64`, Debian 12 (bookworm); a CPU with AVX2 or later | Intel MKL |

The x86-64 builds are compiled for the x86-64-v3 level. They fail with an illegal-instruction error on older CPUs, and run unchanged on newer ones, including those with AVX-512. There are no Windows or Intel Mac builds.

## Limitations

- **Hard calls only.** ROAR stores genotype hard calls. Dosages and genotype probabilities are converted to hard calls on `convert`, by a rule you choose, and phase is dropped. See [dosage vs hard calls](docs/user-guide/dosage-vs-hard-calls.md). Keep the source VCF or BGEN if a study needs them.
- **Biallelic rows.** A multi-allelic VCF site is split on `convert` into one row per alternate allele by default (`--vcf-multiallelic`). No joint multi-allelic representation is kept.
- **Burden testing.** Support for gene-burden testing is limited.
- **Supported builds.** Only the builds listed under [Where it runs](#where-it-runs) are published: Linux x86-64 and ARM64 with glibc 2.35 or later, and Apple Silicon Macs. To build from source see the [docs site](https://docs.empiroar.io/latest/getting-started/installing-from-source/)
- **Benchmark environment.** The published benchmarks were run with the Linux x86-64 build (Intel MKL) in the Debian 12 Docker image, on Google Cloud C4 instances (5th Gen Intel Xeon, Emerald Rapids). The Linux ARM64 and macOS builds use OpenBLAS and Accelerate, so their performance may differ.
- **Cloud workflows.** The cloud workflows were developed on the All of Us Researcher Workbench. Support for the UK Biobank Research Analysis Platform is planned.

## Citing empiROAR

If you use empiROAR in published work, please cite the paper and the build that produced the results.

> Jakubosky, D., Avila, R., Bartell, E., Romer, Z., Stepanovich, G., Karra, N., McInnes, G., Bruse, S., Cajes, B. & Gottesman, O. empiROAR: a next-generation toolkit for biobank-scale genetic studies. Manuscript in preparation (2026).

This entry will be replaced with the preprint reference when it is posted.

`empiroar citation` and `empiroar.core.citation()` print the citation for the build you ran, including the version and commit. `empiroar citation --bibtex` prints the same facts as a BibTeX entry. [CITATION.cff](CITATION.cff) names the last tagged release.

empiROAR builds on published methods, including REGENIE ([Mbatchou et al. 2021](https://doi.org/10.1038/s41588-021-00870-7)) for whole-genome regression and PLINK ([Purcell et al. 2007](https://doi.org/10.1086/519795); [Chang et al. 2015](https://doi.org/10.1186/s13742-015-0047-8)) for formats and command conventions. For citations of the methods each command implements, see the [references](docs/references.md).

## Getting help

Ask questions and get usage help in [GitHub Discussions](https://github.com/empirico-oss/empiroar/discussions). Open a [GitHub issue](https://github.com/empirico-oss/empiroar/issues) for bug reports and feature requests. Report security problems privately, as described in [SECURITY.md](SECURITY.md).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. It covers development setup, pull request expectations, and commit sign-off under the [Developer Certificate of Origin](https://developercertificate.org/).

**Never post personal data, including real genetic or health data,** in issues, pull requests, or attachments. Use synthetic data for fixtures and bug reproductions. If you post sensitive data by accident, report it privately through the Security tab, as described in [SECURITY.md](SECURITY.md).

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

empiROAR is released under the [MIT License](LICENSE). Copyright (c) 2026 Empirico Inc. and its contributors. Third-party license notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

[docs]: https://docs.empiroar.io
[quickstart]: https://empiroar.io/quickstart
[format]: https://empiroar.io/format
[paper]: https://empiroar.io/paper
