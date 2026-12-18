<h1>
  <img src="assets/logo-hero.svg#only-light" alt="empiROAR" width="260">
  <img src="assets/logo-hero-dark.svg#only-dark" alt="empiROAR" width="260">
</h1>

**Genetic studies at any scale, from one trait to a whole biobank**

empiROAR is an open-source toolkit, developed by [Empirico](https://empiri.co/), for genotype QC, LD, PCA, whole-genome regression, GWAS and meta-analysis. Run a single-phenotype GWAS or thousands of phenotypes across multiple ancestries.

It runs on a laptop, on a cloud VM, or in a Jupyter notebook on the All of Us Researcher Workbench, and can read your genotype files straight from cloud storage.

## Overview

The [quickstart](https://empiroar.io/quickstart) shows how to convert genotypes and run a genome-wide association study (GWAS). To account for relatedness and population structure, you can add a [whole-genome regression (WGR) step](user-guide/wgr.md). It generates leave-one-chromosome-out (LOCO) predictions for each trait. Pass the output directory to [`gwas`](user-guide/gwas.md#use-loco-offsets-from-wgr) with `--loco-root`.

The same dataset supports [sample QC](user-guide/sample-qc.md), [variant QC](user-guide/variant-qc.md), [linkage disequilibrium (LD) analysis](user-guide/ld.md), [principal component analysis (PCA)](user-guide/pca.md) and [conditional association analysis](user-guide/gwas-conditional.md).

### Architecture

How does empiROAR analyze several sample sets without rereading genotypes for each one? The [architecture walkthrough](architecture/overview.md) follows a genotype block from a shared read to separate association tests.

[![The CLI and Python API share a Rust interface for tool configuration and execution. GWAS reads each block once per phenotype batch and tests each sample set separately.](assets/architecture/overview.svg)](assets/architecture/overview.svg)

### ROAR format

[ROAR](user-guide/formats.md#genetic-data-roar-format) stores hard calls in Parquet files partitioned by chromosome. For each variant, three [Roaring bitmaps](https://roaringbitmap.org/) record the sample indices of heterozygotes, homozygotes for the encoded allele and samples with missing calls.

### Interface

Use the [command-line tools](user-guide/commands.md) in shell scripts and bioinformatics pipelines. The [Python API](user-guide/python-api/index.md) lets you configure analyses, run them and read the results in a notebook or application. Both interfaces use the same Rust engine.

## Key features

- **Format conversion.** [`convert`](user-guide/convert.md) reads and writes PLINK BED, PGEN, BGEN, VCF and BCF. It can also import [msprime/tskit tree sequences](user-guide/formats.md#tree-sequences-msprimetskit).
- **Parallel streaming.** GWAS processes genotype blocks in parallel, so the full dataset can exceed available memory. You can stream blocks directly from [Amazon S3 or Google Cloud Storage](user-guide/cloud-storage.md).
- **CPU optimizations.** empiROAR uses SIMD instructions for bitmap operations. The Linux x86-64 wheels use Intel MKL for linear algebra.
- **Multiple ancestry groups.** Use `--sample-set` to analyze groups separately in one pass over the genotypes. You can [meta-analyze](user-guide/meta.md) the group results in the same run.
- **Workflow orchestration.** [`empiroar-workflows`](user-guide/python-api/empiroar-workflows/quickstart.md) runs analyses locally or distributes them across Google Cloud Batch jobs. See the [All of Us walkthrough](https://empiroar.io/all-of-us) for a Workbench example.

## Quick start

For a complete workflow, follow the [end-to-end Python example](user-guide/end-to-end-example.md), with local and Google Cloud Batch versions.

### Requirements

- **Python 3.11+**
- **Linux x86-64** (glibc 2.35+, CPU with AVX2), **Linux ARM64** (glibc 2.35+) or an **Apple Silicon Mac** (macOS 11+). Other platforms need a [source build](./getting-started/installing-from-source.md), which also requires Rust.

### Install

Install the command-line tools and Python API with pip or uv.

```shell
pip install empiroar
# or
uv pip install empiroar
```

See the [installation guide](getting-started/standard-install.md) for supported platforms and optional dependencies. The Python example below uses `empiroar-workflows`. Install it with `pip install "empiroar[workflows]"`.

### Basic GWAS pipeline

This example uses three steps to run a GWAS with LOCO correction.

[Convert genotypes](user-guide/convert.md) → [Fit the WGR model](user-guide/wgr.md) → [Run GWAS](user-guide/gwas.md)

=== "CLI"

    ```bash
    # Step 1: Convert PLINK to ROAR format
    empiroar convert --bed-glob 'plink/chr*.bed' --output data/genotypes --min-mac 10

    # Step 2: Generate LOCO offsets
    empiroar wgr \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --output results/loco_offsets/

    # Step 3: Run GWAS with LOCO correction
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --loco-root results/loco_offsets/ \
        --phenotypes asthma \
        --output results/gwas/
    ```

=== "Python"

    ```python
    from pathlib import Path
    from empiroar.core import ConvertConfig, WgrConfig, GwasConfig

    from empiroar.workflows import get_session_context
    from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker

    ctx = get_session_context()
    ctx.set_default_invoker(SubprocessInvoker())  # uses empiroar on PATH


    def local_path(path: str) -> str:
        return str(Path(path).resolve())


    # Step 1: Convert PLINK to ROAR format
    ctx.tools.convert.run(
        ConvertConfig(
            local_path("data/genotypes"),
            bed_glob=local_path("plink/chr*.bed"),
            min_mac=10,
        )
    )

    # Step 2: Generate LOCO offsets
    ctx.tools.wgr.run(
        WgrConfig(
            local_path("data/genotypes"),
            local_path("data/pheno.parquet"),
            local_path("data/covariates.parquet"),
            local_path("results/loco_offsets/"),
            phenotypes=["asthma"],
        )
    )

    # Step 3: Run GWAS with LOCO correction
    ctx.tools.gwas.run(
        GwasConfig(
            local_path("data/genotypes"),
            local_path("data/pheno.parquet"),
            local_path("results/gwas/"),
            covariate_data=local_path("data/covariates.parquet"),
            loco_root=local_path("results/loco_offsets/"),
            phenotypes=["asthma"],
        )
    )
    ```

## Development status

empiROAR is in active development, working toward a stable 1.0 release in 2027. Its core features have been validated and used internally for several biobank-scale analyses.
