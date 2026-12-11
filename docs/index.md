<h1>
  <img src="assets/logo-hero.svg#only-light" alt="empiROAR" width="260">
  <img src="assets/logo-hero-dark.svg#only-dark" alt="empiROAR" width="260">
</h1>

A high-performance streaming GWAS and variant analysis toolkit written in Rust.

## Overview

**empiROAR** provides highly efficient **genome-wide association (GWAS) testing operations** with optional support for leave-one-chromosome-out (LOCO) offsets generated through **whole-genome regression (WGR)**. The toolkit includes additional highly-optimized features that support the wider analysis workflow, including operations for tasks such as:

- genotype format conversion
- quality control
- PCA
- meta-analysis
- linkage disequilibrium (LD)
- conditional association analysis

### ROAR Format

The toolkit introduces a new genotype data format, referred to as **ROAR** (based on [roaring bitmaps](https://roaringbitmap.org/)), which acts as the foundation for **highly compute and storage-efficient multi-ancestry, biobank-scale analyses**.

### Interface

**empiROAR** provides a CLI interface for running its core operations in classic bioinformatics pipelines. It also offers a Python API for embedding operations in Jupyter Notebooks and applications, which also offers additional orchestration and analytics capabilities.

### Development status

The project is in active development, working toward a stable v1.0 release in 2027. Its core features have been extensively validated and utilized internally for multiple biobank-scale analyses.

## Key Features

- **ROAR Format**: Custom genotype storage using Roaring bitmaps for improved memory efficiency compared to traditional array representations
- **Format interoperability**: Easily convert industry-standard genotype data formats to and from ROAR for integrating with existing datasets, with support for PLINK, VCF/BCF, BGEN, PGEN, and [msprime/tskit tree sequences](user-guide/formats.md#tree-sequences-msprimetskit)
- **Chip-level Optimizations**: Automatically utilizes low-level chipset features to maximize compute efficiency, with support for SIMD and Intel MKL to enable cache-friendly vectorized operations and accelerated linear algebra computations (Intel MKL on x86-64)
- **Parallel Streaming**: Streaming-first architecture and automatic parallelization for efficient operation on larger-than-memory datasets common in modern biobanks
- **First-class cloud storage support**: Optimized for datasets stored on [cloud storage](user-guide/cloud-storage.md), a requirement for modern biobank-scale analyses
- **Multi-Ancestry**: Keep multiple ancestries together in one compact ROAR dataset and analyze multiple sample sets in one run, reducing redundant data access and computation
- **Cloud job orchestration**: Run locally or split analyses into parallel Google Cloud Batch jobs with [empiroar-workflows](https://github.com/empirico-oss/empiroar/tree/main/python/empiroar-workflows#run-with-google-cloud-batch)

## Quick Start

For a complete workflow, follow the [end-to-end Python example](user-guide/end-to-end-example.md), with local and Google Cloud Batch versions.

### Requirements

- **Python 3.11+**
- **Linux x86-64** (glibc 2.35+, CPU with AVX2), **Linux ARM64** (glibc 2.35+) or an **Apple Silicon Mac** (macOS 11+). Other platforms need a [source build](./getting-started/installing-from-source.md), which also requires Rust.

### Install

```shell
uv pip install empiroar
# OR
pip install empiroar
```
The python package installs the underlying Rust CLI as well as the python API. 

For more information on supported platforms and optional dependencies, see the [installation guide](./getting-started/standard-install.md). To install from source, see the [this guide](./getting-started/installing-from-source.md).

### Basic GWAS Pipeline

The example below follows three steps: 
[convert](user-guide/convert.md) → [WGR](user-guide/wgr.md) → [GWAS](user-guide/gwas.md).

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
## Learn more
- [Installation](getting-started/standard-install.md) for detailed installation instructions
- [Commands Overview](user-guide/commands.md) for all available commands.
- [Python API](user-guide/python-api/index.md) for an overview of the Python packages and how to get started.
- [Input formats](user-guide/formats.md) to understand what formats are interoperable with empiroar.
