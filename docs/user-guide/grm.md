# `grm`: genetic relationship matrix

Build a standardized genetic relationship matrix (GRM),
either as a **sparse matrix of related pairs** that scales to biobank cohorts or as
the **exact dense matrix**, and write it as Parquet or as SAIGE / GCTA input files.

**Outputs generated are compatible with SAIGE and fastGWA**.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · *optional* sample list · *optional* variant list (for example an LD-pruned set) |
    | **Outputs** | `grm/` as Hive-partitioned Parquet and/or SAIGE `.mtx`, GCTA `.grm.sp`, GCTA `.grm.bin` · run metadata file |
    | **Comes before** | Mixed-model tools that take a GRM: SAIGE (`--sparseGRMFile`), GCTA / fastGWA (`--grm-sparse`, `--grm`) |
    | **Comes after** | [`convert`](convert.md), usually [`ld-prune`](ld.md#ld-pruning-ld-prune) |
    | **Python** | `empiroar.core.GrmConfig` → `empiroar.results.GrmResults` (run metadata only) |
    | **Reference method** | GCTA `--make-grm-alg 0` (`dense`); SAIGE `createSparseGRM.R` method (`screen-refine`). See [Standardization](#standardization-and-differences-from-saige) (VanRaden / Yang 2010) |

!!! note "Feature gate"
    The standard CLI build includes `grm`. For a custom build with reduced
    features, enable the `pca` feature to include this command.

## Quick start

=== "CLI"

    ```bash
    empiroar grm \
        --genetic-data data/genotypes.roar \
        --output results/grm/ \
        --compute-mode screen-refine \
        --relatedness-cutoff 0.05
    ```

=== "Python"

    ```python
    from empiroar.core import GrmConfig

    GrmConfig(
        "data/genotypes.roar",
        "results/grm/",
        compute_mode="screen-refine",
        relatedness_cutoff=0.05,
    ).run()
    ```

This writes the sparse GRM (the diagonal plus every pair at or above `0.05`) to
`results/grm/grm/sample_set_id=all_samples/`. See [Outputs](#outputs) for the
layout and [Working with results](#working-with-results) to read it back.

## Common tasks

### Write a sparse GRM for SAIGE

=== "CLI"

    ```bash
    empiroar grm \
        --genetic-data data/genotypes.roar \
        --output results/grm/ \
        --compute-mode screen-refine \
        --relatedness-cutoff 0.05 \
        --output-formats parquet,saige-mtx
    ```

=== "Python"

    ```python
    GrmConfig(
        "data/genotypes.roar",
        "results/grm/",
        compute_mode="screen-refine",
        relatedness_cutoff=0.05,
        output_formats="parquet,saige-mtx",
    ).run()
    ```

This writes the native Parquet GRM plus `<id>.sparseGRM.mtx` and its sample-ID
file for SAIGE. See [SAIGE MatrixMarket](#saige-matrixmarket-saige-mtx).

### Use an LD-pruned marker set and a sample subset

=== "CLI"

    ```bash
    empiroar grm \
        --genetic-data data/genotypes.roar \
        --output results/grm/ \
        --variants results/prune/ \
        --sample-list cohort_samples.txt \
        --output-formats parquet,gcta-sp
    ```

=== "Python"

    ```python
    GrmConfig(
        "data/genotypes.roar",
        "results/grm/",
        variants="results/prune/",
        sample_list="cohort_samples.txt",
        output_formats="parquet,gcta-sp",
    ).run()
    ```

All chromosomes are used. The sample axis follows the order of
`cohort_samples.txt`. See [Sample and Variant Subsetting](#sample-and-variant-subsetting).

### Build the exact dense GRM for GCTA

=== "CLI"

    ```bash
    empiroar grm \
        --genetic-data data/genotypes.roar \
        --output results/grm_dense/ \
        --compute-mode dense \
        --no-cutoff \
        --output-formats gcta-bin
    ```

=== "Python"

    ```python
    GrmConfig(
        "data/genotypes.roar",
        "results/grm_dense/",
        compute_mode="dense",
        no_cutoff=True,
        output_formats="gcta-bin",
    ).run()
    ```

This is the whole-matrix path: the full `n×n` matrix is held in memory
(`8·n²` bytes). See [Sparse versus dense calculation](#sparse-versus-dense-calculation) before running it on a
large cohort.

### Make the screen reproducible

=== "CLI"

    ```bash
    empiroar --threads 32 grm \
        --genetic-data data/genotypes.roar \
        --output results/grm/ \
        --target-chromosomes chr21,chr22 \
        --screen-markers 4000 \
        --screen-seed 42 \
        --sample-set-id eur
    ```

=== "Python"

    ```python
    GrmConfig(
        "data/genotypes.roar",
        "results/grm/",
        target_chromosomes=["chr21", "chr22"],
        screen_markers=4000,
        screen_seed=42,
        sample_set_id="eur",
        threads=32,
    ).run()
    ```

A fixed `--screen-seed` picks the same random screen markers on every run.

### Read from and write to Google Cloud Storage

`--genetic-data` and `--output` accept Google Cloud Storage paths:

=== "CLI"

    ```bash
    empiroar grm \
        --genetic-data gs://my-bucket/genotypes.roar \
        --output gs://my-bucket/grm/ \
        --output-formats parquet
    ```

=== "Python"

    ```python
    GrmConfig(
        "gs://my-bucket/genotypes.roar",
        "gs://my-bucket/grm/",
        output_formats="parquet",
    ).run()
    ```

## Inputs

| Input | Flag / argument | Format | Meaning |
| --- | --- | --- | --- |
| Genotypes | `--genetic-data` / `genetic_data` | ROAR dataset from [`convert`](convert.md) | Genotypes used to estimate genetic relationships between samples. |
| Samples | `--sample-list` / `sample_list` | One sample ID per line, or a PLINK FAM-style file. See [Sample subsetting](#sample-subsetting-sample-list). | Samples to include in the matrix, in the order listed. All other samples are excluded. |
| Variants | `--variants` / `variants` | A file of variant ids, an `ld-prune` output root, or one `sample_set_id=` partition of it. | Markers to use for estimating relatedness; all other variants are excluded. |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--relatedness-cutoff` → `relatedness_cutoff`).
`target_chromosomes` and `tags` take a `list[str]`, `grm_part` is a `"P/K"`
string, and `compute_mode`, `output_formats`, and `write_mode` are plain
strings. See [Python API](python-api/core.md#configs-mirror-cli-flags).

### Required Options

| Option | Description |
| --- | --- |
| `--genetic-data <PATH>` | Input ROAR (Parquet) genotype dataset. |
| `-o, --output <PATH>` | Output root; GRM files land under `<output>/grm/`. |

### Options

| Option | Default | Description |
| --- | --- | --- |
| `-t, --threads <NUM>` | all CPUs | Number of analysis threads. This global option may appear before or after the subcommand |
| `--compute-mode <MODE>` | `screen-refine` | Choose `screen-refine` to screen for related pairs and then calculate their GRM values, or `dense` to calculate every pair. See [Sparse versus dense calculation](#sparse-versus-dense-calculation). |
| `--relatedness-cutoff <F>` | `0.05` | Minimum relationship value to report between different samples. Self-relatedness entries are always included |
| `--no-cutoff` | `false` | Dense mode only: emit the full matrix with no thresholding (overrides `--relatedness-cutoff`) |
| `--min-maf <F>` | `0.01` | Minor-allele-frequency floor for markers used in the GRM |
| `--max-missing <F>` | `0.15` | Maximum per-marker missing rate |
| `--screen-markers <NUM>` | `2000` | Number of random markers used by the screening pass (screen-refine mode) |
| `--screen-seed <NUM>` | `1` | Seed for the screen's random marker selection (reproducibility) |
| `--band-size <NUM>` | `2048` | Number of samples per processing block during screening. Affects memory use and performance; normally leave at the default |
| `--grm-band-rows <NUM>` | `8192` | Number of sample rows calculated at a time in tiled dense mode. Smaller values reduce peak memory but require more passes through the genotypes |
| `--grm-part <P/K>` | whole matrix | Compute part `P` of `K`, numbered from 1. Run all `K` parts to cover the matrix. Parquet readers combine the parts; dense GCTA parts can be concatenated. To produce SAIGE output from Parquet parts, use `grm-gather` |
| `--diagonal-one` | `false` | Force the diagonal to exactly `1.0` (SAIGE's `isDiagofKinSetAsOne`) |
| `--block-size <NUM>` | `10000` | Variants per streaming block |
| `--sample-set-id <ID>` | `all_samples` | Partition / file label written into every output |
| `--sample-list <FILE>` | all samples | FAM (column 2, the individual id) or one id per line |
| `--target-chromosomes <CSV>` | all | Chromosome allowlist, e.g. `chr21,chr22`. |
| `--variants <PATH>` | all markers | Variants to use: a file of ids (one per line), an `ld-prune` output root, or one `sample_set_id=<id>` partition of it. See [Chromosome and variant subsetting](#chromosome-and-variant-subsetting) |
| `--output-formats <CSV>` | `parquet` | Serializations to emit (see [Output Formats](#output-formats)) |
| `--write-mode <MODE>` | `error-if-exists` | Existing-output handling: `error-if-exists`, `overwrite`, `append-skip-existing` (parquet and tiled parts only). See [Write Modes](#write-modes) |
| `-d, --description <STR>` | - | Operator description on the envelope |
| `--tags <CSV>` | - | Comma-separated tags on the envelope |

All defaults match SAIGE's sparse-GRM conventions (cutoff `0.05`, MAF `0.01`,
missing-rate `0.15`, 2000-marker screen, diagonal not forced to `1`).

#### Sparse versus dense calculation

`--compute-mode screen-refine` (the default) first estimates
relatedness using `--screen-markers` randomly selected markers. It then
calculates GRM values over all QC-passing markers for the candidate pairs and
keeps those meeting `--relatedness-cutoff`, plus the diagonal. This reduces
computation and memory for large cohorts, but a related pair missed by the
initial screen is not recovered during refinement. `--screen-seed` makes the
marker selection reproducible.

`--compute-mode dense` calculates every pair over all QC-passing
markers, avoiding screening misses at a higher computational cost. With a
cutoff, it can still write a sparse result; “dense” describes which pairs are
calculated, not necessarily the output format. Native Parquet output with a
cutoff is calculated in batches of sample rows to limit memory use. A full,
unpartitioned matrix requires roughly `8 × n²` bytes for `n` samples.

Both modes use the same genotype standardization. Choose `screen-refine` for
a scalable sparse GRM, or `dense` when every pair must be evaluated.

### Marker QC

Markers enter the GRM only if they pass:

- MAF ≥ `--min-maf` (default `0.01`)
- per-marker missing rate ≤ `--max-missing` (default `0.15`)

Missing genotypes are mean-imputed per marker (alg-0 convention). Restrict the
marker set explicitly with `--variants` (for example the output root of
`empiroar ld-prune`) and the sample set with `--sample-list` (see
[Sample and Variant Subsetting](#sample-and-variant-subsetting)).

### Sample and Variant Subsetting

#### Sample subsetting (`--sample-list`)

`--sample-list` restricts the GRM to an allowlist of samples.

- **Order**: the sample axis follows the order in the file, not the dataset
  order. Matrix indices `i` and `j` in the output are assigned in that order.
- **Missing ids**: ids absent from the dataset are dropped with a warning; the
  run errors only if none match.
- **Include-only**: `grm` has no `--exclude-samples`. To exclude samples, pass
  the complement as the allowlist.

The file format and parser rules are in [Sample Files](formats.md#sample-files).
A plain one-id-per-line file also works for `ld-prune --include-samples` and the
other commands that take a sample list, so derive the cohort once and reuse it.

#### Chromosome and variant subsetting

- `--target-chromosomes chr21,chr22` restricts the run
  to those chromosomes.
- `--variants <PATH>` is a variant allowlist, given as one of:
    - a file of variant ids, one per line. Blank lines and lines starting with
      `//` are ignored, anything after `#` is a comment, and duplicate ids
      count once. A file that names no variant on some dataset chromosomes
      gets a warning that suggests `--target-chromosomes`;
    - an `ld-prune` output root, e.g. `results/prune/`, which must hold one
      sample set;
    - one partition of a root, e.g. `results/prune/sample_set_id=eur`. Use this
      when the prune run had several sample sets; a multi-set root is refused
      with a message that lists the partition paths.

    Write-mode behavior, the errors for unfinished chromosomes, the
    logged digest, and how to freeze a list are in
    [Using prune output as a variant list](ld.md#using-prune-output-as-a-variant-list).

    The flag is `--variants` (as on `pca` and `wgr`); `ld-prune`, `ld-clump`,
    `variant-filter`, and `convert` call it `--variant-list`. Of these, only
    `pca`, `grm`, and `variant-filter` also accept an `ld-prune` root or
    partition.

### Write Modes

The unit each output replaces or skips is listed in the
[write-mode table](configuration.md#write-modes). `grm` specifics:

- Mixing `parquet` with a flat format refuses `append-skip-existing`, because
  the flat files have no unit to skip.

## Outputs

### Output Formats

Selected via `--output-formats` (comma-separated). All files are written under
`<output>/grm/`. The GRM is computed in `float64`; the SAIGE / GCTA
compatibility writers emit `float32` to match those tools' precision, while the
native parquet stays `float64`.

| Value | Files | Mode | Precision | Meaning |
| --- | --- | --- | --- | --- |
| `parquet` (default) | `sample_set_id=<id>/part-00000000.parquet` | both | `float64` | Native GRM output for reading with Parquet tools. |
| `saige-mtx` | `<id>.sparseGRM.mtx`, `<id>.sparseGRM.mtx.sampleIDs.txt` | both (sparse) | `float32` | Sparse matrix and sample IDs for SAIGE. |
| `gcta-sp` | `<id>.grm.sp`, `<id>.grm.id` | both (sparse) | `float32` | Sparse relationship matrix and sample IDs for GCTA or fastGWA. |
| `gcta-bin` | `<id>.grm.bin`, `<id>.grm.N.bin`, `<id>.grm.id` | **dense only** | `float32` | Dense binary relationship matrix for GCTA. Requires dense compute mode. |

### Native parquet (`parquet`)

Long-form sparse triplet, Hive-partitioned by `sample_set_id`, one entry per row
in lower-triangle order (`i >= j`), diagonal included, sorted by `(i, j)`. This
is the recommended format for downstream analysis in polars / pandas / Spark.

```
<output>/grm/sample_set_id=<id>/part-00000000.parquet
```

The **tiled dense path** (dense + cutoff + parquet-only) instead writes one
`band-<offset>.parquet` file per sample-row band under a `grm_part=<P>/`
sub-partition:

```
<output>/grm/sample_set_id=<id>/grm_part=<P>/band-000000000000.parquet
```

A Hive-partitioned read of `grm/sample_set_id=<id>/` unions all parts and bands
transparently; the union is exactly the full lower-triangle GRM.

Tiled runs also write `grm/sample_set_id=<id>/_grm_parts.json`
(`{"num_parts": K}`), and each part writes `grm_part=<P>/_part_complete.json`
(`{"part", "num_parts", "files", "cells"}`) last. Parquet readers skip both as
`_`-prefixed files. A part that owns no rows or band pairs still writes one
zero-row `part-00000000.parquet` and its marker, so every part of a complete
scatter is visible on object stores too.

**Schema**:

`sample_set_id` is encoded in the Hive partition path
(`.../sample_set_id=<id>/`) only, not as an in-file column; a Hive-partitioned
read (polars / pandas / Spark) reconstructs it from the directory layout.

| Column | Type | Description |
| --- | --- | --- |
| `sample_set_id` | `utf8` | The `--sample-set-id` label |
| `sample_i` | `utf8` | Sample id of row `i` |
| `sample_j` | `utf8` | Sample id of column `j` |
| `i` | `uint32` | 0-based matrix row index (`i >= j`) |
| `j` | `uint32` | 0-based matrix column index |
| `value` | `float64` | Relatedness (diagonal = self-relatedness; off-diagonal ≥ cutoff) |

Rows where `sample_i == sample_j` (equivalently `i == j`) are the diagonal;
off-diagonal rows are retained related pairs.

### SAIGE MatrixMarket (`saige-mtx`)

Drop-in input for SAIGE's `--sparseGRMFile` / `--sparseGRMSampleIDFile`.

- `<id>.sparseGRM.mtx` — MatrixMarket coordinate format, header
  `%%MatrixMarket matrix coordinate real symmetric`, then a `n n nnz` size line,
  then **1-based** `row col value` entries over the symmetric lower triangle
  (`row >= col`), diagonal included, `float32` values.
- `<id>.sparseGRM.mtx.sampleIDs.txt` — one sample id per line in matrix order.

#### Standardization and differences from SAIGE

The MatrixMarket files can be read by SAIGE, but their values need not match
matrices generated by SAIGE itself. empiROAR estimates allele frequencies from
called genotypes and replaces missing genotypes with the mean. The SAIGE 1.3.1
implementation examined in our benchmarks instead rounds missing genotypes to
`round(2p)` and recomputes allele frequencies after filling them in. This changes
the centering and scaling, so relatedness values—and pairs near the cutoff—can
differ even with the same samples and markers.

| Aspect | empiROAR | GCTA (`--make-grm-alg 0`) | SAIGE 1.3.1 (`createSparseGRM`) |
| --- | --- | --- | --- |
| Allele frequency `p` | from non-missing calls | from non-missing calls | from non-missing calls, **then recomputed after imputation** |
| Missing genotype | **mean-imputed** (centered value → 0) | **mean-imputed** (centered value → 0) | **hard-imputed to `round(2p)`** ∈ {0,1,2}, repacked |
| Center / scale | `2p` / `sqrt(2p(1−p))` | `2p` / `sqrt(2p(1−p))` | `2p'` / `sqrt(2p'(1−p'))` using the **post-imputation** `p'` |
| Precision | `float64` | `float32` (binary output) | `float32` |
| Diagonal | computed (`--diagonal-one` optional) | computed | computed |

empiROAR calculates the GRM in `float64` and writes `saige-mtx` values in
`float32`. Choosing this output format does not change genotype standardization.
The diagonal is calculated from the genotypes unless `--diagonal-one` is set.

### GCTA sparse text (`gcta-sp`)

Drop-in input for GCTA / fastGWA `--grm-sparse`.

- `<id>.grm.sp` — tab-separated `i\tj\tvalue`, **0-based** lower triangle
  (`i >= j`), diagonal included, `float32` values written with 8 significant
  digits.
- `<id>.grm.id` — tab-separated `FID\tIID` per row in matrix order. With no
  separate family id, `FID` is set equal to `IID`.

### GCTA dense binary (`gcta-bin`) — dense mode only

Drop-in input for GCTA `--grm`.

- `<id>.grm.bin` — `float32`, little-endian, lower triangle including the
  diagonal, row-major: `n(n+1)/2` elements, element `(i, j<=i)` at index
  `i(i+1)/2 + j`.
- `<id>.grm.N.bin` — same layout, storing the per-pair non-missing marker count.
  Under alg-0 mean-imputation co-observed counts are not tracked, so this is the
  constant marker count `M` for every pair.
- `<id>.grm.id` — `FID\tIID` per row (FID = IID).

Requesting `gcta-bin` in `screen-refine` mode is an error (there is no dense
matrix to serialize).

## Run metadata

`grm` writes `{output}/metadata/grm_run__{run_id}.jsonl`. Use it to check the
run settings and the number of samples and markers used. `grm-gather` does
not write run metadata.

See the [GRM JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/grm_run_metadata.schema.json),
the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json),
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

`GrmResults` reads run metadata. Read the matrix from the output files.

```python
from empiroar.core import GrmConfig
from empiroar.results import GrmResults

handle = GrmConfig("data/genotypes.roar", "results/grm/", sample_set_id="eur").run()
recorded = GrmResults.from_run(handle).metadata.get(handle.run_id)
print(recorded.status)  # "ok"
```

Point a parquet reader at the Hive-partitioned directory
`<output>/grm/sample_set_id=<id>/`:

```python
import polars as pl

grm = pl.scan_parquet("results/grm/grm/sample_set_id=eur/", hive_partitioning=True)

# related pairs only (drop the diagonal)
related = grm.filter(pl.col("sample_i") != pl.col("sample_j"))
print(related.sort("value", descending=True).head().collect())
```

The reader API shared by every tool is described in
[Python API](python-api/core.md#working-with-results).

## Limits & troubleshooting

- **Out of memory on a dense run:** `--no-cutoff` and `gcta-bin` hold the full
  `8·n²` matrix. Keep a cutoff and Parquet output to use the tiled path, lower
  `--grm-band-rows`, or use `screen-refine`. See [Sparse versus dense calculation](#sparse-versus-dense-calculation).
- **`gcta-bin` rejected:** it needs `--compute-mode dense`. See
  [GCTA dense binary](#gcta-dense-binary-gcta-bin-dense-mode-only).
- **`saige-mtx` rejected with `--grm-part`:** run `grm-gather --output-formats saige-mtx`
  on the Parquet parts.
- **Fewer related pairs than SAIGE near the cutoff:** expected; SAIGE imputes
  missing genotypes differently. See
  [Standardization](#standardization-and-differences-from-saige).
- **No sample IDs matched:** the run errors only when none of the
  `--sample-list` IDs are in the dataset. See
  [Sample subsetting](#sample-subsetting-sample-list).

## See also

- [`ld-prune`](ld.md#ld-pruning-ld-prune) — produce the LD-pruned marker set commonly passed to
  `--variants`. Pass its output root, or one `sample_set_id=` partition, directly.
- [`king`](king.md) — KING-robust kinship, the other relatedness estimator on
  the same feature gate.
- [`pca`](pca.md) — population structure over the same ROAR input.
- [VanRaden (2008, method 2)](https://doi.org/10.3168/jds.2007-0980) and [Yang et al. (2010)](https://doi.org/10.1038/ng.608): per-variant standardization underlying empiROAR’s GRM.
- [SAIGE sparse GRM workflow](https://saigegit.github.io/SAIGE-doc/docs/createSparseGRM.html): the comparable random-marker screening and related-pair refinement approach. Shared workflow does not imply identical normalization or matrix values.
- [Jiang et al. (2019), fastGWA](https://www.nature.com/articles/s41588-019-0530-8): mixed-model association analysis using a sparse GRM to account for relatedness. The `gcta-sp` output can be supplied to fastGWA with `--grm-sparse`.
