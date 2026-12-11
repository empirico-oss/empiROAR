# `wgr`: LOCO offset generation

Generates leave-one-chromosome-out (LOCO) predictions using ridge regression with cross-validation. Each prediction excludes the chromosome being tested, so it can adjust a GWAS for genetic effects elsewhere in the genome. The output is supplied to `gwas` through `--loco-root`.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · phenotype table · covariate table · *optional* cohort files or JSONL config |
    | **Outputs** | Hive-partitioned Parquet LOCO offsets (`sample_set_id=/chrom=/phenotype_id=`) · run metadata file · run log · *optional* fold assignments |
    | **Comes before** | [`gwas`](gwas.md) (`--loco-root`) · [`gwas-conditional`](gwas-conditional.md) |
    | **Comes after** | [`convert`](convert.md) · usually [`variant-filter`](variant-filter.md) or [`ld-prune`](ld.md#ld-pruning-ld-prune) |
    | **Python** | `empiroar.core.WgrConfig` → `empiroar.results.WgrResults` |
    | **Reference method** | REGENIE Step 1 (ridge Level 0 / Level 1 with LOCO). Compared against REGENIE on constructed fixtures. See [References](../references.md#whole-genome-regression-and-association-testing) for the method. |

## Choosing variants

Use a quality-controlled subset of variants spread across the genome to fit
the WGR model. As a reference, [REGENIE recommends approximately 500,000 directly
genotyped SNPs for Step 1](https://rgcgithub.github.io/regenie/faq/#step-1);
this is not an established optimum for empiROAR. Supply a shared variant list
through `--variants`, or select variants separately for each cohort with the
[per-cohort variant filters](#per-cohort-variant-filters).

## Quick start

=== "CLI"

    ```bash
    empiroar wgr \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --output results/wgr_offsets/
    ```

=== "Python"

    ```python
    from empiroar.core import WgrConfig
    from empiroar.results import WgrResults

    handle = WgrConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "data/covariates.parquet",
        "results/wgr_offsets/",
        phenotypes=["asthma"],
    ).run()
    wgr = WgrResults.from_run(handle)
    ```

This writes one LOCO offset partition per sample set, chromosome, and
phenotype under `results/wgr_offsets/`. Pass that directory to
[`gwas --loco-root`](gwas.md#use-loco-offsets-from-wgr); see
[Outputs](#outputs) for the layout.

## Common tasks

### Fit only some chromosomes with a custom block size

=== "CLI"

    ```bash
    empiroar wgr \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --block-size 500 \
        --target-chromosomes chr1,chr2,chr3 \
        --output results/wgr_offsets/
    ```

=== "Python"

    ```python
    WgrConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "data/covariates.parquet",
        "results/wgr_offsets/",
        phenotypes=["asthma"],
        block_size=500,
        target_chromosomes=["chr1", "chr2", "chr3"],
    ).run()
    ```

`--target-chromosomes` only limits which LOCO partitions are written; Level 0
still fits the whole genome.

### Cache Level 0 for iterative analysis

=== "CLI"

    ```bash
    empiroar wgr \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --enable-level0-caching \
        --level0-cache-dir ./cache \
        --output results/wgr_offsets/
    ```

=== "Python"

    ```python
    WgrConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "data/covariates.parquet",
        "results/wgr_offsets/",
        phenotypes=["asthma"],
        enable_level0_caching=True,
        level0_cache_dir="./cache",
    ).run()
    ```

See [Level 0 Caching Options](#level-0-caching-options).

### Label the cohort and write to Google Cloud Storage

=== "CLI"

    ```bash
    empiroar wgr \
        --genetic-data gs://my-bucket/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --sample-set-id eur \
        --output gs://my-bucket/loco_offsets/
    ```

=== "Python"

    ```python
    WgrConfig(
        "gs://my-bucket/genotypes",
        "data/pheno.parquet",
        "data/covariates.parquet",
        "gs://my-bucket/loco_offsets/",
        phenotypes=["asthma"],
        sample_set_id="eur",
    ).run()
    ```

The `--genetic-data` and `--output` options support Google Cloud Storage paths.
Offsets land under `sample_set_id=eur/`. `--sample-set-id` names the implicit
cohort when no sample sets are configured. It does not select a sample file.
A later `gwas` with no `--sample-set` looks up `sample_set_id=all_samples/`,
so pass the same `--sample-set-id` only when that GWAS step uses the same
label, or omit the flag and keep the default. Selecting ancestries is covered
in [Fit several cohorts in one run](#fit-several-cohorts-in-one-run).
Authentication is covered in [Cloud Storage](cloud-storage.md).

### Fit several cohorts in one run

=== "CLI"

    ```bash
    empiroar wgr \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --sample-set EUR=cohorts/eur.txt \
        --sample-set AFR=cohorts/afr.txt \
        --min-mac 20 \
        --min-mac-override AFR=10 \
        --output results/wgr_offsets/
    ```

=== "Python"

    ```python
    WgrConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "data/covariates.parquet",
        "results/wgr_offsets/",
        phenotypes=["asthma"],
        sample_set={"EUR": "cohorts/eur.txt", "AFR": "cohorts/afr.txt"},
        min_mac=20,
        min_mac_override={"AFR": 10},
    ).run()
    ```

Two cohorts from one genotype dataset; AFR keeps its own MAC floor. In
`WgrConfig`, repeatable `ID=VALUE` flags are a `dict` keyed by the id, as in
`gwas`. See [Multi-cohort runs](#multi-cohort-runs) and
[Per-cohort variant filters](#per-cohort-variant-filters).

## Inputs

| Input | Flag / argument | Format | Meaning |
| --- | --- | --- | --- |
| Genotypes | `--genetic-data` / `genetic_data` | ROAR dataset from [`convert`](convert.md); local paths | Genotypes used to fit the prediction models. |
| Phenotypes | `--phenotype-data` / `phenotype_data` | Wide table, one column per phenotype. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Traits for which to generate chromosome-specific predictions. |
| Covariates | `--covariate-data` / `covariate_data` | Numeric or boolean columns only. Required for `wgr`. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Variables to adjust for when fitting each phenotype, such as age, sex, or ancestry principal components. |
| Cohorts | `--sample-set`, `--sample-set-config` / `sample_set`, `sample_set_config` | Cohort membership files or a JSONL config (same format as `gwas`) | Named groups of samples to fit separately, for example different ancestries. |
| Fold assignments | `--load-fold-assignments` / `load_fold_assignments` | TSV written by a prior `--emit-fold-assignments` run | Previously saved sample groups to reuse for cross-validation. |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--block-size` → `block_size`). For `wgr`, repeatable
`ID=VALUE` flags become a `dict` keyed by the id and
comma-separated lists become a `list`. See [Python API](python-api/core.md#configs-mirror-cli-flags).

### Required Options

| Option                    | Description                                         |
| ------------------------- | --------------------------------------------------- |
| `--genetic-data <PATH>`   | ROAR Parquet directory. |
| `--phenotype-data <PATH>` | Wide phenotype table. Accepts local Parquet files or directories. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension) must be a single local file. |
| `--covariate-data <PATH>` | Covariate table. Accepts local Parquet files or directories. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension) must be a single local file. |
| `--phenotypes <CSV>`      | Comma-separated phenotype IDs to fit. Required unless `--phenotype-list` is supplied                 |
| `-P, --phenotype-list <FILE>` | File of phenotype IDs to fit, one per line. Required unless `--phenotypes` is supplied. |
| `-o, --output <PATH>`     | Output directory. |

### Options

| Option                           | Default         | Description                                                     |
| -------------------------------- | --------------- | --------------------------------------------------------------- |
| `-t, --threads <NUM>`            | all CPUs        | Number of threads                                               |
| `--block-size <NUM>`             | 1000            | Variant block size for Level 0 processing                       |
| `--prefetch-depth <N>`           | 0               | Level 0 block-decode schedule. `0` (auto) is the parallel block schedule. `1` is the same schedule explicitly. `>= 2` opts into a bounded decode-ahead producer feeding parallel compute. |
| `--phenotype-batch-size <NUM>`   | all phenotypes  | Number of phenotypes per outer Level 0/L1 batch. Cannot be combined with `--low-mem`. |
| `--low-mem`                      | off             | One genotype pass over every requested phenotype, with one dense genotype block live. Level 0 for each trait is spilled under the output directory and removed after a successful run (kept, with its path logged, if the run fails). Requires a local output directory (rejected at parse time when `--output` is remote). Cannot be combined with `--phenotype-batch-size` or `--enable-level0-caching`. |
| `--target-chromosomes <CSV>` | all | LOCO partitions to emit. Level 0 still fits the whole genome. |
| `-c, --covariates <CSV>`         | every non-id column | Covariate column subset. A missing name, or a sample-id alias, is an error. |
| `--allow-missing-covariates`     | off             | Drop samples with a missing covariate row or a non-finite used covariate from each cohort. Default: error if any sample the cohort would fit is incomplete. |
| `--sample-set-id <ID>`           | all_samples     | Name of the implicit cohort when no sample sets are configured  |
| `--sample-set <ID>=<FILE>`       | -               | Cohort membership file (repeatable). See Multi-cohort runs      |
| `--sample-set-config <FILE>`     | -               | JSONL cohort config, same format as `gwas`                      |
| `-T, --trait-type <TYPE>` | auto-detect | Trait type of every phenotype: `binary` or `quantitative` (see [Phenotype Data](formats.md#phenotype-data)). Decides the sample intersection and the model fit, as in `gwas`; pass both commands the same value. |
| `--write-mode <MODE>`            | error-if-exists | Partition conflict handling (see [Write Modes](configuration.md#write-modes)) |
| `--gram-strategy <STRATEGY>`     | independent     | Multi-phenotype gram matrix strategy (see below)                |
| `--emit-fold-assignments`        | false           | Write per-phenotype CV fold sample IDs to output (see below)    |
| `--load-fold-assignments <FILE>` | -               | Reproduce folds from a prior run's assignments file (see below) |
| `-d, --description <TEXT>`       | none            | Optional description stored on the run-metadata envelope    |
| `--tags <CSV>`                   | none            | Comma-separated tags stored on the run-metadata envelope. A `list[str]` in Python. |
| `--sample-id-column <NAME>`      | `person_id`     | Sample-id column in the phenotype and covariate tables       |
| `--resource-profile`             | off             | Sample resident memory and CPU during the run and record the summary in run metadata |
| `--resource-profile-interval <SECS>` | 10.0        | Resource profiling sample interval (seconds)                 |
| `--resource-profile-output-timeseries <PATH>` | -  | Parquet path for the resource-profile time series            |

### Multi-cohort runs

`--sample-set` and `--sample-set-config` fit each cohort separately using the same genotype dataset. Cohorts are processed independently, with separate models, cross-validation folds, cache directories, and output partitions under `sample_set_id=<ID>/`. Existing results for one cohort do not cause another cohort to be skipped.

When neither flag is set, the run is a single implicit cohort named by `--sample-set-id` (default `all_samples`) over the full genotype/phenotype/covariate intersection.

`--sample-set ID=PATH` overrides a JSONL row with the same id. `loco_offsets_root` on a JSONL row is ignored: this command produces offsets, it does not consume them.

```bash
empiroar wgr \
    --genetic-data data/genotypes \
    --phenotype-data data/pheno.parquet \
    --covariate-data data/covariates.parquet \
    --phenotypes asthma \
    --sample-set EUR=cohorts/eur.txt \
    --sample-set AFR=cohorts/afr.txt \
    --output results/wgr_step1/
```

#### Per-cohort variant filters

Minor allele count (MAC), minor allele frequency (MAF), and missing-genotype rates are calculated separately for each cohort. These filters and any variant inclusion list use the same rules as `gwas`. A variant excluded from one cohort can still be used in another.

| Option | Description |
| --- | --- |
| `--min-mac <N>` | Global minimum minor allele count, evaluated inside each cohort |
| `--min-case-count <N>` | Skip a binary phenotype in a sample set when its analyzed case count is below `N`. Quantitative phenotypes are not gated. `0` gates nothing. |
| `--min-control-count <N>` | Skip a binary phenotype in a sample set when its analyzed control count is below `N`. Same predicate as `--min-case-count`. Quantitative phenotypes are not gated. `0` gates nothing. |
| `--min-qt-samples <N>` | Minimum complete samples for a quantitative phenotype. Default 3. Binary phenotypes ignore it. `0` is rejected. |
| `--max-mac <N>` | Global maximum minor allele count, evaluated inside each cohort |
| `--min-maf <F>` | Global minimum minor allele frequency, [0.0, 0.5], evaluated inside each cohort |
| `--max-maf <F>` | Global maximum minor allele frequency, [0.0, 0.5], evaluated inside each cohort |
| `--max-missing <F>` | Global maximum missingness rate, [0.0, 1.0], evaluated inside each cohort |
| `--variant-list <FILE_OR_IDS>` | Default per-cohort variant allowlist, used by each cohort without an override: a file, comma-separated ids, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. Cannot be combined with `--variants` |
| `--min-mac-override <ID>=<N>` | Per-cohort MAC lower bound (repeatable) |
| `--min-case-count-override <ID>=<N>` | Per-sample-set case-count threshold (repeatable). Overrides `--min-case-count` for that sample set, including `0`, which disables the gate there. |
| `--min-control-count-override <ID>=<N>` | Per-sample-set control-count threshold (repeatable). Overrides `--min-control-count` for that sample set, including `0`, which disables that side there. |
| `--max-mac-override <ID>=<N>` | Per-cohort MAC upper bound (repeatable) |
| `--min-maf-override <ID>=<F>` | Per-cohort MAF lower bound (repeatable) |
| `--max-maf-override <ID>=<F>` | Per-cohort MAF upper bound (repeatable) |
| `--max-missing-override <ID>=<F>` | Per-cohort missingness upper bound (repeatable) |
| `--variant-list-override <ID>=<FILE_OR_IDS>` | Per-cohort allowlist (repeatable): a file, comma-separated ids, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory |
| `--variants <FILE_OR_IDS>` | Variant id list applied to each cohort that has no variant list of its own (see below): a file, comma-separated ids, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. Cannot be combined with `--variant-list` |

`--min-case-count`, `--min-control-count`, and their overrides are not variant filters. See [Filtering based on case-count](#filtering-based-on-case-count). `--min-qt-samples` is not a variant filter. See [Quantitative sample floor](#quantitative-sample-floor).

Precedence per cohort, per knob: CLI override, then JSONL `variant_qc`, then the global flag, then unset. HWE is not available. The rules, including how an `ld-prune` root or partition is selected per cohort, are described in [Variant QC Filters](gwas.md#variant-qc-filters) and [Using prune output as a variant list](ld.md#using-prune-output-as-a-variant-list).

The run-wide `--variants` flag refuses an `ld-prune` root that holds more than one sample set and names the partitions. Level 0 still fits every chromosome the list covers; `--target-chromosomes` does not narrow that fit.

The Level 0 ridge penalty grid is scaled by the number of variants that survived that cohort's filter, and `--block-size` counts surviving variants, so each Level 0 block holds the same variants it would in a dataset physically reduced to the survivors. A filtered cohort therefore matches a run on that reduced dataset. It does not match an unfiltered run of the same samples.

A site whose called dosages have zero variance is excluded before that count, on a filtered run and on an unfiltered run. The called dosages are the dosages on the fitted sample set. An all-missing site stays. The run does not abort.

A filtered cohort makes one extra pass over the panel before Level 0 to evaluate its filter, and planning reads the variant id column of each row group once to count survivors.

#### Filtering based on case-count

`wgr` takes the same `--min-case-count`, `--min-control-count`, and per-sample-set override flags as `gwas`, with the same predicate, override rules, and `--trait-type` interaction; see [Case-count gate](gwas.md#case-count-gate) for those. This section covers what differs in `wgr`.

A binary phenotype below either threshold is skipped before covariate standardization and Level 0, so no offset partition is written for that pair. The count is the cases (or controls) among the finite values in the cohort vector after the genotype ∩ covariate intersection and after dropping samples with a missing phenotype. A column with no value for any sample is skipped with a warning. A quantitative column is not gated; with no LOCO offsets it fails a later GWAS run, or is `loco_skip` there under `--allow-missing-loco-offsets`.

Counts include samples in the cohort with genotype data, usable covariates, and a finite, non-missing phenotype. They can therefore be smaller than the counts in the original phenotype table. GWAS counts can differ further because individual variants and LOCO coverage can exclude additional samples.

Use the [run metadata](#run-metadata) to see why a binary phenotype was skipped.

An all-gated cohort produces no offset partition and does not fail the run. It
is still reported in run metadata, and a configured variant-filter planning
pass does not run.

#### Quantitative sample floor

`--min-qt-samples <N>` is the same floor `gwas` uses (default 3, `0` rejected, binary phenotypes ignore it; see [Quantitative sample floor](gwas.md#quantitative-sample-floor)), counted here on the cohort vector after the genotype ∩ covariate intersection.

A quantitative phenotype below the floor is skipped before covariate
standardization and Level 0, so no offset partition is written. This skip does
not make the run fail. Check the [run metadata](#run-metadata) for the observed
sample count and threshold. A phenotype with zero complete samples is skipped
as an empty phenotype vector.

### Gram Strategy

The Gram matrix summarizes relationships among variants for ridge regression. `--gram-strategy` controls whether that calculation is performed separately for each phenotype or shared across phenotypes with different missing samples:

- **`independent`** (default) — Calculates the matrix separately using each phenotype's eligible samples and covariate adjustment, without the approximation introduced by sharing the calculation.
- **`shared-corrected`** — Reuses a matrix calculated across samples and adjusts it for each phenotype's missing samples. This reduces repeated computation but introduces an approximation from shared covariate adjustment. It also shares cross-validation folds, so phenotypes with different missing samples can have different numbers of eligible samples in each fold.

### Phenotype Batching

- **`--phenotype-batch-size <NUM>`** controls outer batching of phenotypes in the Level 0 -> Level 1 pipeline. If omitted, WGR processes all selected phenotypes in a single outer batch.
- Use smaller values (for example, `1`) to reduce retained Level 0 predictions and per-phenotype projections at the cost of additional outer-batch overhead. The cohort-level shared projection stays outside the batches.
- **`--low-mem`** keeps every requested phenotype in one genotype pass and does not force a batch width; to run a subset of traits, pass fewer phenotypes. Level 0 for each trait is appended to a spill file under the output directory and freed before the next trait in that block. The spill is removed after a successful run and left in place, with its path logged, if the run fails. The flag cannot be combined with `--phenotype-batch-size` or `--enable-level0-caching`, and it requires a local output directory.

### Missing covariates

By default, WGR stops with an error if a sample eligible for a cohort's analysis has no covariate row or has a missing or non-finite value in a selected covariate. Eligibility is limited to samples present in both the genotype and phenotype inputs and, when specified, the cohort membership file. Samples outside the cohort are not checked. `--allow-missing-covariates` excludes samples with incomplete covariates before fitting. Run metadata records missing-value counts for each covariate and the number of samples excluded from each cohort, including zero when none were excluded.

Covariate columns must be numeric or boolean and each sample ID may appear on only one row; see [Covariate Data](formats.md#covariate-data).

Fold assignments saved with `--emit-fold-assignments` exclude samples dropped for missing covariates. A saved assignment file that still includes those samples cannot be reused: loading it reports a sample-intersection mismatch.

### Fold Assignment Reproducibility

WGR uses K-fold cross-validation to select ridge regression parameters. By default, fold assignments are generated fresh each run based on sample ordering.

- **`--emit-fold-assignments`** -- After the run, writes a TSV per cohort (`fold_assignments/fold_assignments__{run_id}__{sample_set_id}.tsv`) containing the exact sample-to-fold mapping used for each phenotype. Each cohort's metadata records that path. A later `--load-fold-assignments` takes one of those files.
- **`--load-fold-assignments <FILE>`** -- Loads fold assignments from a prior run's TSV file (produced by `--emit-fold-assignments`). Ensures that the same samples are assigned to the same CV folds, making Level 0 and Level 1 results reproducible across runs even if sample ordering changes.

### Level 0 Caching Options

Caching is active only when `--enable-level0-caching` is passed **and** `--level0-cache-dir` is supplied. No cache directory is assumed; without one, caching stays inactive.

Files land under `<DIR>/<sample_set_id>/universe-<n>-<digest>/phenotype-<hex>/`, one directory per phenotype named by the hex encoding of its id, so ids that share a prefix or differ only in case never share files.

The cache key is the build plus the inputs below. A phenotype's cached Level 0 is reused only when all of them match the current run:

- The cohort's fitted samples, in order: the completeness universe described under [Missing covariates](#missing-covariates), minus any samples `--allow-missing-covariates` dropped. This set is the union over the requested phenotypes, so it changes with the phenotype list, covariate missingness, or sample-set membership.
- The phenotype's values and missingness within that set, and its trait type.
- The covariate columns used, in order, and their values.
- Which variants enter Level 0: the genotype dataset and the variant selection (`--variants`, variant QC), not only how many variants it keeps. The dataset is identified by its `metadata.json` sample order, file layout, row counts, format version, genotype coding, and write time, so rewriting the dataset, even with identical contents, invalidates the cache.
- `--block-size`, `--gram-strategy`, and the phenotype's cross-validation folds (`--load-fold-assignments`).
- The build: the full git commit the binary was built from, its CPU architecture, and its BLAS backend, so any change of binary recomputes every entry once; pass `--force-recompute-level0` after rebuilding local edits on the same commit, which are not detected. The key does not distinguish CPU dispatch paths within one BLAS build, so a cache shared across nodes with different CPUs reproduces the floating-point results of whichever node wrote each entry. A binary built without a full commit SHA logs a warning on each run that requests caching and neither reads nor writes the cache.

Each phenotype's directory holds a `manifest.json` that records the build and these inputs and names every block file of one write. It is written last, through a temporary file and a rename. An entry without a manifest, with a manifest from another build or whose inputs differ, or with a listed block file missing is recomputed in full and rewritten, and the log names the reason. A write interrupted by a crash, a full disk, or a failed block save leaves no manifest. Each phenotype keeps a single entry per set of fitted samples, so runs that alternate configurations on the same samples, or builds that alternate on one cache directory, replace each other's entries and recompute every time. Null-model offsets are not cached; they are fitted on every run.

Phenotype ids longer than 122 bytes (UTF-8) are not cached, because the directory name would exceed the 255-byte file-name limit. WGR logs one warning per such phenotype and recomputes its Level 0 on every run.

Each set of fitted samples keeps its own subdirectory; remove ones you no longer need.

| Option                     | Description                                         |
| -------------------------- | --------------------------------------------------- |
| `-C, --enable-level0-caching` | Cache Level 0 block outputs for faster re-runs |
| `-D, --level0-cache-dir <DIR>` | Directory for cache files; no default is assumed |
| `-R, --force-recompute-level0` | Ignore existing cache and recompute |

## Outputs

### Output Format

```
<output>/
  metadata/
    wgr_run__<run_id>.jsonl
  logs/
    wgr_run__<run_id>.log
  sample_set_id=eur/
    chrom=chr1/
      phenotype_id=asthma/
        offsets-<UUID>.parquet
      phenotype_id=copd/
        offsets-<UUID>.parquet
    chrom=chr2/
      ...
```

**Parquet Schema**: `[sample_set_id, sample_id, phenotype_id, chrom, loco_offset, trait_type]`

`trait_type` is the type wgr fitted the phenotype as, `binary` or
`quantitative`. `gwas` checks it against the type it tests the phenotype as.

Each `phenotype_id=` directory holds one file. `gwas` loads a directory that
holds several files only when they cover disjoint samples; otherwise the load
fails and names both files and the sample, and you rerun
`wgr --write-mode overwrite` for that phenotype or delete the file that is not
current. See [Write Modes](configuration.md#write-modes).

## Run metadata

WGR writes `{output}/metadata/wgr_run__{run_id}.jsonl`. Use it to check which
sample sets and phenotypes produced LOCO offsets and to investigate skips or
convergence problems.

See the [WGR JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/wgr_run_metadata.schema.json),
the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json),
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

These are Python-only: the CLI writes files, and the Python package reads
them.

```python
from empiroar.results import WgrResults, phenotypes, sample_sets, chroms

wgr = WgrResults.from_path("results/wgr_offsets")  # or WgrResults.from_run(handle)

offsets = wgr.results.filter(
    phenotypes("asthma") & sample_sets("eur") & chroms("chr1")
)
df = offsets.to_pandas()      # sample_id, loco_offset, ...; needs empiroar[pandas]

for meta in wgr.metadata.to_records():  # one run metadata file per run
    print(meta.run_id, meta.status)
```

Partition filters (`phenotypes`, `sample_sets`, `chroms`) only open the files
they need. A `WgrResults` reader can be passed straight to `gwas` as
`loco_root`, which also records which run made the offsets (see
[Use LOCO offsets from `wgr`](gwas.md#use-loco-offsets-from-wgr)). The reader
API that every tool shares is described in
[Python API](python-api/core.md#working-with-results).

## Limits & troubleshooting

- **A phenotype got no offsets?** Check the error summary in the
  [run metadata](#run-metadata) for its sample set and phenotype.
- **Offsets were written with a `partial_convergence` diagnostic?** Some
  cross-validation fits did not fully converge; the offsets are still usable.
- **A binary phenotype was skipped as `insufficient_cases`?** It fell below
  `--min-case-count` or `--min-control-count`. See
  [Filtering based on case-count](#filtering-based-on-case-count).
- **A quantitative phenotype wrote nothing?** It may have fewer complete
  samples than `--min-qt-samples`. See
  [Quantitative sample floor](#quantitative-sample-floor).
- **Covariate errors?** See [Missing covariates](#missing-covariates).
- **`--low-mem` rejected?** It needs a local `--output` and cannot be combined
  with `--phenotype-batch-size` or `--enable-level0-caching`.

### Degenerate binary phenotypes

A binary phenotype with no cases or no controls in a sample set is recorded
as `degenerate_null_model` and is not fit for that sample set. It skips
preprocessing, Level 0, and Level 1, and gets no offsets; other sample sets in
the run are unaffected. The trait type comes from `--trait-type` when it is set,
and otherwise from every row of the phenotype table, so a 0/1 column stays
binary in a sample set where it has one value. A sample set where every
phenotype is declined writes no offsets, and the run still exits 0 with status
`completed_with_failures`. If the phenotype falls below an active case or
control minimum, it is a gate skip instead. See
[Filtering based on case-count](#filtering-based-on-case-count).

## See also

- [`gwas`](gwas.md): consumes the offsets through `--loco-root`
- [`gwas-conditional`](gwas-conditional.md): conditional analysis that can reuse the same offsets
- [Configuration](configuration.md#write-modes): write modes
- [Mbatchou et al. (2021), REGENIE](https://doi.org/10.1038/s41588-021-00870-7): the two-level whole-genome regression approach used by `wgr` to generate LOCO predictions.
- [REGENIE Step 1: whole-genome model](https://rgcgithub.github.io/regenie/overview/#step-1-whole-genome-model): blockwise ridge regression, cross-validation, and leave-one-chromosome-out prediction.
