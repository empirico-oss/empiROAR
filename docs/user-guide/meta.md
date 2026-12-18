# `meta`: IVW meta-analysis

Aggregates per-cohort GWAS summary statistics into a pooled meta-analysis using
inverse-variance weighting (IVW). Two aggregators are available: fixed-effect
(`IVW_FE`) and DerSimonian-Laird random-effects (`IVW_RE_DL`).

There are two entry points that share the same aggregators, output schema, and
run metadata contract:

- **Offline replay** (`empiroar meta`): reads an existing partitioned GWAS
  Parquet tree and aggregates it into a meta output tree.
- **Inline streaming** (`empiroar gwas --meta-output-dir`): runs the meta
  aggregation on a background worker as a GWAS run streams its
  results, writing meta Parquet alongside the GWAS output.

Inline and offline paths are verified to produce identical row values. Both
treat a row with a null or empty `effect_allele` as a non-contributor and take
the lowest contributing cohort's allele as the reference. Replay row order inside a `(phenotype_id, chrom)`
file follows `(position, genetic_entity_id)` and can differ from inline order.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | A partitioned [`gwas`](gwas.md) output tree with two or more sample sets (replay), or a multi-cohort `gwas` run (inline) |
    | **Outputs** | Hive-partitioned Parquet (`phenotype_id=/chrom=`) · run metadata file (`meta_ivw_fe__` / `meta_ivw_re_dl__`) |
    | **Comes before** | [`ld-clump`](ld.md#ld-clumping-ld-clump) · [`gwas-conditional`](gwas-conditional.md) |
    | **Comes after** | [`gwas`](gwas.md) |
    | **Python** | `empiroar.core.MetaConfig` → `empiroar.results.MetaResults` (inline: `GwasConfig(meta_output_dir=...)`) |
    | **Reference method** | PLINK 1.9 `--meta-analysis`, on oracle fixtures |

## Quick start

=== "CLI"

    ```bash
    empiroar meta \
        --gwas-output results/gwas \
        --output results/meta \
        --meta-method IVW_FE
    ```

=== "Python"

    ```python
    from empiroar.core import MetaConfig
    from empiroar.results import MetaResults

    handle = MetaConfig("results/gwas", "results/meta", meta_method="IVW_FE").run()
    meta = MetaResults.from_run(handle)
    ```

This pools every `sample_set_id=*` cohort in `results/gwas/` with fixed-effect
IVW and writes one partition per phenotype and chromosome under
`results/meta/`. See [Outputs](#outputs).

## Common tasks

### Pool with random effects for a cohort subset

=== "CLI"

    ```bash
    # Random-effects replay for a cohort subset, requiring all cohorts
    empiroar meta \
        --gwas-output results/gwas \
        --output results/meta_re \
        --meta-method IVW_RE_DL \
        --cohorts EUR,AFR,EAS \
        --require-all-cohorts
    ```

=== "Python"

    ```python
    MetaConfig(
        "results/gwas",
        "results/meta_re",
        meta_method="IVW_RE_DL",
        cohorts=["EUR", "AFR", "EAS"],
        require_all_cohorts=True,
    ).run()
    ```

See [Options](#options) for the available meta-analysis methods.

### Meta-analyse inline during a multi-ancestry GWAS run

=== "CLI"

    ```bash
    # Inline meta as part of a multi-ancestry GWAS run
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --sample-set EUR=eur.fam \
        --sample-set AFR=afr.fam \
        --output results/gwas \
        --meta-output-dir results/meta \
        --meta-min-cohorts 2
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig

    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        sample_set={"EUR": "eur.fam", "AFR": "afr.fam"},
        meta_output_dir="results/meta",
        meta_min_cohorts=2,
    ).run()
    ```

Inline meta options are the `--meta-*` flags on `gwas`; see
[Inline meta-analysis](gwas.md#inline-meta-analysis).

### Also pool Fisher's exact rows

Adding `FisherExact` admits eligible log odds ratios to inverse-variance pooling. Each contribution needs a finite effect and a usable standard error.

=== "CLI"

    ```bash
    # Replay that also pools Fisher's exact rows. The default leaves them out.
    empiroar meta \
        --gwas-output results/gwas \
        --output results/meta_with_fisher \
        --regression-types LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression,FisherExact
    ```

=== "Python"

    ```python
    MetaConfig(
        "results/gwas",
        "results/meta_with_fisher",
        regression_types="LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression,FisherExact",
    ).run()
    ```

`regression_types` is one comma-separated string in Python, not a list.

### Read from and write to Google Cloud Storage

=== "CLI"

    ```bash
    empiroar meta \
        --gwas-output gs://my-bucket/gwas-results \
        --output gs://my-bucket/meta-results \
        --meta-method IVW_FE
    ```

=== "Python"

    ```python
    MetaConfig(
        "gs://my-bucket/gwas-results",
        "gs://my-bucket/meta-results",
        meta_method="IVW_FE",
    ).run()
    ```

## Inputs

| Input | Flag / argument | Format |
| --- | --- | --- |
| GWAS results (replay) | `--gwas-output` / `gwas_output` | Output root of [`gwas`](gwas.md). A `GwasResults` reader is also accepted in Python |
| Cohorts | `--cohorts` / `cohorts` | `sample_set_id` values, in `direction` slot order; default all |

Formats are described in [Input/Output Formats](formats.md).
## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--meta-method` → `meta_method`). Comma-separated
lists become a `list`, except `--regression-types`, which stays one
comma-separated string. Inline options are `GwasConfig` keywords
(`--meta-output-dir` → `meta_output_dir`).

### Offline replay: `empiroar meta`

#### Required Options

| Option                  | Description                                                                 |
| ----------------------- | --------------------------------------------------------------------------- |
| `--gwas-output <PATH>`  | GWAS output root to replay. Hive layout `sample_set_id=*/phenotype_id=*/chrom=*/*.parquet`, or `sample_set_id=*/chrom=*/phenotype_id=*/*.parquet`. Replay reads only a `*.parquet` directly in a directory at that depth; deeper parquet is ignored. |
| `-o, --output <PATH>`   | Meta output root. Partitioned by `(phenotype_id, chrom)`. |

The GWAS input and meta output may live under different roots (and, on GCS,
different buckets); each is bound to its own storage backend.

#### Options

| Option                        | Default              | Description                                                        |
| ----------------------------- | -------------------- | ------------------------------------------------------------------ |
| `--meta-method <ID>`          | `IVW_FE`             | Aggregator id: `IVW_FE` or `IVW_RE_DL`                             |
| `--cohorts <CSV>`             | all `sample_set_id=*` | Cohorts to pool, in `direction` slot order. |
| `--min-cohorts <N>`           | 2                    | Minimum contributing cohorts before a variant row is emitted. Minimum 1 (`0` is a clap error). |
| `--regression-types <LIST>`   | `LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression` | Tests that may enter the pool. Fisher's exact is left out; add `FisherExact` to include it. |
| `--min-cohort-mcc <N>`        | 5                    | Minimum `min_cell_count` for a cohort row to enter the pool. `0` admits every row. |
| `--min-mcc <N>`               | 0                    | Minimum `min_cell_count` for an otherwise poolable row. Inclusive. `0` admits every non-negative count. |
| `--min-mac <N>`               | 100                  | Minimum minor allele count, `min(n_alt_alleles, n_ref_alleles)`, for an otherwise poolable row. Inclusive. `0` disables the gate. |
| `--require-all-cohorts`       | off                  | Require every configured cohort to contribute to every emitted row. |
| `--allow-missing-headline-columns` | off              | Pool a GWAS file that wrote neither `p_value` nor `error_kind`. Refused by default, because a salvage beta would enter the pool as a finished headline. |
| `--threads <N>`               | CPU count            | Worker budget. |
| `--compaction-workers <N>`    | `min(8, threads)`    | Compaction workers. An explicit value wins, including an explicit `2`. |
| `--target-chromosomes <CSV>`  | all                  | Chromosome filter. Names are canonicalized (`1` becomes `chr1`) and matched verbatim against the `chrom=` directories of the GWAS output, so a tree with bare `chrom=1` directories does not match `chr1`. Names no cohort wrote are logged and skipped; it is an error only when none match |
| `--phenotypes <CSV>`          | all                  | Target phenotypes (comma-separated)                                |
| `-P, --phenotype-list <FILE>` | -               | File with phenotype IDs (one per line)                             |
| `--working-dir <PATH>`        | `/tmp/empiroar/meta` | Staging directory for pre-compaction Parquet, and for a merge spill |
| `--write-mode <MODE>`         | error-if-exists      | Handling of existing planned `(phenotype_id, chrom)` partitions; see [Write modes](#write-modes) |
| `--tags <CSV>`                | -                    | Tags recorded in run metadata                                      |
| `--description <TEXT>`        | -                    | Operator description on the envelope                               |
| `--resource-profile`          | off                  | Capture a resource-utilization summary                             |
| `--resource-profile-interval <SEC>` | 10.0           | Sampling interval for resource profiling                           |
| `--resource-profile-output-timeseries <PATH>` | -      | Write the full resource time series to this path                   |

### Inline streaming: `empiroar gwas --meta-output-dir`

The inline flags listed below belong to `gwas` and are documented in
[Inline meta-analysis](gwas.md#inline-meta-analysis).

### Write modes

Meta output is partitioned by `(phenotype_id, chrom)`, and `--write-mode`
governs exactly the partitions a run plans to write, never the whole output
root. Both meta paths enforce the same semantics before any result is computed;
the general rules are in [Write modes](configuration.md#write-modes). For meta:

| Mode                   | Behavior against an existing planned partition                       |
| ---------------------- | -------------------------------------------------------------------- |
| `error-if-exists`      | Refuse before result rows are read, naming the conflicting partitions. A run whose planned partitions are disjoint from what the root holds still succeeds. (default) |
| `overwrite`            | Delete each planned partition first; partitions outside the plan, `metadata/`, and the output root stay. |
| `append-skip-existing` | Leave every existing planned partition byte-identical and write only the missing ones. Replay does not read GWAS result rows from skipped groups. When every planned partition exists, the run finishes `ok` without compute. |

Refusal and skipping avoid result-row reads of a skipped group, not all input
access: replay lists the GWAS tree (never parsing `metadata/` or `logs/`, and
never reading a GWAS run metadata file) and may read parquet footers before the
write-mode decision. If listing the output root fails (an auth error, a
throttled bucket), the run exits with an error rather than treating the output
as empty. A run cannot append into a partition another run wrote, because the
result sink merge-compacts within a partition. Reuse a completed partition with
`overwrite`, or write independent versions to a separate `--output`.

#### After a failed run

Replay publishes each `(phenotype_id, chrom)` partition when its group
finishes, not at the end of the run. A failed run writes its run metadata file with
`status: failed` and the error in `analysis_specific.error_message`.

- A group that fails, or that another group's failure stops, deletes the rows
  it already staged. The run still publishes the partitions of groups that
  finished, and each published partition is complete.
- If a failed group's staged rows cannot be deleted, the run aborts, the error
  names that partition, and every partition the run published is rolled back.
- An interrupt (Ctrl-C) also rolls back: staged rows are removed and every
  partition the run published is restored to what the run found.

Inline meta commits each partition it publishes, so a published inline
partition is complete; a meta failure fails the GWAS run and rolls back
uncommitted meta partitions, and a GWAS failure rolls them back too. See
[Inline Meta-Analysis](gwas.md#inline-meta-analysis).

## Outputs

### Output layout

```
<output>/
  metadata/
    meta_ivw_fe__<UUID>.jsonl        # or meta_ivw_re_dl__<UUID>.jsonl
  phenotype_id=asthma/
    chrom=chr1/
      <run_id>-part-001.parquet
    chrom=chr2/
      ...
```

Each run writes one parquet file per partition, for both
standalone and inline runs; readers union all files in a partition and all run metadata files. See
[Result file names](run-metadata.md#result-file-names).

#### Parquet schema

Partitioned by `(phenotype_id, chrom)`. Column naming mirrors the GWAS schema
where columns overlap.

| Column                 | Type    | Description                                                             |
| ---------------------- | ------- | ----------------------------------------------------------------------- |
| `genetic_entity_id`    | String  | Genetic entity identifier                                               |
| `phenotype_id`         | String  | Phenotype identifier (partition column)                                 |
| `chrom`                | String  | Chromosome (partition column)                                           |
| `position`             | UInt32  | Base-pair position                                                      |
| `meta_method`          | String  | Aggregator id (`IVW_FE` or `IVW_RE_DL`)                                 |
| `meta_beta`            | Float32 | Pooled effect estimate                                                  |
| `meta_se`              | Float32 | Pooled standard error                                                   |
| `meta_z`               | Float32 | Pooled z-statistic (`meta_beta / meta_se`)                              |
| `meta_p_value`         | Float64 | Two-sided pooled p-value                                                |
| `meta_q`               | Float64 | Cochran heterogeneity p-value (`Q` in PLINK `.meta`)                    |
| `meta_i2`              | Float64 | I² heterogeneity percentage (`I` in PLINK `.meta`)                      |
| `n_studies`            | UInt16  | Number of cohorts that contributed a usable beta/SE pair                |
| `direction`            | String  | Per-cohort effect direction in declared order: `+`, `-`, or `?`         |
| `cohorts_included`     | String  | Comma-separated list of contributing cohort ids                         |
| `regression_types`     | String  | Comma-joined sorted set of regression types observed across cohorts     |
| `consistent_test_type` | Boolean | True when every contributing cohort used the same regression type       |
| `meta_mcc`             | UInt32  | Minimum `min_cell_count` across cohorts that entered the pool. A row below `--min-cohort-mcc` or `--min-mcc` is not included. |
| `meta_mac`             | UInt32  | Minimum of per-cohort minor-allele counts across cohorts that entered the pool. A row below `--min-mac` is not included. |
| `n_samples_total`      | UInt32  | Sum of per-cohort sample counts                                         |
| `n_cases_total`        | UInt32  | Sum of per-cohort case counts (0 for QT)                                |
| `n_controls_total`     | UInt32  | Sum of per-cohort control counts (0 for QT)                             |
| `n_alt_alleles_total`  | UInt32  | Sum of per-cohort alternate allele counts                               |
| `n_ref_alleles_total`  | UInt32  | Sum of per-cohort reference allele counts                               |

When `consistent_test_type` is false, the pooled estimate mixes standard errors
from different estimators; treat the pooled p-value with caution and consult
`regression_types`. The default `--regression-types` keeps `FisherExact` out of
that mix, but a run that names it can still mix it with a regression.

## Run metadata

Meta-analysis writes `meta_ivw_fe__{run_id}.jsonl` (fixed effects) or
`meta_ivw_re_dl__{run_id}.jsonl` (random effects) under `{output}/metadata/`.
Inline meta-analysis writes to `--meta-output-dir` and has its own run ID.
Use the drop counters to see why cohort rows were not pooled. Some counters
overlap: for example, Fisher's exact and Firth rows dropped for lack of a
usable standard error already count toward `n_dropped_no_usable_se`.

See the [meta-analysis JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/meta_run_metadata.schema.json),
the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json),
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

These are Python-only: the CLI writes files, and the Python package reads
them.

```python
from empiroar.results import MetaResults, phenotypes, chroms

meta = MetaResults.from_run(handle)  # or MetaResults.from_path("results/meta")

top = (
    meta.results
    .filter(phenotypes("asthma") & chroms("chr1"))
    .sort("meta_p_value")
)
df = top.to_pandas(limit=1_000)                   # needs empiroar[pandas]

run_metadata = meta.metadata.get(handle.run_id)  # IVW_FE or IVW_RE_DL run metadata file
run_metadata.status, run_metadata.analysis_specific
```

Partition filters (`phenotypes`, `chroms`) only open the files they need;
meta output has no `sample_set_id` partition. The QQ and Manhattan helpers in
[`gwas`](gwas.md#plot-qq-and-manhattan) recognise `MetaResults` and plot
`meta_p_value`. The reader API that every tool shares is described in
[Python API](python-api/core.md#working-with-results).

## Limits & troubleshooting

- **A variant is missing from the meta output?** Fewer than `--min-cohorts`
  cohorts contributed a usable beta/SE pair, or a cohort row was dropped by a
  gate. Check the drop counters in [Run metadata](#run-metadata).
- **Duplicate cohort rows disagree?** Check whether replay is reading output
  from different GWAS runs. When duplicates are present, replay keeps the row
  with the smallest standard error, then the smallest beta.
- **Alleles do not line up across cohorts?** Meta does not harmonize alleles.
  Cohorts must share an identical `chr:pos:ref:alt` encoding, and a contributing
  cohort whose `effect_allele` differs from the lowest contributing cohort's   is
  not pooled.
- **Replay refused a file without `p_value` or `error_kind`?** Pass
  `--allow-missing-headline-columns`, or re-run GWAS so those columns are
  written.
- **`error-if-exists` refused the run?** A planned `(phenotype_id, chrom)`
  partition already exists. See [Write modes](#write-modes).
- **A cohort is missing from a sample set skipped by
  [`--min-case-count`](gwas.md#case-count-gate)?** That sample set writes no
  GWAS partition, so replay `--cohorts` naming it follows the absent-cohort
  rules. Inline meta does not shrink
  `n_cohorts`; `--meta-require-all-cohorts` treats the set as absent, while
  `--meta-min-cohorts` still admits a variant with enough remaining cohorts.

## See also

- [`gwas`](gwas.md): produces the per-cohort results, and runs meta inline
- [Cloud Storage](cloud-storage.md): remote `--gwas-output`, `--output`, and `--meta-output-dir`
- [Willer, Li, and Abecasis (2010), METAL](https://pmc.ncbi.nlm.nih.gov/articles/PMC2922887/): fixed-effect inverse-variance meta-analysis, as used by `IVW_FE`. See [METAL’s `SCHEME STDERR`](https://genome.sph.umich.edu/wiki/METAL_Documentation#Selecting_an_Analysis_Scheme) for the corresponding analysis scheme.
- [DerSimonian and Laird (1986)](https://pubmed.ncbi.nlm.nih.gov/3802833/): the random-effects estimator used by `IVW_RE_DL`.
- [PLINK 1.9 meta-analysis](https://www.cog-genomics.org/plink/1.9/postproc#meta): the fixed-effect and random-effects implementation used for comparison. Variant matching and allele handling differ between the tools.
- [Feng et al. (2014), RAREMETAL](https://pmc.ncbi.nlm.nih.gov/articles/PMC4173011/) and [software documentation](https://genome.sph.umich.edu/wiki/RAREMETAL): related methods for single-variant and gene-level meta-analysis using score statistics and between-variant covariance. This differs from the beta/standard-error pooling implemented by `empiroar meta`.
