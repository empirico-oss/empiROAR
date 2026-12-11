# `gwas`: genome-wide association

Test every variant in a ROAR dataset against one or more phenotypes, with LOCO
offsets and optional inline meta-analysis across ancestries.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · phenotype table · *optional* covariate table · *optional* LOCO offsets from [`wgr`](wgr.md) |
    | **Outputs** | Hive-partitioned Parquet (`sample_set_id=/phenotype_id=/chrom=`) · run metadata file · run log |
    | **Comes before** | [`meta`](meta.md) · [`ld-clump`](ld.md#ld-clumping-ld-clump) · [`gwas-conditional`](gwas-conditional.md) |
    | **Comes after** | [`convert`](convert.md) · [`wgr`](wgr.md) |
    | **Reference method** | Score test with LOCO offsets, plus Firth and SPA corrections for binary traits. Compared against PLINK 2 and REGENIE on constructed fixtures. See [References](../references.md#whole-genome-regression-and-association-testing) for the methods. |
    | **Python** | `empiroar.core.GwasConfig` → `empiroar.results.GwasResults` |

## Quick start

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --output results/gwas
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig
    from empiroar.results import GwasResults

    handle = GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        covariate_data="data/covariates.parquet",
    ).run()
    gwas = GwasResults.from_run(handle)
    ```

This run uses the supplied [covariates](formats.md#covariate-data) and no LOCO offsets. To use offsets from `wgr`, add `--loco-root results/wgr_offsets/`. See the [phenotype input schema](formats.md#phenotype-data).

This writes one Parquet partition per sample set, phenotype, and chromosome
under `results/gwas/`. See [Outputs](#outputs) for the layout and
[Working with results](#working-with-results) to read it back.

To inspect one result in Python (`empiroar[pandas]`), use the `gwas` reader from the quick start.

```python
row = gwas.results.to_pandas(limit=1)
print(row[["regression_type", "p_value", "beta", "score_beta"]])
```

For binary traits, read `regression_type` to see which test produced `p_value` and which effect `beta` carries. This quick start uses the default Firth correction, so the first row is often not `SPA`. See the [test hierarchy](#binary-trait-test-hierarchy).

## Common tasks

### Use LOCO offsets from `wgr`

=== "CLI"

    ```bash
    empiroar wgr \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --output results/wgr_offsets/

    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --phenotypes asthma \
        --loco-root results/wgr_offsets/ \
        --output results/gwas_with_loco
    ```

=== "Python"

    ```python
    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas_with_loco",
        covariate_data="data/covariates.parquet",
        phenotypes=["asthma"],
        loco_root="results/wgr_offsets/",
    ).run()
    ```

In Python, `loco_root` also accepts the `WgrResults` reader from the
[WGR quick start](wgr.md#quick-start). Passing it records which run produced
the offsets.

### Test a subset of phenotypes and variants

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --phenotypes asthma,copd \
        --variant-list variants.txt \
        --output results/gwas
    ```

=== "Python"

    ```python
    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        phenotypes=["asthma", "copd"],
        variant_list="variants.txt",
    ).run()
    ```

`--variant-list` takes a file or inline IDs and intervals. See
[Chromosome and Variant-List Interaction](#chromosome-and-variant-list-interaction).

### Run several ancestries and meta-analyse them

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --sample-set pop1=pop1.fam \
        --sample-set pop2=pop2.fam \
        --loco-root-override pop1=/data/loco_pop1 \
        --loco-root-override pop2=/data/loco_pop2 \
        --meta-output-dir results/meta \
        --output results/gwas
    ```

=== "Python"

    ```python
    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        covariate_data="data/covariates.parquet",
        sample_set={"pop1": "pop1.fam", "pop2": "pop2.fam"},
        loco_root_override={"pop1": "/data/loco_pop1", "pop2": "/data/loco_pop2"},
        meta_output_dir="results/meta",
    ).run()
    ```

Each sample set gets its own partitions. See [Multi-Ancestry Options](#multi-ancestry-options)
for precedence between CLI flags and a JSONL `--sample-set-config`, and
[Inline Meta-Analysis](#inline-meta-analysis) for the meta options.

### Read from and write to Google Cloud Storage

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data gs://my-bucket/genotypes \
        --phenotype-data data/pheno.parquet \
        --output gs://my-bucket/gwas-results \
        --loco-root gs://my-bucket/wgr-offsets
    ```

=== "Python"

    ```python
    GwasConfig(
        "gs://my-bucket/genotypes",
        "data/pheno.parquet",
        "gs://my-bucket/gwas-results",
        loco_root="gs://my-bucket/wgr-offsets",
    ).run()
    ```

Genetic data, output, and LOCO paths accept `gs://` and `s3://` URLs. Authentication is
covered in [Cloud Storage](cloud-storage.md).

### Use SPA instead of Firth for binary traits

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --binary-correction spa \
        --output results/gwas
    ```

=== "Python"

    ```python
    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        covariate_data="data/covariates.parquet",
        binary_correction="spa",
    ).run()
    ```

`--binary-correction spa` turns Firth off and needs covariates. On an `SPA` row, `beta` is the p-matched effect estimate and `score_beta` is the original score-test estimate. See
[Binary-trait corrections](#binary-trait-corrections) for which test produces
the headline p-value.

## Inputs

| Input | Flag / argument | Format | Description |
| --- | --- | --- | --- |
| Genotypes | `--genetic-data` / `genetic_data` | ROAR dataset from [`convert`](convert.md); local paths | Genotypes of the variants tested for association with each phenotype. |
| Phenotypes | `--phenotype-data` / `phenotype_data` | Wide table, one column per phenotype. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Traits tested for association with the genetic variants. |
| Covariates | `--covariate-data` / `covariate_data` | Numeric or boolean columns only. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Variables to adjust for in the association tests, such as age, sex, or ancestry principal components. |
| LOCO offsets | `--loco-root` / `loco_root` | Output root of [`wgr`](wgr.md); local paths | Chromosome-specific predictions from WGR used to adjust for genetic effects elsewhere in the genome. |
| Sample sets | `--sample-set`, `--sample-set-config` | `.fam`-style ID lists or a JSONL config; local files | Groups of samples to analyze separately, for example different ancestries. |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--loco-root` → `loco_root`). For `gwas`, repeatable
`ID=VALUE` flags become a `dict` and comma-separated lists become a `list`.

### Required Options

| Option                    | Description                                       |
| ------------------------- | ------------------------------------------------- |
| `--genetic-data <PATH>`   | ROAR genotype dataset read from local paths. |
| `--phenotype-data <PATH>` | Phenotype table with one column per trait. Accepts local Parquet files or directories. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension) must be a single local file. |
| `-o, --output <PATH>`     | Directory for GWAS results, run metadata, and logs; writes to local paths. |

### Options

| Option                         | Default     | Description                                     |
| ------------------------------ | ----------- | ----------------------------------------------- |
| `-t, --threads <NUM>`          | num_cpus    | Number of analysis threads. |
| `-p, --phenotypes <CSV>`       | all         | Comma-separated phenotype column names to analyze. |
| `-P, --phenotype-list <FILE>` | - | File listing phenotype column names to analyze, one per line. |
| `-L, --variant-list <FILE_OR_IDS>` | all | Variants to analyze: a file, a comma-separated list of variant IDs and/or genomic intervals, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. |
| `--block-size <N>`             | 20000       | Number of variants processed per block. |
| `--common-carrier-threshold <N>` | 1000      | Binary traits only. Carrier count (heterozygotes plus alternate homozygotes, not MAC) at or above which a variant is scheduled as its own task. Performance only: results are unchanged. `0` isolates every variant. Quantitative scans ignore it. |
| `--prefetch-depth <N>`         | 0           | Number of genotype blocks to buffer while analysis runs. `0` uses 2; `1` disables background loading. |
| `--prefetch-read-concurrency <N>` | 0        | Additional threads for loading and decoding genotype blocks. `0` uses 8; ignored when `--prefetch-depth` is `1`. |
| `--phenotype-batch-size <N>`   | all phenotypes | Number of phenotypes analyzed per pass through the genotypes. Smaller batches require more passes. With `--meta-output-dir`, each pass publishes its phenotypes' meta partitions. On glibc Linux, the scan returns freed memory to the OS between passes, on a best-effort basis. |
| `--memory-budget <GiB\|auto>`  | off         | Pick `--phenotype-batch-size` from a memory budget; exclusive with it. A budget that cannot fit one phenotype per pass fails before any partition or run-metadata sidecar is written; the run log records the refusal. Refused by `gwas-conditional` and `gwas-conditional-loci`. See [Running thousands of phenotypes](#running-thousands-of-phenotypes). |
| `--target-chromosomes <CSV>`   | all         | Comma-separated chromosomes to analyze. Omit to analyze every chromosome. |
| `--covariate-data <PATH>`      | none        | Numeric or boolean covariate table. Accepts Parquet files or directories, or local delimited files (`.csv`, `.tsv`, `.txt`, or no extension). |
| `-c, --covariates <CSV>`       | every non-id column | Comma-separated covariate column names to include. Names must exist and cannot identify the sample ID column. |
| `--allow-missing-covariates`   | off         | Exclude samples with missing or non-finite values in the selected covariates instead of stopping with an error. |
| `--variant-covariates <IDS>` | none | Condition every test on fixed variants by adding each variant's per-sample ALT dosage as a covariate column. Repeatable and/or comma-separated `chr:pos:ref:alt` IDs, possibly on several chromosomes. Every variant must exist in `--genetic-data`. No lead is selected automatically. |
| `--covariate-preflight-auto-remediate` | off | Screen each phenotype's covariate-only design on its own fit cohort for separation and rank deficiency, skip the unfittable pairs as `covariate_preflight_skipped`, and drop a covariate level seen once. Binary and quantitative traits. |
| `-T, --trait-type <TYPE>` | auto-detect | Trait type of every phenotype: `binary` or `quantitative` (see [Phenotype Data](formats.md#phenotype-data)). `wgr` applies the same rule; pass both commands the same value. |
| `-d, --description <TEXT>`     | none        | Description to record in the run metadata. |
| `--tags <CSV>`                 | none        | Comma-separated free-form tags recorded in the run metadata. A `list[str]` in Python. |
| `--sample-id-column <NAME>`    | `person_id` | Sample-id column in the phenotype and covariate tables. |
| `--working-dir <DIR>`          | `/tmp/empiroar/gwas` | Local directory for staging. |
| `--num-compaction-workers <N>` | `min(--threads, 16)` | Size of the parallel compaction worker pool. Raise it on large machines to bypass the cap. |
| `--resource-profile`           | off         | Sample resident memory and CPU during the run and record the summary in run metadata. |
| `--resource-profile-interval <SECS>` | 10.0  | Resource profiling sample interval (seconds). |
| `--resource-profile-output-timeseries <PATH>` | - | Parquet path for the resource-profile time series. |

`--prefetch-depth` overlaps the next block's decode with scoring; `0` is auto (depth 2), `1` is synchronous and starts no extra thread, and `>= 2` is the channel depth. `--prefetch-read-concurrency` is the size of the decode pool that depth 2 and above use, on top of `--threads`. It does not promise that many GETs in flight, and at depth 1 decoding stays on the caller thread, one row group at a time.

Covariate columns must be numeric or boolean (a boolean enters the design matrix as 0/1), and each sample ID may appear on only one row across the covariate files. See [Covariate Data](formats.md#covariate-data).

#### Chromosome and Variant-List Interaction

- Effective variant scope is the intersection of all active filters.
- If `--target-chromosomes` is set, only variants on those chromosomes are processed.
- If `--variant-list` is set, only variants matching the provided variant IDs and/or regional intervals are processed.
- If both are set, a variant must satisfy both conditions (in list and on a target chromosome).
- If `--target-chromosomes` is not set and a variant list is set, processed chromosomes are exactly the chromosomes represented by the loaded variant list (subject to what exists in the dataset).
- If neither is set, all chromosomes present in the dataset are processed.

### LOCO Integration

| Option                             | Description                               |
| ---------------------------------- | ----------------------------------------- |
| `--loco-root <PATH>`               | Directory containing leave-one-chromosome-out (LOCO) offsets from `wgr`. |
| `--loco-root-override <ID>=<PATH>` | Use a different LOCO directory for the named sample set. Repeat for additional sample sets. Without configured sample sets the run's set is `all_samples`. Overrides that leave no set of the run with a LOCO root fail the run; with `--allow-missing-loco-offsets` those sets are recorded as `loco_skip` instead. |
| `--allow-missing-loco-offsets`     | Record a requested (sample set, phenotype, chromosome) with no LOCO offset partition, whose partition holds none of the set's samples, or whose sample set has no LOCO root while `--loco-root` or `--loco-root-override` configures LOCO for another set (including a batch step of one set that keeps its cohort's overrides), as `loco_skip` and analyze the rest. Default off: such a gap fails the run before that phenotype batch is scored, and the error lists the missing pairs. Batches scored before the failing one stay written. A partition with fewer finite offsets than `--min-qt-samples` is `loco_skip` either way. A `sample_set_id=<ID>` root passed for a different sample set is always an error. |

#### Chromosome Request Resolution

`--target-chromosomes` is resolved once against the dataset's chromosome
partitions, before any compute, LOCO read, or output write. The resolved list
drives variant selection, the output write plan, and the LOCO scope.

`gwas-conditional-loci` applies the named-chromosome rules to the partitions
of the prior GWAS output it discovers loci from: each named chromosome must
be present, and an alias spelling of a named chromosome is an error. An empty
request there still accepts a prior tree whose partitions are not canonical.

#### Effective LOCO Chromosome Scope

LOCO partitions are only read for chromosomes the analysis can actually score.
The effective scope is resolved once from the genotype dataset's file-map
metadata (no genotype rows are decoded for this):

- No `--target-chromosomes`: the scope is the set of chromosomes present in the
  genetic dataset. A WGR output root with offsets for chromosomes outside the
  dataset is loaded only for the dataset's chromosomes.
- `--target-chromosomes` set: the scope is exactly the resolved request (see
  above). Chromosomes in the LOCO root that were not requested are never looked
  up, and a request that names a chromosome absent from the dataset is refused
  before the LOCO load.
- A dataset with no chromosomes reads no LOCO partition.

An inferred scope and an equivalent explicit `--target-chromosomes` list produce
identical rows, identities, and counts. Offsets for every analyzed chromosome
are still required: a sample set whose LOCO root lacks offsets for a dataset
chromosome fails the run, or is `loco_skip` for that phenotype under
`--allow-missing-loco-offsets`. Each run logs the resolved scope and its origin
(`Effective LOCO chromosome scope: ... (origin: ...)`), separately from the
requested configuration recorded in the run parameter report.

A planned chromosome the scan never reaches, because no block on it survives the
variant filters, gets no LOCO null fit and no fit-failure record, and its
planned work units get only `no_results_emitted`.

### Row filters and test selection

`empiroar gwas --help` groups the flags that decide which rows exist apart from
the flags that decide how an existing row is tested. Two rules hold:

- A **row filter** removes variants, rows, or whole `(sample set, phenotype)`
  work units. It never changes a surviving row's statistics.
- A **test-selection** flag chooses the test for a row that is emitted either
  way. It never removes a row.

Row filters, under `Row filters` in `--help`:

| Flag | Removes | Section |
| --- | --- | --- |
| `--variant-list`, `--target-chromosomes` | variants outside the list or chromosomes | [Options](#options) |
| `--min-mac`, `--max-mac`, `--min-maf`, `--max-maf`, `--max-missing` and their `-override` forms | variants, per sample set, before any test | [Variant QC Filters](#variant-qc-filters) |
| `--min-case-count`, `--min-control-count` and their `-override` forms | a binary `(sample set, phenotype)` before its null fit | [Case-count gate](#case-count-gate) |
| `--min-qt-samples` | a quantitative pair or row with too few samples | [Quantitative sample floor](#quantitative-sample-floor) |
| `--min-effective-mac-filter`, `--max-effective-mac-filter` | emitted rows outside the effective-MAC bounds | [Row-Level Effective-MAC Filter](#row-level-effective-mac-filter) |

Test selection, under `Test selection` in `--help`, is the table below. For
the order the engine applies these in, see
[Binary trait test hierarchy](#binary-trait-test-hierarchy).

### Test selection

| Option                       | Default | Description                                                                 |
| ---------------------------- | ------- | --------------------------------------------------------------------------- |
| `--binary-correction <C>`    | `firth` | Corrections applied to a binary score test: `firth`, `spa`, or `none`. See [Binary-trait corrections](#binary-trait-corrections). Python: `binary_correction="spa"`. |
| `--firth-threshold <N>`      | 0.05    | Apply Firth regression to binary-trait associations with a score-test p-value below this threshold, in `(0, 1]`. Read only when `--binary-correction` is `firth`. `0` is rejected: choose `--binary-correction none` or `spa` to run without Firth. |
| `--fet-min-cell-count <N>`   | 0 (off) | A binary row whose called 2×2 table has a cell below this count takes Fisher's exact test and skips score, Firth, and SPA. The row is still emitted. Quantitative traits ignore this option. |
| `--spa-pthresh <N>`          | 0.05    | Significance threshold for attempting SPA correction. Read only when `--binary-correction` is `spa`. Smaller p-value thresholds restrict correction to stronger associations. Must be between 0 and 1, excluding both endpoints. A closed z gate stays a score row and does not consult the Fisher fallback. |
| `--fet-max-mac <N>`          | 100     | Inclusive effective-MAC ceiling for the shared SPA/Firth Fisher fallback. `0` disables this route. See [Fisher fallback ceilings](#fisher-fallback-ceilings). |
| `--fet-max-emcc <X>`         | 3       | Inclusive expected-min-cell ceiling for the shared SPA/Firth Fisher fallback. `0` disables this route. See [Fisher fallback ceilings](#fisher-fallback-ceilings). |
| `--firth-sparse-mac-threshold <N>` | 50 | MAC threshold that selects the sparse Firth solver (binary traits). Chooses the solver only; it is not a Fisher fallback ceiling. |
| `--consistent-test-type-across-sample-sets` | off | Use one test type for a phenotype across sample sets. Forces Firth on the work that can fit it; see [Error summary semantics](#error-summary-semantics). |
| `--consistent-test-type-across-sample-sets-mcc <N>` | 5 | Cell-count bound of the cross-sample-set trigger, logged as `MCC < N` in the resolved strategy. |
| `--consistent-test-type-across-sample-sets-mac <N>` | 100 | Allele-count bound of the cross-sample-set trigger, logged as `MAC > N` in the resolved strategy. |
| `--consistent-test-type-p-threshold <P>` | `--firth-threshold` | P-value bound of the cross-sample-set trigger, logged as `p < P` in the resolved strategy. |
| `--always-fisher-exact`      | off     | Also compute Fisher's exact p-value in `fe_p_value` alongside regression results. This test does not adjust for covariates or LOCO offsets. |

### Multi-Ancestry Options

| Option                       | Description                               |
| ---------------------------- | ----------------------------------------- |
| `--sample-set <ID>=<FILE>`   | Define a named sample set using a `.fam`-style local sample ID file. Repeat for additional sample sets. |
| `--sample-set-config <FILE>` | JSONL file defining sample sets and their analysis settings. |

**Precedence Rules**:

- CLI `--sample-set` definitions take priority over JSONL `--sample-set-config` when the same sample set ID exists
- LOCO offset priority: CLI `--loco-root-override` > JSONL `loco_offsets_root` field > CLI `--loco-root`
- This allows using a JSONL config as a base while overriding specific sample sets or LOCO paths via CLI
- When CLI `--sample-set` only provides a path, JSONL fields like `loco_offsets_root` and `variant_qc` are preserved

### Inline Meta-Analysis

When a run has at least one sample set, `--meta-output-dir` enables streaming
IVW meta-analysis on a background worker as GWAS results are produced. The meta
output is independent of `--output` and partitioned by `(phenotype_id, chrom)`.
This is the same aggregation as the offline [`meta`](meta.md) command; see that
page for aggregator math, the output schema, and drop-counter semantics.

#### Options relevant when using `--meta-output-dir`
| Option                          | Default   | Description                                                            |
| ------------------------------- | --------- | --------------------------------------------------------------------- |
| `--meta-output-dir <PATH>`      | none      | Directory for inline meta-analysis results in Parquet format. Requires at least one sample set. |
| `--meta-method <ID>`            | `IVW_FE`  | Meta-analysis method: fixed effects (`IVW_FE`) or random effects (`IVW_RE_DL`). |
| `--meta-min-cohorts <N>`        | 2         | Minimum number of cohorts contributing usable results for a variant to appear in the meta-analysis. Minimum 1; `0` is a clap error. The default of 2 skips a variant present in only one cohort. With 1, single-cohort rows are emitted. A Firth row's stored SE is replaced by `|beta|/sqrt(chi_square)` before pooling, so single-cohort identity is against that contribution SE. |
| `--meta-min-mcc <N>`            | 0         | Minimum cell count required for a cohort result to enter the meta-analysis. `0` disables this filter. See [`meta`](meta.md). |
| `--meta-min-mac <N>`            | 100       | Minimum minor allele count required for a cohort result to enter the meta-analysis. `0` disables this filter. See [`meta`](meta.md). |
| `--meta-regression-types <LIST>` | `LogisticRegression,FirthRegression,ScoreTest,SPA,LinearRegression` | Comma-separated test types to include in meta-analysis. Fisher's exact results are excluded unless `FisherExact` is added. |
| `--meta-min-cohort-mcc <N>`     | 5         | Minimum cell count for including a cohort result, applied to all test types. `0` disables this filter. Same as `meta --min-cohort-mcc`. |
| `--meta-require-all-cohorts`    | off       | Report a meta-analysis result only when every configured cohort contributes a usable result, including cohorts skipped by sample-count filters. |
| `--meta-compaction-workers <N>` | 2         | Number of parallel workers combining meta-analysis output files by chromosome. |


#### Inline under `append-skip-existing`

- A meta failure fails the run, including a meta partition that cannot be
  compacted. The meta partitions not yet committed are rolled back.
- A GWAS failure aborts the meta output the same way: a meta partition is never
  published without every sample set's rows. A chromosome publishes its
  partitions phenotype by phenotype, each in every sample set, so a cancel
  during publication leaves whole phenotypes published.
- Under `append-skip-existing`, existing meta partitions are skipped. A missing
  meta partition is streamed only if the run computes its GWAS partition for
  every sample set. Otherwise, meta reads the completed GWAS output and pools
  every sample set, including empty contributions from sets that did not write
  a partition. If GWAS output is already complete, no genotype scan is needed.
  When meta needs to read existing GWAS output, the run is refused if
  `--output-schema` omits any column it needs.
- With `--meta-require-all-cohorts`, the run refuses a missing meta partition
  whose GWAS partitions exist in some sample sets but not others. Run standalone
  [`meta`](meta.md) over the completed GWAS output instead.

### Variant QC Filters

Sample-set-scoped variant filters are applied upstream of every association kernel. HWE filtering is not available.

| Option                                        | Description                                                          |
| --------------------------------------------- | -------------------------------------------------------------------- |
| `--min-mac <N>`                               | Exclude variants with a minor allele count below this value in the sample set. |
| `--min-case-count <N>`                        | Skip binary traits with fewer than this many cases in the analyzed sample set. `0` disables this filter; quantitative traits are unaffected. |
| `--min-control-count <N>`                     | Skip binary traits with fewer than this many controls in the analyzed sample set. `0` disables this filter; quantitative traits are unaffected. |
| `--min-qt-samples <N>`                        | Minimum samples with complete data for quantitative-trait analysis. Also sets the minimum number of samples with LOCO offsets for all traits. Default: 3; must be at least 1. |
| `--max-mac <N>`                               | Exclude variants with a minor allele count above this value in the sample set. |
| `--min-maf <F>`                               | Exclude variants with a minor allele frequency below this value in the sample set. Range: 0 to 0.5. |
| `--max-maf <F>`                               | Exclude variants with a minor allele frequency above this value in the sample set. Range: 0 to 0.5. |
| `--max-missing <F>`                           | Exclude variants with a missing-genotype fraction above this value in the sample set. Range: 0 to 1. |
| `--variant-list <FILE_OR_IDS>`                | Variants to retain in each sample set: a file, a comma-separated list of IDs and/or intervals, an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. |
| `--min-mac-override <ID>=<N>`                 | Override the minimum minor allele count for the named sample set. Repeat for additional sample sets. |
| `--min-case-count-override <ID>=<N>`          | Override the minimum case count for the named sample set. `0` disables its case-count filter. Repeat for additional sample sets. |
| `--min-control-count-override <ID>=<N>`       | Override the minimum control count for the named sample set. `0` disables its control-count filter. Repeat for additional sample sets. |
| `--max-mac-override <ID>=<N>`                 | Override the maximum minor allele count for the named sample set. Repeat for additional sample sets. |
| `--min-maf-override <ID>=<F>`                 | Override the minimum minor allele frequency for the named sample set. Repeat for additional sample sets. |
| `--max-maf-override <ID>=<F>`                 | Override the maximum minor allele frequency for the named sample set. Repeat for additional sample sets. |
| `--max-missing-override <ID>=<F>`             | Override the maximum missing-genotype fraction for the named sample set. Repeat for additional sample sets. |
| `--variant-list-override <ID>=<FILE_OR_IDS>`  | Replace the global variant list for the named sample set. Repeat for additional sample sets. |

`--min-case-count`, `--min-control-count`, and their overrides are not variant filters. See [Case-count gate](#case-count-gate). `--min-qt-samples` is not a variant filter. See [Quantitative sample floor](#quantitative-sample-floor).

**Precedence (per sample set, per filter knob)**:

1. Per-sample-set CLI override (`--<knob>-override <ID>=<VALUE>`)
2. Sample-set JSONL `variant_qc` field
3. Global CLI default (`--<knob> <VALUE>`)
4. Unset (no constraint)

For variant-list selection specifically, a sample-set list given by CLI or JSONL
completely replaces the global `--variant-list` for that sample set. The two
lists are not intersected or merged.

`--variant-list` accepts:

- a file path containing one variant ID per line, or
- an inline comma-separated list containing variant IDs and/or intervals such as `chr21:100:A:T,chr21:200:G:C,chr1:1000-2000`, or
- an `ld-prune` output directory, or one `sample_set_id=` partition of that directory. The global `--variant-list` refuses a root that holds more than one sample set and names the partitions. Passing that same root to each set (`--variant-list-override ID=<root>`, or the same path in that set's JSONL `variant_qc.variant_list`) selects that set's partition. See [Using prune output as a variant list](ld.md#using-prune-output-as-a-variant-list); the run records the source under `inputs.variant_list_sources`.

Regional interval format:

- `chrom:start-end` (inclusive), for example `chr1:1000-2000` or `2:30000-40000`.
- Chromosome aliases are canonicalized (for example `2` -> `chr2`, `X` -> `chrX`).

JSONL `variant_qc` example:

```jsonl
{"sample_set_id":"pop1","sample_set_ids":"/data/pop1.fam","variant_qc":{"min_mac":5,"max_missing":0.05}}
{"sample_set_id":"pop2","sample_set_ids":"/data/pop2.fam","variant_qc":{"min_mac":10}}
```

JSONL `variant_qc` can also include a sample-set-specific list:

```jsonl
{"sample_set_id":"pop1","sample_set_ids":"/data/pop1.fam","variant_qc":{"variant_list":"/data/pop1_variants.txt"}}
{"sample_set_id":"pop2","sample_set_ids":"/data/pop2.fam","variant_qc":{"variant_list":"/data/pop2_variants.txt","min_mac":10}}
```

#### Case-count gate

`--min-case-count <N>` and `--min-control-count <N>` set the minimum numbers of cases and controls needed to analyze a binary phenotype in each sample set. If either count is below its minimum, that phenotype is skipped for that sample set on all chromosomes. A count equal to the minimum is accepted; `0` disables the corresponding minimum.

Counts include samples with genotype data, a non-missing phenotype, and usable covariates when covariates are supplied. They are calculated before samples with missing LOCO predictions are excluded, so they can differ from the counts in individual variant results. With `--allow-missing-covariates`, samples with missing or non-finite covariates are excluded from these counts too.

Use `--min-case-count-override SAMPLE_SET=N` or `--min-control-count-override SAMPLE_SET=N` to replace the corresponding minimum for one sample set. For example, `--min-case-count 100 --min-case-count-override AFR=50` requires at least 100 cases in other sample sets and 50 in `AFR`. Case and control overrides are independent. If the same override is supplied more than once for a sample set, the last value is used. An override of `0` disables that minimum for the named sample set; an unrecognized sample-set ID has no effect.

Skipped analyses produce no result files. Use the [run metadata](#run-metadata)
to check the observed case and control counts in the `insufficient_cases`
diagnostic, which also covers insufficient controls. These skips do not
themselves make the command fail, even if every analysis is skipped.

These checks happen before LOCO predictions are loaded: no predictions are required for a skipped analysis. Analyses that meet the case and control minimums still need sufficient LOCO coverage when LOCO is enabled. Replay meta-analysis that requests a fully skipped sample set still reports an error; see [meta](meta.md).

The thresholds apply only to binary phenotypes. With automatic trait detection, constant columns (including all-zero or all-one columns) and all-missing columns are treated as quantitative. Use `--trait-type binary` to apply these checks to such binary phenotypes. Explicit `--trait-type quantitative` cannot be combined with either minimum or its overrides, even when set to `0`.

`gwas-conditional` and `gwas-conditional-loci` also accept these thresholds. If an analysis does not meet them, the conditional round produces no rows and stops; conditional run metadata does not include the `insufficient_cases` diagnostic.

#### Quantitative sample floor

`--min-qt-samples <N>` is the minimum complete-sample count for a quantitative (sample set, phenotype) pair and the minimum called samples for a quantitative variant row. The default is 3, matching intercept-only PLINK linear regression: more samples than the intercept and the genotype. `0` is rejected at parse time. Binary association kernels ignore the flag, so combining it with `--trait-type binary` changes nothing (the binary Fisher fallback for `valid_count < 10` is independent of it), and combining it with `--trait-type quantitative` is valid.

The count uses ancestry membership, a finite phenotype, and a finite covariate
row. A pair below the floor writes no partition and does not fail the run.
Check the [run metadata](#run-metadata) for a `quantitative_sample_floor`
diagnostic. A per-variant called-count miss writes no row and is not reported
individually.

The same value is the LOCO coverage floor for both binary and quantitative pairs: a pair with fewer finite offsets than the floor is `loco_skip` before a fit. A binary pair that clears this floor can still fail the binary null model, which requires 10 valid samples; that miss is `standard_null_model_fit_failed`, not a sample-floor diagnostic.

Residual degrees of freedom of `y ~ Q + g` remain a separate gate: `n - rank(Q) - 1 >= 1`. A pair that clears `--min-qt-samples` and fails that gate still emits no row, and a constant genotype (`s_gg < 1e-12`) still emits nothing. `--min-case-count` and `--min-control-count` stay binary-only, and there is no per-sample-set override of `--min-qt-samples`.

### Row-Level Effective-MAC Filter

These bounds are applied per emitted `(variant, phenotype, sample_set)` row after the valid-sample intersection is built for that row (post phenotype missingness, LOCO coverage, and variant genotype missingness effects).

| Option                               | Default | Description                                                                 |
| ------------------------------------ | ------- | --------------------------------------------------------------------------- |
| `--min-effective-mac-filter <N>`     | 1       | Exclude association results with a minor allele count below this value among the samples used for that result. `0` disables this filter. |
| `--max-effective-mac-filter <N>`     | none    | Exclude association results with a minor allele count above this value among the samples used for that result. |

Notes:

- This filter is distinct from pre-kernel sample-set QC (`min_mac`, `min_maf`, etc.).
- Both this row-level filter and MAC QC are sample-set-scoped; the difference is stage and cohort semantics:
    - `--min-mac`: pre-kernel, variant-level, minor allele count.
    - `--min-effective-mac-filter` / `--max-effective-mac-filter`: post-intersection, row-level effective MAC over the samples that actually enter that emitted row.
- Check the [run metadata](#run-metadata) for counts of rows dropped by this filter.

## Outputs

### Output-related options

Output is always Hive-partitioned on by sample set ID, phenotype ID, and chrom.

| Option                      | Default         | Description                                                 |
| --------------------------- | --------------- | ----------------------------------------------------------- |
| `--write-mode <MODE>`       | error-if-exists | How to handle existing result partitions: `error-if-exists`, `overwrite`, or `append-skip-existing`. |
| `--output-schema <COLS>`    | all columns     | **Advanced usage**: Comma-separated columns to write. Partition keys are implied by the path. A subset must include the columns listed under [Output schema](#output-schema) unless `--output-schema-allow-partial` is set. Useful for limiting the total output size by dropping unneeded columns before write |
| `--output-schema-allow-partial` | off         | Let `--output-schema` omit the columns a reader needs to interpret a p-value. Identity columns stay required. A file written this way can carry a p-value with no test, allele, or effect. |

### Output schema

**Parquet Schema**:

| Column                   | Type    | Description                             |
| ------------------------ | ------- | --------------------------------------- |
| `genetic_entity_id`      | String  | Genetic entity identifier               |
| `phenotype_id`           | String  | Phenotype identifier                    |
| `sample_set_id`          | String  | Sample set/ancestry identifier          |
| `chrom`                  | String  | Chromosome                              |
| `position`               | UInt32  | Genomic position                        |
| `effect_allele`          | String  | Allele `beta`, the odds ratios, and `n_alt_*` are relative to. Null when the genotype shard had no `ref`/`alt` (a legacy shard, or an RSID with no allele columns). Never parsed from `genetic_entity_id`. |
| `other_allele`           | String  | Allele the effect is contrasted with. Null in the same cases as `effect_allele`. |
| `p_value`                | Float64, nullable | Headline p-value of the terminal test. Null when that value is non-finite, and when `error_kind` describes the terminal test: a Fisher salvage of a failed regression, or a Firth kind left on a `FirthRegression` row. A finished terminal test keeps its headline when the kind describes a different method (Fisher-only route, converged Firth after a failed SPA correction, score row whose correction did not replace the score test). A requested SPA correction that failed while the score p-value is below `--spa-pthresh` is not a finished score test: the headline is null and the score p-value stays in `score_p_value`. Not NaN. |
| `score_p_value`          | Float64 | Score test p-value                      |
| `spa_p_value`            | Float64 | SPA-corrected p-value, floored at `1e-308` |
| `firth_p_value`          | Float64 | Firth-corrected p-value                 |
| `fe_p_value`             | Float64 | Fisher's exact test p-value             |
| `chi_square`             | Float64 | 1-df chi-square of the test named in `regression_type`. On `SPA`, the chi-square whose 1-df tail is the unfloored SPA p, computed in log space. Null for Fisher, and for a non-finite headline other than a `spa_correction_failed` score row below `--spa-pthresh`, which keeps the score test's U²/V. See the outcomes grid. |
| `neg_log10_p_value`      | Float64 | `-log10` of the emitted headline, computed in log space so it stays finite when `p_value` underflows. Null whenever the emitted headline `p_value` is null. |
| `error_details`          | String  | Error details for failed tests          |
| `error_kind`             | String, nullable | Machine-readable kind naming the problem with the row, such as `spa_correction_failed`. Null when the row has none. See [Error summary semantics](#error-summary-semantics). |
| `score_beta`             | Float32 | Score-test estimate `U/V`. Unchanged when SPA replaces headline `beta`. |
| `firth_beta`             | Float32 | Firth regression beta coefficient. The Firth MLE. |
| `score_odds_ratio`       | Float32 | `exp(U/V)`. Not `exp(beta)` on an SPA row. |
| `firth_odds_ratio`       | Float32 | Firth regression odds ratio             |
| `contingency_odds_ratio` | Float32 | Contingency table odds ratio            |
| `odds_ratio`             | Float32 | Headline odds ratio of `regression_type`. `exp(beta)` on `SPA`. The contingency cross-product on `FisherExact`. Otherwise the Firth odds ratio when Firth converged, else `exp(U/V)`, else the contingency odds ratio. |
| `beta`                   | Float32 | Headline effect of `regression_type`. On `FisherExact`, `ln` of the contingency odds ratio, which is ±infinity when that ratio is 0 or infinite, and null when that ratio is absent. A promoted Fisher row does not keep a score or Firth beta. On `FirthRegression`, the Firth beta. On `SPA`, the p-matched effect `sgn(U) * sqrt(chi_square_SPA) * SE` (`score_beta` still holds `U/V`). On a score row, `U/V`. |
| `standard_error`         | Float32 | Null on `FisherExact`. Score SE `1/sqrt(V)` on score and SPA rows. On a converged `FirthRegression` row, this is `|beta| / sqrt(chi_square)` when chi-square is above `1e-8` and that width is a positive finite f32. At or below that floor, the row stays when the curvature standard error is positive and finite. An inversion above the floor that is not a positive finite f32 is a non-convergence: no Firth headline and no standard error. A non-finite curvature standard error is a non-convergence. |
| `regression_type`        | String  | Type of regression used                 |
| `n_alt_cases`            | UInt32  | `effect_allele` count in cases          |
| `n_alt_controls`         | UInt32  | `effect_allele` count in controls       |
| `n_ref_cases`            | UInt32  | `other_allele` count in cases           |
| `n_ref_controls`         | UInt32  | `other_allele` count in controls        |
| `n_samples`              | UInt32  | Per-row valid sample intersection: \|cohort − pheno.missing − loco_missing(pheno, chr) − variant.missings\| |
| `n_cases`                | UInt32  | Cases in the per-row valid intersection (0 for quantitative traits) |
| `n_controls`             | UInt32  | Controls in the per-row valid intersection (0 for quantitative traits) |
| `n_alt_alleles`          | UInt32  | Total `effect_allele` count (BT: case/control table sum; QT: genotype-bucket derived) |
| `n_ref_alleles`          | UInt32  | Total `other_allele` count (BT: case/control table sum; QT: genotype-bucket derived) |
| `aaf`                    | Float32 | Called-only `effect_allele` frequency: `n_alt_alleles / (n_alt_alleles + n_ref_alleles)`. Null when the denominator is 0. Float32, so a frequency near 0 or 1 loses precision the integer counts still have. |
| `aaf_cases`              | Float32 | `effect_allele` frequency in cases: `n_alt_cases / (n_alt_cases + n_ref_cases)`. Null when `n_cases` is 0. |
| `aaf_controls`           | Float32 | `effect_allele` frequency in controls: `n_alt_controls / (n_alt_controls + n_ref_controls)`. Null when `n_controls` is 0. |
| `min_cell_count`         | UInt32  | BT: minimum 2x2 contingency cell; QT: minimum genotype bucket count (`ref_hom`, `het`, `alt_hom`) |
| `n_gt_missing`           | UInt32  | Genotype-only missing samples surviving every other intersection: \|(cohort − pheno.missing − loco_missing(pheno, chr)) ∩ variant.missings\|. This column always counts them. The score mean-imputes them to the per-SNP average (REGENIE Step 2 semantics) when the usable-weight gate retains every called carrier. When that gate drops a called carrier, those missing calls are scored as dosage 0. The sample stays in the null fit. |
| `forced_firth`           | Boolean, nullable | Outcome of the cross-sample-set forced-Firth reprocess (`--consistent-test-type-across-sample-sets`). `true`: Firth was forced and produced the headline. `false`: the row was selected for forced Firth but Firth did not produce the headline (Fisher's exact replaced it, or the Firth reprocess failed). Null: the row was never selected, or the feature is off. Only binary Firth rows are ever selected, so quantitative rows are always null. |
| `forced_firth_attempted` | Boolean, nullable | `true` when the row was selected for forced Firth, whether or not Firth produced the headline. Always set together with `forced_firth`. Null in the same cases as `forced_firth`. |

### End-of-run summary

When GWAS finishes and writes its run metadata file, the log prints a summary
just before `Wrote gwas run metadata to {path}`. This example uses automatic
trait detection over two sample sets:

```text
GWAS completed: 12 results in 86.65ms
Results exported successfully to: /tmp/x/out
GWAS run summary:
  strategy: trait type auto-detect; correction Firth when the score p-value is below 0.05, then Fisher's exact replaces Firth when the minor allele count is at most 100 and the expected smallest cell is at most 3; fewer than 50 minor alleles uses the sparse Firth solver (details: "GWAS resolved test strategy:" at the start of the log)
  binary: 2 pairs (1 phenotype, 2 sample sets), 6 rows (ScoreTest 6)
  quantitative: 2 pairs (1 phenotype, 2 sample sets), 6 rows (LinearRegression 6)
Wrote gwas run metadata to /tmp/x/out/metadata/gwas_run__mixed-summary.jsonl
```

The following lines are printed only when their count is non-zero:

```text
  variant QC rejected, summed over sample sets: min_mac 90, max_missing 40
  row effective-MAC filter dropped (rows): below_min 12
  exceptions: 117 rows in 2 scopes (score_computation 17, spa_correction_failed 100)
  failures (pairs): <kind> <n>
  diagnostics (pairs): insufficient_cases 3
```

`other` counts written rows whose `regression_type` has no counter, such as
`None`, so the per-type counts plus `other` equal the group's rows.
Exceptions count rows; a scope is one (sample set, phenotype, chromosome).
Failures and diagnostics count distinct (sample set, phenotype) pairs, so a
gated pair counts once however many chromosomes the run covers. The QC
rejections are summed over sample sets, so a variant rejected in two sample
sets counts twice.
`insufficient_cases` is the [case-count gate](#case-count-gate). A run that
wrote no rows prints `  rows written: 0`.

With `--meta-output-dir`, the inline meta-analysis prints its own block and
metadata line first. Its optional line is
`  cohort rows not pooled: min_mac 2004, no_usable_se 11`.

```text
Meta-analysis run summary:
  3 variants written
Wrote meta_ivw_fe run metadata to /tmp/x/meta/metadata/meta_ivw_fe__meta-summary.jsonl
GWAS run summary:
  ...
```

When GWAS writes a failed run metadata file, the log prints
`Wrote failed gwas run metadata to {path}`. If the test strategy was resolved,
the one-line `GWAS strategy: ...` follows. The metadata records the error text
in `analysis_specific.error_message`.

The log summary does not list individual phenotypes. Use run metadata for
per-phenotype counts.

## Run metadata

GWAS writes `{output}/metadata/gwas_run__{run_id}.jsonl`. Use it to check the
resolved test strategy, per-phenotype row counts, or why a phenotype produced
no rows. Test counts use each row's headline test (`regression_type`), even
when the row also carries p-values from other tests.

See the [GWAS JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/gwas_run_metadata.schema.json)
and [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json).
Inline meta-analysis (`--meta-output-dir`) writes [its own run metadata](meta.md#run-metadata)
under that directory, using the
[meta-analysis JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/meta_run_metadata.schema.json).
See [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

These are Python-only: the CLI writes files, and the Python package reads
them.

```python
from empiroar.results import GwasResults, phenotypes, sample_sets

gwas = GwasResults.from_path("results/gwas")  # or GwasResults.from_run(handle)

top = (
    gwas.results
    .filter(phenotypes("asthma") & sample_sets("pop1"))
    .sort("p_value")
)
df = top.to_pandas(limit=1_000)                   # needs empiroar[pandas]

for meta in gwas.metadata.to_records():  # one run metadata file per run
    print(meta.run_id, meta.status)
```

`filter` and `sort` are lazy. Partition filters (`phenotypes`, `sample_sets`,
`chroms`) only open the files they need. The reader API that every tool
shares is described in [Python API](python-api/core.md#working-with-results).

### Plot QQ and Manhattan

The `empiroar[viz]` extra draws QQ plots with genomic-control lambdas
and Manhattan plots straight from a results accessor, for example in a Jupyter
notebook:

```python
from empiroar.results import GwasResults, phenotypes, sample_sets
from empiroar.integrations.viz.qq import qq_plot
from empiroar.integrations.viz.manhattan import manhattan_plot
from empiroar.integrations.viz.lambdas import gc_lambda

gwas = GwasResults.from_path("gs://my-bucket/gwas-results")
res = gwas.results.filter(phenotypes("asthma") & sample_sets("pop1"))

qq_plot(res)                                  # figure + lambda table
qq_plot(res, maf_bins=(0.001, 0.01, 0.05))    # one series and lambda per MAF stratum
manhattan_plot(res, annotate_top=10)          # labels the 10 strongest loci
median_lambda = gc_lambda(res).lambda_gc()
```

- Each plot covers one phenotype in one sample set; a source spanning several
  is refused with a message naming the values found.
- Lambda at quantile q is \( \chi^2_{1,\mathrm{isf}}(p_{(q)}) / \chi^2_{1,\mathrm{isf}}(q) \),
  where \(p_{(q)}\) is the empirical q-quantile of the p-values and
  \(\chi^2_{1,\mathrm{isf}}\) is the inverse survival function of a 1-df
  chi-square; q = 0.5 is the usual median lambda. MAF strata use
  `min(aaf, 1 - aaf)`, and a stratum with fewer than 100 variants reports `n/a`.
- Only the columns a plot needs are read, one batch at a time. Variants with p
  below `keep_all_below` (default `1e-3`) are drawn individually and the null
  bulk is thinned, so a 10-million-variant phenotype draws in about a second.
- Plots use the headline `p_value`; pass `p_column="spa_p_value"` (or any other
  p-value column) to plot a specific test instead. Meta-analysis results
  (`MetaResults`) are recognised and use `meta_p_value`.
- Pass `ax=` to draw into your own matplotlib axes, for example to put a QQ
  plot beside a Manhattan plot.

### Running thousands of phenotypes

By default `gwas` scores every selected phenotype in one pass through the
genotypes. Each phenotype holds per-sample state for the whole pass, so memory
grows with the phenotype count. To bound it, score the phenotypes in batches:
each batch is one more pass through the genotypes.

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --memory-budget 48 \
        --output results/gwas
    ```

=== "Python"

    ```python
    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        covariate_data="data/covariates.parquet",
        memory_budget=48,
    ).run()
    ```

- `--phenotype-batch-size <N>` scores `N` phenotypes per pass. It is not
  checked against memory.
- `--memory-budget <GiB|auto>` picks the largest batch whose estimated peak
  fits the budget. It accepts a plain decimal number of GiB (`48`, `12.5`),
  optionally followed by `G` or `GiB`, and Python also accepts a number.
  `auto` is 90% of the memory the process can use: the cgroup limit when one
  is set, otherwise physical RAM. A size must be below 17179869184 GiB
  (2^64 bytes), including after the decimal is rounded; `auto` has no bound.
- The two flags are exclusive. With neither, the run is one pass.
- `gwas-conditional` and `gwas-conditional-loci` refuse `--memory-budget`:
  they score one phenotype per region round.

The batch size and the phenotype order change only how many passes the run
makes. Binary-trait rows are exactly equal at every batch size and order.
Quantitative rows are equal up to rounding, because traits with different
missingness share one walk over each variant's carriers: statistics differ by
about 1e-10 relative (measured over 8 million rows), and the single-precision
`beta` and `standard_error` can differ in the last bit. For the same reason, a
variant whose genotype is within rounding of the covariate span can be skipped
at one batch size and written at another.

#### Setting a memory budget
Under `--memory-budget` the run logs one `Phenotype slices:` line before it
starts: the batch size, the most passes it can make, and the estimated peak
broken into its parts. A run with either flag then logs a `Phenotype slice
plan:` line once its existing outputs are checked: the batch size, the
phenotypes that still have partitions to write, and the passes over them.

Use [run metadata](#run-metadata) to compare the planned batch size with the
passes the scan actually made. When `--resource-profile` is set, the sampled
scan peak excludes setup. If a budgeted run failed before choosing a batch size,
check its [effective parameters](run-metadata.md#envelope-fields) for the
requested budget.

The `--memory-budget` estimate adds up a fixed process cost; the covariate
matrix; the decoded genotype blocks the prefetch queue holds (`--prefetch-depth`
plus two, or one at depth 1, never more than the run plans); the whole row
groups the block being decoded reads at once (decoded on the pool sized by
`--prefetch-read-concurrency`); per-thread scoring scratch (two dense design
matrices per thread for binary-trait Firth); per-phenotype bookkeeping for each
sample set and chromosome; and, per phenotype in a batch, its values and fitted
state, its LOCO offsets for one chromosome, and its staged result rows. The
total is multiplied by an allocator factor of 5/4 (printed as `allocator factor
5/4`), and each part is rounded up to a whole byte. The block sizes come from
the row-group footers of every planned genotype file, which a budgeted run reads
before the scan starts, so setup time grows with the number of genotype files,
notably on a remote store.

The setup pass that reads phenotype availability runs before any scan state
exists and is estimated on its own. Under `--memory-budget`, the budget also
caps the phenotype-file metadata that pass holds; when the cap is below what the
pass would hold, the run warns how many phenotype files do not fit, how much
metadata it still holds, and at most how many extra times the files are opened.
An `append-skip-existing` resume is charged as if every selected phenotype were
still to run, so it can pick a smaller batch than a fresh run over only the
remaining phenotypes would.

If the budget cannot fit one phenotype per batch, or cannot fit the availability
pass, the run fails before it writes any partition or run-metadata sidecar; the
run log records the refusal, and the error names the budget and every part of
the estimate. Any other error in a budgeted run, such as an unreadable input or
a genotype footer that cannot be read, is recorded as a failed run, as without
the flag. When the budget fits fewer than two phenotypes per thread, some
workers can sit idle, and the run logs a line saying so.

The estimate is conservative but has not been checked against measured peaks
(the decision line and the refusal say so). A budget below the real peak can
still run out of memory, and a budget above it can pick smaller batches than
needed.

## How it works

### Binary trait test hierarchy

Binary-trait (BT) association rows can run multiple statistical methods in
sequence (score test, SPA correction, Firth regression, Fisher's exact test).
Each row ends with exactly one **terminal** `regression_type` that identifies
which method produced the headline `p_value`. Run metadata counts that terminal
method only; intermediate attempts are not double-counted.

Terminal `regression_type` values for BT rows:

- `ScoreTest` — score-test p-value is the headline result
- `SPA` — SPA-corrected p-value is the headline result. SPA success replaces headline `beta` with the p-matched effect `sgn(U) * sqrt(chi_square_SPA) * SE` and leaves `score_beta` as `U/V`.
- `FirthRegression` — Firth regression p-value is the headline result
- `FisherExact` — Fisher's exact p-value is the headline result

Quantitative traits use `LinearRegression` instead; the sections below apply
only to BT analysis.

### Binary-trait corrections

`--binary-correction` alone decides which correction a binary score row may
receive. Thresholds only tune a correction that was selected; they never turn
one on or off.

| `--binary-correction` | SPA | Firth | Needs covariates |
| --- | --- | --- | --- |
| `firth` (default) | off | when `score_p_value < --firth-threshold` | no |
| `spa` | when the score `\|z\|` meets `--spa-pthresh` | off | yes |
| `none` | off | off | no |

`spa` needs `--covariate-data` or `--variant-covariates`; the
run is refused otherwise. `--variant-covariates` counts because those dosages
become design columns. `--covariates` alone does not: it only names columns
inside `--covariate-data`. Neither correction is applied to quantitative traits,
regardless of the requested setting, and an explicit `--binary-correction` is
reported as inert. An explicit `--firth-*` flag when Firth is not selected, or `--spa-*`
flag when SPA is not selected, is reported as inert too.

Firth runs when `score_p_value` is below `--firth-threshold`. SPA mode applies
SPA after the score test when the score z-statistic meets `--spa-pthresh`; a
closed z gate stays a score row and does not consult the Fisher fallback below.
`--fet-min-cell-count` routes before the score test when it is greater than `0`.

#### Fisher fallback ceilings

Fisher's exact replaces a triggered Firth or SPA correction when effective MAC
is at most `--fet-max-mac` (default 100) and the expected min cell is at most
`--fet-max-emcc` (default 3). Both ceilings are inclusive; `0` on either
disables the fallback. The expected-cell check compares
`numerator <= bound * n`. Called min cell count is not part of the decision.
The cross-ancestry Firth reprocess is forced on eligible work and is not gated
by these ceilings.

- The effective MAC is `min(n_alt_alleles, n_ref_alleles)` on the row's emitted
  contingency table, the same count `--min-effective-mac-filter` uses. The
  table's `n` is phenotype-eligible samples minus genotype-missing calls. A
  heterozygote contributes one allele and an alternate homozygote two, and the
  minor allele is whichever end is scarce, so an ALT-major variant counts REF
  copies. A zero-weight sample that still has a called genotype stays in the
  table and in this count.
- The expected min cell is
  `min(cases, controls) * min(ALT alleles, REF alleles) / genotyped samples`,
  with two alleles per sample in the case arm. Prevalence above 50% swaps the
  scarce arm and gives the same value.

A skip emits Fisher's exact (`regression_skipped_low_sample_bound`,
`OkWithCaveat`) and does not attempt the correction. It is terminal: it does not
continue to Firth. The skip detail prints the table count as `effective MAC`.

The startup log prints a resolved-strategy block after the parameter banner:
routing, correction, SPA, the Fisher companion column, LOCO, inline meta, and
consistent-test-type. An explicit flag that this configuration ignores is listed
there and emitted as a warning, with the condition that would make it take
effect. The same object is `analysis_specific.resolved_strategy`.

#### Headline p-value and result status

The emitted `p_value` column is null when the in-memory headline is non-finite, or when `error_kind` describes the terminal `regression_type`. A kept headline with a kind set is `OkWithCaveat`, a kept headline with no kind is `Ok`, and a null headline is `Failed`. `regression_skipped_low_sample_bound` does not describe `FisherExact`, so a Fisher skip stays rankable, and a `spa_correction_failed` score row keeps its headline when the score p is at or above `--spa-pthresh`. Conditional lead selection still excludes every `FisherExact` row and every row with an `error_kind`.

#### Outcomes and fallback grid

The headline p-value is the `p_value` column. Plots, ranking, and meta-analysis use that column. A blank headline means the row had a problem and should not be ranked. The problem is named in `error_kind`.

Beta, standard error, and odds ratio stay on the row and describe the test named in `regression_type`. Chi-square stays only on a withheld SPA failure, where it is the score test's U²/V. A Firth failure and `firth_null_model_unavailable` clear chi-square. A blank headline is not a ranking signal.

Each method also keeps its own p-value column (`score_p_value`, `spa_p_value`, `firth_p_value`, `fe_p_value`); none of them is the headline. A score test that does not reach the `--spa-pthresh` bar is a finished score test, and under `spa`, `--firth-threshold` does not decide a SPA failure's headline.

| What you ran | What happened | Reported test | Headline p-value | Error |
| --- | --- | --- | --- | --- |
| Score only (`--binary-correction none`). | The score test succeeds. | `ScoreTest` | Score p-value, including values below 0.05. | — |
| Firth on (`firth`). | Score p-value is at or above the Firth threshold. | `ScoreTest` | Score p-value. | — |
| Firth on. | Score p-value is below the Firth threshold. Firth succeeds. | `FirthRegression` | Firth p-value. | — |
| Firth on. The row is inside both `--fet-max-mac` and `--fet-max-emcc`. | Score p-value is below the Firth threshold. Firth fails. Fisher's exact is in `fe_p_value`: the companion with `--always-fisher-exact`, otherwise computed for this row. | `FisherExact` | Blank. The Fisher p-value stays in `fe_p_value`. The score p-value stays in `score_p_value`. | The Firth failure kind, such as `firth_non_convergence`. |
| Firth on, with `--always-fisher-exact`. The row is outside either ceiling, or either ceiling is `0`. | Score p-value is below the Firth threshold. Firth fails. `fe_p_value` is present, and the row is not promoted. | `FirthRegression` | Blank. The score p-value stays in `score_p_value`. The Fisher p-value stays in `fe_p_value`. | The Firth failure kind, such as `firth_non_convergence`. |
| Firth on, without `--always-fisher-exact`. The row is outside either ceiling, or either ceiling is `0`. | Score p-value is below the Firth threshold. Firth fails. Fisher's exact is not computed. | `FirthRegression` | Blank. The score p-value stays in `score_p_value`. | The Firth failure kind, such as `firth_non_convergence`. |
| Firth on. | Score p-value is below the Firth threshold. The Firth model could not be fit. | `ScoreTest` | Blank. The score p-value stays in `score_p_value`. | `firth_null_model_unavailable` |
| SPA on, Firth off (`spa`). | The score statistic is not large enough to try SPA. | `ScoreTest` | Score p-value. | — |
| SPA on, Firth off (`spa`). | SPA succeeds. | `SPA` | SPA p-value, floored at `1e-308`. | — |
| SPA on, Firth off (`spa`). | SPA fails. The score p-value is below `--spa-pthresh`. | `ScoreTest` | Blank. The score p-value stays in `score_p_value`. | `spa_correction_failed` |
| SPA on, Firth off (`spa`). | SPA fails. The score p-value is at `--spa-pthresh`, or above it. | `ScoreTest` | Score p-value. | `spa_correction_failed` |
| Too few samples, or a cell count below `--fet-min-cell-count`. | Fisher's exact test runs instead of regression. | `FisherExact` | Fisher p-value. | — for a sparse table. `fisher_fallback_insufficient_samples_for_regression` when there are too few samples. |
| The null model is missing, and `--always-fisher-exact` is on. | No regression runs. | `FisherExact` | Blank. The Fisher p-value stays in `fe_p_value`. | `fisher_fallback_no_null_model_available` |
| The null model is rejected. | No regression runs. | `FisherExact` when `--always-fisher-exact` is on. Otherwise the work writes no rows. | Blank. The Fisher p-value stays in `fe_p_value`. | `fisher_fallback_degenerate_null_model` |
| `--always-fisher-exact` is on. The row is inside both `--fet-max-mac` and `--fet-max-emcc`. | The score test has too little information. The score p-value cannot be computed. A companion `fe_p_value` is present. | `FisherExact` | Blank. The Fisher p-value stays in `fe_p_value`. | `score_insufficient_information` |
| `--always-fisher-exact` is on. The row is outside either ceiling, or either ceiling is `0`. | The score test has too little information. The score p-value cannot be computed. A companion `fe_p_value` is present, and the row is not promoted. | `ScoreTest` | Blank. The Fisher p-value stays in `fe_p_value`. | `score_insufficient_information` |
| `--always-fisher-exact` is off. | The score test has too little information. The score p-value cannot be computed. No companion `fe_p_value`, so no promotion, inside or outside the ceilings. | `ScoreTest` | Blank. | `score_insufficient_information` |
| The score test fails numerically. | The score p-value cannot be computed. | `FisherExact`; Fisher's exact is computed for the row with or without `--always-fisher-exact`, inside or outside the ceilings. | Blank. The Fisher p-value stays in `fe_p_value`. | `score_computation` |

An SPA tail below the double range is not an SPA failure. The row is `SPA`, its `p_value` is `1e-308`, and its `neg_log10_p_value` comes from the SPA chi-square.

A Firth or SPA success still leaves the score numbers in `score_p_value`, `score_beta`, and `score_odds_ratio`.

`--always-fisher-exact` stores a companion Fisher p-value in `fe_p_value`. That number does not become the headline. For a regression failure inside both `--fet-max-mac` and `--fet-max-emcc` it changes the reported test to `FisherExact`, and the headline stays blank; outside the ceilings, or with either ceiling at `0`, the reported test stays the one that failed. Without `--always-fisher-exact`, a failed Firth fit inside both ceilings gets Fisher's exact computed for that row alone and the same relabel; no other row computes it. A score computation error (`score_computation`) is the exception: it always computes Fisher's exact and reports `FisherExact` with a blank headline, with or without `--always-fisher-exact`. An SPA failure whose score p-value is below `--spa-pthresh` is the exception: the reported test stays `ScoreTest`, the headline stays blank, and the Fisher p-value stays in `fe_p_value`.

#### Effect allele orientation (ALT-centric)

Every allele-oriented output field is reported relative to `effect_allele`,
which for an `"alt"` run is the dataset's stored ALT (the ROAR `alt` of the
tested row). `other_allele` is the ROAR `ref`. Concretely:

- `score_beta`, `firth_beta` (and the internal score effect) are the log-odds
  (BT) or additive (QT) effect of **each additional copy of `effect_allele`**.
- `score_odds_ratio`, `firth_odds_ratio`, and `contingency_odds_ratio` are
  `effect_allele`-vs-`other_allele` odds ratios.
- The contingency cells (`n_alt_cases`, `n_alt_controls`, `n_ref_cases`,
  `n_ref_controls`) and the allele totals (`n_alt_alleles`, `n_ref_alleles`)
  count `effect_allele` in the `n_alt_*` fields and `other_allele` in the
  `n_ref_*` fields. `aaf`, `aaf_cases`, and `aaf_controls` are frequencies of
  that same `effect_allele`.

`effect_allele` and `other_allele` are copied from the ROAR row after
orientation. They are null when that row had no stored labels: a legacy shard
missing `ref`/`alt`, an RSID-keyed dataset whose parquet has no allele
columns, or the metadata-free streaming path. The CPRA id is not parsed to
fill them. After `--reference`, the id's alleles can differ from the stored
labels, so the id is not a source of truth.

The allele orientation for the run is recorded in the [run metadata](#run-metadata).

##### Fitting stays on stored ALT

Score, SPA, and dense Firth fit the stored hard-call ALT allele count (`0`
reference homozygote, `1` heterozygote, `2` alternate homozygote), and every
emitted effect, odds ratio, and count is per copy of stored ALT. Sparse Firth
and SPA walk the rare allele internally when the stored ALT frequency on the
regression cohort is above 0.5, but restore the stored-ALT sign before the row
is written. The score statistic and its variance are not serialized.

##### When does ALT equal the reference allele?

The ALT allele equals the genome reference base only when the ROAR dataset was
built with `convert --reference <FASTA>` and reference-unaligned variants were
dropped (`reference_unaligned_variants = "drop"`). Without a reference, "ALT" is
the encoded non-reference label from ingest, not a genome-anchored REF. See
[`convert`](convert.md) for alignment metadata and unaligned-variant handling.

#### Failed / cancelled runs

- A run cancelled by an interrupt or SIGTERM (a Spot preemption, for example)
  writes its metadata file with `status: failed` and rolls back every partition it
  had not committed. What stays is the committed partitions of the chromosomes
  it had left, each complete. A partition whose compaction was still running
  when the signal arrived is rolled back and written again on resume. The
  default `error-if-exists` refuses a rerun into them; rerun with
  `--write-mode append-skip-existing` to keep them and write only the missing
  ones. With inline meta, that resume also replays each meta partition the
  signal left uncommitted, including one whose sample sets were only partly
  committed.
- A run that fails for any other reason is not rolled back. Its committed
  partitions stay and are complete, but it can also leave partitions it
  published without committing them, and those can be incomplete. Its inline
  meta output, if any, keeps only committed partitions. Resume with
  `append-skip-existing` only after a cancel or SIGTERM, after an inline meta
  failure whose error names that resume, or after the dataset error below;
  after another failure, rerun with `--write-mode overwrite`.

The [run metadata](#run-metadata) records variant selection and QC provenance.

#### Sample-count semantics { #sample-count-semantics }

`n_samples` and `n_gt_missing` are defined against the per-row
**phenotype-eligible cohort**:

```
phenotype_eligible_cohort
  = master_samples                  (all sample IDs in the genotype data)
  ∩ ancestry(sample_set)            (when --sample-set is provided)
  ∩ covariate_present               (has a covariate row and every used covariate is finite)
  − phenotype.missing               (BT) / ∩ qt_present (QT)
  ∩ loco_present(pheno, chr)        (when LOCO offsets are loaded)
```

This is the largest sample set the regression could consider for a given
`(sample_set, phenotype, chromosome)`; let `phenotype_base_count` be its
cardinality. Per-row invariants:

- `n_samples + n_gt_missing = phenotype_base_count`
- `n_samples = | phenotype_eligible_cohort − variant.missings |`
- `n_gt_missing = | phenotype_eligible_cohort ∩ variant.missings |`
  (only genotype-missing samples; phenotype- and LOCO-missing samples are
  excluded from the cohort itself, not double-counted here)
- `2 * n_cases = n_alt_cases + n_ref_cases` and the analogous control identity
- For quantitative traits, `n_cases = n_controls = 0`
- For quantitative traits, `n_alt_alleles + n_ref_alleles = 2 * n_samples`
  and `min_cell_count = min(ref_hom, het, alt_hom)` over the QT-valid cohort
- `aaf = n_alt_alleles / (n_alt_alleles + n_ref_alleles)`. The denominator is
  twice the called count, `2 * n_samples`, for both binary and quantitative
  rows: called samples, not the phenotype-present cohort. It is null only when
  that denominator is 0, so a monomorphic row is `0.0` or `1.0`, not null. It is
  `Float32`, so compare the counts when a frequency near 0 or 1 matters.
- `aaf` is called-only. Filling each missing call with the called mean of the
  `{0,1,2}` hard-call counts and dividing by the phenotype-present cohort is an
  identity with called-only `aaf`. The score mean-imputes those samples when the
  usable-weight gate retains every called carrier; this column does not count
  them. REGENIE's `A1FREQ_CONTROLS` is not comparable to the control frequency
  here; rebuild one from `A1FREQ`, `A1FREQ_CASES`, `N`, `N_CASES`, and
  `N_CONTROLS`.
- `aaf_cases` and `aaf_controls` use the matching contingency cells and are
  null when `n_cases` or `n_controls` is 0, which covers every quantitative row.
  The cells, and therefore `aaf`, use the valid intersection
  (`eligible cohort − variant.missings`), not the nonzero-weight-gated sample
  set the regression may fit on.
- This is not the variant-qc `aaf`. That column is `ac / (2 * n_not_missing)`
  over `sample_set.samples − missings`, is `Float64`, is `0.0` rather than
  null when there are no calls, and ignores phenotype-missing, LOCO, and
  `qt_present`. A GWAS row's `aaf` is per `(sample_set, phenotype, chrom)`.

These values are path-independent: Fisher-fallback, score-test, and
Firth-fallback rows for the same variant report identical sample counts.
`phenotype_base_count` matches the per-(sample-set, phenotype)
`intersected_sample_count` in the run metadata sidecar when LOCO covers every
cohort sample.

When LOCO covers only a subset of cohort samples for a
`(sample_set, phenotype, chromosome)`, the run logs a warning and records a
`partial_loco_coverage` diagnostic. The dropped samples are excluded from the
eligible cohort, so they reduce `n_samples` for every row of that partition
without inflating `n_gt_missing`, which is genotype-only.

## Back-calculating confidence intervals

Confidence intervals are not written. For linear regression, derive a 95% Wald
interval downstream as `beta ± 1.96 * standard_error`. For a logistic Firth row
the same formula is `exp(beta ± 1.96 * standard_error)` on the odds-ratio scale;
because `standard_error` is `|beta| / sqrt(chi_square)` on most Firth rows (see
its column description), that is a test-inverted interval, and a Wald interval
on the rows that keep the curvature standard error. On `regression_type = SPA`,
`beta / standard_error` matches the SPA z and `standard_error` is the score SE
`1/sqrt(V)`, so the same formula is a test-inverted interval around the SPA z,
not a likelihood interval and not an interval around `U/V`. `odds_ratio` is
`exp(beta)` there, while `score_odds_ratio` keeps `exp(U/V)`. None of these is a
profile confidence interval.

## Interpreting `chi_square` and `neg_log10_p_value`

`neg_log10_p_value` is null whenever the emitted headline is null. Otherwise it is derived as shown below, so a floored `p_value` does not collapse the ranking of the strongest hits.

| Terminal `regression_type` | `chi_square` | `neg_log10_p_value` |
| --- | --- | --- |
| `ScoreTest` | U²/V | from `chi_square` |
| `FirthRegression` | likelihood-ratio statistic | from `chi_square` |
| `LinearRegression` | Wald z² (`None` when `se` is too small to form z) | from `chi_square`, else from `p_value` |
| `SPA` | 1-df chi-square whose tail is the unfloored SPA p (p-equivalent, not the saddlepoint statistic) | from `chi_square` |
| `FisherExact` | null | `-log10(p_value)`, or the 2x2 table when `p_value` underflowed |
| non-finite in-memory `p_value`, other than a withheld SPA failure | null | null |
| `ScoreTest` with `spa_correction_failed` and a non-finite headline | U²/V (the score test that ran) | null |
| `error_kind` describes the terminal test | unchanged (method statistic) | null |
| `error_kind` names a different method | unchanged (method statistic) | from the emitted headline |

## Limits & troubleshooting

- **Missing rows for a phenotype?** Read `analysis_specific.error_summary` in
  the run metadata ([Error summary semantics](#error-summary-semantics)).
- **Covariate errors?** See [Covariate Data](formats.md#covariate-data).
  `--allow-missing-covariates` drops incomplete samples instead of failing.
- **A quantitative phenotype wrote nothing?** It may have fewer complete
  samples than `--min-qt-samples`. See
  [Quantitative sample floor](#quantitative-sample-floor).
- **`error-if-exists` refused the run?** A partition the run planned to write
  already exists.
- **Missing genotypes?** `n_gt_missing` counts genotype-missing samples in the
  eligible cohort.

### Error summary semantics

Use the [run metadata](#run-metadata) error summary to find the affected sample
set, phenotype, and chromosome. For rows with `error_kind` set, the headline
`p_value` is null if that kind describes the terminal test; method-specific
p-values are unchanged.

A binary phenotype with no cases or no controls among the samples its null
model would be fit on (the sample set, minus samples with a missing phenotype
or a non-finite covariate) is recorded as `degenerate_null_model` on every
chromosome. That happens before any null model fit and before LOCO coverage is
checked, and the pair is not scored. It writes no partition, including under
`--always-fisher-exact`. Its planned work units also get `no_results_emitted`.
When a phenotype falls below an active case or control minimum, it is
recorded as `insufficient_cases` instead (see [Case-count gate](#case-count-gate)).
If the configured minimums allow a phenotype with no cases or no controls
through, it is recorded as `degenerate_null_model`.

The same kind is recorded when the standard null fit leaves no model a score
test can use: it separates the response completely, the response it sees is
constant after LOCO trimming, or it converges but keeps almost no information.
The last happens when covariates or LOCO offsets push most fitted
probabilities to 0 or 1, as an overfit Level 1 model can in a small cohort. A
score test on such a fit has a near-zero variance, so a variant with no
association can report a p-value at the `1e-308` floor. A converged fit is
rejected when either of these holds:

- `information_ratio`, the sum of the null-fit weights `p(1-p)` divided by
  `n * pi * (1 - pi)` for case fraction `pi`, is below 0.1. That denominator is
  what an intercept-only fit carries.
- `collapsed_weight_share`, the share of samples whose weight is below 1% of
  `pi * (1 - pi)`, is above 0.5.

The detail also reports the largest `|eta|` (LOCO offset included) and the
largest standardized covariate coefficient `|beta_j| * sd(x_j)`. Neither is a
rejection criterion: healthy designs with strong covariates reach both values
too.

A rejected fit is recorded once per work unit in the run metadata and logged
once as a warning. No score test and no Firth fit run on it. What is written
depends on `--always-fisher-exact`:

- Off (the default): the work writes no rows. Its planned work units also get
  `no_results_emitted`.
- On: the work writes Fisher-only rows. Fisher's exact test never uses the null
  model, so its p-value stays valid. Each row has `regression_type =
  FisherExact`, `error_kind = fisher_fallback_degenerate_null_model`, a null
  headline `p_value` and `neg_log10_p_value`, and the Fisher number in
  `fe_p_value`. The run metadata counts those rows as exceptions of that kind,
  next to the work unit's `degenerate_null_model` failure. Anything that
  ranks the headline (plots, meta-analysis, clumping) skips these rows. Fisher
  is unadjusted for covariates and offsets, so read `fe_p_value` within a
  single-ancestry sample set.

Without LOCO, the null model is shared across chromosomes, so the record
covers every chromosome. Under LOCO, only the chromosome whose fit was rejected
is affected.

`--consistent-test-type-across-sample-sets` forces Firth only on work that can
fit it: a work unit whose standard or Firth null model is missing neither
triggers the cross-ancestry pass nor is reprocessed by it. With
`--binary-correction spa` or `none`, Firth does not run, so no cross-ancestry
pass runs and the run logs a warning.

## See also

- [`wgr`](wgr.md): generates the LOCO offsets
- [`meta`](meta.md): offline meta-analysis, aggregator math
- [`gwas-conditional`](gwas-conditional.md): conditional analysis on lead variants
- [REGENIE Step 2: single-variant association testing](https://rgcgithub.github.io/regenie/overview/#step-2-single-variant-association-testing): association testing with LOCO predictions and binary-trait corrections; empiROAR has its own test-selection and output rules.
- [Firth (1993)](https://doi.org/10.1093/biomet/80.1.27): bias reduction by penalized likelihood, the basis of Firth correction.
- [Dey et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5501775/): saddlepoint approximation for binary-trait association tests with unbalanced case/control counts.
