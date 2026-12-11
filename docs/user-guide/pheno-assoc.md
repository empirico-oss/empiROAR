# `pheno-assoc`: phenotype–phenotype association

Fit a covariate-adjusted regression and correlation for every (predictor,
response) pair in a grid of phenotypes, for example Olink proteins against
binary or quantitative traits.

Each output row carries the regression estimate together with unadjusted and
covariate-adjusted correlation statistics. Unlike [`gwas`](gwas.md) and
[`wgr`](wgr.md), `pheno-assoc` reads **wide phenotype tables** directly, with
no ROAR conversion step.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | Wide predictor table · wide response table · *optional* covariate table (Parquet, or local CSV/TSV) |
    | **Outputs** | Hive-partitioned Parquet (`sample_set_id=/response_id=`) · run metadata file · run log |
    | **Comes before** | No empiROAR tool consumes the output; read it back with `PhenoAssocResults` |
    | **Comes after** | Phenotype and covariate preparation (no [`convert`](convert.md) step) |
    | **Python** | `empiroar.core.PhenoAssocConfig` → `empiroar.results.PhenoAssocResults` |

Built with the `pheno-analysis` cargo feature, which is on by default in
`empiroar-cli`; released binaries, the Docker image and wheels include it.

## Quick start

=== "CLI"

    ```bash
    empiroar pheno-assoc \
        --predictor-data data/proteins/ \
        --response-data data/pheno.parquet \
        --output results/pheno-assoc
    ```

=== "Python"

    ```python
    from empiroar.core import PhenoAssocConfig
    from empiroar.results import PhenoAssocResults

    handle = PhenoAssocConfig(
        "data/proteins/", "data/pheno.parquet", "results/pheno-assoc"
    ).run()
    results = PhenoAssocResults.from_run(handle)
    ```

This is an intercept-only run over every non-id column of both tables. It
writes one Parquet partition per sample set and response under
`results/pheno-assoc/`. See [Outputs](#outputs) for the layout and
[Working with results](#working-with-results) to read it back.

## Common tasks

### Test selected columns with covariates

=== "CLI"

    ```bash
    empiroar -t 8 pheno-assoc \
      --predictor-data data/proteins/ \
      --response-data data/pheno.parquet \
      --covariate-data data/covariates.parquet \
      --covariates age,sex \
      --predictors prot_a,prot_b,prot_c \
      --responses qt_trait,bt_trait \
      --output results/pheno-assoc \
      --sample-id-column person_id \
      --sample-set-id all_samples \
      --block-size 512 \
      --min-samples 30
    ```

=== "Python"

    ```python
    handle = PhenoAssocConfig(
        "data/proteins/",
        "data/pheno.parquet",
        "results/pheno-assoc",
        covariate_data="data/covariates.parquet",
        covariates=["age", "sex"],
        predictors=["prot_a", "prot_b", "prot_c"],
        responses=["qt_trait", "bt_trait"],
        sample_id_column="person_id",
        sample_set_id="all_samples",
        block_size=512,
        min_samples=30,
        threads=8,
    ).run()
    ```

Omit `--covariate-data` for an intercept-only design, or a column flag to use
every non-id column of that input. Python has no `predictor_list` / `response_list`: pass the ids as
`predictors=[...]` / `responses=[...]` lists. See
[Options reference](#options-reference).

### Keep `beta` in raw units

=== "CLI"

    ```bash
    empiroar pheno-assoc \
      --predictor-data data/proteins/ \
      --response-data data/pheno.parquet \
      --covariate-data data/covariates.parquet \
      --covariates age,sex,PC1,PC2 \
      --predictors prot_001,prot_002 \
      --responses T2D,BMI \
      --normalize-predictors false \
      --normalize-responses false \
      --output results/pheno-assoc
    ```

=== "Python"

    ```python
    PhenoAssocConfig(
        "data/proteins/",
        "data/pheno.parquet",
        "results/pheno-assoc",
        covariate_data="data/covariates.parquet",
        covariates=["age", "sex", "PC1", "PC2"],
        predictors=["prot_001", "prot_002"],
        responses=["T2D", "BMI"],
        normalize_predictors=False,
        normalize_responses=False,
    ).run()
    ```

Restricting columns and disabling normalization on both axes keeps `beta` in
raw units. See [Normalization options](#options-reference).

### Run a phenotype-on-phenotype all-by-all

=== "CLI"

    ```bash
    empiroar pheno-assoc \
      --predictor-data data/pheno.parquet \
      --response-data data/pheno.parquet \
      --normalize-predictors false \
      --normalize-responses true \
      --output results/pheno-assoc
    ```

=== "Python"

    ```python
    PhenoAssocConfig(
        "data/pheno.parquet",
        "data/pheno.parquet",
        "results/pheno-assoc",
        normalize_predictors=False,
        normalize_responses=True,
    ).run()
    ```

Here the predictor axis is already rank-inverse-normalized upstream, so only
the response axis is standardized. Pairs of a column with itself are skipped.

### Report separation and non-convergence as failures

=== "CLI"

    ```bash
    empiroar pheno-assoc \
      --predictor-data data/proteins/ \
      --response-data data/pheno.parquet \
      --logistic-ols-fallback false \
      --output results/pheno-assoc
    ```

=== "Python"

    ```python
    PhenoAssocConfig(
        "data/proteins/",
        "data/pheno.parquet",
        "results/pheno-assoc",
        logistic_ols_fallback=False,
    ).run()
    ```

This surfaces separation and non-convergence as failure rows instead of an OLS
fallback. See [Error kinds](#error-kinds).

### Drop covariates that make the design unfittable

=== "CLI"

    ```bash
    empiroar pheno-assoc \
      --predictor-data data/proteins/ \
      --response-data data/biomarkers.parquet \
      --covariate-data data/covariates.parquet \
      --covariate-preflight-auto-remediate \
      --output results/pheno-assoc
    ```

=== "Python"

    ```python
    PhenoAssocConfig(
        "data/proteins/",
        "data/biomarkers.parquet",
        "results/pheno-assoc",
        covariate_data="data/covariates.parquet",
        covariate_preflight_auto_remediate=True,
    ).run()
    ```

Screening is decided per response. Without it, one duplicated or constant
covariate column fails every pair for the affected response with
`singular_design`. See [Covariate screening example](#drop-covariates-that-make-the-design-unfittable).

### Skip regressions that a correlation already rules out

=== "CLI"

    ```bash
    empiroar pheno-assoc \
      --predictor-data data/proteins/ \
      --response-data data/pheno.parquet \
      --covariate-data data/covariates.parquet \
      --correlation-gate-adjusted-p 0.10 \
      --output results/pheno-assoc
    ```

=== "Python"

    ```python
    PhenoAssocConfig(
        "data/proteins/",
        "data/pheno.parquet",
        "results/pheno-assoc",
        covariate_data="data/covariates.parquet",
        correlation_gate_adjusted_p=0.10,
    ).run()
    ```

The gate is lossy and its safe threshold depends on grid size. Read
[correlation gate options](#options-reference) before enabling it.
On the CLI a bare `--correlation-gate-*` flag means `0.10`. Python has no bare
form, so pass the threshold explicitly.

### Write to Google Cloud Storage with resource profiling

=== "CLI"

    ```bash
    empiroar -t 16 pheno-assoc \
      --predictor-data gs://bucket/olink/ \
      --response-data gs://bucket/responses/ \
      --covariate-data gs://bucket/covariates/ \
      --output gs://bucket/pheno_assoc/ \
      --resource-profile \
      --tags benchmark,v1
    ```

=== "Python"

    ```python
    PhenoAssocConfig(
        "gs://bucket/olink/",
        "gs://bucket/responses/",
        "gs://bucket/pheno_assoc/",
        covariate_data="gs://bucket/covariates/",
        resource_profile=True,
        tags=["benchmark", "v1"],
        threads=16,
    ).run()
    ```

Use this for performance baselines. The CPU and memory summary is recorded in
the run metadata.

## Inputs

| Input | Flag / argument | Format | Meaning |
| --- | --- | --- | --- |
| Predictors | `--predictor-data` / `predictor_data` | Wide table. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Variables whose associations with the responses are tested. |
| Responses | `--response-data` / `response_data` | Wide table. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Traits modeled as outcomes in each association test. |
| Covariates | `--covariate-data` / `covariate_data` | Numeric or boolean columns only. Parquet files or directories: local paths. Delimited input (`.csv`, `.tsv`, `.txt`, or no extension): a single local file | Variables to adjust for when fitting each association. |
| Column lists | `--predictor-list`, `--response-list` | One column id per line (CLI only). | Predictor or response columns to include in the analysis. |

All three inputs use the **wide** layout: one row per sample, one column per
trait, plus a shared sample-id column. A directory is parquet-only, and remote
delimited files are rejected. See [formats](formats.md).

In every `--write-mode`, `--output` must be a separate tree from
`--predictor-data`, `--response-data`, and `--covariate-data`. An output that
equals one of those inputs, aliases it, contains it, or sits inside it is
refused before anything is cleared. `overwrite` otherwise clears the output
root except `logs/`.

### Shared layout

| Column | Required | Description |
| --- | --- | --- |
| `<sample_id_column>` | yes | Sample identifier (default column name: `person_id`; GWAS-style tables often use `eid`) |
| `<trait_1>` … `<trait_n>` | per selection | Trait values for that input role |

Samples are intersected across predictor, response, and covariate inputs on the
shared id column. Only the **master intersection cohort** is analyzed; per-pair
complete-case counts can be smaller when individual traits have missing values.

Null/missing cells are treated as sample-level missingness for that column.

### Column typing (both axes)

Both axes are **auto-typed** per column using the same binary/quantitative
detection as GWAS phenotype loading. Binary columns are never z-scored on either
axis, since rescaling a 0/1 indicator would destroy its case/control reading and
put its coefficient in non-interpretable units.

Only the **response** type selects the regression model. A binary predictor
enters the design as a 0/1 numeric column and does not change the model.

### Predictor data (`--predictor-data`)

| Constraint | Rule |
| --- | --- |
| Column typing | Auto-detected **binary or quantitative**; reported per row in `predictor_type` |
| Typical use | Protein levels, biomarkers, quantitative exposures, binary exposures |
| Normalization | Quantitative predictors are z-scored when `--normalize-predictors true`; binary predictors never are. Independent of the response axis |
| Selection | All columns except the sample-id column, unless `--predictors` / `--predictor-list` restricts the set |

For a binary predictor, `beta` is the difference in the response between the two
groups (case minus control), and `n_predictor_cases` / `n_predictor_controls`
report its split over the pair's complete-case cohort.

Example (one parquet file under the directory):

| person_id | prot_signal | prot_noise | ever_smoked |
| --- | --- | --- | --- |
| s0 | 0.0 | 0.0 | 0 |
| s1 | 0.025 | 0.841 | 1 |
| s2 | 0.05 | 0.909 | 1 |

### Response data (`--response-data`)

The response type selects the regression model:

| Detected type | Regression model | `test_type` column | Normalization when `--normalize-responses true` |
| --- | --- | --- | --- |
| Binary (0/1) | Logistic IRLS | `logistic` | not z-scored |
| Quantitative | OLS | `linear` | z-scored |

Example:

| person_id | qt_response | bt_response |
| --- | --- | --- |
| s0 | 1.02 | 0 |
| s1 | 1.55 | 0 |
| s2 | 2.08 | 1 |

When logistic IRLS fails and `--logistic-ols-fallback true` (default), the
row is emitted from an OLS fit on the 0/1 response with
`error_kind = logistic_ols_fallback`. `test_type` stays `logistic`, but a row
that reports an estimate sets `estimator = linear_probability`. See
[Separation detection](#separation-detection) and
[`beta` scales and `estimator`](#beta-scales-and-estimator). Each axis is
normalized independently; see [Per-axis normalization](#per-axis-normalization).

### Covariate data (`--covariate-data`)

| Constraint | Rule |
| --- | --- |
| Column typing | Numeric or boolean covariates (boolean enters as 0/1) aligned to the master sample order. A requested string column, including numeric values stored as strings, is an error at validation. |
| Omitted | Intercept-only design (no `--covariate-data`) |
| Selection | All columns except the sample-id column and id aliases (`eid`, `person_id`, `FID`, `IID`, `master_index`, `master_idx`, `sample_id`, `id`, `index`), unless `--covariates` restricts the set. A requested name that is absent, or that is a sample-id alias, is an error. |
| Incomplete samples | Default: error if a predictor∩response sample has no covariate row or a non-finite used covariate. `--allow-missing-covariates` drops those samples from the master cohort before fitting. |
| Duplicate sample IDs | A sample ID on more than one covariate row, within one file or across the files of a covariate directory, is an error; deduplicate the covariate data before running. |

Example:

| person_id | age | sex |
| --- | --- | --- |
| s0 | 45.0 | 1.0 |
| s1 | 52.0 | 0.0 |
| s2 | 38.0 | 1.0 |

See also [phenotype data](formats.md#phenotype-data). pheno-assoc defaults to
`person_id` but accepts any name via `--sample-id-column`.

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--min-samples` → `min_samples`). Comma-separated
lists become a `list`, and `<BOOL>` flags take `True` / `False`. The table
names the Python argument for each flag. See
[Python API](python-api/core.md#configs-mirror-cli-flags) for the shared rules.

| CLI flag | Python (`PhenoAssocConfig`) | Default | Meaning |
| --- | --- | --- | --- |
| `--predictor-data <PATH>` | `predictor_data` | *(required)* | Wide predictor table: parquet file or directory, or a local `.csv` / `.tsv` / `.txt` / extensionless delimited file |
| `--response-data <PATH>` | `response_data` | *(required)* | Wide response table: parquet file or directory, or a local `.csv` / `.tsv` / `.txt` / extensionless delimited file |
| `-o, --output <PATH>` | `output` | *(required)* | Output root (local, `gs://`, or `s3://`) |
| `--covariate-data <PATH>` | `covariate_data` | `None` | Covariate table: parquet file or directory, or a local `.csv` / `.tsv` / `.txt` / extensionless delimited file; omitted ⇒ intercept-only |
| `--predictors <CSV>` | `predictors` | all non-id | Predictor column subset |
| `--predictor-list <FILE>` | *(CLI only)* | — | File of predictor ids (one per line) |
| `--responses <CSV>` | `responses` | all non-id | Response column subset |
| `--response-list <FILE>` | *(CLI only)* | — | File of response ids (one per line) |
| `--covariates <CSV>` | `covariates` | every non-id column | Covariate column subset. A missing name, or a sample-id alias, is an error. |
| `--sample-id-column <NAME>` | `sample_id_column` | `person_id` | Shared sample id column across all inputs |
| `--sample-set-id <ID>` | `sample_set_id` | `all_samples` | Cohort label recorded on every result row |
| `--block-size <N>` | `block_size` | `512` | Predictor/response columns loaded per streamed block (memory bound) |
| `--min-samples <N>` | `min_samples` | floor `3` | Minimum samples with complete data for each predictor–response pair. Pairs with fewer samples produce an error row |
| `--normalize-predictors <BOOL>` | `normalize_predictors` | `true` | z-score quantitative predictor columns (binary columns are never z-scored) |
| `--normalize-responses <BOOL>` | `normalize_responses` | `true` | z-score quantitative response columns; the only axis that changes `beta`'s units |
| `--logistic-ols-fallback <BOOL>` | `logistic_ols_fallback` | `true` | Fall back to OLS on 0/1 responses when logistic IRLS fails |
| `--allow-missing-covariates` | `allow_missing_covariates` | `false` | Exclude samples present in both predictor and response inputs if they lack a covariate row or have a missing or non-finite selected covariate. Without this flag, incomplete covariates cause an error. |
| `--covariate-preflight-auto-remediate` | `covariate_preflight_auto_remediate` | `false` | Drop covariate columns that make the design unfittable, per response; see [Covariate screening example](#drop-covariates-that-make-the-design-unfittable) |
| `--output-min-p <FLOAT>` | `output_min_p` | `2.225e-308` | Smallest p-value to report; see [P-value underflow](#p-value-underflow) |
| `--correlation-gate-adjusted-p [FLOAT]` | `correlation_gate_adjusted_p` | off | Skip the regression for a pair whose **covariate-adjusted** correlation `p >= T`. The strongest term. Declines nothing on a run without covariates. Omitted = off; bare flag = `0.10` — see [correlation gate options](#options-reference) |
| `--correlation-gate-unadjusted-p [FLOAT]` | `correlation_gate_unadjusted_p` | off | Same, on the **unadjusted** Pearson `p`. Available for effectively every pair, so this is the term to use when a run may have no covariates. Omitted = off; bare flag = `0.10` |
| `--correlation-gate-fisher-p [FLOAT]` | `correlation_gate_fisher_p` | off | Same, on the 2×2 **Fisher's exact** `p` (binary×binary pairs only). **Lossy alone** — combine it with a correlation term. Omitted = off; bare flag = `0.10` |
| `--write-mode <MODE>` | `write_mode` | `error-if-exists` | `error-if-exists`, `overwrite`, `append-skip-existing`; see [Write modes](configuration.md#write-modes) |
| `--tags <CSV>` | `tags` | `None` | Free-form run tags stored in metadata |
| `--description <TEXT>` | `description` | `None` | Operator description stored on the envelope |
| `--resource-profile` | `resource_profile` | `false` | Record CPU/memory summary in run metadata |
| `--resource-profile-interval <SEC>` | `resource_profile_interval` | `10.0` | Profiling sample interval |
| `--resource-profile-output-timeseries <PATH>` | `resource_profile_output_timeseries` | `None` | Parquet file for the full time series of resource-usage measurements |
| `-t, --threads <N>` | `threads` | all cores | Number of worker threads |

Omit `--predictors`, `--responses` or `--covariates` to use all non-id columns.

List files (`--predictor-list`, `--response-list`) are alternatives to the
comma-separated column flags: one trimmed column id per line. `#` starts a
comment, including mid-line, and the text before it is the id. `//` is not a
comment. A FAM row is not split: `FAM1 IND1 0 0 1 -9` is the column id
`FAM1 IND1 0 0 1 -9`, and `COL1 # note` is `COL1`.


## Outputs

### Output layout

Results are **Hive-partitioned parquet** under `--output`:

```
<output>/
  metadata/
    pheno_assoc_run__<run_id>.jsonl
  sample_set_id=<SAMPLE_SET>/
    response_id=<RESPONSE_ID>/
      <run_id>-part-001.parquet
```

Partition keys are `(sample_set_id, response_id)`. Each run writes one
`<run_id>-part-001.parquet` file per partition, however many streamed blocks
contributed rows. Readers return the union of all files in a partition; see
[Result file names](run-metadata.md#result-file-names). 

Partition column values live in the directory path only, not in the parquet
payload. A partition-aware read (`PhenoAssocResults`, PyArrow or Polars hive
scanning) surfaces `sample_set_id` and `response_id`; reading one file in
isolation does not. Prefer the typed reader.

One row is written per (predictor, response, sample set) pair, except
self-pairs. A grid of `P` predictors and `R` responses produces
`P × R − |P ∩ R|` rows, including error rows for failed pairs, where `P ∩ R` is
the set of column ids present on both axes. See
[Self-pairs](#self-pairs-are-skipped).

### Results parquet schema

Columns are listed in schema order: identifiers, headline estimate, counts,
provenance, diagnostics.

| Column | Type | Nullable | Description |
| --- | --- | --- | --- |
| `response_id` | String | no | Response column name *(partition key, path only)* |
| `predictor_id` | String | no | Predictor column name |
| `sample_set_id` | String | no | Cohort label (`--sample-set-id`) *(partition key, path only)* |
| `p_value` | Float64 | yes | Two-sided p-value for `beta` |
| `beta` | Float64 | yes | Predictor coefficient (log-odds scale for logistic; group mean difference for a binary predictor) |
| `standard_error` | Float64 | yes | Standard error of `beta` |
| `n_samples` | UInt32 | no | Complete-case cohort size for this pair |
| `n_response_cases` | UInt32 | yes | Response case count; null for a quantitative response |
| `n_response_controls` | UInt32 | yes | Response control count; null for a quantitative response |
| `test_type` | String | no | `linear` or `logistic`: the model the **response type** dictated. Stamped before any fit runs, so it is present on fitted, gate-declined and failure rows alike, and does **not** change when a logistic fit falls back to OLS |
| `estimator` | String | yes | The solver that produced `beta`, and therefore its scale: `logistic_irls`, `ols`, or `linear_probability`. Null exactly when no estimate is reported, so `estimator IS NOT NULL` ⟺ `beta IS NOT NULL`. **Stratify `beta` on this column, not on `test_type`**; see [`beta` scales and `estimator`](#beta-scales-and-estimator) |
| `response_type` | String | no | `binary` or `quantitative`: the response's detected type. **Count response types on this column**, not on `test_type` |
| `predictor_type` | String | no | `binary` or `quantitative`: the predictor's detected type |
| `odds_ratio` | Float64 | yes | `exp(beta)`, populated exactly when `estimator = logistic_irls`; null for both OLS paths and for every row with no fit |
| `test_statistic` | Float64 | yes | Wald z-statistic |
| `fisher_p` | Float64 | yes | Two-sided Fisher's exact p on the pair's **unadjusted** 2×2 table. Populated for every binary×binary pair, whether or not a [gate](#correlation-preflight-gate) is configured; null when either axis is quantitative. On a separated row it locates the empty cell rather than measuring an association; see [Precedence](#precedence-separation-and-degeneracy-decide-first) |
| `n_predictor_cases` | UInt32 | yes | Predictor case count; null for a quantitative predictor |
| `n_predictor_controls` | UInt32 | yes | Predictor control count; null for a quantitative predictor |
| `r_unadjusted` | Float64 | yes | Pearson r (predictor vs response) |
| `r2_unadjusted` | Float64 | yes | Squared unadjusted correlation |
| `p_unadjusted` | Float64 | yes | p-value for unadjusted correlation |
| `r_adjusted` | Float64 | yes | Partial correlation after covariate adjustment |
| `r2_adjusted` | Float64 | yes | Squared adjusted correlation |
| `p_adjusted` | Float64 | yes | p-value for adjusted correlation |
| `response_mean` | Float64 | yes | Response column's pre-normalization mean over non-missing samples |
| `response_sd` | Float64 | yes | Response column's pre-normalization sample SD (ddof = 1); what undoes `--normalize-responses` |
| `predictor_mean` | Float64 | yes | Predictor column's pre-normalization mean over non-missing samples |
| `predictor_sd` | Float64 | yes | Predictor column's pre-normalization sample SD (ddof = 1); what undoes `--normalize-predictors` |
| `error_kind` | String | yes | Stable snake_case failure/exception kind (see [Error kinds](#error-kinds)) |
| `error_details` | String | yes | Human-readable detail when `error_kind` is set |

Whether an axis was z-scored is not a column. It follows from the run's
`--normalize-*` settings (recorded in the run metadata), the row's
`predictor_type` / `response_type` (binary axes are never z-scored) and
`error_kind` (a constant column fails as `constant_predictor` /
`constant_response` / `degenerate_response`). The four `*_mean` / `*_sd`
columns describe the column, not what the run did, so they are present on an
unnormalized run too.

Case and control counts are taken over the pair's own complete-case cohort, so
`n_*_cases + n_*_controls == n_samples` whenever that axis is binary. Estimate
columns are null when the pair could not be fit (`error_kind` set, no finite
estimate). An exception row still carries estimates, except an exact-fit
`logistic_ols_fallback`, which keeps the label and nulls the rankable numerics,
including `estimator`.

#### P-value underflow

A two-sided tail probability can be smaller than `f64` can represent: once `|t|`
exceeds roughly 38 at genome-scale degrees of freedom the survival function
evaluates to exactly `0` (a Pearson `r` of `0.212` over `43,872` samples has a
true p-value near `7.3e-441`). A reported `0` breaks `-log10(p)` plots and any
consumer that divides by a p-value, so `--output-min-p` floors what is reported.
It defaults to the smallest *normal* `f64`, `2.2250738585072014e-308`, because
subnormals below it carry fewer significand bits and several readers flush them
to zero. This mirrors PLINK 2's
[`--output-min-p`](https://www.cog-genomics.org/plink/2.0/other#output_min_p).

| Column | Floored? |
| --- | --- |
| `p_value`, `p_unadjusted`, `p_adjusted` | yes |
| `beta`, `standard_error`, `test_statistic` | no, always exact |
| `r_unadjusted`, `r2_unadjusted`, `r_adjusted`, `r2_adjusted` | no, always exact |

- A p-value exactly at the floor means "at most this". The true value is
  recoverable in log space from the unclamped `test_statistic` and the degrees
  of freedom.
- The effective floor is recorded under `parameters.output_min_p` in the run
  metadata.
- Null p-values are never floored, so "no test was run" stays distinguishable
  from "an extremely significant result".

!!! note "Perfect fits report the floor, with an infinite `test_statistic`"
    When the response is an exact affine function of the predictor (a duplicated
    or unit-rescaled phenotype paired against itself), `standard_error`
    collapses to `~0` and `test_statistic = beta / standard_error` diverges. The
    row reports `test_statistic` as `±inf` (signed by `beta`), `p_value` at the
    floor, and `beta` as the exact slope, consistent with `r = 1` and `p` at the
    floor in the correlation columns. Treat `±inf` as "perfect fit, no residual
    variance", not as a measurement.

#### `beta` scales and `estimator`

`beta` is not on one scale across the output. Three estimators can produce it,
and `estimator` names which one did:

| `estimator` | `beta` is | `odds_ratio` | Reached when |
| --- | --- | --- | --- |
| `logistic_irls` | log-odds | `exp(beta)` | Binary response, IRLS converged |
| `ols` | response units (response-SD if z-scored) | null | Quantitative response |
| `linear_probability` | probability difference | null | Binary response, IRLS failed recoverably, `--logistic-ols-fallback true`, and the OLS fit has residual error |
| *(null)* | null (no estimate reported) | null | Gate decline, separation with no fallback, an exact-fit logistic OLS fallback, constant axis, below `--min-samples` |

`test_type` cannot make this distinction: a converged logistic row and a
linear-probability fallback row both report `test_type = logistic` while their
`beta`s are on different scales. A run with a high separation rate can put a
large fraction of its rows on the probability scale, so pooling `beta` without
filtering on `estimator` silently mixes scales.

```sql
-- log-odds coefficients only (equivalently: odds_ratio IS NOT NULL)
SELECT ... WHERE estimator = 'logistic_irls'

-- how much of the run is on each scale
SELECT estimator, count(*) FROM ... GROUP BY estimator
```

!!! note "`estimator` is not a complete scale key"
    Within `ols` and `logistic_irls`, `beta` is also per-SD on each quantitative
    axis that was z-scored (both default `true`); `estimator` does not capture
    that. Binary axes are never z-scored. The four moment columns return such a
    `beta` to raw units:

    ```sql
    -- raw response units per raw predictor unit, both axes normalized
    SELECT beta / predictor_sd * response_sd AS beta_raw FROM ...
    ```

    Multiply by `response_sd` and divide by `predictor_sd`, each only if that
    axis was normalized. Both pairs are column-scoped, so `beta` stays on one
    unit across the matrix; see
    [The scale of `beta` under normalization](#the-scale-of-beta-under-normalization).

## Run metadata

`pheno-assoc` writes `{output}/metadata/pheno_assoc_run__{run_id}.jsonl`.
It has no published tool-specific JSON Schema. See the
[shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json)
for common fields.

| Field | Description |
| --- | --- |
| `inputs` | Resolved predictor/response/covariate/output paths |
| `parameters` | `block_size`, `min_samples`, `normalize_predictors`, `normalize_responses`, `logistic_ols_fallback`, `covariate_preflight_auto_remediate`, `output_min_p`, `correlation_gate`, `allow_missing_covariates`, `sample_id_column`, `write_mode`, thread count, covariate list. `correlation_gate` is present only when a gate term was configured |
| `total_results_count` | Rows written |
| `n_predictors`, `n_responses` | Resolved *requested* column counts |
| `n_responses_fit` | Response columns actually visited: `n_responses` less the partitions `append-skip-existing` pruned. Equal to `n_responses` in every other write mode |
| `sample_sets[]` | Per cohort: intersected sample count, results count, `pair_model_counts` (`linear` / `logistic`) |
| `timing` | Wall-clock splits: `load_seconds`, `fit_seconds`, `write_seconds`, `total_seconds` |
| `exception_summary` | Aggregated exception/failure counts by kind |
| `covariate_remediations[]` | Per response where preflight screening dropped columns: `response_id`, `dropped_covariates`, `reason` (`low_contrast` / `rank_deficiency` / `separation`), `outcome` (`remediated` / `unrescuable`). Omitted when empty |
| `self_covariate_exclusions` | Column id → excluded covariate name, for every pair axis that is itself a covariate. Omitted when empty |
| `n_self_pairs_skipped` | Pairs skipped because predictor and response are the same column, counted over the pairs this run visited. Omitted when zero |

`total_results_count = n_predictors × n_responses_fit − n_self_pairs_skipped`.
`parameters.covariate_preflight_auto_remediate` disambiguates an empty
`covariate_remediations` list: screening ran and found nothing to drop, versus
screening never ran.

## Working with results

These are Python-only: the CLI writes files, and the Python package reads them.

```python
from empiroar.results import (
    PhenoAssocResults,
    PhenoAssocResultRecord,
    PhenoAssocRunMetadata,
)

results = PhenoAssocResults.from_run(handle)  # or PhenoAssocResults.from_path("results/pheno-assoc")
for row in results.results.to_records(limit=10):
    assert isinstance(row, PhenoAssocResultRecord)
    print(row.predictor_id, row.response_id, row.beta, row.p_adjusted, row.p_value)

meta: PhenoAssocRunMetadata = results.metadata.get(handle.run_id)
print(meta.analysis_specific.total_results_count)
print(meta.analysis_specific.exception_summary)
print(meta.analysis_specific.timing.fit_seconds)
```

`config.run()` returns a typed handle with `tool`, `run_id`, `output_path` and
the `config` you passed. It carries identity only; counts and tallies live in
the metadata envelope read back through `PhenoAssocResults`. Without a handle,
use `next(PhenoAssocResults.from_path("results/pheno-assoc/").metadata.to_records())`.

The reader API every tool shares (filters, sorting, DataFrames) is in
[Python API](python-api/core.md#working-with-results), and the envelope fields are described in
[Run Metadata](run-metadata.md).

## How it works

### Self-pairs are skipped

Always on; no flag. A pair whose predictor and response are the same column id
(exact, case-sensitive match) is skipped and no row is emitted. For a
phenotype-phenotype all-by-all over one table, every column is on the diagonal.

There is no model to fit: regressing a column on itself gives `r = 1`, zero
residual variance and a p-value pinned at the `--output-min-p` floor, which is
indistinguishable by schema from a real, overwhelmingly significant
association. An error row would falsely assert that a fit was attempted and
failed, so the skip is reported as a count (`n_self_pairs_skipped`, see
[Run metadata](#run-metadata)). Only the diagonal is removed: the reverse
ordering of a pair is a different fit and is always kept. This differs from
[self-covariate exclusion](#self-covariate-exclusion), which narrows the design
of a pair whose axes are different columns and still emits an estimate.

!!! warning "Row-count contract"
    A `P × R` grid yields `P × R − |P ∩ R|` rows, so a fully overlapping
    `N × N` all-by-all writes `N² − N` rows (9,120 rather than 9,216 for
    `N = 96`). Reconcile against the metadata:

    ```python
    handle = config.run()
    a = PhenoAssocResults.from_run(handle).metadata.get(handle.run_id).analysis_specific
    assert (
        a.total_results_count + (a.n_self_pairs_skipped or 0)
        == a.n_predictors * a.n_responses_fit
    )
    ```

    Use `n_responses_fit`, not `n_responses`. They differ only under
    `append-skip-existing`, which prunes already-written response partitions
    before any data is read, so a pruned response contributes neither a row nor
    a diagonal skip.

### Covariate handling

Two independent mechanisms can narrow the covariate design. **Preflight
screening decides first** (per response, shared by every predictor fitted
against it); **self-covariate exclusion** then filters that result per pair.

#### Self-covariate exclusion

Always on; no flag. When a pair's predictor or response is itself one of the
covariates (exact, case-sensitive name), that covariate is excluded from the
design for that pair only. Other pairs keep the full covariate set.

| Collision | Without exclusion | With exclusion |
| --- | --- | --- |
| Predictor is a covariate | Predictor residual collapses to ~0 ⇒ `constant_predictor` **failure**, no estimate | Finite estimate, identical to omitting that covariate from `--covariates` |
| Response is a covariate | Response residual collapses to ~0 ⇒ `degenerate_response` **failure**, no estimate and a null `r_adjusted` | Correct estimate, `r_adjusted` restored |

Affected rows carry `error_kind = self_covariate_excluded` (an exception, so the
row still carries estimates), and the metadata records the mapping under
`self_covariate_exclusions`. Dropping the covariate gains one residual degree of
freedom, so the standard error and p-value match a run that never listed it.

A row carries exactly one `error_kind`. When a self-excluded pair also triggers
an OLS fallback, the row reports `logistic_ols_fallback`, because that caveat
changes how the estimate must be read. The exclusion stays recoverable from
`self_covariate_exclusions`, and `exception_summary` still counts it.

#### Degenerate covariate sets

A covariate set can be unfittable regardless of the variable under test, for
example a duplicated or constant column that makes `[1, covariates…]` rank
deficient. Left alone this fails every pair for the affected response with
`singular_design`. Pass `--covariate-preflight-auto-remediate` (off by default)
to screen the design and drop the offending columns instead.

Screening is decided per response column, because fittability depends on which
samples enter the fit and separation depends on the response values:

| Response type | What runs |
| --- | --- |
| Quantitative | A covariate level seen once, then the rank-revealing phase. The separation test needs a binary response. |
| Binary | A covariate level seen once, then rank **and** separation, the same path GWAS uses. |

The cohort is the samples where the covariates are valid and that response is
non-missing. Predictor missingness is deliberately not applied, so all
predictors fitted against a response share one decision. A cohort with no more
rows than design columns is left alone (that case belongs to `--min-samples`).
Dropped columns are logged at WARN and recorded per response in
`covariate_remediations`.

Screening only remediates covariates. A degenerate predictor still fails with
`constant_predictor`, and a response the surviving covariates explain in full
still fails with `degenerate_response`.

#### Identifiability tolerance

Both degeneracy guards compare an axis's residual variation against that axis's
own total variation. An axis is rejected when

```
residual_ss <= centered_ss * n * f64::EPSILON
```

where `centered_ss = Σ(v − v̄)²`. An axis whose own `centered_ss` is
indistinguishable from the rounding error of computing it (a raw-constant
column at any magnitude) is rejected first. Two consequences:

- **The verdict is invariant to units, and to offset while the shifted column is
  representable.** Near an offset of `1e16` the spacing between adjacent doubles
  reaches `2`, so a `sd = 1` column is quantized away by the storage of `v + c`
  before any tolerance rule sees it. That boundary does not move with cohort
  size.
- **There is a resolution floor at `1 − R² ≈ n · f64::EPSILON`.** An axis
  explained by the covariates to better than that precision (about
  `R² > 1 − 1.1e-10` at `n = 500 000`) is reported as degenerate, since no
  slope can be recovered above the residualization's rounding error.

### Correlation definitions

`r_adjusted` is a **partial** correlation: both the predictor and the response
are residualized on the covariate design, and the two residual vectors are
correlated (Frisch–Waugh). It is deliberately not a semi-partial (*part*)
correlation, which residualizes only one axis:

```
r_semipartial = r_partial * sqrt(1 - R2(y|Z))
```

where `R2(y|Z)` is the share of the un-residualized axis's variance explained
by the covariate design. This is the most common source of apparent
disagreement with another tool. A partial correlation is consistent with its
own p-value and with the regression t statistic,
`t = r_adjusted * sqrt(df / (1 - r_adjusted^2))`, which should track
`beta / standard_error` for the same row. If another implementation's
`r_adjusted` implies a `t` that contradicts its own p-value, or differs from
pheno-assoc by a constant ratio across every pair sharing the residualized axis,
it is reporting a semi-partial.

`odds_ratio` is `exp(beta)` and is populated only for converged logistic fits.
Do not line it up against a linear row's `beta`; they are on different scales.

### Per-axis normalization

The two axes are normalized independently. `--normalize-predictors` and
`--normalize-responses` each control z-scoring of the quantitative columns on
their own axis; binary columns are never z-scored. Both default to `true`. They
are separate flags because the axes are symmetric wide inputs that often arrive
on different scales (for example one axis already rank-inverse-normalized
upstream).

Only `beta` and `standard_error` (by the same factor) move:

| `--normalize-predictors` | `--normalize-responses` | Units of `beta` |
| --- | --- | --- |
| `false` | `false` | response units per predictor unit |
| `true` | `false` | response units per predictor SD |
| `false` | `true` | response SD per predictor unit |
| `true` | `true` | response SD per predictor SD |

`p_value`, `test_statistic` and the correlation columns are scale-invariant
under all four settings, so per-axis control is a units decision, not a
statistical one.

### The scale of `beta` under normalization

Each quantitative axis is z-scored with that column's mean and SD over **all
non-missing samples in the master intersection cohort**, reported as
`predictor_mean` / `predictor_sd` and `response_mean` / `response_sd`. Each pair
is fit on its own smaller complete-case cohort. Master scoping is deliberate:
these columns belong to the column, not the pair, so they are the same on every
row that column appears in, which keeps `beta` comparable across rows. With a
per-pair divisor, one predictor (LDL, raw SD 200/40) tested against three
responses with different missingness and the same true raw effect would give
`beta`s of 1.90 / 1.98 / 1.80 instead of 2.00 / 2.00 / 2.00, so sorting by
`beta` would partly sort by data-collection artifact.

- Master scoping is the only choice that inverts the z-score exactly:
  `beta / predictor_sd` (and `* response_sd`) recovers the raw coefficient.
- Only the SD divisor is observable, since the intercept absorbs any constant
  shift. The means are reported for provenance.
- Because dividing before subsetting equals dividing after, `beta` is exactly
  the cohort estimate expressed per master SD: `beta_z = beta_raw * sd_master`.

A tool that z-scores per pair reports a slightly different `beta` but agrees on
the t statistic and p-value. Pass `--normalize-predictors false` /
`--normalize-responses false` to keep an axis in raw units and remove the
difference. Because the moments describe the column, they do not reveal a pair
whose cohort is unrepresentative of the master cohort.

### Separation detection

When both axes of a pair are binary, separation is decided before the solver
runs, from the 2×2 cross-tab over the pair's complete-case cohort. An **empty
cell** means the predictor perfectly separates the response on that side: the
maximum-likelihood estimate diverges and no finite Wald estimate exists. The
pair is reported as separated instead of being fitted, and `error_details`
carries all four cell counts. This also removes the most expensive fits, since
binary-trait cost is dominated by IRLS iterations and separated pairs are the
ones that run to the cap.

- It applies **only when both axes are binary**. A quantitative axis has no 2×2
  table, so IRLS decides as usual.
- **Quasi-separation is not rejected.** A thin but non-empty cell has a finite
  MLE and is fitted normally.
- **A constant axis is not separation.** An empty margin keeps its more
  specific `constant_response` / `constant_predictor` diagnosis.

The check honours `--logistic-ols-fallback` as an IRLS-detected separation
does, so under the default it yields a `logistic_ols_fallback` row. When that
fallback is itself an exact fit (the 0/1 response is a deterministic function of
the 0/1 predictor), the row keeps the label, the separation detail, the
case/control counts and `fisher_p`, and nulls `beta`, `standard_error`,
`p_value`, `test_statistic`, `estimator` and the correlation columns. The
alternative numerics (`beta = 1`, `se = 0`, `r = 1`, p at the floor) would sort
above every real association. A separated table with real OLS residual
(predictor = 1 only on controls, for example) still reports the finite
probability-scale slope. This is distinct from the per-response screening in
[Degenerate covariate sets](#degenerate-covariate-sets), which tests whether
the covariate design separates the response.

### Correlation preflight gate

**Off by default, and lossy: read the tradeoff before enabling it.**

Every statistic the gate reads is already computed before a pair's regression
runs (the unadjusted and adjusted correlations and, for binary×binary pairs,
Fisher's exact p), so the gate costs comparisons and decides whether the far
more expensive regression is worth running. Three independent thresholds, each
off unless set:

| Flag | Statistic | Available for |
| --- | --- | --- |
| `--correlation-gate-adjusted-p T` | `p_adjusted`: covariate-adjusted (partial) correlation | pairs on a run **with covariates** |
| `--correlation-gate-unadjusted-p T` | `p_unadjusted`: raw Pearson correlation | effectively every pair |
| `--correlation-gate-fisher-p T` | `fisher_p`: two-sided Fisher's exact on the 2×2 | binary×binary pairs only |

```bash
# Start here: report everything, gate nothing.
empiroar pheno-assoc ...

# The strongest single term. Declines nothing on a run without covariates.
empiroar pheno-assoc ... --correlation-gate-adjusted-p 0.10

# All three OR'd: any one dissenting statistic keeps the pair.
empiroar pheno-assoc ... --correlation-gate-adjusted-p 0.10 \
                        --correlation-gate-unadjusted-p 0.10 \
                        --correlation-gate-fisher-p 0.10
```

Thresholds are on p-values, not correlation magnitudes, because a fixed `|r|`
cut means different evidence per pair once complete-case counts differ. A gate
changes only whether a fit runs, never what it computes: rows it does not touch
are bit-identical to an ungated run. Both the logistic and the linear path are
gated. A logistic decline avoids up to 50 IRLS passes while a linear decline
avoids one direct solve, so expect a smaller speedup on quantitative responses.

#### OR semantics: one dissenting statistic keeps the pair

A pair is declined only when **every configured term that has a value for it**
agrees there is nothing to find; any single term below its threshold earns the
fit. A gate on the marginal 2×2 alone discards pairs whose marginal table is
null while the adjusted fit is significant, which is exactly what one
dissenting term rescues. A term whose statistic is unavailable for a pair is
skipped, not counted as agreement.

!!! warning "A gate with nothing to read declines nothing"
    If none of the configured terms has a value for a pair, the pair is
    **fitted**. The practical case is `--correlation-gate-adjusted-p` on a run
    with **no covariates**: there is no adjustment to read, so the gate declines
    nothing at all, a full-cost run that looks configured. The `p_adjusted`
    column is still populated on such a run (an intercept-only design's adjusted
    columns carry its unadjusted values), but the gate deliberately does not
    read it, so a non-null `p_adjusted` is not evidence that an adjusted gate
    could act. Add `--correlation-gate-unadjusted-p` if the run may be
    covariate-free. To check, compare `parameters.correlation_gate` in the
    metadata against the declined-row count: a configured gate with no
    `preflight_screened` rows is this situation.

#### Choosing thresholds

The safe threshold is a property of the grid, not of the method: a wider
predictor axis surfaces more real associations, so a threshold that is lossless
on a small grid can discard findings on a large one.

- **Sweep offline from an ungated run.** `p_adjusted`, `p_unadjusted` and
  `fisher_p` are always output columns, so an ungated run already holds each
  statistic next to the `p_value` a gate would have discarded. When sweeping
  `fisher_p`, exclude separated and constant-axis rows (`error_kind` identifies
  them), because the gate never reads it there.
- **Starting point:** about `0.25` on adjusted-p for grids of tens of thousands
  of pairs or more; lower values may discard findings. Lowering a threshold does
  not make a gate safer.
- **With covariates**, use `--correlation-gate-adjusted-p`. Adding the other two
  declines fewer pairs and buys no extra recall.
- **Without covariates**, use `--correlation-gate-unadjusted-p`, optionally with
  `--correlation-gate-fisher-p`.
- **`--correlation-gate-fisher-p` alone can discard real findings.** It is exact
  on small cell counts, so combine it with a correlation term, where OR
  semantics let it contribute without deciding alone.
- A threshold of exactly `1.0` is in range (only an exactly-null statistic is
  declined), unlike `--output-min-p`, where `1.0` is rejected.

#### What a declined row contains

| Column | Value |
| --- | --- |
| `error_kind` | `preflight_screened` |
| `error_details` | each statistic that voted, its value, and the threshold it cleared; a term with no value is omitted, not listed as null |
| `p_adjusted`, `p_unadjusted`, `fisher_p` | present where the pair has them, the evidence for the decision |
| `r_unadjusted`, `r2_unadjusted`, `r_adjusted`, `r2_adjusted` | present |
| `n_samples`, `n_*_cases`, `n_*_controls` | present, so the 2×2 is reconstructible |
| `response_type`, `predictor_type`, `response_mean`, `response_sd`, `predictor_mean`, `predictor_sd` | present (column properties) |
| `p_value`, `beta`, `standard_error`, `odds_ratio`, `test_statistic`, `estimator` | null; no model ran |

The gate never produces an OLS fallback: a declined pair is one we chose not to
estimate. `exception_summary` and the per-row `error_kind` aggregate declined
rows as diagnostics, not failures.

#### Precedence: separation and degeneracy decide first

The gate is consulted only for pairs no stronger verdict claims:

| Cross-tab | `error_kind` | `p_value` | `fisher_p` | Fitted? |
| --- | --- | --- | --- | --- |
| No 2×2 (a quantitative axis) | from fit or gate | from fit | null | gate decides on the correlation terms |
| Constant axis (empty margin) | `constant_*` | null | `1.0` | no |
| Complete separation (empty cell) | `separation` / `logistic_ols_fallback` | null / finite OLS p, or null when the OLS fit is exact | present | no |
| Any term below its threshold | from fit | from fit | present if binary×binary | yes |
| Every available term at or above its threshold | `preflight_screened` | null | present if binary×binary | **no** |
| No configured term available | from fit | from fit | present if binary×binary | **yes** (fails open) |

`fisher_p` is reported on every binary×binary row, but the gate's Fisher term is
withheld for two degenerate shapes:

- **A separated table's Fisher p is bimodal.** `(0, 1, 100, 900)` gives exactly
  `1.0`; the mirrored `(100, 100, 0, 900)` gives `6.4e-86`. A gate reading it
  would give one condition two different `error_kind`s depending on which side
  the empty cell sits. As a reported value, a tiny `fisher_p` beside
  `error_kind = separation` (or a `logistic_ols_fallback` row whose
  `error_details` names perfect separation) says where the empty cell is, not
  that the association is estimable.
- **A constant axis has `fisher_p` exactly `1.0`.** Since `1.0 >= T` for every
  threshold, a gate reading it would relabel every constant-axis pair as
  declined and replace the precise `constant_*` diagnosis.

Quasi-separated pairs are ordinary estimates and are gateable. To read
`fisher_p` as evidence, filter out both separation labels:

```sql
SELECT ... WHERE fisher_p IS NOT NULL
  AND error_kind IS DISTINCT FROM 'separation'
  AND error_kind IS DISTINCT FROM 'logistic_ols_fallback'
```

Fisher's exact is computed for every binary×binary pair so that `fisher_p`
describes the pair rather than what a gate did; its cost is well under 1% of fit
time, and the correlation terms are free because the correlation columns are
always computed.

## Limits & troubleshooting

- **Every pair for one response fails with `singular_design`:** a duplicated
  or constant covariate column. Pass `--covariate-preflight-auto-remediate`;
  see [Covariate screening example](#drop-covariates-that-make-the-design-unfittable).
- **`insufficient_samples` rows:** the pair's complete-case cohort is below
  `--min-samples`.
- **No `separation` or `non_convergence` rows despite separated pairs:** the
  default OLS fallback absorbs them as `logistic_ols_fallback`. Pass
  `--logistic-ols-fallback false`.
- **A configured gate declined nothing:** `--correlation-gate-adjusted-p` on a
  run without covariates. See
  [correlation gate options](#options-reference).
- **Fewer rows than `P × R`:** self-pairs are skipped.

### Error kinds

| `error_kind` | Disposition | Meaning |
| --- | --- | --- |
| `logistic_ols_fallback` | exception | Logistic IRLS failed; OLS fallback ran. Rankable numerics are null when that fallback is an exact fit (complete separation of a 0/1 response by a 0/1 predictor); otherwise the row carries the finite probability-scale estimate |
| `self_covariate_excluded` | exception | The predictor or response is itself a covariate; that covariate was excluded for this pair |
| `insufficient_samples` | failure | Complete-case cohort below `--min-samples` (or too small to fit) |
| `constant_predictor` | failure | No variation in predictor (or collinear with covariates) over the cohort |
| `constant_response` | failure | No variation in response over the cohort (e.g. all 0 or all 1 for logistic) |
| `degenerate_response` | failure | No *residual* variation in the response after covariate adjustment, so no slope is identifiable. Covers a raw-constant quantitative response and a response that varies but is fully explained by the covariates |
| `separation` | failure | Perfect/quasi separation in logistic fit (no fallback). Detected by IRLS (weight collapse) or, for a binary predictor against a binary response, up front from the 2×2 table; see [Separation detection](#separation-detection) |
| `non_convergence` | failure | Iterative fit did not converge (no fallback) |
| `singular_design` | failure | Rank-deficient design matrix |
| `preflight_screened` | diagnostic | The [correlation preflight gate](#correlation-preflight-gate) declined the pair, so no model ran. Every estimate is null and `error_details` names each statistic with its threshold. Emitted on both the logistic and the linear path |

Exception rows carry estimates, except an exact-fit `logistic_ols_fallback` row,
which keeps the label and nulls the rankable numerics. Failure rows have null
estimates. A **diagnostic** row also has null estimates but is not a failure:
nothing was attempted and nothing went wrong. It is counted in
`diagnostics_per_kind` / `work_units_with_diagnostics` rather than
`work_units_with_failures`, so a run that declines most of its grid does not
read as one that failed most of it.

`separation` and `non_convergence` only appear with
`--logistic-ols-fallback false`; under the default, an IRLS failure surfaces as
the `logistic_ols_fallback` exception.

## See also

- [`gwas`](gwas.md): variant–phenotype association over a ROAR dataset
- [Commands](commands.md): every subcommand and its global flags
- [Input/Output Formats](formats.md#phenotype-data): wide phenotype table conventions
- [Python API](python-api/core.md): configs, running tools, and the shared results reader
- [Run Metadata](run-metadata.md): common metadata fields shared by every tool
- [Lovell (1963)](https://doi.org/10.1080/01621459.1963.10480682): the Frisch–Waugh–Lovell result underlying covariate residualization for linear regression. The adjusted correlation uses residuals of both axes.
