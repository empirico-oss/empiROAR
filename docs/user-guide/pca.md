# `pca` / `pca-project`: principal components

## Relevant commands
`pca` computes principal-component scores from a ROAR genotype dataset.
`pca-project` places query samples into that coordinate system by projecting
them onto a prior run's loadings.

## Background
Exact PCA (`--solver exact`) computes the leading PCs without a randomized
approximation, but requires a sample-by-sample matrix in memory. Randomized
PCA (`--solver randomized`) approximates the leading PCs and can stream the
genotypes to reduce memory use. It uses a similar randomized approach to
[scikit-learn's PCA with `svd_solver="randomized"`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
More power iterations generally improve the accuracy of the approximate PCs
at the cost of longer runtime; `--power-iterations` controls this tradeoff.

By default, empiROAR uses exact PCA when the sample-by-sample matrix fits
within `--max-gram-gb`, and switches to streaming randomized PCA when it does
not. See [Engine selection](#engine-selection).

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | `pca`: ROAR genotype dataset · `pca-project`: query ROAR dataset + loadings from a `pca` run |
    | **Outputs** | `pca`: `scores/`, `eigenvalues/`, *optional* `loadings/` · `pca-project`: `projected_scores/`, `projection_qc/` · run metadata file for each |
    | **Comes before** | [`gwas`](gwas.md) and [`wgr`](wgr.md) (scores as covariates) · `pca-project` (from `pca` loadings) |
    | **Comes after** | [`convert`](convert.md), usually [`ld-prune`](ld.md#ld-pruning-ld-prune) and [`king`](king.md) (unrelated samples) |
    | **Python** | `empiroar.core.PcaConfig` → `empiroar.results.PcaResults` · `empiroar.core.ProjectionConfig` → `empiroar.results.PcaProjectResults` (run metadata only) |
    | **Reference method** | Randomized PCA uses a similar approach to scikit-learn’s randomized PCA solver |


## Choosing variants

For ancestry PCA, use quality-controlled, LD-pruned variants so that strongly
correlated regions do not dominate the PCs. This follows
[PLINK’s PCA guidance](https://www.cog-genomics.org/plink/2.0/strat).
Supply the selected variants through `--variants`; [Variant lists](#variant-lists)
includes an example using `ld-prune` output.

## Quick start

=== "CLI"

    ```bash
    empiroar pca \
        --genetic-data data/genotypes.roar \
        --output results/pca/ \
        --loadings
    ```

=== "Python"

    ```python
    from empiroar.core import PcaConfig

    PcaConfig("data/genotypes.roar", "results/pca/", loadings=True).run()
    ```

This writes the top 10 PC scores and eigenvalues, plus per-variant loadings,
under `results/pca/`. See [Outputs](#outputs) for the tables and
[Working with results](#working-with-results) to read them back.

## Common tasks

### Project new samples onto a reference PCA

=== "CLI"

    ```bash
    empiroar pca-project \
        --genetic-data data/query.roar \
        --loadings results/pca/loadings/ \
        --output results/projected/
    ```

=== "Python"

    ```python
    from empiroar.core import ProjectionConfig

    ProjectionConfig(
        "data/query.roar",
        "results/pca/loadings/",
        "results/projected/",
    ).run()
    ```

On `pca`, `--loadings` is a boolean flag (default off) that writes per-variant
loadings. On `pca-project`, `--loadings` is the path to those reference
loadings. The two flags share a name and nothing else.

The reference run must have been made with `--loadings`. See
[Projection options](#pca-project-options).

## Inputs

| Input | Flag / argument | Format |
| --- | --- | --- |
| Genotypes (`pca`), query genotypes (`pca-project`) | `--genetic-data` / `genetic_data` | Roar dataset from [`convert`](convert.md), local or `gs://` |
| Reference loadings (`pca-project`) | `--loadings` / `loadings` | The `loadings/` table of a `pca --loadings` run: the table root or one `sample_set_id=` partition |
| Samples | `--sample-list` / `sample_list` | FAM (column 2) or one id per line, same parser as [`grm`](grm.md#sample-subsetting-sample-list) |
| Variants (`pca`) | `--variants` / `variants` | One variant ID per line, for example an LD-pruned set |
| Reference genotypes (`pca-project`, fallback) | `--reference-genetic-data` / `reference_genetic_data` | Roar dataset. Only for loadings without an `af` column |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

Python keyword arguments have the same names as the CLI flags, with dashes
replaced by underscores (`--max-gram-gb` → `max_gram_gb`), and
`target_chromosomes` and `tags` take a `list[str]`. See
[Python API](python-api/core.md#configs-mirror-cli-flags).

### `pca` options

| Option | Default | Description |
| --- | --- | --- |
| `--genetic-data <PATH>` | *(required)* | ROAR genotype dataset to decompose. |
| `-o, --output <PATH>` | *(required)* | Directory for the PCA tables and the metadata file. |
| `--k <NUM>` | `10` | Number of principal components to retain (`k >= 1`, and `k` must not exceed the sample count) |
| `--solver <MODE>` | `exact` | Method for calculating principal components: `exact` or `randomized` |
| `--power-iterations <NUM>` | `10` in memory; `3` when streaming | Number of refinement passes for randomized PCA. More passes generally improve PC accuracy but take longer. Unused by the exact solver. |
| `--missingness <MODE>` | `mean-impute` | `mean-impute` or `per-pair` (per-pair divides each sample pair by the number of variants where both are non-missing) |
| `--score-scaling <MODE>` | `scaled` | `scaled` (`V · diag(s)`) or `raw` (unit-norm eigenvectors). |
| `--loadings` | `false` | Write per-variant loadings for projecting other samples with `pca-project`. Requires a second pass through the genotypes; this flag takes no path |
| `--gram-free` | `false` | Force the Gram-free streaming randomized engine |
| `--no-gram-free` | `false` | Force the dense in-memory Gram. Conflicts with `--gram-free` |
| `--max-gram-gb <F>` | `8.0` | Auto-stream when the `n×n` Gram would exceed this many GB |
| `--sample-set-id <ID>` | `all_samples` | Hive partition label. Not an in-file column |
| `--sample-list <FILE>` | all samples | FAM (column 2, the individual id) or one id per line |
| `--target-chromosomes <CSV>` | all | Chromosome allowlist, e.g. `chr21,chr22`. |
| `--variants <PATH>` | all polymorphic markers | Variants to use: a file of ids (one per line), an `ld-prune` output root, or one `sample_set_id=<id>` partition of it. See [Variant lists](#variant-lists) |
| `--block-size <NUM>` | `10000` | Variants per streaming block |
| `--oversampling <NUM>` | `20` | Extra randomized-solver dimensions beyond `--k` |
| `--seed <NUM>` | `0` | Seed for the randomized solver |
| `--write-mode <MODE>` | `error-if-exists` | `error-if-exists`, `overwrite`, `append-skip-existing` |
| `-t, --threads <NUM>` | all CPUs | Rayon worker threads. Global; may appear before or after the subcommand |
| `-d, --description <STR>` | - | Description for run to be written to run metadata |
| `--tags <CSV>` | - | Comma-separated tags to be written to run metadata |

#### Variant lists

`--variants` takes a file of variant ids (one per line), an `ld-prune` output
root, or one `sample_set_id=` partition of a root. A root must hold one sample
set; a multi-set root is refused with a message that lists the partition paths.
A list file that names no variant on some dataset chromosomes gets a warning that
suggests `--target-chromosomes`. The run logs the runs read, the id count, and a
digest; write-mode behavior, the errors for unfinished chromosomes, and
how to freeze a list are in
[Using prune output as a variant list](ld.md#using-prune-output-as-a-variant-list).

```bash
empiroar ld-prune --genetic-data data/genotypes.roar -o results/prune/ \
    --r2 0.2 --window-kb 500 --window-variants 50 --min-maf 0.01
empiroar pca \
    --genetic-data data/genotypes.roar \
    --output results/pca/ \
    --variants results/prune/
```

#### Engine selection

By default, PCA chooses how to run based on the memory needed for a
sample-by-sample matrix of genetic similarity, also called the **Gram matrix**.
For `n` included samples, this matrix contains `n²` values of 8 bytes each,
requiring `8 × n²` bytes. The default `--max-gram-gb 8.0` allows 8 GiB
(`8 × 1024³` bytes), enough for this matrix at **32,768 samples**.
Above that sample count, PCA automatically uses streaming randomized PCA,
which avoids storing the full matrix. Otherwise, it stores the matrix in
memory and uses `--solver` (default `exact`). This threshold covers the matrix
alone, not the run's total memory use.

| Flag | Effect |
| --- | --- |
| `--gram-free` | Always use the streaming randomized engine. Requires mean-impute. Rejected with `--solver exact`. |
| `--no-gram-free` | Force the dense in-memory Gram, even when it exceeds `--max-gram-gb`. Mutually exclusive with `--gram-free`. This is the escape hatch that lets `--solver exact` run at large `n` (`O(n²)` memory). |
| (neither) | Auto: stream when `8 · n²` bytes would exceed `--max-gram-gb`. If `--solver exact` is still set, the run warns and proceeds with the streaming randomized engine, because the exact solver cannot stream. |

`--solver randomized` uses `--oversampling` extra dimensions (default `20`)
and power iterations to improve the approximation of the leading PCs. More
iterations generally improve accuracy but increase runtime. Each streaming
iteration reads the genotype data again. When `--power-iterations` is omitted,
the default depends on how the calculation runs:

| Engine | Unset `--power-iterations` |
| --- | --- |
| Dense in-memory Gram | `10` |
| Gram-free streaming | `3` |

Setting `--power-iterations` overrides either default. The exact solver does
not use power iterations.

### `pca-project` options

| Option | Default | Description |
| --- | --- | --- |
| `--genetic-data <PATH>` | *(required)* | Query ROAR dataset to project. |
| `--loadings <PATH>` | *(required)* | Reference PCA loadings: the output root, or a single `sample_set_id=` partition directory. This is a path, not the boolean flag used by `pca`. |
| `-o, --output <PATH>` | *(required)* | Directory for the projected scores and the metadata file. |
| `--sample-set-id <ID>` | `all_samples` | Hive partition label for the query output. Not an in-file column |
| `--sample-list <FILE>` | all query samples | Query sample ids: FAM (column 2, the individual id) or one id per line |
| `--block-size <NUM>` | `10000` | Variants per streaming block (also used by the `af` recompute fallback) |
| `--reference-genetic-data <PATH>` | - | Reference Roar dataset. Used only to recompute `af` when the loadings parquet has no `af` column |
| `--reference-sample-list <FILE>` | full reference dataset, if the fallback runs | Sample ids the reference PCA ran on: FAM (column 2, the individual id) or one id per line. Used only by that `af` recompute so the frequency matches the reference sample set |
| `--write-mode <MODE>` | `error-if-exists` | Same modes as `pca` |
| `-t, --threads <NUM>` | all CPUs | Rayon worker threads |
| `-d` / `--description`, `--tags` | - | Same run metadata annotations as `pca` |

`pca-project` does not take `--k`, `--solver`, `--power-iterations`,
`--missingness`, `--score-scaling`, or the Gram flags. `k` is inferred from
the `PC*` columns in the loadings.

## Outputs

`sample_set_id` is a Hive path column
(`.../sample_set_id=<id>/part-00000000.parquet`), not an in-file column. A
Hive-partitioned read reconstructs it from the directory. A value that would
break the partition path (for example `=` or `/`) is rejected before compute
starts.

### `pca`

Written under `--output`:

| Table | Path | In-file columns |
| --- | --- | --- |
| Scores | `<output>/scores/sample_set_id=<id>/part-00000000.parquet` | `sample_id`, `PC1`..`PCk` (`float64`) |
| Eigenvalues | `<output>/eigenvalues/sample_set_id=<id>/part-00000000.parquet` | `pc_index` (`uint32`, 1-based), `eigenvalue` (`float64`) |
| Loadings | `<output>/loadings/sample_set_id=<id>/part-00000000.parquet` | `variant_id`, `PC1`..`PCk`, `af` (`float64`). Written only when `--loadings` is set |

The `af` column records allele frequencies in the reference dataset for use in projection and is separate from the `PC*` loading columns. Pass the
`loadings` directory (the table root or one partition) to `pca-project
--loadings`.

### `pca-project`

| Table | Path | In-file columns |
| --- | --- | --- |
| Projected scores | `<output>/projected_scores/sample_set_id=<id>/part-00000000.parquet` | `sample_id`, `PC1`..`PCk` (same schema as PCA scores) |
| QC | `<output>/projection_qc/sample_set_id=<id>/part-00000000.parquet` | `n_reference_variants`, `n_variants_used` (`uint64`), `overlap_fraction` (`float64`) |

## Run metadata

Both commands write a file under `{output}/metadata/`. Use it to check the
run settings and how many variants went into the fit or projection.

| Command | Metadata file | JSON Schema |
| --- | --- | --- |
| `pca` | `pca_run__{run_id}.jsonl` | [PCA](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/pca_run_metadata.schema.json) |
| `pca-project` | `pca_project_run__{run_id}.jsonl` | [PCA projection](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/pca_project_run_metadata.schema.json) |

See the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json)
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

`PcaResults` and `PcaProjectResults` read the run metadata file. The matrix
itself is the parquet under the output root, not a typed row loader, so read
the score tables with Polars:

```python
import polars as pl
from empiroar.core import PcaConfig
from empiroar.results import PcaResults

handle = PcaConfig(
    "data/genotypes.roar",
    "results/pca/",
    variants="results/prune/",  # ld-prune root, partition, or id file
    loadings=True,
).run()
print(PcaResults.from_run(handle).metadata.get(handle.run_id).status)  # "ok"

scores = pl.scan_parquet("results/pca/scores/", hive_partitioning=True).collect()
eigenvalues = pl.scan_parquet(
    "results/pca/eigenvalues/", hive_partitioning=True
).collect()
```

Open a projection's run metadata file with `PcaProjectResults.from_path("results/projected/")`,
and its scores at `results/projected/projected_scores/`. The reader API shared
by every tool is described in [Python API](python-api/core.md#working-with-results).

## Limits & troubleshooting

- **`--loadings` rejected with `--missingness per-pair`:** loadings need the
  mean-impute normalization. See [PCA options](#pca-options).
- **`--gram-free` rejected with `--solver exact`:** the streaming engine is
  randomized only. See [Engine selection](#engine-selection).
- **Warning that the exact solver was replaced:** the Gram exceeded
  `--max-gram-gb`. Pass `--no-gram-free` (CLI only) to keep the dense exact
  solver, or raise `--max-gram-gb`.
- **`pca-project` warns about low overlap, or fails with zero matches:** fewer
  than half, or none, of the reference variants are in the query. Check
  `projection_qc/`. See [Projection options](#pca-project-options).
- **`--sample-set-id` rejected:** the value contains a character such as `=`
  or `/` that would break the partition path.

## See also

- [`grm`](grm.md) — relatedness matrix over the same ROAR input. Also gated on
  the `pca` cargo feature. `--sample-list` uses the same parser as `pca`.
- [`king`](king.md) — choose unrelated samples before running PCA.
- [`ld-prune`](ld.md#ld-pruning-ld-prune) — the near-independent variant set
  passed to `--variants`. Pass its output root, or one `sample_set_id=`
  partition, directly.
- [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html): its `svd_solver="randomized"` uses a similar approximation approach. empiROAR applies genotype-specific normalization, so the comparison is between solver approaches rather than identical outputs.
- [scikit-learn randomized SVD](https://scikit-learn.org/stable/modules/generated/sklearn.utils.extmath.randomized_svd.html): how power iterations and oversampling affect approximation accuracy and runtime.
