# `gwas-conditional`: stepwise conditional analysis

Decomposes a genomic region into **independent association signals** by
iteratively conditioning on the strongest variant. Within a region, the command
runs a region-scoped GWAS, selects the lead variant (smallest p-value, ties
broken by strongest `|Z|`), adds that lead's per-sample hard-call ALT allele
count as a covariate, and re-runs — conditioning **cumulatively**
on all prior leads — until the lead p-value exceeds a stop threshold
or a maximum number of rounds is reached.

Conditional analysis helps distinguish multiple association signals at a locus
from a single signal shared by variants in linkage disequilibrium (LD).
Statistical fine-mapping is an alternative when the aim is to prioritize likely
causal variants and quantify uncertainty. Methods such as
[SuSiE](https://doi.org/10.1111/rssb.12388) report variant inclusion probabilities
and credible sets that account for LD. A lead selected by conditional analysis
is not necessarily the causal variant.

Use it when:

- A locus is genome-wide significant and you want to know how many *independent*
  signals it contains.
- You want to see whether a coding variant of interest is an independent signal
  or merely a tag for a nearby lead (`--variants-of-interest`).
- You need conditioned summary statistics for a region (e.g. for fine-mapping or
  reporting secondary signals).

`gwas-conditional-loci` runs the same decomposition on every locus it
discovers in an existing GWAS output; both subcommands are covered here. For a
fixed, manually specified set of conditioning variants (no automatic lead
selection), use `gwas --variant-covariates` instead — see
[Fixed variant covariates](#fixed-variant-covariates-gwas-variant-covariates).
`gwas-conditional` and `gwas-conditional-loci` refuse `--variant-covariates`:
each round conditions on the leads it selects, so fixed variants would be
dropped.

!!! abstract "At a glance"
    | | |
    | --- | --- |
    | **Inputs** | ROAR genotype dataset · phenotype table · *optional* covariate table · *optional* LOCO offsets from [`wgr`](wgr.md) · region or anchor variant(s) (`gwas-conditional`) or a prior [`gwas`](gwas.md) output (`gwas-conditional-loci`) |
    | **Outputs** | `gwas-conditional`: per-region summary TSV · *optional* per-round TSV / Parquet · run metadata file. `gwas-conditional-loci`: Hive-partitioned `per_round/` and `summary/` Parquet · run metadata file |
    | **Comes before** | Fine-mapping and reporting of secondary signals |
    | **Comes after** | [`gwas`](gwas.md) · [`wgr`](wgr.md) |
    | **Reference method** | None compared. Each round is an ordinary [`gwas`](gwas.md) run with the selected leads added as covariates |
    | **Python** | `empiroar.core.GwasConditionalConfig` + `run_gwas_conditional` → `empiroar.results.GwasConditionalResults` (metadata only) · `GwasConditionalLociConfig` + `run_gwas_conditional_loci` (no typed reader) |

## Quick start

=== "CLI"

    ```bash
    # Center a 250 kb window on an anchor variant
    empiroar gwas-conditional \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --output results/conditional \
        --phenotypes Urate \
        --anchor-variant chr4:9930000:G:A \
        --flank-bp 250000 \
        --p-stop-threshold 5e-8 \
        --max-rounds 10 \
        --emit-per-round-parquet \
        --label-ld
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig, GwasConditionalConfig, run_gwas_conditional

    base = GwasConfig(
        genetic_data="data/genotypes",
        phenotype_data="data/pheno.parquet",
        covariate_data="data/covariates.parquet",
        output="results/conditional",
        phenotypes=["Urate"],
    )

    cfg = GwasConditionalConfig(
        base,
        anchor_variants=["chr4:9930000:G:A"],
        flank_bp=250_000,
        p_stop_threshold=5e-8,
        max_rounds=10,
        emit_per_round_parquet=True,
        label_ld=True,
    )

    handle = run_gwas_conditional(cfg)
    print(handle.run_id, handle.output_path)
    ```

This writes a per-region summary TSV and one per-round Parquet file in a
`conditional_<label>_<pheno>_<chrom>_<start>_<end>_<run_id>/` directory under
`results/conditional/`. See
[Outputs](#outputs) for the files and [Stepwise controls](#stepwise-controls)
for the options governing successive rounds.

## Common tasks

### Analyse an explicit region

=== "CLI"

    ```bash
    # Use an explicit region instead of an anchor
    empiroar gwas-conditional \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --output results/conditional \
        --phenotypes Urate \
        --region chr4:9680000-10180000 \
        --p-stop-threshold 5e-8
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig, GwasConditionalConfig, run_gwas_conditional

    base = GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/conditional",
        phenotypes=["Urate"],
    )
    handle = run_gwas_conditional(
        GwasConditionalConfig(
            base,
            regions=["chr4:9680000-10180000"],
            p_stop_threshold=5e-8,
        )
    )
    ```

See [Region definition](#region-definition).

### Check whether a variant of interest is an independent signal

=== "CLI"

    ```bash
    empiroar gwas-conditional \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --output results/conditional \
        --phenotypes Urate \
        --anchor-variant chr4:9930000:G:A \
        --flank-bp 250000 \
        --p-stop-threshold 5e-8 \
        --max-rounds 10 \
        --emit-per-round-parquet \
        --label-ld \
        --variants-of-interest chr4:9925000:C:T
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig, GwasConditionalConfig, run_gwas_conditional

    base = GwasConfig(
        genetic_data="data/genotypes",
        phenotype_data="data/pheno.parquet",
        covariate_data="data/covariates.parquet",
        output="results/conditional",
        phenotypes=["Urate"],
    )

    cfg = GwasConditionalConfig(
        base,
        anchor_variants=["chr4:9930000:G:A"],
        flank_bp=250_000,
        p_stop_threshold=5e-8,
        max_rounds=10,
        emit_per_round_parquet=True,
        label_ld=True,
        variants_of_interest=["chr4:9925000:C:T"],
    )

    handle = run_gwas_conditional(cfg)
    print(handle.run_id, handle.output_path)
    ```

The variant is tracked in every round of the summary (`is_variant_of_interest`).
It is added as a conditioning covariate only if independently selected as a lead. See [Stepwise controls](#stepwise-controls).

### Condition on a fixed set of variants

=== "CLI"

    ```bash
    empiroar gwas \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --output results/gwas \
        --phenotypes Urate \
        --variant-covariates chr4:9930000:G:A,chr1:100:A:T
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig

    GwasConfig(
        "data/genotypes",
        "data/pheno.parquet",
        "results/gwas",
        phenotypes=["Urate"],
        variant_covariates=["chr4:9930000:G:A", "chr1:100:A:T"],
    ).run()
    ```

This is a plain `gwas` run: no lead is selected and no rounds are run. See
[Fixed variant covariates](#fixed-variant-covariates-gwas-variant-covariates).

### Discover and decompose every locus genome-wide

=== "CLI"

    ```bash
    empiroar gwas-conditional-loci \
        --genetic-data data/genotypes \
        --phenotype-data data/pheno.parquet \
        --covariate-data data/covariates.parquet \
        --gwas-output results/gwas \
        --output results/conditional_loci \
        --phenotypes Urate \
        --locus-strategy fixed-merge \
        --buffer-bp 500000 \
        --locus-p-threshold 5e-8 \
        --p-stop-threshold 5e-8 \
        --max-rounds 10
    ```

=== "Python"

    ```python
    from empiroar.core import GwasConfig, GwasConditionalLociConfig, run_gwas_conditional_loci

    base = GwasConfig(
        genetic_data="data/genotypes",
        phenotype_data="data/pheno.parquet",
        covariate_data="data/covariates.parquet",
        output="results/conditional_loci",
        phenotypes=["Urate"],
    )

    cfg = GwasConditionalLociConfig(
        base,
        gwas_output="results/gwas",
        locus_strategy="fixed-merge",
        buffer_bp=500_000,
        locus_p_threshold=5e-8,
        p_stop_threshold=5e-8,
        max_rounds=10,
    )

    handle = run_gwas_conditional_loci(cfg)
    # handle.output_path is the resolved run root under which per_round/ and summary/ live.
    print(handle.run_id, handle.output_path)
    ```

`--gwas-output` is a prior `empiroar gwas` output. See
[`gwas-conditional-loci` options](#gwas-conditional-loci-options) and
[loci output layout](#gwas-conditional-loci-output-layout).

## Inputs

| Input | Flag / argument | Format | Meaning |
| --- | --- | --- | --- |
| Genotypes | `--genetic-data` / `GwasConfig.genetic_data` | ROAR dataset from [`convert`](convert.md) | Genotypes used for association tests and conditioning covariates. |
| Phenotypes | `--phenotype-data` / `GwasConfig.phenotype_data` | Wide table, one column per phenotype. A run must resolve to one phenotype. Accepts parquet files / tables and delimited input (`.csv`, `.tsv`, `.txt`, or no extension) | The single trait to analyze. |
| Covariates | `--covariate-data` / `GwasConfig.covariate_data` | Numeric or boolean columns only. Accepts parquet files / tables and delimited input (`.csv`, `.tsv`, `.txt`, or no extension) | Variables to adjust for in each association test. |
| LOCO offsets | `--loco-root` / `GwasConfig.loco_root` | Output root of [`wgr`](wgr.md); see [GWAS LOCO integration](gwas.md#loco-integration). | Chromosome-specific predictions for adjusting for genetic background. |
| Discovery GWAS (`gwas-conditional-loci`) | `--gwas-output` / `GwasConditionalLociConfig.gwas_output` | Output root of [`gwas`](gwas.md)| Existing association results used to identify loci for conditional analysis. |

Formats are described in [Input/Output Formats](formats.md).

## Options reference

`gwas-conditional` accepts **every** `gwas` option (genetic data, phenotype,
covariates, QC, trait type, LOCO, etc.) plus the region and stepwise controls
below.

!!! warning "Single phenotype, single sample set"
    Each conditional run analyzes exactly **one phenotype** and
    **one sample set**. Requesting more than one phenotype (`--phenotypes`) or
    configuring more than one sample set is rejected up front; a config that
    resolves to multiple phenotype columns is rejected at round 0. Run one
    conditional analysis per phenotype/sample set.

In Python, the `gwas` options go on a `GwasConfig` passed as `base`, with
keyword names that are the flag names with dashes replaced by underscores
(`--loco-root` → `loco_root`; see [Python API](python-api/core.md#configs-mirror-cli-flags)).
The conditional options go on `GwasConditionalConfig` or
`GwasConditionalLociConfig`. Two names differ from the flags:
`--region` → `regions` and `--anchor-variant` → `anchor_variants`, both a
`list[str]`.

`run_gwas_conditional` returns a `ConditionalRunHandle` (`run_id`,
`output_path`, `config`).

### `gwas-conditional`

#### Region definition

At least one of `--region` or `--anchor-variant` is required. Both may be
combined, and each accepts comma-separated lists (one independent conditional
analysis is run per resolved region).

| Option                          | Default  | Description                                                            |
| ------------------------------- | -------- | ---------------------------------------------------------------------- |
| `--region <CSV>`                | -        | Explicit `chr:start-end` interval(s), comma-separated                  |
| `--anchor-variant <CSV>`        | -        | Comma-separated variants (`chr:pos:ref:alt`) around which to analyze a region extending `--flank-bp` bases in each direction       |
| `--flank-bp <N>`                | 250000   | Distance in base pairs to include on each side of every anchor variant          |

The anchor window start is clamped to position 1. `--flank-bp` only affects
`--anchor-variant`; explicit `--region` intervals are used as given.

#### Stepwise controls

| Option                       | Default | Description                                                                 |
| ---------------------------- | ------- | --------------------------------------------------------------------------- |
| `--p-stop-threshold <P>`     | 5e-8    | Stop once a round's lead p-value exceeds `P`                                 |
| `--max-rounds <N>`           | 10      | Maximum conditioning rounds per region (round 0 included)                    |
| `--variants-of-interest <CSV>` | -     | Comma-separated variants to track in the summary. They are used for conditioning only if independently selected as leads            |

When a round's best eligible p-value exceeds `--p-stop-threshold`, conditioning
stops, but that round's results are still reported. Its peak is recorded in
`index_variant` and is not marked as `is_lead` or added as a conditioning
covariate. The round is not included in the count of conditioned rounds.

#### Output controls

| Option                       | Default | Description                                                                 |
| ---------------------------- | ------- | --------------------------------------------------------------------------- |
| `--region-label <NAME>`      | region  | Gene/region label used in output file names                                  |
| `--emit-per-round`           | off     | Emit the full per-round region statistics as one TSV per round               |
| `--emit-per-round-parquet`   | off     | Emit the full per-round region statistics as a single streaming Parquet file |
| `--label-ld`                 | off     | Annotate every region variant with its LD `R2` to the round's lead           |

The per-region **summary** is always written. The per-round emissions are
optional and independent; enable one or both. `--label-ld` populates the `R2`
columns in the summary and per-round files.

### `gwas-conditional-loci` options

`gwas-conditional-loci` accepts every `gwas` option plus:

| Option | Default | Description |
| --- | --- | --- |
| `--gwas-output <PATH>` | required | Existing GWAS Parquet output root used for locus discovery. Must contain outputs for the target `sample_set` / `phenotype_id` / `chrom` units |
| `--locus-strategy <STRATEGY>` | fixed-merge | `fixed-merge` (fixed ± buffer window per lead, then interval-merge overlaps) or `adaptive` (fixed window as a floor, then grow outward while contiguous significant signal remains near a boundary) |
| `--buffer-bp <N>` | 500000 | Half-window (bp) opened on each side of a discovered lead |
| `--extend-gap-bp <N>` | 500000 | Adaptive only: keep extending a locus boundary while a significant variant lies within this gap (bp) of it |
| `--max-locus-span-bp <N>` | 10000000 | Adaptive only: hard cap on total locus span (bp) |
| `--locus-p-threshold <P>` | 5e-8 | Keep variants with `p_value <= P` during discovery |
| `--p-stop-threshold <P>` | 5e-8 | Stop conditioning once a locus round's lead p-value exceeds `P` |
| `--max-rounds <N>` | 10 | Maximum conditioning rounds per locus (round 0 included) |
| `--label-ld` | off | Label every locus variant with its LD `r2` to the round's lead |
| `--region-label <NAME>` | - | Label prefixed onto every `locus_id` and used in output names |

`gwas-conditional-loci` has no per-round TSV and no `--variants-of-interest`.

### Fixed variant covariates (`gwas --variant-covariates`)

When you already know exactly which variants to condition on (no automatic lead
selection), pass them to the standard `gwas` subcommand. Each variant's
per-sample hard-call ALT allele count is appended as a covariate for every
association test.

| Option                          | Description                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------------ |
| `--variant-covariates <CSV>`    | Fixed conditioning variant(s) `chr:pos:ref:alt`; repeatable and/or comma-separated   |

Variants may span multiple chromosomes. Every variant must exist in
`--genetic-data`; a missing variant is a hard error. Unlike `gwas-conditional`,
no lead is selected and no rounds are run — the tests are conditioned on exactly
the variants provided.

## Outputs

### `gwas-conditional` output files

Region-specific files are written to a folder labeled as `conditional_<label>_<pheno>_<chrom>_<start>_<end>_<run_id>/`, in the output location the user provided via the `--output` argument.

| File | Contents |
| --- | --- |
| `summary_*.tsv` | Trimmed per-region summary: leads + variants of interest, one row per (tracked variant × round) |
| `per_round_*.parquet` | Full region statistics for all rounds in one file, keyed by `condition_num` (only with `--emit-per-round-parquet`) |

Files that are not region-specific are written directly under `--output` (not in the region subdirectory).

| File | Contents |
| --- | --- |
| `per_round_<pheno>_<chrom>_<start>_<run_id>_round<k>.tsv` | Full region statistics for round `k` (only with `--emit-per-round`) |

The run id in the per-round TSV name keeps two runs of the same region into one
`--output` from replacing each other's TSVs.

#### Summary schema

The per-region `summary_*.tsv` has 19 tab-separated columns, in this order:

`sample_set_id, variant_id, rsid, p_value, beta, standard_error,
phenotype_name, condition_num, is_lead, is_variant_of_interest, lead_round,
Z_abs, Z, index_variant, regression_type, R2, AAF, MAF, n_non_ref`

- `sample_set_id` — the single resolved sample set for the run.
- `variant_id` — the variant, `chr:pos:ref:alt` (the canonical GWAS pipeline id).
- `rsid` — annotation column, emitted empty (see below).
- `p_value`, `beta`, `standard_error` — the round's association statistics for
  this variant.
- `phenotype_name` — the single resolved phenotype for the run.
- `condition_num` — round index (0 = unconditioned).
- `is_lead` — whether this variant was selected **and conditioned on** (an independent signal). The last round of a p-value stop still names its residual peak in `index_variant`, but that row is not `is_lead`.
- `is_variant_of_interest` — whether the variant was passed via `--variants-of-interest`.
- `lead_round` — significance rank of a conditioned lead in its selection round (empty otherwise).
- `Z_abs`, `Z` — `|beta / standard_error|` and the signed Z used for lead
  tie-breaking.
- `index_variant` — this round's peak variant (best remaining eligible signal), including the unconditioned residual of a threshold-stop round.
- `regression_type` — the association test used, written as
  `RegressionType::label()` (`LinearRegression`, `ScoreTest`,
  `FirthRegression`, `LogisticRegression`, `SPA`, `FisherExact`, `None`).
  Not the short names `linear` or `score`.
- `R2` — LD `r2` to the round's lead (populated only with `--label-ld`); the
  lead's own `R2` is `1`.
- `AAF` — ALT allele frequency from the genotype contingency table
  (`n_alt / (n_alt + n_ref)`); empty when no alleles are observed.
- `MAF` — minor allele frequency, `min(AAF, 1 - AAF)`.
- `n_non_ref` — count of non-reference (ALT) alleles observed.

Annotation columns (`rsid`, gene consequence, exome frequencies) are emitted
empty; they require an external annotation input that is out of scope for the
core engine.

#### Per-round TSV (`--emit-per-round`)

One TSV per round (`per_round_<pheno>_<chrom>_<start>_<run_id>_round<k>.tsv`,
directly under `--output`) carrying the full region statistics for that round. It has 10 tab-separated columns:


```
variant_id          p_value    beta    standard_error  Z     condition_num  is_lead  index_variant       R2         regression_type
chr21:35962740:G:A  3.562e-14  0.2134  0.02817         7.58  0              true     chr21:35962740:G:A  1          LinearRegression
chr21:35958450:G:C  7.835e-10  0.1602  0.02605         6.15  0              false    chr21:35962740:G:A  0.5882     LinearRegression
chr21:36138900:G:C  1.509e-08  0.1746  0.03085         5.66  0              false    chr21:35962740:G:A  2.986e-05  LinearRegression
```

#### Per-round Parquet layout (`--emit-per-round-parquet`)

`condition_num` is a regular leading column (not a directory partition), so a
single flat file can be filtered to one round or scanned across the whole sweep.
Each round is flushed as its own row group the moment it completes, keeping peak
memory bounded to a single round; the file is opened lazily, so a run that emits
nothing leaves no file behind.

The flat single-region Parquet has 17 columns (no `sample_set_id`; `locus_id` is
empty for the single-region command). Note it carries `chrom`/`position` and a
populated `phenotype_name`, which the per-round TSV omits:

`locus_id, condition_num, variant_id, chrom, position, phenotype_name, p_value,
beta, standard_error, Z, is_lead, index_variant, R2, regression_type, AAF, MAF,
n_non_ref`

| locus_id | condition_num | variant_id | chrom | position | phenotype_name | p_value | beta | standard_error | Z | is_lead | index_variant | R2 | regression_type | AAF | MAF | n_non_ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | 0 | chr21:35962740:G:A | chr21 | 35962740 | PHENO_1 | 3.562e-14 | 0.2134 | 0.02817 | 7.58 | true | chr21:35962740:G:A | 1 | LinearRegression | 0.1520 | 0.1520 | 912 |
|  | 0 | chr21:35958450:G:C | chr21 | 35958450 | PHENO_1 | 7.835e-10 | 0.1602 | 0.02605 | 6.15 | false | chr21:35962740:G:A | 0.5882 | LinearRegression | 0.1900 | 0.1900 | 1140 |
|  | 1 | chr21:36138900:G:C | chr21 | 36138900 | PHENO_1 | 8.921e-09 | 0.1757 | 0.03056 | 5.75 | true | chr21:36138900:G:C | 1 | LinearRegression | 0.1220 | 0.1220 | 732 |

### `gwas-conditional-loci` output layout

All artifacts land under a per-run root:

```
<output>/conditional_loci/{label}_{phenotype}_{sample_set}_{run_id}/
├── per_round/sample_set_id=<id>/condition_num=<n>/part-*.parquet
└── summary/sample_set_id=<id>/part-00000000.parquet
```

- **`per_round/`** — hive-partitioned per-round region statistics for every
  executed round of every locus, keyed inside by the `locus_id` column. One part
  file per `(locus, round)` under the round's `condition_num=<n>` partition.
- **`summary/`** — the trimmed independent-lead summary for all loci in one file.
  Group by `locus_id` and filter `is_lead` to list a locus's independent
  (conditioned) leads. A threshold-stop residual is `index_variant` of the last
  round, not `is_lead`.

**`summary/` Parquet — 20 columns.** Same statistics as the single-region
Summary TSV, but with leading `sample_set_id, locus_id` and a different column
order: the Z pair is `Z, Z_abs` (the single-region TSV uses `Z_abs, Z`), and
`regression_type` precedes `R2`:

`sample_set_id, locus_id, variant_id, rsid, p_value, beta, standard_error,
phenotype_name, condition_num, is_lead, is_variant_of_interest, lead_round, Z,
Z_abs, index_variant, regression_type, R2, AAF, MAF, n_non_ref`

| sample_set_id | locus_id | variant_id | rsid | p_value | beta | standard_error | phenotype_name | condition_num | is_lead | is_variant_of_interest | lead_round | Z | Z_abs | index_variant | regression_type | R2 | AAF | MAF | n_non_ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EUR | chr21_35462740_36462740 | chr21:35962740:G:A |  | 3.562e-14 | 0.2134 | 0.02817 | PHENO_1 | 0 | true | true | 0 | 7.58 | 7.58 | chr21:35962740:G:A | LinearRegression | 1 | 0.1520 | 0.1520 | 912 |
| EUR | chr21_35462740_36462740 | chr21:36138900:G:C |  | 8.921e-09 | 0.1757 | 0.03056 | PHENO_1 | 1 | true | false | 0 | 5.75 | 5.75 | chr21:36138900:G:C | LinearRegression | 1 | 0.1220 | 0.1220 | 732 |

**`per_round/` Parquet — 18 columns.** The flat 17-column per-round layout with a
leading `sample_set_id` prepended (both a hive partition key and a column), so
each part file is self-describing. Files land under
`per_round/sample_set_id=<id>/condition_num=<n>/part-*.parquet`:

| sample_set_id | locus_id | condition_num | variant_id | chrom | position | phenotype_name | p_value | beta | standard_error | Z | is_lead | index_variant | R2 | regression_type | AAF | MAF | n_non_ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EUR | chr21_35462740_36462740 | 0 | chr21:35962740:G:A | chr21 | 35962740 | PHENO_1 | 3.562e-14 | 0.2134 | 0.02817 | 7.58 | true | chr21:35962740:G:A | 1 | LinearRegression | 0.1520 | 0.1520 | 912 |
| EUR | chr21_35462740_36462740 | 0 | chr21:35958450:G:C | chr21 | 35958450 | PHENO_1 | 7.835e-10 | 0.1602 | 0.02605 | 6.15 | false | chr21:35962740:G:A | 0.5882 | LinearRegression | 0.1900 | 0.1900 | 1140 |

## Run metadata

`gwas-conditional` writes `{output}/metadata/gwas_conditional_run__{run_id}.jsonl`.
Use it to check the resolved region and settings for the run. See the
[conditional GWAS JSON Schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/gwas_conditional_run_metadata.schema.json).

`gwas-conditional-loci` writes `metadata/conditional_loci_run__{run_id}.jsonl`
inside the [per-run output root](#gwas-conditional-loci-output-layout). It has
no published tool-specific JSON Schema.

See the [shared envelope schema](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/schemas/run_metadata_envelope.schema.json)
and [Reading run metadata](run-metadata.md#reading-run-metadata) for shell and
Python examples.

## Working with results

These are Python-only: the CLI writes files, and the Python package reads
them.

`gwas-conditional` summaries stay in their TSV and Parquet files.
`GwasConditionalResults` reads the run metadata file only:

```python
import polars as pl
from empiroar.results import GwasConditionalResults

cond = GwasConditionalResults.from_run(handle)     # or .from_path("results/conditional")
meta = cond.metadata.get(handle.run_id)
meta.status, meta.analysis_specific

per_round = pl.scan_parquet(f"{handle.output_path}/conditional_*_{handle.run_id}/per_round_*.parquet")
round1 = per_round.filter(pl.col("condition_num") == 1).collect()
```

`gwas-conditional-loci` has no typed reader.
To read the datasets with Polars, point at the resolved run root
(`handle.output_path` from the Python SDK):

```python
import polars as pl

root = handle.output_path  # <output>/conditional_loci/{label}_{pheno}_{sset}_{run_id}
summary = pl.scan_parquet(f"{root}/summary", hive_partitioning=True)
leads = summary.filter(pl.col("is_lead")).select("locus_id", "variant_id", "condition_num", "p_value").collect()
```

The reader API that every tool shares is described in
[Python API](python-api/core.md#working-with-results).

## Limits & troubleshooting

- **Small fixtures:** if a dataset has no genome-wide (5e-8) signal, relax
  `--p-stop-threshold` (e.g. to `1e-2`) so the stepwise decomposition runs
  multiple rounds. Real cohorts should use `5e-8`.

Write modes follow [Write Modes](configuration.md#write-modes), with these
specifics:

- The default `error-if-exists` is not checked against existing GWAS partitions
  in the output root, because each round runs through the GWAS engine with
  in-memory result capture. `gwas-conditional-loci` applies `--write-mode` once
  per run to the per-round and summary dataset roots it writes (`error-if-exists`
  aborts, `overwrite` clears this sample set's partitions). `gwas-conditional`
  has no existing-output preflight of its own: every region file is named by the
  run id, the run-metadata sidecar refuses an `error-if-exists` rerun of a
  finished run id, and `overwrite` with a reused run id replaces that run's files
  in place.
- `append-skip-existing` is refused by both commands, because neither has a unit
  it could skip. It fails before the run-metadata sidecar is written or any
  input is read, on a fresh `--output` too:

    ```
    gwas-conditional-loci: --write-mode append-skip-existing is not supported
    for a conditional-loci run; supported: error-if-exists, overwrite
    ```

    `gwas-conditional` fails the same way, naming "a conditional region run".

## See also

- [`gwas`](gwas.md): the association scan each round runs, and `--variant-covariates`
- [`wgr`](wgr.md): LOCO offsets for the conditioned rounds
- [`ld-clump`](ld.md#ld-clumping-ld-clump): LD-based grouping of GWAS hits, without conditioning
- [Cloud storage](cloud-storage.md): remote `--output` and `--gwas-output`
