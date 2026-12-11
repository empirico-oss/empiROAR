---
name: loading-empiroar-results
description: >-
  Run empiroar analyses from Python and load their results and v2 run-metadata
  envelopes. Use when executing empiroar from Python, opening
  RoarDataset/GwasResults/WgrResults/LdPairsResults/LdClumpResults/MetaResults/
  PhenoAssocResults/MrResults/PcaResults/GrmResults/VariantQcResults/
  GwasConditionalResults, inspecting ROAR variants, calling metadata.get(run_id), filtering
  partition-keyed outputs, or exporting to pandas — especially when result
  sets may be tens to hundreds of TB.
---

# Loading Empiroar Results (Python / pyo3)

Use the published `empiroar` package (`crates/pyo3-empiroar` + `python/empiroar`). Configs and tool descriptors live in `empiroar.core._empiroar`; `empiroar.core` re-exports them, and `empiroar.results` adds typed result loading and filter helpers.

**Deeper references:** [`docs/user-guide/run-metadata.md`](../../../docs/user-guide/run-metadata.md) (sidecar contract: path, envelope, status, collisions, per-analysis catalog), [`docs/user-guide/python-api/core.md`](../../../docs/user-guide/python-api/core.md), [`python/docs/empiroar/usage-examples.md`](../../../python/docs/empiroar/usage-examples.md), [`python/docs/empiroar/architecture.md`](../../../python/docs/empiroar/architecture.md), [`python/docs/empiroar/filter-language.md`](../../../python/docs/empiroar/filter-language.md), and the matching page under [`docs/user-guide/`](../../../docs/user-guide/).

## Install

```bash
# From repo root (editable dev build)
just py-dev

# Or consumer install
pip install empiroar
pip install "empiroar[pandas]"   # optional: installs pandas for .to_pandas()
```

```python
import empiroar.core
import empiroar.results
from empiroar.core import GwasConfig, tool_by_name
from empiroar.results import GwasResults
```

Run an analysis with `config.run()`; the returned native `RunHandle` carries its tool, config, run id, and output path only. The conditional GWAS wrappers remain separate entrypoints. For scheduled multi-step runs, use `empiroar-workflows` and its session context.

## Run metadata envelope

Every v1 analysis writes one JSON object, one line:

```text
{output_root}/metadata/{prefix}__{run_id}.jsonl
```

The document is a schema-version-2 envelope. Identity fields sit on the outside. Analysis fields sit under `analysis_specific`.

```text
metadata_schema_version: 2
analysis_type, run_id, created_at, output_root, duration_seconds
tool_version, git_commit_hash, machine_info
tags, description?, notes? (legacy, read-only), status, error_totals?
analysis_specific: { inputs, parameters, ... }
```

`status` is `ok`, `completed_with_failures`, or `failed`. `completed_with_failures` means `error_totals.work_units_with_failures > 0`; GWAS, WGR, pheno-assoc, and pairwise MR carry `error_totals`. A failed run records the inputs and configured parameters from its arguments. GWAS and WGR still write the required counters and `sample_sets` (empty or zero); other commands omit the success summary. Loaders accept this shape only. A pre-v2 sidecar does not load. `meta.to_dict()` reproduces the document the Rust writer wrote, key for key.

```python
meta = results.metadata.get(handle.run_id)
meta.run_id
meta.status
meta.analysis_specific.inputs
meta.analysis_specific.parameters
```

`metadata.get(run_id)` is the accessor. GWAS sample sets are `meta.analysis_specific.sample_sets`. GWAS and WGR error detail is `meta.analysis_specific.error_summary`. The short rollup, when present, is `meta.error_totals`. `effect_allele_orientation` is `meta.analysis_specific.effect_allele_orientation`.

`--run-id`, `--description`, and `--tags` are the annotation flags. The default run id is a UUID v4. An override is a filesystem-safe single path segment. The sidecar follows the command's result `--write-mode`; under `error-if-exists` a repeated run id is refused before inputs or results are touched. A prior `status=failed` sidecar never blocks a retry with the same run id.

Two paths differ from the parent `--output`:

- A window LD report whose output is a single parquet file keeps the sidecar in that file's parent directory; a sharded report keeps it in the shard directory. The reader detects the output type from the filesystem (and uses the file suffix for missing paths).
- `gwas-conditional-loci` and pairwise MR keep the sidecar in the resolved run root (`handle.output_path`), beside the result tables. Open MR with `MrResults.from_run` or `from_run_root`. `from_path` on an `mr_results/` directory reads rows and cannot see `metadata/`. A run that failed while loading its inputs leaves only `metadata/`; `from_run_root` needs `mr_results/` to exist, so read that sidecar with `MrResults.from_path(run_root).metadata.get(run_id)`.

These commands write no run-metadata JSONL. Their catalog is something else, or none:

| Command | Catalog |
| --- | --- |
| convert, variant-filter, sample, burden | roar dataset `metadata.json` via `RoarDataset.from_path` |
| KING | no v2 envelope |
| `grm-gather`, `help`, `otel-trace` | no analysis catalog |

A normal GWAS run writes a sidecar, including a run whose partitions all existed under `append-skip-existing`. `metadata.get` reads that document; there is no flag to skip it. In-memory conditional rounds write no files and no sidecar.

## Catalog

| Command | Python entry | Results class | Prefix |
| --- | --- | --- | --- |
| gwas | `GwasConfig(...).run()` | `GwasResults` | `gwas_run__` |
| wgr | `WgrConfig(...).run()` | `WgrResults` | `wgr_run__` |
| meta | `MetaConfig(...).run()` | `MetaResults` | `meta_ivw_fe__`, `meta_ivw_re_dl__` |
| pheno-assoc | `PhenoAssocConfig(...).run()` | `PhenoAssocResults` | `pheno_assoc_run__` |
| experimental mr | `MrConfig(...).run()` | `MrResults`, `MrInstrumentsResults` | `causal_pairwise_mr__` |
| ld | `LdConfig(...).run()` | `LdPairsResults` | `ld_run__` |
| ld-prune | `LdPruneConfig(...).run()` | `LdPruneResults` (metadata) | `ld_prune_run__` |
| ld-clump | `LdClumpConfig(...).run()` | `LdClumpResults` | `ld_clump_run__` |
| pca | `PcaConfig(...).run()` | `PcaResults` (metadata) | `pca_run__` |
| pca-project | `ProjectionConfig(...).run()` | `PcaProjectResults` (metadata) | `pca_project_run__` |
| grm | `GrmConfig(...).run()` | `GrmResults` (metadata) | `grm_run__` |
| variant-qc | `VariantQcConfig(...).run()` | `VariantQcResults` | `variant_qc_run__` |
| gwas-conditional | `run_gwas_conditional` | `GwasConditionalResults` | `gwas_conditional_run__` |
| gwas-conditional-loci | `run_gwas_conditional_loci` | no results class; Polars on `handle.output_path` | `conditional_loci_run__` |

One meta output root can hold either aggregator's sidecar. `MetaResults.metadata.get(run_id)` reads whichever exists and raises `ValueError` when both do for the same run id; `metadata.list_files()` lists both. The Python prefixes are checked against the Rust writer's file names in `python/empiroar/tests/test_schema_alignment.py`.

LD, pheno-assoc, and pairwise MR handles also carry an in-memory summary (`handle.summary`). That object is the engine return value. The durable catalog is the JSONL.

PCA, pca-project, GRM, and variant-qc readers expose `metadata`. Scores, loadings, GRM matrices, and `variant_qc_results.parquet` stay in their own files. `GwasConditionalResults` reads the conditional envelope, not `gwas_run__` and not `conditional_loci_run__`.

## Run jobs

Kwargs on the generated configs match CLI flags. Failures raise `EmpiroarError`.

### GWAS

```python
from empiroar.core import EmpiroarError, GwasConfig
from empiroar.results import GwasResults

config = GwasConfig(
    "/path/to/genetic.roar",
    "/path/to/phenotypes",
    "/path/to/gwas/out/",               # local or gs://bucket/prefix
    phenotypes=["trait_a"],             # and/or phenotype_list=...
    threads=8,
    covariate_data="/path/to/covariates",       # optional
    loco_root="/path/to/wgr/loco/out",          # when using LOCO from WGR
    sample_set={"eur": "/path/to/eur.fam"},
    run_id="ukb-bmi-v3",                # optional; default is UUID v4
    description="EUR BMI",
    tags=["ukb", "bmi"],
)

try:
    handle = config.run()
except EmpiroarError as e:
    raise RuntimeError(f"GWAS failed: {e}") from e

# handle.run_id, handle.output_path, handle.tool.name == "gwas", handle.config
gwas = GwasResults.from_run(handle)
meta = gwas.metadata.get(handle.run_id)
meta.analysis_specific.sample_sets
```

The staging directory under `working_dir` is a separate UUID. It is not `--run-id`.

### WGR

WGR requires covariates and at least one of `phenotypes=[...]` or `phenotype_list_file=...`.

```python
from empiroar.core import WgrConfig
from empiroar.results import WgrResults

config = WgrConfig(
    "/path/to/genetic.roar",
    "/path/to/phenotypes",
    "/path/to/covariates",
    "/path/to/wgr/out/",
    phenotypes=["y1", "y2"],
    sample_set_id="all_samples",
    threads=8,
    trait_type="quantitative",  # or "binary"
)

handle = config.run()
wgr = WgrResults.from_run(handle)
```

`WgrResults.from_run` expects a WGR tool handle and checks its identity at runtime.

### Convert

Convert prepares genetic inputs (PLINK, VCF, BGEN, PGEN, trees → roar). Open
with `RoarDataset.from_run` or `from_path`. `dataset.summary` reads the
dataset's `metadata.json`, not a run envelope (`metadata` is reserved for run
envelopes and `RoarDataset` does not expose it yet). `summary` returns `None`
if `metadata.json` is absent; replace `dataset.metadata.sample_ids` with
`summary = dataset.summary` and check it before reading the record.

```python
from empiroar.core import ConvertConfig
from empiroar.results import GenomicInterval, RoarDataset

handle = ConvertConfig(
    "/path/to/output.roar/",
    bed="/path/to/data.bed",
    bim="/path/to/data.bim",
    fam="/path/to/data.fam",
    threads=4,
    write_mode="error-if-exists",
).run()
dataset = RoarDataset.from_run(handle)  # or RoarDataset.from_path(handle.output_path)
summary = dataset.summary
if summary is not None:
    print(summary.sample_ids[:5])

view = dataset.variants.subset([GenomicInterval("1"), GenomicInterval("2", 500_000, 800_000)])
lf = view.to_polars(columns=["genetic_entity_id", "pos"], limit=1000)
# Or stream Arrow batches without materializing the selection:
for batch in view.iter_batches(batch_size=100_000):
    ...
```

`subset()` constructs a lazy union of 1-based inclusive regions (`None` is
unbounded). `variants` never reads genotypes. Use `count_rows()` to size a selection,
then prefer a lazy scan or Arrow batches for large reads. `to_pandas()` requires
`empiroar[pandas]` and has no default limit. `dataset.logs.list_files()` lists
available logs. See [the ROAR reader guide](../../../docs/user-guide/convert.md#working-with-results).

Typical pipeline: **convert → WGR (LOCO) → GWAS** on the same workspace paths.

### LD (report / prune / clump)

Each tool returns a typed handle with `run_id`, `output_path`, and the config. The durable catalog is the envelope. Report output may be sharded; clump units are separate parquet files.

```python
from empiroar.core import (
    LdConfig, LdPruneConfig, LdClumpConfig,
)
from empiroar.results import LdPairsResults, LdPruneResults, LdClumpResults

# Window pairwise LD report -> pairs parquet + metadata/ld_run__{run_id}.jsonl
report = LdConfig(
    "/path/to/genetic.roar",
    "/path/to/ld/pairs.parquet",
    window_kb=1000, window_variants=100, window_r2=0.2,
    # A gate (window_r2 / window_dprime*) or all_by_all=True is required.
    metrics="r2",          # or "r2,dprime" (required before setting window_dprime*=...)
).run()
pairs = LdPairsResults.from_run(report)   # or .from_path("/path/to/ld/pairs.parquet")
pairs.metadata.get(report.run_id).analysis_specific.summary

# LD pruning -> .prune.in/.prune.out plus metadata/ld_prune_run__{run_id}.jsonl
prune = LdPruneConfig("/path/to/genetic.roar", "/path/to/prune_out/", r2=0.1).run()
LdPruneResults.from_run(prune).metadata.get(prune.run_id)

# LD clumping -> per-(sample_set, phenotype) .clumps.parquet
clump = LdClumpConfig(
    "/path/to/genetic.roar",
    "/path/to/clump_out/",
    gwas_results="/path/to/gwas/out",   # exactly one p-value source:
    # assoc="/path/to/assoc.tsv",       # gwas_results, assoc, or parquet_results
    # parquet_results="/path/to/hits",  # also needs parquet_*_field mappings
).run()
clumps = LdClumpResults.from_run(clump)   # or .from_path("/path/to/clump_out")
clumps.metadata.get(clump.run_id)
```

`LdClumpResults.from_run` reads the parquet paths recorded on that handle. `from_path` reads every `clumps.parquet` under the directory.

Config validation happens in the constructor (raises `ValueError`): `metrics` / `dense_fast_path` / `pack_mode` / `prune_mode` / `clump_mode` must be valid enum strings; `LdConfig` requires at least one emit gate (`window_r2` / `window_dprime*`) or `all_by_all=True` (mutually exclusive with any gate); `LdClumpConfig` requires **exactly one** of `gwas_results` / `assoc` / `parquet_results` (`parquet_results` also needs `parquet_p_field`, `parquet_chrom_field`, `parquet_pos_field`, and either `parquet_variant_id_field` or both `parquet_ref_field` and `parquet_alt_field`); `include_samples` is mutually exclusive with `sample_set` / `sample_set_config`.

Record types: `LdPairRecord` (`variant1`, `variant2`, `r2`, `dprime` — `dprime` is `None` for `r2`-only runs) and `LdClumpRecord` (`chrom`, `lead_variant_id`, `lead_position`, `lead_p_value`, `in_window_candidates`, `n_clumped`, PLINK sig bins `nsig`/`s05`/`s01`/`s001`/`s0001`, `members`). Both accessors support the same `filter` / `sort` / `take` / `to_records` surface and `to_pandas()` / `to_polars()` conversion as GWAS/WGR:

```python
df = pairs.results.sort("r2").to_pandas(limit=10_000)
leads = list(clumps.results.to_records())
```

### PCA, pca-project, GRM

```python
from empiroar.core import GrmConfig, PcaConfig, ProjectionConfig
from empiroar.results import GrmResults, PcaProjectResults, PcaResults

pca = PcaConfig("/path/to/genetic.roar", "/path/to/pca/out", k=20).run()
PcaResults.from_run(pca).metadata.get(pca.run_id)

projected = ProjectionConfig(
    "/path/to/query.roar",
    "/path/to/pca/out/loadings",
    "/path/to/projection/out",
).run()
PcaProjectResults.from_run(projected).metadata.get(projected.run_id)

grm = GrmConfig("/path/to/genetic.roar", "/path/to/grm/out").run()
GrmResults.from_run(grm).metadata.get(grm.run_id)
```

Read scores, loadings, and the GRM matrix from their parquet directories. `GrmResults` does not load the matrix.

### Meta, pheno-assoc, pairwise MR, gwas-conditional

```python
from empiroar.core import (
    GwasConditionalConfig,
    GwasConfig,
    MetaConfig,
    MrConfig,
    PhenoAssocConfig,
    run_gwas_conditional,
)
from empiroar.results import (
    GwasConditionalResults,
    MetaResults,
    MrResults,
    PhenoAssocResults,
)

meta = MetaResults.from_run(MetaConfig(
    "/path/to/gwas/out",
    "/path/to/meta/out",
).run())
pheno = PhenoAssocResults.from_run(PhenoAssocConfig(
    "/path/to/predictors",
    "/path/to/responses",
    "/path/to/pheno/out",
).run())
# from_run resolves the run root. from_path on mr_results/ cannot see metadata/.
mr = MrResults.from_run(MrConfig(
    "/path/to/gwas/out",
    "/path/to/mr/out",
).run())
conditional = GwasConditionalResults.from_run(run_gwas_conditional(
    GwasConditionalConfig(
        GwasConfig(
            "/path/to/genetic.roar",
            "/path/to/phenotypes",
            "/path/to/conditional/out",
            phenotypes=["trait_a"],
        ),
        regions=["chr21:1-1000000"],
    )
))
```

Pairwise MR is experimental. Columns and `PairwiseMrRunMetadata` can change without a deprecation cycle. `gwas-conditional-loci` returns `ConditionalLociRunHandle`; read `per_round/` and `summary/` with Polars from `handle.output_path`, and the envelope from `{handle.output_path}/metadata/conditional_loci_run__{run_id}.jsonl`.

### Paths and auth

- `output_path` and `from_path` accept local paths and `gs://bucket/prefix`.
- GCS uses the standard GCP credential chain (`GOOGLE_APPLICATION_CREDENTIALS`, ADC, `gcloud auth`).

## Load GWAS / WGR results

### Open an output directory

```python
# After a run
gwas = GwasResults.from_run(handle)

# Or existing output (no re-run)
gwas = GwasResults.from_path("/path/to/gwas/out")
gwas = GwasResults.from_path("gs://bucket/gwas-runs/2026-05-14")

wgr = WgrResults.from_path("/path/to/wgr/out")
```

GWAS, WGR, meta, and pheno-assoc expose three lazy accessors (nothing hits disk until an action runs):

| Accessor | Purpose |
|----------|---------|
| `results` | Parquet result rows — filter, sort, `take`, `to_records`, counts |
| `metadata` | v2 run JSONL for that command's prefix |
| `logs` | Per-run log files |

```python
schema = gwas.get_schema()           # pyarrow.Schema from Rust
meta = gwas.metadata.get(handle.run_id)
log_text = gwas.logs.read(handle.run_id)

gwas.results.list_files()
gwas.results.partitions()
gwas.results.filter_spec   # Filter | None (inspect lazy state)
```

Record types: `GwasResultRecord`, `WgrResultRecord` (frozen dataclasses). Schemas align with Rust (`gwas_results_schema_ipc()` / `wgr_schema_ipc()` on `empiroar.core._empiroar`).

### Partition filters (required before heavy reads)

GWAS, WGR, meta, and pheno-assoc results are hive-partitioned parquet. **Partition keys** (pruned at read time):

| Command | Partition columns |
|---------|-------------------|
| GWAS | `phenotype_id`, `chrom`, `sample_set_id` |
| WGR | `phenotype_id`, `sample_set_id` (and related layout per export) |
| meta | `chrom` |
| pheno-assoc | `sample_set_id`, `response_id` |
| pairwise MR | `outcome_id` on `mr_results` |

LD report/clump, PCA score tables, GRM, and variant-qc are not this hive layout. Filter them only when the reader exposes `results`.

Build filters with helpers — never pass raw `pyarrow` expressions in user code:

```python
from empiroar.results import phenotypes, chroms, sample_set, sample_sets, and_, or_, not_

acc = gwas.results.filter(
    and_(
        phenotypes("trait_a"),
        chroms("1", "2"),
        sample_set("eur"),
    )
)

# Operators work too: phenotypes("x") & chroms("1")
acc.count_rows()      # respects filter (may still scan if not partition-only)
acc.partitions()      # only matching partitions
```

Rules:

- One `.filter()` per accessor — combine predicates with `and_()` / `or_()`, not `.filter().filter()` (raises `TypeError`).
- `phenotypes()`, `chroms()`, `sample_sets()` require at least one id (`ValueError` if empty).

### Terminal actions (read rows)

| Method | Default | Notes |
|--------|---------|-------|
| `take(n, streaming=True)` | stream batches | `streaming=False` materializes full filtered table in memory |
| `to_records(limit=..., streaming=True)` | iterator of records | Same memory tradeoff |
| `to_result_sets(..., max_batch_size=...)` | batched `ResultSet` | Use small `max_batch_size` when streaming wide filters |
| `count_rows()` | metadata or scan | Cheap when partition filter prunes files; still scans if filter is not partition-keyed |

Sort:

```python
top = (
    gwas.results
    .filter(phenotypes("trait_a"))
    .sort("p_value")
    .take(50, streaming=False)   # sort is applied on the materialized path
)
```

**Sort + `streaming=True`:** sort is ignored (set `EMPIROAR_WARN_ON_SORTED_STREAMING=true` to log a warning). Use `streaming=False` or sort after export.

### Pandas (`empiroar[pandas]`)

```python
df = gwas.results.filter(phenotypes("trait_a")).sort("p_value").to_pandas(limit=10_000)
```

`.to_pandas()` is a method on results accessors, metadata accessors and `ResultSet`. It always materializes via `to_arrow_table` (filter + sort applied). Pass `limit=` to cap rows. Filter through the accessor chain — there is no separate `filter=` argument.

---

## Critical pitfalls (read before materializing)

### 1. Never materialize unfiltered results

Production GWAS/WGR outputs can be **enormous (dozens to hundreds of TB)** across all phenotypes, chromosomes, and sample sets. The Python API is lazy, but **terminal methods that materialize the full filtered dataset** will load matching parquet into process memory.

**Do not:**

```python
# OOM risk — entire dataset (or huge partition union)
df = gwas.results.to_pandas()
rows = list(gwas.results.to_records())
big = gwas.results.take(10_000_000, streaming=False)
n = gwas.results.count_rows()   # without .filter(...) on a full run
```

**Do:**

```python
# Narrow partitions first
acc = gwas.results.filter(and_(phenotypes("trait_a"), chroms("1"), sample_set("eur")))

# Cheap exploration
acc.partitions()
acc.count_rows()

# Bounded reads
for record in acc.to_records(limit=100_000):
    ...
for batch in acc.to_result_sets(limit=100_000, max_batch_size=5_000):
    ...

# Small materialized slice
hits = acc.sort("p_value").take(100, streaming=False)
df = acc.sort("p_value").to_pandas(limit=10_000)
```

`streaming=True` (default) avoids holding the **entire** filtered table at once but still reads all matching rows from object storage if the filter is wide — it is not a substitute for partition filters.

### 2. `to_pandas` without `limit` on a broad filter

`accessor.to_pandas()` materializes the full accessor selection. Always combine **tight partition filters** with an explicit **`limit=`** unless you have verified `count_rows()` is small.

### 3. Sort + streaming

Sorted order requires `streaming=False` on `take` / `to_records` / `to_result_sets`, or use `to_pandas` (which materializes with sort).

### 4. Chaining filters or sorts

Second `.filter()` or `.sort()` on the same accessor raises `TypeError`. Use `and_(f1, f2)` and pass all sort columns to one `.sort("a", "b", increasing=(True, False))`.

### 5. Cross-command handles

`from_run` checks the native handle's tool identity. Re-open an existing tree with `from_path` (MR: `from_run_root`). `open_results(tool_by_name(name), path)` resolves a persisted tool name to its reader; reader-less tools return `None`.

### 6. Convert is a dataset catalog

Use `RoarDataset.variants` for genotype-free variant rows and `.summary`
for the dataset catalog (no run ID). Use `GwasResults` / `WgrResults` only on
GWAS/WGR `output_path` trees.

### 7. Envelope field path

Sample sets, inputs, parameters, and the detailed error summary live on `analysis_specific`. A reader that looks them up as siblings of `run_id` is reading the pre-v2 document.

---

## Quick decision guide

| Goal | Pattern |
|------|---------|
| Run analysis | config → `config.run()` → matching `Results.from_run` |
| Open old run | `Results.from_path(output_path)`; MR uses `from_run_root` |
| Run catalog | `metadata.get(run_id)` → envelope; payload on `.analysis_specific` |
| How many rows? | `.filter(...).count_rows()` after narrow filter |
| Top hits by p-value | `.filter(...).sort("p_value").take(k, streaming=False)` |
| Stream many rows | `.filter(...).to_records(limit=N)` with partition filter |
| DataFrame export | `accessor.filter(...).to_pandas(limit=N)` |
| Logs | `logs.read(run_id)` on GWAS, WGR, meta, pheno-assoc |
| PLINK → roar | `ConvertConfig(...).run()` → `RoarDataset.from_run` |
| Window LD report | `LdConfig(...).run()` → `LdPairsResults.from_run` |
| LD pruning | `LdPruneConfig(...).run()` → `LdPruneResults.from_run(handle).metadata.get` |
| LD clumping | `LdClumpConfig(...).run()` → `LdClumpResults.from_run` |
| PCA / project / GRM | `PcaResults` / `PcaProjectResults` / `GrmResults` |
| variant-qc | CLI, then `VariantQcResults.from_path` |
| gwas-conditional | `GwasConditionalResults.from_run` |
| conditional-loci | Polars on `handle.output_path`; envelope beside `per_round/` |

## Agent checklist

Before suggesting code that reads results:

1. Pick the results class from the catalog. Match the handle type on `from_run`.
2. Load the catalog with `metadata.get(run_id)` and read analysis fields from `analysis_specific`.
3. For hive-partitioned outputs, require **partition filters** (`phenotypes`, `chroms`, `sample_set`) sized to the analysis question.
4. Prefer **`limit=`**, **`streaming=True`**, and **`max_batch_size`** over full materialization.
5. Keep `to_pandas` and `list(...to_records())` bounded. A full GWAS or WGR tree does not fit in memory.
6. For sorted top-k, use **`streaming=False`** or **`to_pandas`** with **`limit`**.
7. Run tools through `config.run()`; use `empiroar-workflows` for scheduled runs.
8. On config changes, keep pyo3 configs aligned with CLI via `cargo xtask codegen --check` (see repo `AGENTS.md`).
