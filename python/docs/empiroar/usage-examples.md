# Usage examples

A tour of the Python surface described in `architecture.md`, `filter-language.md`, and `integrations-protocol.md`. Examples are grouped from the headline "I just ran a thing" path down to advanced wiring (engine injection, integrations). Examples that depend on functionality not yet shipped are explicitly marked **future**; everything else is shipped.

This document is illustrative — it does not introduce new public API. If something here disagrees with `architecture.md`, the architecture wins.

## Install

```bash
# Core: run + read results, no DataFrame library required.
pip install empiroar

# With pandas conversions (`to_pandas`).
pip install "empiroar[pandas]"

# With Polars conversions (`to_polars`: lazy LazyFrame or eager DataFrame).
pip install "empiroar[polars]"

# With QQ / Manhattan plots (matplotlib).
pip install "empiroar[viz]"
```

The `pandas`, `polars` and `pyspark` extras install the dataframe library itself; the conversion methods (`to_pandas`, `to_polars`, `to_pyspark`) are part of the base package and there is nothing extra to import. Each library is imported only when its method is called. Calling a method without its library installed raises an `ImportError` before any data is read, with a copyable command, for example `pip install "empiroar[pandas]==<installed empiroar version>"`.

## Run an analysis end-to-end

```python
from empiroar.core import GwasConfig
from empiroar.results import GwasResults

config = GwasConfig(
    genetic_data="/path/to/data",
    output="/scratch/runs/2026-05-14-pilot",
    # ... other tunables
)

handle = config.run()            # RunHandle[GwasConfig, GwasResults]
handle.run_id                    # str
handle.output_path               # str
handle.tool                      # Tool(name="gwas", config_type=GwasConfig)
handle.config                    # GwasConfig

gwas = GwasResults.from_run(handle)
```

`WgrConfig(...).run()` follows the same shape and returns
`RunHandle[WgrConfig, WgrResults]`. `WgrResults.from_run(handle:
RunHandle[WgrConfig, WgrResults])` is statically narrow — passing a GWAS
handle is a type error.

`config.run()` runs one analysis at a time, releases the GIL while the engine
runs, and observes a pending `KeyboardInterrupt` mid-run. A handle carries
identity only — `tool`, `config`, `run_id`, `output_path` — and every
tool-specific run report is the persisted metadata envelope, read back through
the tool's results reader. Convert-to-ROAR returns `RunHandle[ConvertConfig,
RoarDataset]`; Convert **export** modes produce no typed reader. For scheduled
multi-step runs (concurrency, durable state, Google Cloud Batch) use the
separate `empiroar-workflows` executor; the conditional GWAS wrappers
(`run_gwas_conditional`, `run_gwas_conditional_loci`) remain their own
entrypoints.
Convert-to-ROAR uses the dataset catalog `metadata.json`, not a run-metadata JSONL.

The five tools whose run writes no metadata sidecar — `ConvertConfig`,
`KingConfig`, `VariantFilterConfig`, `SampleConfig` and `BurdenConfig` —
accept an optional `run_id` keyword that names the run log only (one identity
per dispatch):

```python
from empiroar.core import ConvertConfig

config = ConvertConfig("results/cohort.roar/", run_id="workflow-step-001")
handle = config.run()
handle.run_id  # "workflow-step-001"; the log is logs/convert_run__workflow-step-001.log
```

`SampleConfig` and `BurdenConfig` are experimental. Their Python import paths
and tool names (`sample` and `burden`) are unchanged. Scripts invoking the CLI
must use `empiroar experimental sample` and `empiroar experimental burden`.

An omitted `run_id` is generated and written back; an invalid one raises
`EmpiroarError` before the handler runs. `no_log=True` still binds the id but
writes no log file.

## Open results that already exist on disk

Local:

```python
gwas = GwasResults.from_path("/scratch/runs/2026-05-14-pilot")
```

GCS (auth handled by the underlying `obstore` / `pyarrow.fs` chain):

```python
gwas = GwasResults.from_path("gs://my-bucket/gwas-runs/2026-05-14-pilot")
```

WGR is symmetric:

```python
from empiroar.results import WgrResults
wgr = WgrResults.from_path("gs://my-bucket/wgr-runs/2026-05-14-pilot")
```

## Chain one run into the next tool

An annotated input field accepts the upstream reader in place of its path
string. `from_run` opens the reader with the run's identity, and the
downstream config both resolves the path and records that identity:

```python
from empiroar.core import ConvertConfig, VariantFilterConfig
from empiroar.results import RoarDataset

convert = ConvertConfig(output="results/cohort.roar", bed="plink/mini.bed",
                        bim="plink/mini.bim", fam="plink/mini.fam").run()
raw = RoarDataset.from_run(convert)      # RunHandle -> RoarDataset

filtered = VariantFilterConfig(input=raw, output="results/filtered.roar",
                               max_missing=0.025)
filtered.input        # "results/cohort.roar" — the stored field is a str
filtered.input_provenance
# {"input": {"kind": "RoarDataset", "path": "results/cohort.roar",
#            "tool": "convert", "run_id": "<convert run id>",
#            "workflow_run_id": None}}

filtered.run()
```

The same three readers are accepted wherever their artifact makes sense:
`RoarDataset` on every ROAR-dataset input field (including gwas
`genetic_data` and the `input` fields of convert, variant-filter, sample, and
burden), `WgrResults` on gwas `loco_root`, and `GwasResults` on meta
`gwas_output` and ld-clump `gwas_results`. The stub types each such parameter
as a concrete union (`input: str | RoarDataset`), so passing the wrong reader
is a type error statically and at runtime:

```python
VariantFilterConfig(input=gwas, output="results/filtered.roar")
# TypeError: VariantFilterConfig.input accepts str | RoarDataset; got GwasResults
```

`input_provenance` is a read-only mapping of field name to the `InputRef`
the reader reported through `__empiroar_input__()` (`kind`, `path`, `tool`,
`run_id`, `workflow_run_id`); it survives `to_dict()` → constructor and
pickling, never reaches the CLI argv, and a round trip rejects an entry whose
path does not match the field. A reader opened with `from_path` reports
`None` for `tool`, `run_id`, and `workflow_run_id` — a bare-path open
genuinely does not know which run produced it — while
`open_results(tool, path, run_id=...)` and `from_run` bind the identity they
were told. For chaining through the `empiroar-workflows` executor, see the
[workflows usage guide](../../../docs/user-guide/python-api/empiroar-workflows/usage.md).

## Linkage disequilibrium (LD)

Three LD operations mirror the `ld` / `ld-prune` / `ld-clump` CLI subcommands.
Each tool's `run` returns a typed handle exposing the parsed engine
**summary** (frozen native value types) and the `output_path`. The on-disk
catalog is an envelope, `{output}/metadata/{prefix}__{run_id}.jsonl`, read
with `metadata.get(run_id)`. Pair and clump readers also expose a `results`
accessor for parquet rows.

```python
from empiroar.core import (
    LdConfig, LdPruneConfig, LdClumpConfig,
)
from empiroar.results import (
    LdPairsResults, LdPruneResults, LdClumpResults,
)

# Window pairwise LD report -> pairs parquet + metadata/ld_run__{run_id}.jsonl
report = LdConfig(
    "/path/to/data.roar",
    "/scratch/ld/pairs.parquet",
    window_kb=1000, window_variants=100, r2=0.2,
    # A gate (r2 / window_dprime*) or all_by_all=True is required.
    metrics="r2",            # or "r2,dprime"; window_dprime*=... needs "r2,dprime"
    # Index-variant mode: emit only pairs touching these ids (not all-by-all).
    # index_variant=["chr21:11000:A:T"],   # or index_variant_list=<file>
    # index_region=(10000, 12000),           # optional bp span (one chromosome)
    # Extended report: add signed metrics + coupled alleles (see below).
    # extended_metrics=True,
).run()
report.run_id                     # generated run id
meta = LdPairsResults.from_run(report).metadata.get(report.run_id)
meta.analysis_specific.summary    # LdReportSummary (total_pairs, per_chromosome, ...) or None
meta.analysis_specific.summary.index_variants_matched   # index-mode: how many ids were present
meta.analysis_specific.summary.index_variants_missing   # index-mode: requested ids never seen
pairs = LdPairsResults.from_run(report)
# LdPairRecord base cols: variant1, variant2, r2, dprime (dprime None for r2-only).
# extended_metrics=True adds (else None): r_signed, dprime_signed, phase (minor-
# referenced hap1/hap2 string), aaf1, aaf2; index-variant runs also add
# index_variant, neighbor_variant.

# LD pruning -> per-chromosome prune.in/prune.out + run envelope
prune = LdPruneConfig("/path/to/data.roar", "/scratch/prune_out/", r2=0.1).run()
prune_meta = LdPruneResults.from_run(prune).metadata.get(prune.run_id)
prune_meta.analysis_specific.sample_sets   # list[LdPruneSampleSetSummary]
# LdPruneResults.from_run(prune).partitions() -> exactly this run's recorded
# prune.in/prune.out/clusters.tsv triples, resolved against the output root.

# LD clumping -> per-(sample_set, phenotype) .clumps.parquet
clump = LdClumpConfig(
    "/path/to/data.roar",
    "/scratch/clump_out/",
    gwas_results="/path/to/gwas/out",   # exactly one of gwas_results / assoc / parquet_results
).run()
clump_meta = LdClumpResults.from_run(clump).metadata.get(clump.run_id)
clump_meta.analysis_specific.units  # list[LdClumpUnitSummary]
clumps = LdClumpResults.from_run(clump)
# LdClumpRecord: chrom, lead_variant_id, lead_position, lead_p_value,
#                in_window_candidates, n_clumped, nsig/s05/s01/s001/s0001, members
```

**Index-variant mode** (`index_variant` / `index_variant_list` / `index_region`) restricts the `ld` scan to pairs touching a requested variant instead of all-by-all — useful for LD *around* a GWAS lead / eQTL / fine-mapping target. Missing ids are non-fatal (skipped, reported in the summary). The output schema is unchanged; only *which rows* are emitted differs.

**Extended metrics** (`extended_metrics=True`) augments any `ld` run with directional LD: `r_signed` (`sign(D)·sqrt(r2)`, ALT-referenced), `dprime_signed` (ALT-referenced), the minor-referenced coupled-haplotype string `phase` (`hap1/hap2`, e.g. `"TC/CG"`, PLINK `--r2 in-phase` parity), and the per-variant original-ALT subset frequencies `aaf1` / `aaf2` (index runs also get `index_variant` / `neighbor_variant`). `r_signed`/`dprime_signed` are *composite*-LD direction (the sign of `cov` over hard-call allele counts, re-referenced to the original ALT allele, PLINK `--r2-unphased` style), not an EM haplotype phase; because they are ALT-framed they compose with GWAS `beta` for conditional annotation, while `phase` follows the minor-allele frame (use `aaf1`/`aaf2` to recover each locus's minor allele and MAF). It costs no extra kernel work (the sign is already computed) — only a wider output — so it is opt-in, and the base `r2`/`dprime` columns stay byte-identical to a default run. See the [LD user guide](../../../docs/user-guide/ld.md) for the full column reference and sign interpretation.

Configs validate in the constructor (`ValueError`): enum fields (`metrics`, `dense_fast_path`, `ld_pack_mode`, `prune_mode`, `clump_mode`), numeric bounds (`r2` ∈ `[0, 1]`, `clump_p1`/`clump_p2` ∈ `(0, 1]` with `clump_p1 <= clump_p2`, `window_kb > 0`, `window_variants >= 2`), `LdConfig` requires at least one emit gate (`r2` / `window_dprime*`) or `all_by_all=True` (mutually exclusive with any gate), `index_region` requires at least one index variant with `end >= start`, `LdClumpConfig` requires exactly one p-value source, and `include_samples` is mutually exclusive with `sample_set` / `sample_set_config`. Note that enum-valued summary fields use the Rust `serde` snake_case form (`"r2_dprime"`, `"approx_mis"`), which differs from the config strings for multi-token values.

## Browse the surface

Every results object exposes three accessors and a couple of metadata getters:

```python
gwas.output_path           # str
gwas.results               # ResultsAccessor[GwasResultRecord]
gwas.metadata              # MetadataAccessor[GwasRunMetadata]
gwas.logs                  # LogsAccessor
gwas.get_schema()          # pyarrow.Schema (surfaced from Rust)
```

Accessors are immutable and lazy — assigning to an accessor after construction raises `TypeError`. Nothing reads disk until you invoke an action (`take`, `count_rows`, `to_records`, …).

Inspect lazy state without reading rows:

```python
gwas.results.filter_spec   # Filter | None
gwas.results.sort_spec     # Sort | None
```

Quick listings:

```python
gwas.results.list_files()      # list[str] of parquet files in the dataset
gwas.results.partitions()      # list[dict[str, str]] of partition values (Might have a custom ResultPartition type later if useful)
gwas.metadata.list_files()     # list[str] of metadata JSONL files
gwas.logs.list_files()         # list[str] of log files
```

## Filter

Filters are opaque values built from named helpers; raw `pyarrow` expressions never leak into user code.

```python
from empiroar.results import phenotypes, chroms, sample_sets, sample_set, and_, or_, not_

f = phenotypes("phen_height", "phen_bmi")
gwas.results.filter(f).count_rows()
```

Common combinations:

```python
gwas.results.filter(
    and_(
        phenotypes("phen_height"),
        chroms("1", "2", "X"),
        sample_set("eur"),
    )
).count_rows()
```

Operator forms are equivalent (use `and_`/`or_`/`not_` for readability):

```python
phenotypes("phen_height") & chroms("1", "2") & ~sample_sets("afr")
```

Single-id convenience helper:

```python
gwas.results.filter(sample_set("amr")).count_rows()
```

Filters are values — store them, log them, reuse them:

```python
height_chr1 = and_(phenotypes("phen_height"), chroms("1"))
print(repr(height_chr1))                     # stable, human-readable
gwas.results.filter(height_chr1).count_rows()
# The same Filter applies to any source with the same partition keys, e.g. wgr.results.filter(height_chr1).
```

Empty inputs raise at the helper site:

```python
phenotypes()                                  # ValueError: requires at least one phenotype_id
```

A single accessor can hold at most one filter and one sort. Combine multiple predicates with `and_(...)` / `or_(...)`, not by chaining `.filter().filter(...)`:

```python
# Anti-pattern (raises TypeError at runtime):
# gwas.results.filter(phenotypes("phen_height")).filter(chroms("1"))

# Idiomatic:
gwas.results.filter(and_(phenotypes("phen_height"), chroms("1")))
```

## Sort

```python
gwas.results.sort("p_value").take(10)
gwas.results.sort("p_value", increasing=True).take(10)
gwas.results.sort("chrom", "position", increasing=(True, True)).take(10)
```

Filter and sort (either order in the chain). For sorted `take` / `to_records`, pass `streaming=False`; `.to_pandas()` always applies sort via materialization:

```python
top_hits = (
    gwas.results
    .filter(phenotypes("phen_height"))
    .sort("p_value")
    .take(50, streaming=False)
)
```

Each accessor instance holds at most one filter and one sort. A second `.filter()` or `.sort()` raises `TypeError`.

## Take, count, iterate

Terminal methods accept an optional `limit` and a `streaming` flag (default `True`). Streaming reads parquet in batches via the engine without materializing the full filtered table; it is appropriate for large or unfiltered datasets. Sort is **not** applied when `streaming=True` — use `streaming=False` when you need sorted output, or sort in pandas/polars after collection.

Materialize a small slice (streaming by default):

```python
top50 = gwas.results.filter(phenotypes("phen_height")).sort("p_value").take(50)
len(top50)                       # 50
top50[0]                         # GwasResultRecord
top50[:10]                       # list[GwasResultRecord]  (slicing returns a plain list)
top50.count_rows()               # 50
top50.to_dicts()                 # list[dict[str, object]]
```

Sorted top hits (materialize so sort is honored):

```python
top50_sorted = (
    gwas.results
    .filter(phenotypes("phen_height"))
    .sort("p_value")
    .take(50, streaming=False)
)
```

Stream all matching rows (lazy iterator over typed records):

```python
for record in gwas.results.filter(chroms("1", "2")).to_records():
    if record.p_value < 1e-8:
        process(record)
```

Bounded iteration with an explicit row cap:

```python
for record in gwas.results.filter(chroms("1")).to_records(limit=10_000):
    ...
```

Stream as `ResultSet` batches (vectorized downstream work or bounded memory per batch):

```python
for batch in gwas.results.to_result_sets(limit=10_000, max_batch_size=1_000):
    print(len(batch), batch[0].chrom)
```

Non-streaming batches after sort (each batch is a slice of the sorted table):

```python
for batch in (
    gwas.results.sort("p_value").to_result_sets(limit=500, max_batch_size=100, streaming=False)
):
    process_batch(batch)
```

Counts and listings respect the stored filter (sort does not change row counts):

```python
acc = gwas.results.filter(phenotypes("phen_height"))
acc.count_rows()                 # only height rows
acc.list_files()                 # only files reachable for height
acc.partitions()                 # only partitions for height
```

### Streaming warnings

If you call a streaming terminal method on an accessor that has `.sort(...)` applied, sort is ignored. Set `EMPIROAR_WARN_ON_SORTED_STREAMING=true` or `EMPIROAR_VERBOSE=true` to log a warning when that happens. For sorted exports, prefer `streaming=False` or `to_pandas` (which always materializes via `to_arrow_table` and applies sort).

## Records and `ResultSet`

`GwasResultRecord` and `WgrResultRecord` are frozen dataclasses with `__slots__`. Both support attribute and dict-style access:

```python
r = top50[0]
r.p_value                        # attribute
r["p_value"]                     # mapping-style
r.to_dict()                      # plain dict
hash(r)                          # default frozen-dataclass hash; usable in sets
```

`ResultSet[TRecord]` is iterable, sized, indexable, and converts to pandas and Polars (see below):

```python
import pandas as pd                                           # only for the type

records: ResultSet[GwasResultRecord] = gwas.results.take(100)
df: pd.DataFrame = records.to_pandas()
```

## Metadata

`gwas.metadata` returns typed dataclass trees per run:

```python
gwas.metadata.list_files()                # list[str] of JSONL paths

meta = gwas.metadata.get(run_id="abc123uuid")   # GwasRunMetadata
meta.run_id
meta.tool_version
meta.status
meta.analysis_specific.sample_sets
meta.resource_profile.mem_resident_max_gib     # envelope field, when profiled
meta.to_dict()                                 # round-trips back to JSON dict
```

Analysis fields live on `analysis_specific`. The same `metadata.get(run_id)` call works for WGR, meta, pheno-assoc, LD, pairwise MR, PCA, pca-project, GRM, variant-qc, and gwas-conditional. Prefixes and results classes are in `.claude/skills/loading-empiroar-results/SKILL.md`.

Iterate every run's metadata:

```python
for meta in gwas.metadata.to_records():
    print(meta.run_id, meta.status)
```

A pandas DataFrame across every metadata file (union-schema promotion handles cross-version drift — older runs with missing fields get null):

```python
metadata_df = gwas.metadata.to_pandas()
```

`MetadataAccessor` does not have `.filter()`; query the materialized DataFrame directly when you need that.

## Logs

```python
gwas.logs.list_files()                    # list[str]
text = gwas.logs.read(run_id="abc123uuid") # whole file
for line in gwas.logs.iter_lines(run_id="abc123uuid"):
    if "ERROR" in line:
        ...
```

The accessor locates the single listed file ending in
`_run__{run_id}.log` (the production layout); the legacy `{run_id}.log` name
remains a fallback for older outputs, and more than one match raises
`ValueError`. `iter_lines` streams through the shared
`empiroar.results.RunLogReader` — the same reader workflows use — so a large
or growing log is never loaded whole:

```python
from empiroar.results import RunLogLocation, RunLogReader

reader = RunLogReader(
    RunLogLocation.from_uri("/data/out/logs/gwas_run__abc123uuid.log")
)
for line in reader.snapshot(tail=200):    # bounded last-N scan, then stop
    ...
for line in reader.follow(is_terminal=lambda: False, timeout=600):
    ...                                    # streams until terminal and drained
```

The reader handles contiguous segmented parts and the final-object
transition without loss or duplication, supports local growing files, and
bounds every wait; see
[the workflows usage guide](../../../docs/user-guide/python-api/empiroar-workflows/usage.md#read-run-logs)
for the workflow-side surface (`get_logs`, `follow_logs`, `print_logs`,
`display_logs`, `download_logs`).

Logs are file-level, not row-level. There is no `Filter` chain or DataFrame integration on logs.

## DataFrame integrations

Conversions are instance methods. `ResultsAccessor` (including filtered and
sorted views) has `to_pandas`, `to_polars` and `to_pyspark`; `MetadataAccessor`
and `ResultSet` have `to_pandas` and `to_polars` only. `LogsAccessor` has none.

### `to_pandas`

```python
# Whole result table, filtered and sorted.
df = gwas.results.filter(phenotypes("phen_height")).sort("p_value").to_pandas()

# A bounded sample.
df = gwas.results.filter(phenotypes("phen_height")).to_pandas(limit=10_000)

# Already-materialized records.
df = gwas.results.take(100).to_pandas()

# Metadata across all runs.
df = gwas.metadata.to_pandas()

# Forward pyarrow.Table.to_pandas options.
df = gwas.results.filter(phenotypes("phen_height")).to_pandas(
    self_destruct=True,          # opt in; no option is set by default
    types_mapper=pd.ArrowDtype,  # backed by Arrow extension dtypes
)
```

`to_pandas(limit=None, **pandas_options)` materializes through Arrow: there is
no implicit row limit and no count preflight, so bound large selections with a
filter or `limit=`. There is no `filter=` argument; filtering goes through the
accessor chain.

### `to_polars`

`to_polars()` and `to_polars(lazy=True)` return a `pl.LazyFrame`;
`to_polars(lazy=False)` returns an eager `pl.DataFrame` through Arrow
materialization. The return type is checked statically: `lazy=True` (or omitted)
is `LazyFrame`, `lazy=False` is `DataFrame`, and a runtime `bool` is the union.

```python
lf = gwas.results.filter(chroms("1", "2")).to_polars()                   # parquet scan
lf = gwas.results.filter(phenotypes("phen1")).sort("p_value").to_polars()  # sort on LazyFrame
lf = gwas.results.to_polars(limit=1_000, rechunk=False)                  # scan_parquet options
df = gwas.results.filter(phenotypes("phen_height")).to_polars(lazy=False, limit=10_000)
df = gwas.metadata.to_polars(lazy=False)
```

A results accessor scans its parquet files directly, so the lazy path does not
build an Arrow table. `MetadataAccessor` and `ResultSet` only have Arrow
materialization: their lazy mode materializes first and wraps the result, which
is lazy in API only. Scan options (the `polars.scan_parquet` keyword arguments)
apply only to the lazy parquet scan on a results accessor. The Arrow fallback
ignores them, and `lazy=False` (which always reads through Arrow) rejects them
with `TypeError` rather than silently dropping them.

Accessor filters provide partition pruning only; they are not translated into
row predicates. Re-apply any non-partition predicate with `.filter(...)` on the
returned frame. `limit=` is applied before that predicate; to cap the matching
rows, omit `limit=` and call `.head(n)` after filtering (`df.limit(n)` for Spark).

The lazy scan returns the same frame as the Arrow path for the same accessor:
the dataset schema's column order (partition columns are not moved to the end),
its dtypes, partition columns typed by the schema (`chrom=1` stays a string, not
an integer), a partition written with the Hive null sentinel as null, and files
from an older run that lack a column read as nulls. A sort places NaN and then
nulls last in both directions, and rows (including ties in a sort) come in the
same order, as on the Arrow path. Differences that
remain:

- File dtypes may differ from the schema only by widening an integer or changing
  float precision; any other mismatch (for example `int64` into a `uint32`
  column) raises `SchemaError` at `collect()`. Pass `cast_options=` to change
  that. Options you pass (`cast_options`, `missing_columns`, `extra_columns`)
  replace the defaults.
- Remote paths (`s3://`, `gs://`) are read by Polars with its own credential
  resolution, not through the filesystem the accessor was opened with. Pass
  `storage_options=` or `credential_provider=` when the environment's default
  credentials are not the ones the accessor used.
- `schema`, `hive_schema` and `hive_partitioning` are derived from the dataset
  schema and rejected as scan options (`TypeError`).

### `to_pyspark`

Install with `pip install empiroar[pyspark]`. PySpark reads filesystem-backed
results accessors directly; `ResultSet` and `MetadataAccessor` have no
`to_pyspark` (use `to_pandas()` with `spark.createDataFrame`). The returned lazy
DataFrame belongs to the session you pass in (`df.sparkSession is spark`); no
derived session is created.

empiroar writes every float column with BYTE_STREAM_SPLIT encoding, which
Spark's vectorized parquet reader cannot decode, and Hive partition columns as
Utf8 strings, which Spark's default partition type inference would re-type as
integers. The session that executes the lazy DataFrame must therefore set the
entries of `empiroar.core.ext.pyspark.REQUIRED_SPARK_CONFS`; `to_pyspark`
validates this and raises `ValueError` naming each offending conf if not. Pass
your own session, or omit `spark` to use `get_spark_session()`. As with Polars,
accessor filters only prune partitions: re-apply other predicates with
`df.filter(...)`.

```python
from empiroar.core.ext.pyspark import get_spark_session

spark = get_spark_session()
sdf = gwas.results.filter(phenotypes("phen_height")).sort("p_value").to_pyspark(
    spark,
    limit=10_000,
)
# spark defaults to get_spark_session() when omitted:
sdf = gwas.results.filter(phenotypes("phen_height")).sort("p_value").to_pyspark()
```

`get_spark_session()` builds a session with the required confs via
`SparkSession.builder.config(...).getOrCreate()`. Note that only one SparkSession
may exist per JVM: `getOrCreate()` against a pre-existing session applies those
confs to that session and returns the same object, so `get_spark_session()`
mutates an existing session's confs when one is already active — build and pass
your own session when you need `master`, an app name, connectors, or cloud
credentials.

## Plots (`empiroar[viz]`)

QQ plots with genomic-control lambdas and Manhattan plots for one phenotype in
one sample set. In a notebook, leaving the call as the last expression renders
the figure with a summary table underneath; nothing is registered with pyplot.

```python
from empiroar.results import phenotypes, sample_sets
from empiroar.integrations.viz.qq import qq_plot
from empiroar.integrations.viz.manhattan import manhattan_plot
from empiroar.integrations.viz.lambdas import gc_lambda

res = gwas.results.filter(phenotypes("phen_height") & sample_sets("EUR"))

qq = qq_plot(res, maf_bins=(0.001, 0.01, 0.05))
qq.lambdas.lambda_gc()                      # median lambda, all variants
qq.lambdas.lambda_gc(0.01, "MAF 1%-5%")     # one stratum, one quantile
qq.lambdas.to_dicts()                       # rows for a DataFrame

man = manhattan_plot(res, annotate_top=10, significance=5e-8, suggestive=1e-5)
man.top_hits                                # tuple[TopHit, ...]

gc_lambda(res, quantiles=(0.5, 0.1, 0.01, 0.001))   # numbers only, no figure
qq_plot(res.take(10_000))                            # ResultSet falls back through Arrow

import matplotlib.pyplot as plt
fig, (left, right) = plt.subplots(1, 2, figsize=(16, 5), width_ratios=(1, 3))
qq_plot(res, ax=left)
manhattan_plot(res, ax=right)
```

Install with `pip install empiroar[viz]`.

## Composing across results objects

Filters and sort specs are values, so the same query can be applied across runs:

```python
height_top10 = lambda res: (
    res.filter(phenotypes("phen_height")).sort("p_value").take(10, streaming=False)
)

dfs = {
    label: height_top10(GwasResults.from_path(path)).to_pandas()
    for label, path in runs.items()
}
```

## Engine injection (tests / advanced wiring)

Engines are public, importable, injectable. Default construction goes through `from_path` / `from_run`; the constructor accepts pre-built engine instances for tests or alternate backends.

```python
from empiroar.results import GwasResults
from empiroar.results.location import result_location_from_path
from empiroar.results.engines.arrow import ArrowParquetResultsEngine, JsonlMetadataEngine
from empiroar.results.engines.logs import FilesystemLogsEngine

location = result_location_from_path("/scratch/runs/2026-05-14-pilot")

gwas = GwasResults(
    location,
    results_engine=ArrowParquetResultsEngine(location),
    metadata_engine=JsonlMetadataEngine(location, run_prefix="gwas_run__"),
    logs_engine=FilesystemLogsEngine(location),
)
```

For the common case of "I just want defaults," use `GwasResults.from_path(...)` or `GwasResults.from_run(...)` — engine kwargs default to `None`, which selects the default Arrow / JSONL / filesystem engines under the hood.

For tests, swap any engine for an in-memory fake that satisfies the same `Protocol`:

```python
class FakeResultsEngine:
    def __init__(self, table: pa.Table) -> None: ...
    @property
    def schema(self) -> pa.Schema: ...
    def list_files(self, filter=None): return ["mem://table"]
    def partitions(self, filter=None): return [{}]
    def count_rows(self, filter=None): return self._table.num_rows
    def to_arrow_table(self, filter=None, sort=None, limit=None): ...
    def to_arrow_batches(self, filter=None, batch_size=None, limit=None): ...

gwas = GwasResults(location, results_engine=FakeResultsEngine(my_table))
```

Translators are not part of the swap seam — they are wired internally by `GwasResults` / `WgrResults` based on command kind. A test fake `ResultsEngine` continues to be paired with the real `GwasRecordTranslator`, so the typed record output is exercised end-to-end.

## Patterns that raise at runtime or type-check time

```python
# 1. Two filters on one accessor. Combine with and_(...) / or_(...).
gwas.results.filter(a).filter(b)   # TypeError: already has a filter

# 2. Two sorts on one accessor. Pass all sort columns at once.
gwas.results.sort("p_value").sort("maf")   # TypeError: already has a sort

# 3. Cross-command from_run (pyright error).
WgrResults.from_run(config.run())  # config: GwasConfig
#                  ^^^^^^^^^^^^ argument is RunHandle[GwasConfig, GwasResults],
#                                                     expected RunHandle[WgrConfig, WgrResults]

# 4. Dataframe conversion on a source that has none (pyright error).
gwas.logs.to_pandas()
#         ^^^^^^^^^ LogsAccessor has no to_pandas
```

## Pitfalls (runtime)

```python
# Empty filter input.
phenotypes()                                  # ValueError

# Filter on a column the schema doesn't know.
gwas.results.filter(some_filter_referring_to_unknown_col).count_rows()
# raises EmpiroarFilterColumnNotFoundError(column, available_columns)

# count_rows with row-level predicates is not O(metadata).
gwas.results.filter(p_value_below(1e-8)).count_rows()   # falls back to a scan
# (p_value_below is a future helper; see Deferred decisions in architecture.md.)

# Sort + streaming: order is undefined until you materialize.
rows = list(gwas.results.sort("p_value").to_records(limit=100))   # not sorted
rows = list(gwas.results.sort("p_value").to_records(limit=100, streaming=False))  # sorted

# Mutating an accessor after construction.
gwas.results._filter = None   # TypeError: ResultsAccessor is frozen
```

## Forward references — what is *not* shipped yet

The following appear in `architecture.md` for completeness but are not implemented yet:

- `accessor.show()` — pretty-print to stdout. Defined on the architecture surface; **planned for iter 2**.
- `to_csv`, `to_parquet` — output writers. Future work.
- `MetadataAccessor.filter(...)` — richer query DSL on metadata. Future work.
- `run_ids(*ids)` filter helper for **results** — deferred indefinitely (no `run_id` provenance in the parquet output).
- Row-level filter helpers (`p.lt(threshold)`, `maf.gt(...)`) — added on demand.
- Daft / Ray integrations — separate per-library additions. Polars ships as `empiroar[polars]` (`to_polars`); PySpark ships as `empiroar[pyspark]` (`to_pyspark`, above).
- AST-based `Filter` — coupled to the addition of a second engine; user-facing helpers stay stable across the change.
- Azure filesystems — future work. Local, GCS, and S3 are implemented (`ResultStorage.from_local` / `from_gcs` / `from_s3`).

When these land, the examples above keep working unchanged — the additions are new methods or new integration packages, not changes to existing signatures.
