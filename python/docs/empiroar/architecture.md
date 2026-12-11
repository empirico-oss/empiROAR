# Python bindings architecture

This document describes the **target architecture** for the Python bindings that wrap the `empiroar` Rust crate. It is the long-term reference; the shipped surface may cover a subset of it.

Companion documents:
- `filter-language.md` — the `Filter` type, helpers, compilation, and the representation change.
- `integrations-protocol.md` — protocols and packaging for dataframe integrations.

## Goals

The Python package serves two audiences:
1. Users who want to **run** Empiroar operations (`config.run()`, or the workflow executor for scheduled multi-step runs) and **read back** the results / metadata / logs they produce.
2. Users who want to **analyze** results from existing Empiroar output directories.

Most users want a typed, predictable, ergonomic API that hides filesystem and engine details, with cheap escape hatches into Arrow / pyarrow / dataframes when needed.

## Core principles

1. **Small public surface.** Most users should only need: a results object (`GwasResults` / `WgrResults`), its `.results` / `.metadata` / `.logs` accessors, the `Filter` helpers, and optional `to_pandas` / `to_polars` / etc. functions from integration packages.
2. **Lazy and chainable.** Read-side accessors are immutable; chaining `filter` → `sort` → action returns new objects. Nothing reads disk until an action is invoked.
3. **Engines are swappable but not surfaced.** Engines implement narrow protocols. They are public Python classes (importable, injectable, testable) but never appear in headline tutorials.
4. **Filters are opaque.** Public APIs accept and produce a `Filter` value object; raw `pyarrow.dataset.Expression` never crosses the user-facing boundary.
5. **Integrations are separate wheels with no engine imports.** They depend on the core `empiroar` package and protocols, and are pulled in via `empiroar[<lib>]` extras.
6. **Predictable construction.** Objects that look alike are constructed alike: every results-side object resolves through `ResultLocation`; every accessor pair (results / metadata / logs) is built by composing an engine with a translator; every typed result row goes through one of `GwasResultRecord` / `WgrResultRecord` and the generic `ResultSet[TRecord]`.
7. **No leakage of low-level types.** `pyarrow.Table`, `pyarrow.dataset.Dataset`, and `pyarrow.dataset.Expression` are implementation details of the Arrow engine. They appear on engines, never on accessors' user-facing surface.
8. **Results are immutable.** Prefer user-facing representations of real results read from disk that are immutable (frozen dataclasses with `__slots__`).

## Layered model

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Results objects:   GwasResults       WgrResults                        │
│                     (command-typed; wire engine + translator pair)      │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │  .results   .metadata   .logs
┌──────────────────────────▼──────────────────────────────────────────────┐
│  Accessors (lazy, chainable, generic over TRecord / TMetadata)          │
│   ResultsAccessor[TRecord]  (optional filter + sort on one immutable view) │
│   MetadataAccessor[TMetadata]                                           │
│   LogsAccessor                                                          │
│   compose:  Engine (record-agnostic IO)                                 │
│           + Translator (operation-specific Arrow→typed)                 │
└────────────┬────────────────────────────────┬───────────────────────────┘
             │ pyarrow batches/tables         │ typed records / metadata
┌────────────▼─────────────────┐  ┌───────────▼────────────────────┐
│  Engines (record-agnostic)   │  │  Translators (operation-typed) │
│   ResultsEngine              │  │   RecordTranslator[TRecord]    │
│   MetadataEngine             │  │   MetadataTranslator[TMetadata]│
│   LogsEngine                 │  │                                │
│  Iter-1 concrete:            │  │  Concrete:                     │
│   ArrowParquetResultsEngine  │  │   GwasRecordTranslator         │
│   JsonlMetadataEngine        │  │   WgrRecordTranslator          │
│   FilesystemLogsEngine       │  │   GwasMetadataTranslator       │
│                              │  │   WgrMetadataTranslator        │
└────────────┬─────────────────┘  └────────────────────────────────┘
             │  ResultLocation
┌────────────▼────────────────────────────────────────────────────────────┐
│  IO / Location: ResultLocation, ResultStorage (local + GCS + S3)        │
│  Filter algebra (filter-language.md)                                    │
└─────────────────────────────────────────────────────────────────────────┘

           Dataframe conversions (instance methods, optional libraries):

  ResultsAccessor / MetadataAccessor / ResultSet  →  .to_pandas(limit=None, **kwargs)
                                                     .to_polars(limit=None, lazy=True, **scan_options)
  ResultsAccessor                                 →  .to_pyspark(spark=None, *, limit=None, ...)

                Out-of-tree (separate wheels):

  empiroar.integrations.viz     →  qq_plot / manhattan_plot / gc_lambda
  empiroar.integrations.daft    →  to_daft(source, **kwargs)         (future)
```

## Module layout

```
python/
  empiroar/                           ← core wheel
    __init__.py
    logs.py                           ← get_logger (Python level resolved per call
                                         through the settings resolver; EMPIROAR_LOG_LEVEL
                                         is one tier)
    settings.py                       ← SETTINGS (streaming warnings, verbose flag)
    runs.py                           ← conditional GWAS wrappers (run_gwas_conditional, ...);
                                         every other tool runs through config.run()
    results/
      __init__.py
      results.py                      ← GwasResults, WgrResults, _BaseAnalysisResults
      location.py                     ← ResultLocation, result_location_from_path
      filesystem.py                   ← ResultStorage (obstore listing + PyArrow I/O)
      filters.py                      ← Filter, helpers (phenotypes, chroms, and_/or_/not_)
      sort.py                         ← Sort value object
      records/
        results.py                    ← GwasResultRecord, WgrResultRecord, ResultSet[TRecord]
        metadata.py                   ← GwasRunMetadata, WgrRunMetadata (+ ResourceProfile, …)
      accessors/
        results.py                    ← ResultsAccessor (generic)
        metadata.py                   ← MetadataAccessor[TMetadata]
        logs.py                       ← LogsAccessor
      engines/
        protocols.py                  ← ResultsEngine, MetadataEngine, LogsEngine
        arrow.py                      ← ArrowParquetResultsEngine, JsonlMetadataEngine
        logs.py                       ← FilesystemLogsEngine
      translators/
        protocols.py                  ← RecordTranslator, MetadataTranslator
        results.py                    ← GwasRecordTranslator, WgrRecordTranslator
        metadata.py                   ← GwasMetadataTranslator, WgrMetadataTranslator
      integration_protocols.py        ← SupportsArrowMaterialization, SupportsArrowDatasetHandoff, SupportsFilesystemHandoff
      _dataframes.py                  ← ArrowDataFrameConversions (to_pandas, to_polars: all three sources)
                                        and FilesystemDataFrameConversions (to_pyspark: ResultsAccessor only)
      exceptions.py
    core/ext/
      pandas.py, polars.py            ← conversion functions behind to_pandas / to_polars
      pyspark.py                      ← REQUIRED_SPARK_CONFS, get_spark_session, reader behind to_pyspark
      optional.py                     ← require_optional_dependency: ImportError naming the extra to install

  empiroar-viz/                       ← separate wheel (workspace member)
    empiroar/integrations/viz/        ← plots; a protocol consumer, not a dataframe conversion
  empiroar-daft/                      ← future
```

Notes:
- The `pandas`, `polars` and `pyspark` extras depend directly on the library. There is no companion wheel; the library is imported only when its conversion is called.
- `empiroar.integrations` is a **PEP 420 namespace package**: no wheel ships an `empiroar/integrations/__init__.py`. CI must enforce this.
- `engines/` is its own subpackage — engine code lives separately from accessor code. Accessors import engine **protocols** but not concrete engine modules unless wiring defaults.

## Results objects: `GwasResults`, `WgrResults`

These are the headline classes. They are constructed from a path or a `RunHandle` and expose three accessor attributes.

```python
from empiroar.results import GwasResults

gwas = GwasResults.from_path("/path/to/gwas/outputs")
gwas.output_path              # str
gwas.results                  # ResultsAccessor
gwas.metadata                 # MetadataAccessor
gwas.logs                     # LogsAccessor
gwas.get_schema()             # pyarrow.Schema (advanced; from the Rust crate via IPC)
```

### Construction

There are two supported public constructors plus optional engine injection:

```python
class GwasResults:
    results: ResultsAccessor[GwasResultRecord]
    metadata: MetadataAccessor[GwasRunMetadata]
    logs: LogsAccessor

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,    # default: ArrowParquetResultsEngine(location)
        metadata_engine: MetadataEngine | None = None,  # default: JsonlMetadataEngine(location, "gwas_run__")
        logs_engine: LogsEngine | None = None,          # default: FilesystemLogsEngine(location)
    ) -> None:
        # Wires the chosen engines with GwasRecordTranslator / GwasMetadataTranslator
        # to build typed accessors. Translators are not part of the swap seam.
        ...

    @classmethod
    def from_path(cls, path: str) -> Self: ...

    @classmethod
    def from_run(cls, handle: RunHandle[GwasConfig, GwasResults]) -> Self: ...
```

- `from_path` resolves the URI to a `ResultLocation` (local, GCS, or S3) and constructs the default Arrow / JSONL / filesystem engines.
- `from_run(handle)` opens the run the typed handle returned by `GwasConfig(...).run()` describes, validating tool identity and delegating to the tool-to-reader table behind `empiroar.results.open_results`. The handle is statically typed as `RunHandle[GwasConfig, GwasResults]`, so passing a WGR handle is a type error.
- The constructor accepts pre-built engine **instances** (`ResultsEngine`, `MetadataEngine`, `LogsEngine`) for tests and advanced wiring. Passing `None` selects the default Arrow / JSONL / filesystem engine. This is the **engine-swap seam** — instance injection only, no registry. Translators are constructed internally by `GwasResults` / `WgrResults` based on command kind and are not part of the swap seam.

### Two classes, one base

`GwasResults` and `WgrResults` differ in:
- the Rust Arrow schema they pull (`_ext.gwas_results_schema_ipc` vs `_ext.wgr_schema_ipc`),
- the metadata file `run_prefix` (`gwas_run__` vs `wgr_run__`),
- the metadata dataclass returned by `metadata.get(...)` (`GwasRunMetadata` vs `WgrRunMetadata`, see "Metadata model" below),
- the result record type returned by `results.to_records(...)` and friends (`GwasResultRecord` vs `WgrResultRecord`),
- the translator pair wired in (`Gwas...Translator` vs `Wgr...Translator`).

A single `_BaseAnalysisResults[TRecord, TMetadata]` carries the shared construction and accessor wiring. The two public classes stay distinct (rather than collapsing into a single `Results[command_kind]` generic) for clarity in tutorials, type signatures, and error messages.

### `Config.run()`, `Tool`, and the typed `RunHandle`

Every generated config class has a `run()` method that executes the config in
process (one analysis at a time, GIL released, cancellable) and returns a
frozen typed `RunHandle`. It dispatches through the `Tool` descriptor the
generated config class carries, which `tool_by_name` also resolves by name; the
descriptor runs one config of exactly that tool's `config_type`:

```python
class Tool[C, R_co]:
    name: str                                  # the clap token of the subcommand
    config_type: type[C]
    def output_path(self, config: C) -> str: ...
    def run(self, config: C) -> RunHandle[C, R_co]: ...


handle = config.run()   # RunHandle[GwasConfig, GwasResults]
```

`RunHandle[C, R_co]` is a frozen native value — not constructible from
Python — carrying `tool`, `config`, `run_id` (the id bound before dispatch:
the config's `run_id`, or a generated one), and `output_path`. A handle carries
identity only: the run's tool-specific information is the persisted v2
metadata envelope, read back through the tool's results reader (see
[Results objects](#results-objects-gwasresults-wgrresults) below) rather
than any handle attribute.
Generic parameterization over the config and
reader types makes `from_run` statically typed: `GwasResults.from_run`
accepts a GWAS handle only, `WgrResults.from_run` accepts a WGR handle only,
and a wrong handle is a type error (and a runtime `TypeError`).

`R_co` — the results reader a tool's output feeds — is bound by a closed
tool-to-reader table behind `empiroar.results.open_results(tool, path)`:
the four roar-writing tools (convert, variant-filter, sample, burden) share
`RoarDataset`. `open_results` binds `pca`, `pca-project`, `grm`, and
`king` to `None`, and every other tool in the table feeds its own reader
class — including `ld-prune` (`LdPruneResults`, whose run-scoped
`partitions()` reads the file-set triples the run's envelope recorded)
and `ld-clump` (`LdClumpResults`, scoped by `for_run`). That `None`
binding is the workflow and `Tool.run` result type, not a claim that no
reader class exists: `PcaResults`, `PcaProjectResults`, and `GrmResults`
load those outputs' run-metadata sidecars through `from_path` /
`from_run`. `king` has no such class. The same table types the workflow
executor's `ToolRun[R]`, so a reader factory and the table cannot
disagree about which reader `open_results` returns.

The conditional GWAS wrappers (`run_gwas_conditional`,
`run_gwas_conditional_loci`) remain their own `empiroar.core` entrypoints;
every other tool runs through `config.run()` or the
`empiroar-workflows` session.

## Accessors

Accessors are the lazy, chainable, engine-agnostic surface that 95% of users interact with. They are immutable. They never expose `pyarrow.Table` / `pyarrow.dataset.*` types in their public method signatures — those only appear on engines.

### `ResultsAccessor`

One generic, **frozen** accessor (`ResultsAccessor[TRecord]`) holds optional filter and sort state. `filter()` and `sort()` return a new accessor with that state set; attribute assignment after construction raises `TypeError`. Inspect stored state via `filter_spec` and `sort_spec`.

```python
class ResultsAccessor[TRecord]:
    # state (read-only)
    @property
    def filter_spec(self) -> Filter | None: ...
    @property
    def sort_spec(self) -> Sort | None: ...

    # introspection (respect stored filter; sort does not affect counts or listings)
    def list_files(self) -> list[str]: ...
    def partitions(self) -> list[dict[str, str]]: ...

    # actions (terminal)
    def count_rows(self) -> int: ...
    def take(
        self, limit: int | None = None, *, streaming: bool = True
    ) -> ResultSet[TRecord]: ...
    def to_records(
        self, limit: int | None = None, *, streaming: bool = True
    ) -> Iterator[TRecord]: ...
    def to_result_sets(
        self,
        limit: int | None = None,
        *,
        streaming: bool = True,
        max_batch_size: int | None = None,
    ) -> Iterator[ResultSet[TRecord]]: ...

    # lazy chaining (each at most once per accessor instance)
    def filter(self, filter: Filter) -> ResultsAccessor[TRecord]: ...
    def sort(
        self, *columns: str, increasing: bool | tuple[bool, ...] = True
    ) -> ResultsAccessor[TRecord]: ...
        # tuple[bool, ...]: per-column ascending/descending flags (length must match columns)
    def show(self) -> None: ...   # pretty-print to stdout; **not implemented until iter 2**

    # integration hook (see integrations-protocol.md) — always materializes via to_arrow_table
    def _empiroar_arrow_table_for_integrations(
        self, limit: int | None = None,
    ) -> pyarrow.Table: ...
```

**Chaining rules:** Each accessor instance holds at most one filter and one sort. Chaining `.filter().filter(...)` or `.sort().sort(...)` raises `TypeError` at runtime — combine predicates with `and_(...)` / `or_(...)` and pass all sort columns in one `sort(...)` call.

**Streaming vs materialization:** Terminal methods default to `streaming=True`, which reads via `ResultsEngine.to_arrow_batches` (filter pushdown only; no full-table materialization). Sort is **not** applied on the streaming path — if `sort_spec` is set and `SETTINGS.warn_on_sorted_streaming` is true (from `EMPIROAR_WARN_ON_SORTED_STREAMING=true` or `EMPIROAR_VERBOSE=true`), a warning is logged and sort is ignored. Pass `streaming=False` to materialize through `to_arrow_table`, which applies both filter and sort before translating batches. `take` unions all streamed or materialized batches into one `ResultSet` via `ResultSet.union`. `to_records` is sugar over `to_result_sets`. `max_batch_size` caps batch size when streaming (engine `batch_size`); when not streaming, it maps to `Table.to_batches(max_chunksize=...)`.

**Integration hook:** `_empiroar_arrow_table_for_integrations` always calls `to_arrow_table` (non-streaming), so pandas and other collect-then-convert integrations see filter, sort, and limit applied consistently regardless of the `streaming` flag on terminal methods.

| Allowed | Notes |
|---|---|
| `accessor.filter(f).sort(...).take(limit)` | Common pipeline; use `streaming=False` for sorted output. |
| `accessor.sort(...).filter(f).take(limit)` | Allowed; filter and sort specs both set. |
| `accessor.filter(f).take(limit)` | Filter only. |
| `accessor.sort(...).take(limit)` | Sort spec set; honored only when `streaming=False`. |
| `accessor.take(limit)` | Neither filter nor sort. |

| Not allowed | Why |
|---|---|
| Chained `.filter().filter(...)` | One filter per accessor; use `and_(...)` / `or_(...)`. |
| Chained `.sort().sort(...)` | One sort per accessor; pass all columns in one call. |

**Pass-through:** `list_files`, `partitions`, and `count_rows` use the stored filter when set (sort does not affect counts or listings). The integration hook materializes with both stored filter and sort via `to_arrow_table`.

### `MetadataAccessor`

```python
class MetadataAccessor[TMetadata]:
    def list_files(self) -> list[str]: ...
    def get(self, run_id: str) -> TMetadata: ...
    def to_records(self) -> Iterator[TMetadata]: ...

    # integration hook
    def _empiroar_arrow_table_for_integrations(
        self, limit: int | None = None,
    ) -> pyarrow.Table: ...
```

`MetadataAccessor` does **not** have `.filter()` in this architecture. The richer filter-by-run-id-or-cpu-max DSL is deferred until there is a concrete user need; if added later, it follows the same `Filter` pattern.

`get(run_id)` returns a typed metadata dataclass — `GwasRunMetadata` for `GwasResults`, `WgrRunMetadata` for `WgrResults`. `to_records()` parses each JSONL file into the corresponding metadata instance and yields them. The integration hook returns the union-schema Arrow table across all metadata files.

### `LogsAccessor`

```python
class LogsAccessor:
    def list_files(self) -> list[str]: ...
    def read(self, run_id: str) -> str: ...
    def iter_lines(self, run_id: str) -> Iterator[str]: ...
```

Logs are file-level, not row-level, so they have no `Filter` chain or integration hook at present. The architectural value of running them through the engine pattern is consistency: every accessor delegates IO to a `LogsEngine` constructed from `ResultLocation`, so adding a future `gs://` log backend or distributed log reader is a small change.

Future work may involve providing filtering and searching capabilities on logs and structured log attributes.

## Engines

Engines do the actual filesystem and decoding work. They are concrete classes that satisfy narrow `Protocol` interfaces, constructed from a `ResultLocation`.

### Protocols

```python
class ResultsEngine(Protocol):
    """Record-agnostic IO over a partitioned parquet results dataset.

    Engines expose pyarrow.Table / pyarrow.RecordBatch only. Conversion to
    typed result records happens in record translators (see "Record translators").
    """

    @property
    def schema(self) -> pyarrow.Schema: ...

    def list_files(self, filter: Filter | None) -> list[str]: ...
    def partitions(self, filter: Filter | None) -> list[dict[str, str]]: ...

    def count_rows(self, filter: Filter | None) -> int: ...
    def to_arrow_table(
        self,
        filter: Filter | None,
        sort: Sort | None,
        limit: int | None = None,
    ) -> pyarrow.Table: ...
    def to_arrow_batches(
        self,
        filter: Filter | None = None,
        batch_size: int | None = None,
        limit: int | None = None,
    ) -> Iterator[pyarrow.RecordBatch]: ...


class MetadataEngine(Protocol):
    """Record-agnostic IO over per-run JSONL metadata files."""

    def list_files(self) -> list[str]: ...
    def get(self, run_id: str) -> dict[str, object]: ...   # raw JSON dict
    def to_records(self) -> Iterator[dict[str, object]]: ...
    def to_arrow_table(self) -> pyarrow.Table: ...


class LogsEngine(Protocol):
    def list_files(self) -> list[str]: ...
    def read(self, run_id: str) -> str: ...
```

Sort is intentionally **not** on `ResultsEngine.to_arrow_batches`. Streaming consumers that need sort must use `to_arrow_table` (accessor `streaming=False`) or sort after collection in the target library.

Engines are the **only** place `pyarrow.Table` / `pyarrow.RecordBatch` / dataset objects appear. Engines do not know about typed record classes or metadata dataclasses; that conversion happens in **translators** (see below). Accessors compose an engine with a translator and expose the typed surface (`Iterator[GwasResultRecord]`, `ResultSet[GwasResultRecord]`, `GwasRunMetadata`, …) to users.

### Concrete engines

- **`ArrowParquetResultsEngine`**
  Hive-partitioned Parquet over a `ResultStorage` (PyArrow filesystem for reads, obstore for recursive listing). Parquet paths come from `ResultStorage.parquet_paths()` — fast object-store listing via `LocalStore` / `GCSStore`, with paths mapped into the PyArrow filesystem namespace before `pyarrow.dataset` is built. Non-result `.parquet` under `metadata/` or `logs/`, and `resource-profile-timeseries.parquet`, are excluded at listing time. Compiles `Filter` to `pyarrow.dataset.Expression` at the boundary. `list_files` / `partitions` tolerate an empty tree (`error_if_no_files=False`); `count_rows` and `to_arrow_table` require at least one parquet file. `to_arrow_table` applies filter, then in-memory `sort_by`, then `limit`. `to_arrow_batches` streams filtered batches with optional `batch_size` and row `limit` (slicing the final batch when needed); sort is not applied here. Schema mismatches during read raise `EmpiroarSchemaMismatchError`.
- **`JsonlMetadataEngine`**
  Lists `metadata/<run_prefix>*.jsonl`, reads them with `pyarrow.json.read_json`, and **promotes to a union schema** when fields drift across runs (missing fields become null). Per-run reads return raw `dict[str, object]`; the metadata translator converts to the command's run-metadata dataclass (`GwasRunMetadata`, `WgrRunMetadata`, and the siblings for meta, LD, PCA, GRM, and the other v1 analyses) at the accessor.
- **`FilesystemLogsEngine`**
  Lists `logs/*.log`, reads them as text. Same `pyarrow.fs` filesystem as everything else.

Engines and `ResultStorage` are stateless aside from the configuration they were built with (filesystem, prefixes, obstore store). Neither caches open file handles nor parquet path lists between calls. Each `parquet_paths()` performs a fresh obstore list. Parquet discovery is delegated to `ResultStorage` instead of PyArrow's recursive `FileSelector` (which is slow on large GCS trees).

## Record translators

Engines speak in `pyarrow.Table` and `pyarrow.RecordBatch` and know nothing about typed record classes. The conversion from Arrow batches and JSONL dicts into typed dataclasses lives in **translators** — operation-specific objects an accessor composes with the engine.

```python
class RecordTranslator[TRecord](Protocol):
    """Convert pyarrow.RecordBatch instances into typed result records."""
    def translate_batch(self, batch: pyarrow.RecordBatch) -> Iterator[TRecord]: ...


class MetadataTranslator[TMetadata](Protocol):
    """Convert per-run metadata JSON objects into typed metadata dataclasses."""
    def translate(self, raw: dict[str, object]) -> TMetadata: ...
```

Concrete translators ship for each command kind:
- `GwasRecordTranslator` / `WgrRecordTranslator` — produce `GwasResultRecord` / `WgrResultRecord` from `pyarrow.RecordBatch`.
- `GwasMetadataTranslator` / `WgrMetadataTranslator` — produce `GwasRunMetadata` / `WgrRunMetadata` from parsed JSONL dicts.

Translators are constructed from a schema and cache column-to-field bindings once; they are stateless thereafter. "Schema" means different things for the two translator families:

- **Record translators** take a `pyarrow.Schema` at construction — the same schema the Rust crate exposes via `gwas_results_schema_ipc` / `wgr_schema_ipc`. The translator caches a mapping from Arrow column name to the corresponding `GwasResultRecord` / `WgrResultRecord` field.
- **Metadata translators** take the target dataclass type (`GwasRunMetadata` / `WgrRunMetadata`) at construction. The translator caches a mapping from JSONL key to dataclass field. The dataclass tree itself is hand-written from the OpenAPI specs in `crates/empiroar/schemas/`. Future direction: move generation to the Rust side, where the metadata schemas are defined inside the `empiroar` crate, and have the pyo3 layer expose them the way it exposes Arrow schemas today.

Translators are wired internally by `GwasResults` / `WgrResults` based on command kind; users do not interact with translators directly. Engine swap (instance injection) and translator wiring are independent concerns: a test can substitute an in-memory `ResultsEngine` while the real translator continues to produce real records.

## Records and result sets

```python
@dataclass(frozen=True, slots=True)
class GwasResultRecord:
    """One row of GWAS results. Hand-written to match the GWAS Arrow schema in Rust."""
    # one field per column from gwas_results_schema
    def to_dict(self) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class WgrResultRecord:
    """One row of WGR results. Hand-written to match the WGR Arrow schema in Rust."""
    # one field per column from make_wgr_schema
    def to_dict(self) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class ResultSet[TRecord]:
    records: list[TRecord]

    def __iter__(self) -> Iterator[TRecord]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> TRecord: ...
    def __getitem__(self, index: slice) -> list[TRecord]: ...
    def count_rows(self) -> int: ...
    def to_dicts(self) -> list[dict[str, object]]: ...

    # integration hook (so result_set.to_pandas() works)
    def _empiroar_arrow_table_for_integrations(
        self, limit: int | None = None,
    ) -> pyarrow.Table: ...
```

**Separate record classes.** GWAS and WGR results have distinct schemas, so they have distinct record classes. Both are frozen dataclasses with `__slots__`; both support attribute access (`record.p_value`) and dict-style access (`record["p_value"]`) via a `Mapping`-flavored `__getitem__`. `frozen=True` derives the default `__hash__` from the field tuple, which is enough for in-process set / dedup use cases.

**Shared shape, no shared Protocol.** `GwasResultRecord` and `WgrResultRecord` both ship `to_dict()` (and the dict-style `__getitem__` above), but the design deliberately does **not** introduce a `ResultRecord` `Protocol` over them — no shared analytics behavior justifies it yet. If a real abstraction emerges (e.g. a helper that needs to consume any record kind), the Protocol can be added at that point without changing the existing concrete classes.

**Generic `ResultSet[TRecord]`.** A single generic `ResultSet` parameterized by record type lets `gwas.results.take(50)` return `ResultSet[GwasResultRecord]` while `wgr.results.take(50)` returns `ResultSet[WgrResultRecord]`. Slicing returns a plain `list[TRecord]`; promote back to a `ResultSet` explicitly if needed.

**Hand-written record classes.** `GwasResultRecord` and `WgrResultRecord` are checked-in frozen dataclasses whose fields mirror the Arrow schemas defined in Rust (`gwas_results_schema`, `make_wgr_schema`). No runtime codegen from IPC bytes; CI compares Python fields to Rust to catch drift. Hand-written `.pyi` stubs give pyright static field types.

**Future possibility.** Move record types and construction into the pyo3 / Rust layer (single source of truth, tighter alignment, possible zero-copy), as `python-design-goals.md` notes.

## Metadata model

Each v1 analysis has a typed dataclass tree for its JSONL sidecar. The document is a schema-version-2 envelope: identity fields (`run_id`, `status`, `description`, `tags`, `machine_info`) sit on the outside, and the analysis payload sits on `analysis_specific`. `GwasRunMetadata.analysis_specific.sample_sets` is the GWAS sample-set list. The same nest holds for WGR, meta, pheno-assoc, LD, pairwise MR, PCA, pca-project, GRM, variant-qc, and gwas-conditional. Nested objects from the OpenAPI spec (resource profile summaries, sample counts) are themselves dataclasses with `.to_dict()` methods. **Required vs optional fields follow the OpenAPI spec** (`| None` where the schema allows omission).

`metadata.get(run_id)` returns that dataclass. Prefixes and results classes are listed in `.claude/skills/loading-empiroar-results/SKILL.md`. Convert, variant-filter, sample, and burden write roar `metadata.json`, loaded by `RoarDataset`, not this envelope. KING has no v2 sidecar.

The source of truth is the OpenAPI specs in `crates/empiroar/schemas/`. The Python tree is hand-written from those specs — no codegen step yet. Drift is caught by CI comparing dataclass fields to the OpenAPI definitions and by JSONL round-trip tests on fixtures. Future direction: move metadata schema definition (and dataclass / Arrow generation) into the Rust `empiroar` crate, mirroring `gwas_results_schema_ipc` for results.

Helper-query DSL on metadata (`get_phenotype_sample_counts(...)`, `n_less_than(...)`, filter-by-CPU, etc.) is deferred. The shape of these helpers in `python-design-goals.md` is good but should be added when there is a concrete user request, on top of the typed dataclass tree.

## Filters

See `filter-language.md` for the full spec. Summary:

- **Public type:** `Filter` (opaque value object).
- **Helpers:** `phenotypes(*ids)`, `chroms(*chroms)`, `sample_sets(*ids)`, `and_`, `or_`, `not_`. `run_ids(*ids)` and row-level helpers are deferred (see "Deferred decisions").
- **Current implementation:** thin opaque wrapper around `pyarrow.dataset.Expression`. Public helpers return `Filter`, never raw expressions.
- **Long-term:** `Filter` becomes an engine-agnostic AST; each engine has a compiler. The contract change is acknowledged and isolated to `filters.py` and engine compilers; user-facing helper signatures stay stable.

## Sort

```python
@dataclass(frozen=True, slots=True)
class Sort:
    columns: tuple[str, ...]
    increasing: bool | tuple[bool, ...]   # bool: same direction for all columns
                                          # tuple: per-column flags (length must match columns)

    def to_pa_sort_keys(self) -> list[tuple[str, str]]:
        """Render as pyarrow sort keys: [(name, "ascending"|"descending"), ...]."""
        ...

# constructed via accessor.sort(*columns, increasing=...); not exposed in user code paths
```

Sort is a value object. On the materialized path, `ArrowParquetResultsEngine.to_arrow_table` applies it after filter pushdown via `pyarrow.Table.sort_by(sort.to_pa_sort_keys())`. The streaming path (`to_arrow_batches` / accessor `streaming=True`) does not apply sort. Distributed engines (future) will apply sort natively on their own scan paths.

## Runtime settings

`empiroar.core.settings.SETTINGS` keeps import-time environment reads only for
its own toggles; the process Python level is **not** frozen at import —
`empiroar.core.logs.get_logger` resolves it per call through the settings
resolver (the same layering as the run preflights):

| Input | Effect |
|---|---|
| `get_logger(log_level=...)` | Per-call override; skips the snapshot entirely (strict historic grammar, `ValueError` on invalid names). |
| `configure_process_settings(log_level=...)` | Explicit process selection (highest snapshot tier); updates existing process-managed Python loggers. |
| `EMPIROAR_LOG_LEVEL` | Environment tier of the shared `logging.level`. |
| YAML `logging.level` | Document tier of the selected settings document. |
| (none of the above) | Default `INFO`. |

The shared level accepts case-insensitive `OFF`, `ERROR`, `WARN`/`WARNING`,
`INFO`, `DEBUG`, `TRACE`, and `CRITICAL`/`FATAL`. Python maps `TRACE` to
`DEBUG`; Rust maps `CRITICAL` to `error`. `OFF` suppresses empiroar-managed
Python loggers without disabling application logging globally. `NOTSET` is
valid only for `get_logger(log_level="NOTSET")`. Explicit per-logger choices
survive later process configuration.

Migrate `rust_level=`/`python_level=` kwargs to `log_level=`, and YAML
`logging.rust_level`/`logging.python_level` to `logging.level`. The old kwargs
and YAML keys are rejected. `EMPIROAR_RUST_LOG`, `RUST_LOG`, `LOG_FORMAT`, and
`LOG_TARGET` are ignored; use `EMPIROAR_LOG_LEVEL`, `EMPIROAR_LOG_FORMAT`, and
`EMPIROAR_LOG_TARGET`. Snapshots expose only sourced `logging.level`, with no
per-language fields or legacy warnings.

| Variable | Effect |
|---|---|
| `EMPIROAR_VERBOSE` | When `true`, enables verbose behavior including `warn_on_sorted_streaming`. |
| `EMPIROAR_WARN_ON_SORTED_STREAMING` | When `true` (or when verbose), log a warning if a sorted accessor uses streaming terminal methods. |

These are library-internal toggles; most users do not need to set them.

## Locations and storage

`result_location_from_path` parses the output URI via `extract_filesystem_spec` (Rust), builds a `ResultStorage`, and attaches the command schema (IPC bytes from pyo3).

```python
@dataclass(frozen=True, slots=True)
class ResultLocation:
    output_path: str         # original URI (e.g. "gs://bucket/path" or "/local/path")
    storage: ResultStorage
    schema: pyarrow.Schema

    @property
    def filesystem(self) -> pyarrow.fs.FileSystem: ...  # delegates to storage

    @property
    def root_prefix(self) -> str: ...                    # delegates to storage
```

`ResultStorage` is the single object that knows how to **list** and **read** an empiroar output tree. Listing and reading intentionally use different backends:

| Concern | Backend | Used for |
|---|---|---|
| Recursive object listing | obstore `LocalStore` / `GCSStore` | `iter_objects()`, `parquet_paths()` |
| Parquet scan, metadata JSONL, logs | `pyarrow.fs.FileSystem` | `pyarrow.dataset`, `open_input_file` |

On GCS, reads still go through `PyFileSystem(FSSpecHandler(FsspecStore("gs", ...)))` so PyArrow dataset APIs work unchanged. Listing uses native `GCSStore.list` because recursive PyArrow/fsspec directory walks are too slow on large hive layouts.

`ResultStorage` factory methods:

- **`ResultStorage.create(spec)`** — dispatch from `_FilesystemSpec` (`extract_filesystem_spec`)
- **`ResultStorage.from_local(root_prefix)`** — local output directory
- **`ResultStorage.from_gcs(bucket=..., root_prefix=..., client_options=...)`** — GCS bucket + prefix (no bucket in obstore list keys; paths are mapped to `bucket/...` for PyArrow)
- **`ResultStorage.from_s3(bucket=..., root_prefix=..., client_options=...)`** — S3 bucket + prefix; shares the remote wiring with `from_gcs` via `_from_remote` and resolves credentials from the ambient AWS chain

`ArrowParquetResultsEngine` holds `storage: ResultStorage` and passes explicit parquet paths into `pyarrow.dataset`. `JsonlMetadataEngine` and `FilesystemLogsEngine` still take `filesystem` + `root_prefix` from `ResultLocation` properties and use shallow, non-recursive PyArrow listing on `metadata/` and `logs/`.

`ResultStorage.create` supports `local`, `gcs`, and `s3`. Each backend exposes a `uri_prefix` (`None` / `gs://` / `s3://`) so integrations qualify bucket-relative paths without re-inferring the scheme. Azure remains future work; it slots in as an additional `from_*` constructor without changing `ResultLocation` or accessor shapes.

### Run-log reading

`empiroar.results.run_logs` owns the run-log read side (`RunLogReader`,
`RunLogLocation`, `LogAvailability`, `LogStatus`), shared by
`FilesystemLogsEngine` and by the workflow viewers. The reader consumes the
writer's layout without re-deriving it — `RunLogLocation` is resolved by the
native `resolve_run_log_location` (cloud parts prefix ``{final}.d/``,
publish-to-final transition) or built from an explicit override URI — and
reads through a dedicated *bounded logs store*: the same `ResultStorage`
constructors with tightened per-attempt timeouts, retries disabled, and the
deadline-aware retry loop the reader owns. `FilesystemLogsEngine.open_reader`
resolves the single listed file ending in `_run__{run_id}.log` (legacy
`{run_id}.log` fallback), and `LogsAccessor.iter_lines` streams through the
reader rather than `read().splitlines()`, so large logs are never loaded
whole. See [Logs](usage-examples.md#logs) for usage.

## Integration protocols

See `integrations-protocol.md` for the full spec. Summary:

- Three protocols, defined in core:
  - **`SupportsArrowMaterialization`** — implemented by `ResultsAccessor` and friends, `MetadataAccessor`, and `ResultSet`. Hook `_empiroar_arrow_table_for_integrations(limit=None)` returns `pyarrow.Table`. Used by `to_pandas`, eager `to_polars`, and any other "collect then convert" library.
  - **`SupportsArrowDatasetHandoff`** — implemented by `ResultsAccessor` (parquet-backed engines only). Hook `_empiroar_dataset_handoff_for_integrations()` returns `EmpiroarArrowDatasetHandoff` (underlying `pyarrow.dataset.Dataset`, compiled filter, accessor sort). Used by lazy `to_polars` and similar lazy scan integrations. `ArrowParquetResultsEngine.dataset` is the public view of `_dataset()`.
  - **`SupportsFilesystemHandoff`** — implemented by results accessors (not `MetadataAccessor` / `LogsAccessor` / `ResultSet`). Hook returns `EmpiroarFilesystemHandoff` (filesystem, root prefix, parquet file list, compiled `pyarrow.dataset.Expression`, `Sort | None`, limit). Shipped consumer: `ResultsAccessor.to_pyspark`. Daft and Ray Data are not shipped.
- **`SupportsArrowDatasetHandoff`** is implemented for lazy Polars. `SupportsFilesystemHandoff` is consumed by the shipped PySpark integration, not types-only.

## Deferred decisions

These are intentionally out of scope at the architectural level.

- **`ResultStorage` parquet path cache.** Currently every `parquet_paths()` call performs a fresh obstore list. A follow-on may memoize the filtered parquet path list on `ResultStorage` to avoid repeated walks when an engine builds a dataset multiple times in one session (e.g. `count_rows` then `to_arrow_table`). That design needs an explicit **`refresh()`** (or similar) so callers can invalidate the cache when the output directory changes under them, and may **eagerly list at construction** (`create` / `from_local` / `from_gcs`) so the first accessor action does not pay listing latency alone. Until then, `ResultStorage` stays stateless aside from connection configuration.
- **Output writers.** `to_csv`, `to_parquet`, and similar terminal actions on the accessor chain are follow-on work.
- **`run_ids(*ids)` filter helper for results.** The current parquet output has no `run_id` provenance (not a partition key, not a column), so this helper cannot be implemented at present. Reconsider if `run_id` is added to the output layout.
- **Row-level filter helpers.** Helpers like `p_value_below(threshold)` are added on demand, one per supported predicate.
- **Metadata `.filter()` DSL.** The richer `gwas.metadata.filter(...)` queries are deferred until concrete user need.
- **Distributed engines.** Daft and Ray engines are not shipped. PySpark is: `ResultsAccessor.to_pyspark` is built on `SupportsFilesystemHandoff`. The protocol stays so a later engine can be added without breaking existing integrations.
- **Engine registry / string-keyed engine selection.** Only instance injection is supported. A registry can be added later if the construction overhead of building defaults from `ResultLocation` becomes a real burden.
- **Pickling of `Filter`.** Not a goal until an AST-based `Filter` exists; trivially supported once nodes are frozen dataclasses.
- **Standard dataframe-interchange dunders.** Every `SupportsArrowMaterialization` source could cheaply expose `__dataframe__` (the [data-apis dataframe interchange protocol](https://data-apis.org/dataframe-protocol/latest/design_requirements.html)) and the Arrow PyCapsule Interface (`__arrow_c_array__` / `__arrow_c_stream__`) as thin pass-throughs to `pa.Table.__dataframe__()` / `pa.Table.__arrow_c_stream__()`. This widens ecosystem compatibility (`pd.api.interchange.from_dataframe(gwas.results)`, `pl.from_dataframe(...)`, future libraries with no empiroar conversion) at near-zero implementation cost. It does **not** replace the per-library conversion methods: those still own library-specific kwargs (`types_mapper=`, `self_destruct=`, polars schema), precise return types (`-> pd.DataFrame`), and the filesystem-handoff path for distributed engines. The architecture has already absorbed the design lessons from `__dataframe__` (protocol-based, underscore-prefixed hook, producer-neutral interchange); adding the literal dunders is a follow-on broadening, not a redesign. Deferred because nothing depends on it yet. See `integrations-protocol.md` for the consumer-side reasoning.

## Non-goals

- Wrapping every Empiroar tunable; users who need more should drop down to engines.
- Mutability. Every accessor / record / set / location is frozen.
- Shielding users from PyArrow entirely. Power users will reach into `engine.to_arrow_table(...)` and that's fine.
- Backwards compatibility with the current Python API. There are no external consumers yet.
