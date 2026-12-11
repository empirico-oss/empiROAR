# Dataframe integrations protocol

This document specifies how the dataframe conversions (`to_pandas`, `to_polars`, `to_pyspark`) are built on the integration hooks of the core `empiroar` package, and how consumers outside it (`empiroar-viz`, future engines) use the same hooks. It is the deep-dive companion to `architecture.md`.

## Goals

1. The conversions are **instance methods** of the source types in the base `empiroar` distribution. There is no companion wheel per dataframe library, no `empiroar.integrations.<library>` import path and no free-function form.
2. Each dataframe library stays optional. The `[pandas]`, `[polars]` and `[pyspark]` extras depend directly on the library (`pip install "empiroar[pandas]"`), and the library is imported only when its conversion is called. A missing library raises an `ImportError` before any read or session setup, naming the extra and the installed `empiroar` version.
3. Each conversion is a method from a private mixin (`empiroar.results._dataframes`), chosen by the integration hook it needs. `ArrowDataFrameConversions` (`to_pandas`, `to_polars`) needs the Arrow hook, which `ResultsAccessor`, `MetadataAccessor` and `ResultSet` all implement. `FilesystemDataFrameConversions` (`to_pyspark`) needs the filesystem handoff, which only `ResultsAccessor` implements, so the other two have no `to_pyspark`. A host inherits exactly the mixins whose hook it has. The methods only pick the hook and delegate.
4. All library-specific code lives in `empiroar.core.ext.pandas`, `.polars` and `.pyspark`. Those modules import their library only inside the function that needs it and check the dependency before reading data. Since `core` must not import `results`, they take reader callables (`read_table`, `read_handoff`) and small structural `Protocol`s declared by the consumer, not results types.
5. Shipped conversions use **collect-then-convert** (`to_pandas`, `to_polars(lazy=False)`), dataset handoff (`to_polars()` on accessors) and filesystem handoff (`to_pyspark`).
6. Out-of-tree or future consumers (plots, Daft) still plug in through the protocols below without importing engine internals.

## Two protocols, defined in core

`empiroar.results.integration_protocols` defines two `typing.Protocol` types:

```python
class SupportsArrowMaterialization(Protocol):
    """Sources that can materialize themselves into a single in-memory Arrow table.

    Used by integrations that 'collect then convert' (pandas, polars, …).
    """

    def _empiroar_arrow_table_for_integrations(
        self, limit: int | None = None,
    ) -> pyarrow.Table: ...


@runtime_checkable
class SupportsArrowDatasetHandoff(Protocol):
    def _empiroar_dataset_handoff_for_integrations(
        self,
    ) -> EmpiroarArrowDatasetHandoff: ...


@dataclass(frozen=True, slots=True)
class EmpiroarArrowDatasetHandoff:
    dataset: pyarrow.dataset.Dataset
    filter: pyarrow.dataset.Expression | None
    sort: Sort | None


@runtime_checkable
class SupportsFilesystemHandoff(Protocol):
    """Sources that can describe themselves as a filesystem + parquet file list +
    compiled filter, allowing distributed engines to drive their own IO.

    Used by integrations that scale out reads (daft, pyspark, ray data, …).
    Marked ``@runtime_checkable`` so integrations that choose to support an
    Arrow fallback can dispatch at call time. `ResultsAccessor.to_pyspark` is an explicit
    exception: it uses filesystem handoffs only.
    """

    def _empiroar_filesystem_handoff_for_integrations(
        self,
    ) -> EmpiroarFilesystemHandoff: ...


@dataclass(frozen=True, slots=True)
class EmpiroarFilesystemHandoff:
    filesystem: pyarrow.fs.FileSystem
    root_prefix: str
    parquet_files: list[str]
    schema: pyarrow.Schema
    filter: pyarrow.dataset.Expression | None
    sort: Sort | None
    limit: int | None
    uri_prefix: str | None
```

Both protocols use **underscore-prefixed** hook methods. This is deliberate:

- The names start with `_empiroar_` so it is unambiguous that they are for empiroar's own integrations and not the primary user analytics surface.
- They are not hidden from Python — integrations need to call them — but they do **not** appear in tutorials, autocomplete-promoted method lists, or generated user-facing docs.
- `@runtime_checkable` is applied **only** where a runtime `isinstance` dispatch is required. `SupportsArrowMaterialization` is purely structural at the type-checker level (every integration calls the hook unconditionally). `SupportsFilesystemHandoff` is `@runtime_checkable` for filesystem-handoff integrations that elect to branch to a `SupportsArrowMaterialization` fallback; shipped `to_pyspark` deliberately does not do so. `SupportsArrowDatasetHandoff` is `@runtime_checkable` because `to_polars` dispatches on it: sources with a dataset handoff scan parquet lazily, the others fall back to Arrow.

### Why two protocols and not one rich one

A single hook returning a "rich descriptor" (Arrow table xor filesystem handoff) was considered. Rejected because:
- It forces every integration to dispatch on which payload variant it got, even when it only ever uses one. Pandas/eager-Polars (Arrow-only), PySpark (handoff-only), and future Daft (handoff-preferred, Arrow-fallback) want different runtime behavior; encoding that as one protocol's payload variant pushes the dispatch into every integration regardless of need.
- It conflates "I want a table" (pandas) with "I want to be told where the files are" (Daft) — those are genuinely different contracts and should be different methods.
- A type checker can statically reject `logs_accessor.to_pandas()` because `LogsAccessor` has neither the mixin nor the hook. With a unified hook, every source would advertise the same protocol and that error would only surface at runtime.
- Future handoff integrations may accept the union of both protocols (so `ResultSet` can flow through an Arrow fallback), but that union is expressed at the integration's signature, not inside the protocol. `to_pyspark` is deliberately filesystem-handoff-only and exists only on `ResultsAccessor`. Each integration declares the precise set of protocols it consumes.

### Why `EmpiroarFilesystemHandoff` exposes a `pyarrow.dataset.Expression`

The architecture's general rule is "`pyarrow.dataset.Expression` does not appear in user-facing types." `EmpiroarFilesystemHandoff` is **not** user-facing — only integrations consume it, and they explicitly opt into PyArrow as a dependency through their handoff contract. Distributed engines that want a different filter representation (e.g. Daft) compile from the AST once an AST-based `Filter` exists; until then, `pyarrow.dataset.Expression` is the lingua franca.

## Which empiroar types implement which protocols

**Current:**

| Type | `SupportsArrowMaterialization` | `SupportsArrowDatasetHandoff` | `SupportsFilesystemHandoff` |
|---|---|---|---|
| `ResultsAccessor[TRecord]` (any filter/sort state) | ✓ | ✓ | ✓ |
| `MetadataAccessor[TMetadata]` | ✓ | — | — |
| `LogsAccessor` | — | — | — |
| `ResultSet[TRecord]` | ✓ | — | — |

`ResultSet[TRecord]` implementing `SupportsArrowMaterialization` is what makes `gwas.results.take(50).to_pandas()` work without any special-casing.

`ResultSet[TRecord]` deliberately does **not** implement `SupportsFilesystemHandoff` and is not expected to in the future: a `ResultSet` is an already-materialized list of records held in process memory. There are no files to point at, no compiled filter to forward, and no schema-resolved partition list — the only honest way to feed a `ResultSet` into a distributed engine is to round-trip it through Arrow. This is a contract, not a TODO.

The integration protocols are **not** generic over `TRecord` / `TMetadata` — both hooks return raw `pyarrow.Table` / `EmpiroarFilesystemHandoff` regardless of the source's generic parameters. Conversions are inherently dataframe-typed at their output, not record-typed.

## Integration contract for filesystem-handoff integrations

The general recommendation for future filesystem-handoff integrations is to accept
`SupportsFilesystemHandoff | SupportsArrowMaterialization` and retain an Arrow
fallback for already-materialized values. `to_pyspark` intentionally differs: it
exists only on filesystem-backed `ResultsAccessor`; callers with an already-materialized
`ResultSet` should use `to_pandas()` followed by `spark.createDataFrame`.

```python
def to_<engine>(
    source: SupportsFilesystemHandoff | SupportsArrowMaterialization,
    /,
    **engine_options,
) -> <engine>.DataFrame:
    if isinstance(source, SupportsFilesystemHandoff):
        return _from_handoff(source._empiroar_filesystem_handoff_for_integrations(), **engine_options)
    # Already-materialized (e.g. ResultSet[TRecord]) — round-trip through Arrow.
    return _from_arrow(source._empiroar_arrow_table_for_integrations(), **engine_options)
```

The runtime branch is enabled by `@runtime_checkable` on `SupportsFilesystemHandoff`. The union signature is what makes a future `to_daft(gwas.results.take(50))` type-check and execute correctly — the `ResultSet` flows through the Arrow fallback. It is a recommendation, not a requirement for PySpark.

Integrations may, at their option, special-case `ResultSet[TRecord]` (or any `TRecord`-typed source they recognize) with a translator that converts records directly into the engine's native representation — but that is an integration-level optimization, not a contract requirement. For integrations that adopt the union signature, the required fallback is `SupportsArrowMaterialization`.

`SupportsArrowMaterialization`-only conversions (pandas, eager Polars) are unaffected: they need just that hook, which every empiroar tabular source supports.

## Implementation pattern (accessors → engine + translator)

```python
@dataclass(frozen=True, slots=True)
class ResultsAccessor[TRecord]:
    _engine: ResultsEngine
    _translator: RecordTranslator[TRecord]
    _filter: Filter | None = None
    _sort: Sort | None = None

    def _empiroar_arrow_table_for_integrations(self, limit: int | None = None) -> pyarrow.Table:
        return self._engine.to_arrow_table(
            filter=self._filter, sort=self._sort, limit=limit,
        )
```

The integration hook is a one-liner that goes straight to the engine — translators are not on the integration path because integrations want Arrow tables, not typed records. The accessor's stored filter / sort state is what makes `accessor.filter(...).sort(...).to_pandas()` produce a filtered, sorted DataFrame.

## `to_pandas`

Defined on `ArrowDataFrameConversions` (`python/empiroar/empiroar/results/_dataframes.py`), inherited by `ResultsAccessor`, `MetadataAccessor` and `ResultSet`, and delegating to `empiroar.core.ext.pandas.dataframe_from_arrow`:

```python
def to_pandas(self, limit: int | None = None, **pandas_options: Unpack[ToPandasKwargs]) -> pd.DataFrame:
    return pandas_ext.dataframe_from_arrow(
        lambda: self._empiroar_arrow_table_for_integrations(limit=limit),
        **pandas_options,
    )

# empiroar/core/ext/pandas.py
def dataframe_from_arrow(read_table, **pandas_options):
    require_optional_dependency("pandas", "to_pandas()")
    return read_table().to_pandas(**pandas_options)
```

- pandas is imported by `require_optional_dependency` only when the conversion runs, before `read_table` reads any data.
- Options are forwarded unchanged to `pyarrow.Table.to_pandas`. There is no implicit row limit, no count preflight and no forced `self_destruct` default.
- No `filter=` parameter: filtering goes through the accessor chain, `gwas.results.filter(phenotypes("phen1")).to_pandas()`.

## `to_polars`

Also on `ArrowDataFrameConversions`, delegating to `empiroar.core.ext.polars`. `lazy=True` (default) returns a `pl.LazyFrame`, `lazy=False` an eager `pl.DataFrame`; `typing.overload` with `Literal[True]` / `Literal[False]` (plus a `bool` overload returning the union) gives callers the precise return type, and `python/empiroar/tests/dataframe_typing_test.py` pins it with `assert_type` under pyright.

- Eager export goes through `SupportsArrowMaterialization`: `pl.from_arrow(self._empiroar_arrow_table_for_integrations(limit=limit))`. Scan options are rejected with `lazy=False`.
- Lazy export on a source with a dataset handoff (`ResultsAccessor`) prunes fragments with `dataset.get_fragments(filter=...)` and calls `polars.scan_parquet` on the remaining paths; the accessor sort and `limit` are applied on the `LazyFrame`. No Arrow table is materialized. An accessor filter that matches no partition yields an empty frame with the dataset schema.
- The scan is aligned with the Arrow path. The dataset schema is converted with `pl.from_arrow` (so dtypes equal the eager path's) and passed to `scan_parquet` as `schema` (non-partition columns) and `hive_schema` (partition columns, found from the first fragment's partition expression), with `missing_columns="insert"`, `extra_columns="ignore"` and widening `cast_options`. A final `select` restores the schema's column order. Caller `scan_options` override these defaults; `row_index_name` and `include_file_paths` columns stay first and last.
- Sort uses `nulls_last=True`, `maintain_order=True` and, for float columns, an `is_nan` key ahead of the value: Polars would otherwise put nulls first and make NaN the largest value, which moves it to the front of a descending sort, while `pyarrow.Table.sort_by` keeps NaN then nulls last in both directions.
- Not aligned: remote reads use Polars' credential resolution rather than the accessor's pyarrow filesystem and a file dtype that cannot be widened into the schema type fails at `collect()`.
- Fragments are scanned in dataset order, not sorted, so row order and sort tie-breaking match the Arrow path. `schema`, `hive_schema` and `hive_partitioning` are derived from the dataset schema and rejected as scan options (`TypeError`, also when the filter matches no fragment).
- `lazy=False` stays on the Arrow path and does not become `to_polars().collect()`. It is the reference the parity tests compare against, it needs no Polars-specific cast configuration, and it keeps rejecting scan options. Revisit when the private Polars engine is added.
- Lazy export on a source with only Arrow materialization (`MetadataAccessor`, `ResultSet`) materializes first and wraps the table with `.lazy()`; it is lazy in API only, and scan options do not apply.
- Only partition-level filters are applied (to prune files). Other predicates must be applied by the caller on the returned frame. A stronger contract for new views (for example full `GenomicInterval` handling) belongs to that view's own methods.

The Polars-specific code (`scan_parquet`, path qualification, sort) lives in `empiroar.core.ext.polars`, which imports Polars inside its functions, after the dependency check and before the source is read. `to_polars` chooses between `lazyframe_from_dataset_handoff` (the source has a dataset handoff) and `lazyframe_from_arrow` (it does not) with an `isinstance` check on `SupportsArrowDatasetHandoff`.

## Plots (`empiroar-viz`)

Install via `pip install empiroar[viz]`. Plotting is a protocol consumer
like the dataframe integrations, not a dataframe integration: it never builds a
dataframe and reads only the handful of columns a plot draws.

```python
def qq_plot(source: SupportsArrowDatasetHandoff | SupportsArrowMaterialization, *, ...) -> QqPlot: ...
def manhattan_plot(source: SupportsArrowDatasetHandoff | SupportsArrowMaterialization, *, ...) -> ManhattanPlot: ...
def gc_lambda(source: SupportsArrowDatasetHandoff | SupportsArrowMaterialization, *, ...) -> GcLambdaTable: ...
```

- Accessors use the dataset handoff: `dataset.to_batches(columns=..., filter=handoff.filter)`, so partitions are pruned by the accessor filter and only the projected columns are decoded. Sort is ignored, because plots do not depend on row order.
- Already-materialized sources (`ResultSet`) fall back to `_empiroar_arrow_table_for_integrations().select(...)`.
- Reduction happens per batch: a QQ plot keeps about five bytes per variant (float32 -log10 p plus an int8 MAF stratum). A Manhattan plot keeps rows past `keep_all_below` at full resolution and one cell key per occupied (chromosome, position bin, -log10 p bin) for the rest, so its memory does not grow with the row count.
- Column names come from the source schema: a schema with `meta_p_value` is treated as meta-analysis output, otherwise `p_value`, `neg_log10_p_value` and `aaf` as GWAS output. `p_column=` overrides the p-value column.
- It obeys the same restrictions as the dataframe integrations: no imports from engines or accessors.

The modules `qq`, `manhattan` and `lambdas` are public; `__init__.py` re-exports nothing.

## Shipped PySpark integration and future integrations

### `to_pyspark`

`ResultsAccessor.to_pyspark(spark: SparkSession | None = None, *, limit=None,
uri_prefix=None, **reader_options)` reads the handoff's partition
directories with `basePath` (or explicit flat parquet paths) directly on the
caller's session — no derived session is created, so `df.sparkSession is spark`.
It has no Arrow fallback, and `ResultSet` and `MetadataAccessor` do not have it:
the method comes from `FilesystemDataFrameConversions`, and only `ResultsAccessor`
implements the filesystem handoff it needs. The reader
(`dataframe_from_handoff`) and the session configuration both live in
`empiroar.core.ext.pyspark`, which does not import PySpark at module load.

empiroar writes every float column with BYTE_STREAM_SPLIT encoding, which
Spark's vectorized parquet reader cannot decode, and writes Hive partition
columns as Utf8 strings, which Spark's default partition type inference would
re-type as integers. Both are runtime SQL confs read at execution time, so the
session that executes the lazy DataFrame must set the entries of
`empiroar.core.ext.pyspark.REQUIRED_SPARK_CONFS` to their required values.
`to_pyspark` validates this on both paths: a caller-supplied `spark` is
validated directly, and when `spark` is `None` it calls
`empiroar.core.ext.pyspark.get_spark_session()`, which builds a session with
`SparkSession.builder.config(...).getOrCreate()` using those confs (and then
validates it). A misconfigured session raises `ValueError` naming each offending
conf, its current and required values, and why it is required. Note that
`getOrCreate()` against a pre-existing session applies those confs to that
existing session and returns the same object, so `get_spark_session()` mutates
an existing session's confs when one is already active; a caller who needs
`master`, an app name, connectors, or cloud credentials builds their own session
and passes it in.

Accessor filters provide partition pruning only and are not translated into
Spark row predicates, so callers must re-apply non-partition predicates with
`df.filter(...)`; a filter that does not prune partitions yields one reader path
per partition directory, so prefer partition-column filters or no filter at
biobank scale.

### `to_daft` (`empiroar-daft`, future)

```python
def to_daft(
    source: SupportsFilesystemHandoff | SupportsArrowMaterialization,
    /,
) -> daft.DataFrame:
    if isinstance(source, SupportsFilesystemHandoff):
        handoff = source._empiroar_filesystem_handoff_for_integrations()
        df = daft.read_parquet(
            handoff.parquet_files,
            io_config=...,                # constructed from handoff.filesystem
            schema=handoff.schema,
        )
        if handoff.filter is not None:
            df = df.where(_arrow_to_daft_expr(handoff.filter))   # or compile from AST
        if handoff.sort is not None:
            df = df.sort(handoff.sort.columns, desc=not handoff.sort.increasing)
        if handoff.limit is not None:
            df = df.limit(handoff.limit)
        return df
    return daft.from_arrow(source._empiroar_arrow_table_for_integrations())
```

Daft prefers the filesystem handoff so it can drive its own distributed IO; on a `ResultSet` it falls back to the Arrow path.

## Packaging

### Workspace layout

```
empiroar-repo/
  pyproject.toml                    ← root uv workspace
  uv.lock
  crates/
    pyo3-empiroar/                  ← maturin crate; ships the `empiroar` distribution
      pyproject.toml                   (includes to_pandas / to_polars / to_pyspark)
  python/
    empiroar/                       ← pure-Python sources of the `empiroar` distribution
    empiroar-viz/                   ← plots (QQ + lambdas, Manhattan); a protocol consumer
    empiroar-daft/                  ← future
```

### Core `crates/pyo3-empiroar/pyproject.toml` (excerpt)

```toml
[project.optional-dependencies]
pandas = ["pandas>=2.0"]
polars = ["polars>=1.31"]
pyspark = ["pyspark>=3.5.3"]
viz = ["empiroar-viz"]
all = ["pandas>=2.0", "polars>=1.31", "pyspark>=3.5.3", "empiroar-viz"]
```

`pip install "empiroar[pandas]"` resolves to `empiroar` plus `pandas`; there is no companion wheel. Because the conversions import their library only when called, the base install (no extras) imports `empiroar.core` and `empiroar.results` without any of the three libraries present. A test (`python/empiroar/tests/test_dataframe_extras.py`) blocks the three libraries on the import path and asserts exactly that.

## PEP 420 namespace package

`empiroar.integrations` is a **namespace portion** contributed by `empiroar-viz` (`empiroar.integrations.viz`) and by any future companion wheel. **No wheel ships `empiroar/integrations/__init__.py`**: a CI check (`empiroar.dev.verify_wheel_layout`) enforces it, because a regular package there would silently route every `empiroar.integrations.*` import to whichever wheel landed first on `sys.path`.

## Type-checking

- The core wheel re-exports `SupportsArrowMaterialization` and `SupportsFilesystemHandoff` from `empiroar.results.integration_protocols`. Tutorials may import from `empiroar.results.integration_protocols` directly; companion wheels such as `empiroar-viz` always do.
- The conversion methods are typed with their library's types under `TYPE_CHECKING` only (`to_pandas(...) -> pd.DataFrame`), so the annotations resolve for a type checker without importing the library at runtime.
- `SupportsArrowMaterialization` is **not** `@runtime_checkable`; nothing needs `isinstance(source, SupportsArrowMaterialization)` at runtime (every integration calls the hook unconditionally).
- `SupportsFilesystemHandoff` **is** `@runtime_checkable`. This permits future filesystem-handoff integrations such as `to_daft` to take `SupportsFilesystemHandoff | SupportsArrowMaterialization` and dispatch via `isinstance(source, SupportsFilesystemHandoff)` to an Arrow fallback for already-materialized sources like `ResultSet`. `to_pyspark` is intentionally filesystem-handoff-only; lazy `to_polars` uses `SupportsArrowDatasetHandoff` instead. Structural protocols with a single attribute have negligible `isinstance` overhead, and the alternative (`hasattr` against a private name) is harder to read and easier to drift.

## What companion integrations are forbidden from doing

The conversion methods are part of the core package and may use engine-agnostic hooks only. Companion integration wheels (such as `empiroar-viz`) are limited to the protocol surface, enforced by review (and, if cheap, by lints):

- **No imports from `empiroar.results.engines.*`** — engine internals are not part of the integration contract.
- **No imports from `empiroar.results.accessors.*`** — accessor classes are concrete types; integrations should depend on protocols.
- **No re-implementation of filter compilation** — integrations consume `pyarrow.dataset.Expression` from the handoff (or, in the AST world, the AST), they do not parse the human-facing helpers.
- **No instantiation of accessor classes** — that's the core's job.

These constraints keep integrations small (typically <100 LoC) and shield them from refactors of the engine layer.

## Deferred decisions

### Standard dataframe-interchange dunders (`__dataframe__`, Arrow PyCapsule)

The [Python dataframe interchange protocol](https://data-apis.org/dataframe-protocol/latest/design_requirements.html) (`__dataframe__`) and the more recent Arrow PyCapsule Interface (`__arrow_c_array__` / `__arrow_c_stream__` / `__arrow_c_schema__`) describe a producer-neutral way for a library to be consumed by any dataframe library that speaks the standard, without per-pair integration code.

The architecture has already absorbed the **design lessons** from `__dataframe__`:

- Underscore-prefixed dunder hook to keep producer and consumer decoupled.
- Producer-neutral interchange shape; consumers construct their native type.
- Library-specific knowledge lives in consumers (the conversion methods and companion wheels), not on the producer.
- Structural / protocol-driven, not class-driven (`typing.Protocol`).

We sit one layer **up** from the bare buffer-and-metadata description that `__dataframe__` standardizes: our interchange currency is `pyarrow.Table`. Every dataframe library we care about already consumes `pyarrow.Table` natively, and pyarrow already handles dtype encoding, null masks, chunking, dictionary encoding, and timezones — exactly the surface `__dataframe__` describes. Picking `pa.Table` over the bare protocol loses nothing in practice and saves a meaningful amount of producer-side surface.

That said, a cheap follow-on broadening is possible later: **every `SupportsArrowMaterialization` source can expose `__dataframe__` and Arrow PyCapsule dunders as thin pass-throughs to the underlying `pyarrow.Table`'s own implementations.** Sketch:

```python
class ResultsAccessor[TRecord]:
    def __dataframe__(self, nan_as_null: bool = False, allow_copy: bool = True):
        return self._empiroar_arrow_table_for_integrations().__dataframe__(
            nan_as_null=nan_as_null, allow_copy=allow_copy,
        )

    def __arrow_c_stream__(self, requested_schema=None):
        return self._empiroar_arrow_table_for_integrations().__arrow_c_stream__(requested_schema)
```

This would buy us:

- `pd.api.interchange.from_dataframe(gwas.results)` without going through `to_pandas`.
- `pl.from_dataframe(gwas.results.filter(...))` without going through `to_polars`.
- Free interop with any future dataframe library that supports either standard.

What it deliberately does **not** do:

- It does **not** replace the per-library conversion methods. Those still own library-specific kwargs (`types_mapper=pd.ArrowDtype`, `self_destruct=`, polars schema overrides, daft `io_config`), precise static return types (`to_pandas(...) -> pd.DataFrame` rather than "some dataframe"), and the entire filesystem-handoff path for distributed engines.
- It does **not** apply to `SupportsFilesystemHandoff`. Distributed engines want a parquet file list + filesystem + filter, not in-memory columnar buffers. The dataframe-interchange protocol explicitly treats lazy/virtual sources as "materialize before exchange," which is the opposite of what handoff integrations want.
- It does **not** help `LogsAccessor` (no tabular shape) or change the runtime behavior of any existing integration.

Why it is deferred:

- Nothing in the current implementation depends on it; `to_pandas` and `to_polars` cover the dataframe consumers we ship.
- Adding any dunder broadens the public surface of accessors (it advertises "this object is a dataframe-like," which is a small semantic stretch on a lazy query handle).
- Should be picked up as a small follow-on once a real demand surfaces — most likely the first time a user asks for interop with a dataframe library we have not yet shipped a conversion for.

When picked up, both standards should be added together (PyCapsule for modern consumers, `__dataframe__` for the pre-PyCapsule pandas / polars versions still in the wild). Add a test that asserts every `SupportsArrowMaterialization` source round-trips through `pd.api.interchange.from_dataframe(...)` to the same DataFrame `to_pandas()` produces.
