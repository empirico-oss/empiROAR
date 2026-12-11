"""Polars conversion behind ``to_polars`` on empiroar sources.

Called by the ``to_polars`` method of the results types
(``empiroar.results._dataframes``), not directly by users. Polars is imported
only when a conversion runs, so this module imports without the
``empiroar[polars]`` extra. It sits in ``empiroar.core`` and therefore takes
reader callables and structural types for what it consumes rather than results
objects: ``core`` must not import ``empiroar.results``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, cast

import pyarrow as pa
import pyarrow.dataset as pa_dataset
from pyarrow.fs import LocalFileSystem

from empiroar.core.ext.optional import require_optional_dependency

if TYPE_CHECKING:
    import polars as pl
    from pyarrow.dataset import Dataset, Expression, FileSystemDataset


class ScanParquetKwargs(TypedDict, total=False):
    """Keyword arguments forwarded to ``polars.scan_parquet``."""

    row_index_name: str | None
    row_index_offset: int
    parallel: Literal["auto", "columns", "row_groups", "prefiltered", "none"]
    use_statistics: bool
    rechunk: bool
    low_memory: bool
    cache: bool
    storage_options: dict[str, Any] | None
    credential_provider: Callable[..., Any] | Literal["auto"] | None
    retries: int | None
    include_file_paths: str | None
    missing_columns: Literal["insert", "raise"]
    allow_missing_columns: bool | None
    extra_columns: Literal["ignore", "raise"]
    cast_options: Any


class _SortLike(Protocol):
    """The part of ``empiroar.results.sort.Sort`` this module reads."""

    @property
    def columns(self) -> Sequence[str]: ...

    @property
    def increasing(self) -> bool | Sequence[bool]: ...


class _DatasetHandoffLike(Protocol):
    """The part of ``EmpiroarArrowDatasetHandoff`` this module reads.

    Declared here, by the consumer, so ``core`` does not import ``results``.
    """

    @property
    def dataset(self) -> Dataset: ...

    @property
    def filter(self) -> Expression | None: ...

    @property
    def sort(self) -> _SortLike | None: ...

    @property
    def uri_prefix(self) -> str | None: ...

    @property
    def where_sql(self) -> str | None: ...

    @property
    def columns(self) -> tuple[str, ...] | None: ...

    @property
    def credential_provider(
        self,
    ) -> Callable[[], tuple[dict[str, str], int | None]] | None: ...


def dataframe_from_arrow(read_table: Callable[[], pa.Table]) -> pl.DataFrame:
    """Convert the Arrow table produced by ``read_table`` into an eager DataFrame.

    Args:
        read_table: Zero-argument callable that materializes the source
            (filters, sort and limit already applied).

    Returns:
        A Polars ``DataFrame``.

    Raises:
        ImportError: If Polars is not installed. Raised before ``read_table``.
    """
    require_optional_dependency("polars", "to_polars()")
    import polars as pl

    return cast(pl.DataFrame, pl.from_arrow(read_table()))


def lazyframe_from_arrow(read_table: Callable[[], pa.Table]) -> pl.LazyFrame:
    """Wrap the Arrow table produced by ``read_table`` in a ``LazyFrame``.

    Used for sources with no parquet dataset to scan (metadata, result sets):
    the table is materialized first, so this is lazy in API only.

    Args:
        read_table: Zero-argument callable that materializes the source.

    Returns:
        A Polars ``LazyFrame``.

    Raises:
        ImportError: If Polars is not installed. Raised before ``read_table``.
    """
    return dataframe_from_arrow(read_table).lazy()


def lazyframe_from_dataset_handoff(
    read_handoff: Callable[[], _DatasetHandoffLike],
    limit: int | None,
    scan_options: dict[str, Any],
) -> pl.LazyFrame:
    """Scan the handoff's parquet fragments lazily, applying sort and limit.

    The frame matches what the Arrow path (``dataframe_from_arrow``) returns for
    the same source: the dataset schema's column order and dtypes, Hive
    partition columns typed by the dataset schema (so numeric-looking values such
    as ``chrom=1`` stay strings) and files that lack a column read as nulls.
    ``scan_options`` override the defaults chosen here; see
    ``_scan_parquet_aligned`` for what they are.

    The Arrow filter prunes fragments. Sources that also provide a native SQL
    predicate (ROAR variants) filter the scan before sorting and limiting.
    No Arrow rows are materialized.

    Args:
        read_handoff: Zero-argument callable returning the dataset, filter, sort
            and storage scheme of the source.
        limit: Optional row cap applied after sorting.
        scan_options: Keyword arguments forwarded to ``polars.scan_parquet``,
            overriding the alignment defaults.

    Returns:
        A ``LazyFrame``; an empty typed frame when no fragment matches.

    Raises:
        ImportError: If Polars is not installed. Raised before ``read_handoff``.
        TypeError: If ``scan_options`` names ``schema``, ``hive_schema`` or
            ``hive_partitioning``, which are derived from the dataset schema.
    """
    require_optional_dependency("polars", "to_polars()")
    import polars as pl

    # Checked before reading so the call fails the same way whether or not the
    # filter leaves any fragment to scan.
    owned = sorted(_SCHEMA_OWNED_OPTIONS & scan_options.keys())
    if owned:
        raise TypeError(
            f"to_polars() sets {', '.join(owned)} from the dataset schema; "
            "they cannot be passed as scan options"
        )
    handoff = read_handoff()
    target = _polars_schema(handoff.dataset.schema)
    paths = _parquet_paths_for_handoff(
        handoff.dataset, handoff.filter, handoff.uri_prefix
    )
    if not paths:
        empty_table = pa.Table.from_batches([], schema=handoff.dataset.schema)
        df = cast(pl.DataFrame, pl.from_arrow(empty_table)).lazy()
    else:
        partition_columns = _partition_column_names(
            handoff.dataset, handoff.filter, target
        )
        if handoff.credential_provider is not None and not (
            {"credential_provider", "storage_options"} & scan_options.keys()
        ):
            scan_options = {
                **scan_options,
                "credential_provider": handoff.credential_provider,
            }
        if handoff.columns is not None:
            # The descriptor selected literal paths, not a second glob
            # expansion (a valid dataset root can contain '[' or '*').
            scan_options = {**scan_options, "glob": False}
        df = _scan_parquet_aligned(
            paths,
            target,
            partition_columns,
            scan_options,
            align_struct_fields=handoff.columns is not None,
        )
    if handoff.where_sql is not None:
        df = df.filter(pl.sql_expr(handoff.where_sql))
    if handoff.sort is not None:
        df = _apply_sort(df, handoff.sort, target)
    if handoff.columns is not None:
        leading = (
            [scan_options["row_index_name"]]
            if scan_options.get("row_index_name") and paths
            else []
        )
        trailing = (
            [scan_options["include_file_paths"]]
            if scan_options.get("include_file_paths") and paths
            else []
        )
        df = df.select([*leading, *handoff.columns, *trailing])
    if limit is not None:
        df = df.limit(limit)
    return df


def _polars_schema(arrow_schema: pa.Schema) -> pl.Schema:
    """Return the Polars schema ``pl.from_arrow`` gives a table of ``arrow_schema``.

    Going through ``from_arrow`` keeps the dtypes identical to the eager path
    instead of maintaining a second Arrow-to-Polars type mapping here.
    """
    import polars as pl

    return cast(
        pl.DataFrame, pl.from_arrow(pa.Table.from_batches([], schema=arrow_schema))
    ).schema


def _partition_column_names(
    dataset: Dataset, filter_expr: Expression | None, target: pl.Schema
) -> list[str]:
    """Return the Hive partition columns of ``dataset``, in schema order.

    The dataset schema is the logical one and does not say which of its columns
    are partition keys (they differ per analysis: ``chrom`` only, ``sample_set_id``
    with ``response_id``, ...), but each fragment's partition expression does.
    The first fragment is enough: one dataset has one directory layout.
    """
    fragments = (
        dataset.get_fragments(filter=filter_expr)
        if filter_expr is not None
        else dataset.get_fragments()
    )
    first = next(iter(fragments), None)
    if first is None:
        return []
    keys = pa_dataset.get_partition_keys(first.partition_expression)
    return [name for name in target.names() if name in keys]


# Applied unless the caller passes ``cast_options``. Widening an integer and
# changing float precision are the file drifts empiroar can legitimately have
# (an older run wrote narrower ints or float64 where the schema now says
# float32); Polars' default of ``forbid`` would fail the whole scan on them.
# Narrowing integers is not available as a scan cast, so such files still
# raise: the Arrow path would cast them, but silently truncating is worse.
# Scan options derived from the dataset schema; a caller value would break the
# alignment, so it is rejected rather than overriding.
_SCHEMA_OWNED_OPTIONS = frozenset({"schema", "hive_schema", "hive_partitioning"})

_DEFAULT_CAST_OPTIONS: dict[str, Any] = {
    "integer_cast": "upcast",
    "float_cast": ["upcast", "downcast"],
}


def _scan_parquet_aligned(
    paths: list[str],
    target: pl.Schema,
    partition_columns: list[str],
    scan_options: dict[str, Any],
    *,
    align_struct_fields: bool = False,
) -> pl.LazyFrame:
    """Scan ``paths`` so the result has the dtypes and column order of ``target``.

    A bare ``scan_parquet(..., hive_partitioning=True)`` takes its schema from the
    first file, infers partition dtypes from the path (``chrom=1`` becomes an
    integer, which the Hive interop contract forbids), fails when a later file
    lacks a column, and puts partition columns last. This passes the dataset
    schema instead, which is what ``pyarrow.dataset`` does for the Arrow path.

    Args:
        paths: Parquet files to scan.
        target: Polars form of the dataset schema; defines names, dtypes, order.
        partition_columns: Names in ``target`` that come from the directory path.
        scan_options: Caller overrides, applied over the defaults built here
            (``schema``, ``hive_schema`` and ``hive_partitioning`` are rejected
            by ``lazyframe_from_dataset_handoff``).
            ``row_index_name`` and ``include_file_paths`` columns stay first and
            last respectively.
        align_struct_fields: Match Arrow's projection of evolved nested fields
            in ROAR variant metadata.

    Returns:
        A ``LazyFrame`` whose columns are ``target``'s, in order.
    """
    import polars as pl

    hive_schema = pl.Schema({name: target[name] for name in partition_columns})
    file_schema = pl.Schema(
        {name: dtype for name, dtype in target.items() if name not in hive_schema}
    )
    cast_options = _DEFAULT_CAST_OPTIONS
    if align_struct_fields:
        cast_options = {
            **cast_options,
            "extra_struct_fields": "ignore",
            "missing_struct_fields": "insert",
        }
    options: dict[str, Any] = {
        "hive_partitioning": True,
        "schema": file_schema,
        "extra_columns": "ignore",
        "cast_options": pl.ScanCastOptions(**cast_options),
    }
    if hive_schema:
        options["hive_schema"] = hive_schema
    # ``allow_missing_columns`` is the deprecated spelling of the same switch;
    # passing both makes Polars raise, so only default ours when it is absent.
    if "allow_missing_columns" not in scan_options:
        options["missing_columns"] = "insert"
    options.update(scan_options)

    lazy = pl.scan_parquet(paths, **options)
    # Hive columns come last from the scan; the Arrow path follows the schema.
    leading = [options["row_index_name"]] if options.get("row_index_name") else []
    trailing = (
        [options["include_file_paths"]] if options.get("include_file_paths") else []
    )
    return lazy.select([*leading, *target.names(), *trailing])


def _parquet_paths_for_handoff(
    dataset: Dataset,
    filter_expr: Expression | None,
    uri_prefix: str | None,
) -> list[str]:
    fragments = (
        dataset.get_fragments(filter=filter_expr)
        if filter_expr is not None
        else dataset.get_fragments()
    )
    filesystem = cast("FileSystemDataset", dataset).filesystem
    is_local = isinstance(filesystem, LocalFileSystem)
    # ``uri_prefix`` is the storage scheme threaded from ResultStorage (``gs://`` /
    # ``s3://``; ``None`` for local). It is only needed to scheme-qualify a remote
    # fragment path that does not already carry one, so local reads never require it.
    paths: list[str] = []
    for fragment in fragments:
        if fragment.path is None:
            continue
        path = fragment.path
        if is_local:
            resolved = Path(path)
            if not resolved.is_absolute():
                resolved = resolved.resolve()
            paths.append(str(resolved))
        elif "://" in path:
            # Fragment already carries a scheme; keep it as-is.
            paths.append(path)
        else:
            if uri_prefix is None:
                raise ValueError(
                    "uri_prefix is required to scheme-qualify remote fragment "
                    f"paths, but none was provided for path {path!r}"
                )
            paths.append(f"{uri_prefix}{path}")
    # Fragment order, not sorted: the Arrow path reads fragments in this order, and
    # a sort with ties (any partition key) keeps input order among equal rows, so
    # sorting here would change which rows a ``limit`` keeps.
    return paths


def _apply_sort(lazy: pl.LazyFrame, sort: _SortLike, target: pl.Schema) -> pl.LazyFrame:
    """Sort like ``pyarrow.Table.sort_by``: nulls last, NaN just before them.

    Polars defaults to nulls first and ranks NaN as the largest value, which
    reverses its place in a descending sort; Arrow keeps nulls and NaNs at the
    end in both directions. Ties keep their input order in both engines
    (``maintain_order``) and the scan reads fragments in the order the Arrow
    path does, so the same rows tie-break the same way.
    """
    import polars as pl

    if isinstance(sort.increasing, bool):
        descending = [not sort.increasing] * len(sort.columns)
    else:
        descending = [not asc for asc in sort.increasing]
    by: list[pl.Expr] = []
    by_descending: list[bool] = []
    for column, desc in zip(sort.columns, descending, strict=True):
        if target[column].is_float():
            # NaN rows always rank after real values: sort on is_nan first.
            by.append(pl.col(column).is_nan())
            by_descending.append(False)
        by.append(pl.col(column))
        by_descending.append(desc)
    return lazy.sort(by, descending=by_descending, nulls_last=True, maintain_order=True)
