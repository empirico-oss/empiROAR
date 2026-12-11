"""Projected, summary-backed reads of ROAR variant rows."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, reduce
from operator import index, or_
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, Self, Unpack, cast, overload

import pyarrow as pa
from pyarrow.dataset import field, scalar

from empiroar.core._empiroar import canonical_chromosome, chromosome_sort_key
from empiroar.core.ext.optional import require_optional_dependency
from empiroar.core.ext.pandas import ToPandasKwargs
from empiroar.core.ext.polars import ScanParquetKwargs
from empiroar.results.accessors.results import ResultsAccessor
from empiroar.results.engines.arrow import ArrowParquetResultsEngine
from empiroar.results.engines.roar import RoarDatasetSource
from empiroar.results.filesystem import ResultStorage
from empiroar.results.filters import Filter
from empiroar.results.integration_protocols import (
    EmpiroarArrowDatasetHandoff,
    EmpiroarFilesystemHandoff,
)
from empiroar.results.records.roar import RoarDatasetSummary, RoarVariantRecord
from empiroar.results.sort import Sort

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    from pyspark.sql import DataFrame, SparkSession


# Mirrors the public fields of make_genotypes_schema and info_struct_field in
# empiroar-genotype-io. A declared schema avoids opening files to infer it,
# makes empty reads typed, and prevents filters or sorts on the packed matrix.
_SCHEMA = pa.schema(
    [
        pa.field("chrom", pa.string(), nullable=False),
        pa.field("pos", pa.uint32(), nullable=False),
        pa.field("genetic_entity_id", pa.string(), nullable=False),
        pa.field("ref", pa.string(), nullable=False),
        pa.field("alt", pa.string(), nullable=False),
        pa.field("encoded_allele_is_alt", pa.bool_()),
        pa.field("encoded_allele_flip", pa.bool_()),
        pa.field(
            "info",
            pa.struct(
                [
                    pa.field(
                        "variant_qc",
                        pa.struct(
                            [
                                (name, pa.uint32())
                                for name in (
                                    "n_het",
                                    "n_hom_alt",
                                    "n_hom_ref",
                                    "n_missing",
                                    "n_not_missing",
                                    "ac",
                                )
                            ]
                            + [
                                ("maf", pa.float64()),
                                ("mac", pa.uint32()),
                                ("hwe_pvalue", pa.float64()),
                            ]
                        ),
                    ),
                    pa.field("reference_alignment", pa.string()),
                ]
            ),
        ),
    ]
)
_DEFAULT_COLUMNS = ("chrom", "pos", "genetic_entity_id", "ref", "alt")
_MAX_POS = (1 << 32) - 1


class _VariantPandasKwargs(ToPandasKwargs, total=False):
    columns: Sequence[str] | None


class _VariantScanKwargs(ScanParquetKwargs, total=False):
    columns: Sequence[str] | None


# Leading zeros after an optional "chr", only before another digit so "0"/"00"
# stay unrecognised rather than becoming an empty name.
_LEADING_ZEROS = re.compile(r"^(chr)?0+(?=[0-9])")


# The leniency (whitespace, zero-padded digits) lives here rather than in Rust
# because Rust deliberately rejects those spellings when validating stored
# partitions; only this user-facing region API accepts them. The cache spares a
# pyo3 crossing for the few spellings repeated across file listings; its bound
# keeps arbitrary partition names from growing it without limit.
@lru_cache(maxsize=128)
def _canonical_chrom(chrom: str) -> str | None:
    return canonical_chromosome(_LEADING_ZEROS.sub(r"\1", chrom.strip()))


@dataclass(frozen=True, slots=True)
class GenomicInterval:
    """Select a canonical chromosome and optional inclusive position range.

    Args:
        chrom: Chromosome name or alias, e.g. ``"chr1"``, ``"1"`` or ``"01"``.
        start: First included 1-based position, or ``None`` for no lower bound.
        end: Last included 1-based position, or ``None`` for no upper bound.

    Example:
        >>> GenomicInterval("01", 100, 200)
        GenomicInterval(chrom='chr1', start=100, end=200)
        >>> GenomicInterval("chr2")  # whole chromosome
        GenomicInterval(chrom='chr2', start=None, end=None)
        >>> view = dataset.variants.subset([GenomicInterval("1", 100, 200)])
    """

    chrom: str
    start: int | None = None
    end: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.chrom, str):
            raise TypeError("GenomicInterval chrom must be a string")
        canonical = _canonical_chrom(self.chrom)
        if canonical is None:
            raise ValueError(f"Unknown chromosome {self.chrom!r}")
        for name, bound in (("start", self.start), ("end", self.end)):
            if bound is not None:
                try:
                    value = index(bound)
                except TypeError as exc:
                    raise ValueError(
                        f"GenomicInterval {name} must be a positive integer"
                    ) from exc
                if isinstance(bound, bool) or value < 1:
                    raise ValueError(
                        f"GenomicInterval {name} must be a positive integer"
                    )
                object.__setattr__(self, name, value)
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("GenomicInterval start must not exceed end")
        object.__setattr__(self, "chrom", canonical)


class _VariantTranslator:
    def translate_batch(self, batch: pa.RecordBatch) -> Iterator[RoarVariantRecord]:
        for row in batch.to_pylist():
            yield RoarVariantRecord(**row)


@dataclass(frozen=True, slots=True)
class _RegionSelection:
    """One normalized union, shared by pruning and the three scan backends."""

    regions: tuple[GenomicInterval, ...]

    def _predicates(self) -> Iterator[tuple[tuple[str, str, int | str], ...]]:
        for region in self.regions:
            clauses: list[tuple[str, str, int | str]] = [("chrom", "=", region.chrom)]
            if region.start is not None:
                clauses.append(("pos", ">=", region.start))
            if region.end is not None and region.end < _MAX_POS:
                clauses.append(("pos", "<=", region.end))
            yield tuple(clauses)

    def _for_arrow(self) -> Filter:
        expressions = []
        for clauses in self._predicates():
            expr = scalar(True)
            for column, operator, value in clauses:
                match operator:
                    case "=":
                        expr = expr & (field(column) == value)
                    case ">=":
                        expr = expr & (field(column) >= value)
                    case "<=":
                        expr = expr & (field(column) <= value)
            expressions.append(expr)
        return Filter(reduce(or_, expressions) if expressions else scalar(False))

    def _for_sql(self) -> str:
        # Names and operators are internal. The only inputs are normalized
        # chromosome literals and validated integer bounds.
        return (
            " OR ".join(
                "("
                + " AND ".join(f"{name} {op} {value!r}" for name, op, value in clauses)
                + ")"
                for clauses in self._predicates()
            )
            or "FALSE"
        )


def _variant_paths(
    storage: ResultStorage,
    summary: RoarDatasetSummary | None,
    selection: _RegionSelection | None,
) -> Iterator[str]:
    by_chrom: dict[str, list[GenomicInterval]] = {}
    if selection is not None:
        for region in selection.regions:
            by_chrom.setdefault(region.chrom, []).append(region)
        if not by_chrom:
            return

    if summary is not None:
        seen: set[str] = set()
        for mapping in summary.file_mappings:
            if selection is not None:
                _reject_noncanonical(mapping.chrom, by_chrom)
                partition, _, _ = mapping.file_path.partition("/")
                if partition.startswith("chrom="):
                    _reject_noncanonical(partition[6:], by_chrom)
            if selection is not None and not any(
                (region.start is None or mapping.max_pos >= region.start)
                and (region.end is None or mapping.min_pos <= region.end)
                for region in by_chrom.get(mapping.chrom, ())
            ):
                continue
            path = PurePosixPath(mapping.file_path)
            if path.is_absolute() or ".." in path.parts or path.suffix != ".parquet":
                raise ValueError(
                    f"Invalid ROAR file mapping path {mapping.file_path!r}"
                )
            resolved = storage.resolve_output_relative(path.as_posix())
            if resolved not in seen:
                seen.add(resolved)
                yield resolved
    else:
        discovered: list[str] = []
        for path in storage.iter_output_relative_paths():
            partition, separator, _ = path.partition("/")
            if (
                not separator
                or not path.endswith(".parquet")
                or not partition.startswith("chrom=")
            ):
                continue
            if selection is not None:
                chrom = partition[6:]
                _reject_noncanonical(chrom, by_chrom)
                if chrom not in by_chrom:
                    continue
            discovered.append(path)
        # Without a summary there is no guaranteed listing order. Find the
        # native chromosome/part sequence without sorting any rows.
        for path in sorted(discovered, key=_discovered_path_key):
            yield storage.resolve_output_relative(path)


def _reject_noncanonical(
    chrom: str, by_chrom: dict[str, list[GenomicInterval]]
) -> None:
    canonical = _canonical_chrom(chrom)
    if canonical is not None and canonical != chrom and canonical in by_chrom:
        # Like Rust's ChromosomeSelection, normalize the input spelling only.
        # Silently dropping legacy partitions would produce the wrong count.
        raise ValueError(
            f"ROAR dataset has a non-canonical chromosome {chrom!r} (expected {canonical!r})"
        )


def _discovered_path_key(path: str) -> tuple[int, str, bool, int, str]:
    chrom = path.partition("/")[0][6:]
    part = PurePosixPath(path).stem.removeprefix("part-")
    is_numbered = part.isascii() and part.isdecimal()
    return (
        chromosome_sort_key(chrom),
        chrom,
        not is_numbered,
        int(part) if is_numbered else 0,
        path,
    )


class RoarVariantsAccessor(ResultsAccessor[RoarVariantRecord]):
    """Read variant identity columns of a ROAR dataset, without its genotypes.

    Reach it as ``RoarDataset.variants``. It exposes ``chrom``, ``pos``,
    ``genetic_entity_id``, ``ref`` and ``alt`` by default, plus
    ``encoded_allele_is_alt``, ``encoded_allele_flip`` and ``info`` on request;
    the packed genotype matrix is not a column and cannot be selected, filtered
    or sorted. Nothing is read when a view is built: the summary and files are
    resolved by the call that returns data.

    A view is immutable. ``subset``, ``filter`` and ``sort`` each return a new
    view, and each may be applied once per view (pass all regions, one combined
    filter and all sort columns in a single call). Region selection with
    ``subset`` is preferred over ``filter`` because it prunes whole files from
    the summary's chromosome and position ranges and works on every backend.

    Example:
        >>> dataset = RoarDataset.from_path("data.roar")
        >>> view = dataset.variants.subset([GenomicInterval("1", 100, 200)])
        >>> view.count_rows()
        2
        >>> view.sort("pos", increasing=False).to_arrow(columns=["pos"], limit=1)
        pyarrow.Table
        pos: uint32 not null
        ----
        pos: [[120]]
        >>> lf = view.to_polars(columns=["genetic_entity_id", "pos"])  # lazy
    """

    def __init__(
        self,
        source: RoarDatasetSource,
        *,
        selection: _RegionSelection | None = None,
        columns: tuple[str, ...] = _DEFAULT_COLUMNS,
        filter: Filter | None = None,
        sort: Sort | None = None,
    ) -> None:
        """Bind a view without resolving the dataset.

        Args:
            source: The dataset's shared lazy storage and summary.
            selection: Optional union supplied to ``subset``.
            columns: Public output columns in order.
            filter: An additional Arrow results filter.
            sort: Optional sort specification for non-streaming reads.
        """
        self._source = source
        self._selection = selection
        self._columns = columns
        self._user_filter = filter
        if selection is not None:
            region_filter = selection._for_arrow()
            filter = region_filter if filter is None else region_filter & filter
        super().__init__(
            self._open_engine,
            _VariantTranslator(),
            filter=filter,
            sort=sort,
        )

    def _variant_summary(self) -> RoarDatasetSummary | None:
        summary = self._source.summary()
        if summary is not None and summary.genetic_entity_type != "variant":
            raise ValueError(
                "RoarDataset.variants cannot read a non-variant ROAR dataset "
                f"(genetic_entity_type={summary.genetic_entity_type!r})"
            )
        return summary

    def _engine_for(
        self, summary: RoarDatasetSummary | None
    ) -> ArrowParquetResultsEngine:
        storage = self._source.storage
        return ArrowParquetResultsEngine(
            storage,
            _SCHEMA,
            paths=tuple(_variant_paths(storage, summary, self._selection)),
            columns=self._columns,
        )

    def _open_engine(self) -> ArrowParquetResultsEngine:
        # Handed to ResultsAccessor as a factory, which calls it on every
        # engine access without caching. That keeps summary and file listing
        # lazy and lets a summary written after the view was built take effect.
        return self._engine_for(self._variant_summary())

    def subset(self, regions: Sequence[GenomicInterval]) -> Self:
        """Return a lazy view of the union of ``regions`` in file/row order.

        Args:
            regions: 1-based inclusive regions. An empty sequence matches no
                rows; overlapping regions do not duplicate rows.

        Raises:
            TypeError: The view is already subset or an element is not a region.

        Example:
            >>> variants = dataset.variants
            >>> # Aliases are normalized; bounds are 1-based and inclusive.
            >>> view = variants.subset(
            ...     [GenomicInterval("chr1", 100), GenomicInterval("2", end=14)]
            ... )
            >>> view.to_arrow()["pos"].to_pylist()  # file and row order
            [14, 12, 100, 120]
            >>> variants.subset([]).count_rows()
            0
        """
        if self._selection is not None:
            raise TypeError("RoarDataset.variants already has a subset")
        if isinstance(regions, (str, bytes)):
            raise TypeError("subset() expects a sequence of GenomicInterval objects")
        active: list[GenomicInterval] = []
        for region in regions:
            if not isinstance(region, GenomicInterval):
                raise TypeError(
                    "subset() expects a sequence of GenomicInterval objects"
                )
            if region.start is None or region.start <= _MAX_POS:
                active.append(region)
        selection = _RegionSelection(tuple(active))
        return self._copy(selection=selection)

    def _copy(
        self,
        *,
        selection: _RegionSelection | None = None,
        columns: tuple[str, ...] | None = None,
        filter: Filter | None = None,
        sort: Sort | None = None,
    ) -> Self:
        return type(self)(
            self._source,
            selection=selection if selection is not None else self._selection,
            columns=columns if columns is not None else self._columns,
            filter=filter if filter is not None else self._user_filter,
            sort=sort if sort is not None else self._sort,
        )

    def _mutate(self, filter: Filter | None = None, sort: Sort | None = None) -> Self:
        return self._copy(filter=filter, sort=sort)

    def filter(self, filter: Filter) -> Self:
        """Add a results filter, preferring :meth:`subset` for variant regions.

        Args:
            filter: Arrow filter to combine with the region union. Use an
                Arrow-backed read, or apply a filter in the target library
                before limiting the lazy frame.

        Raises:
            TypeError: The view already has a filter. Combine predicates with
                ``and_(...)``/``or_(...)`` from ``empiroar.results.filters``
                instead of chaining.

        Example:
            >>> import pyarrow.dataset as ds
            >>> view = dataset.variants.filter(Filter(ds.field("pos") >= 100))
            >>> view.count_rows()
            2
            >>> view.to_arrow(limit=1)["pos"].to_pylist()
            [100]
            >>> view.to_polars()  # lazy scans cannot translate this filter
            Traceback (most recent call last):
              ...
            TypeError: Lazy ROAR dataframe scans cannot translate an Arrow .filter(); use .subset() for regions or filter and limit the resulting frame.
            >>> frame = view.to_polars(lazy=False)  # Arrow-backed read
        """
        if self._user_filter is not None:
            raise TypeError("RoarVariantsAccessor already has a filter")
        return self._mutate(filter=filter)

    def sort(self, *columns: str, increasing: bool | tuple[bool, ...] = True) -> Self:
        """Set an explicit sort for materialized and lazy dataframe reads.

        Args:
            columns: Public variant columns to sort by.
            increasing: Ascending order, or one direction per sort column.

        Raises:
            ValueError: A column is not a public variant column.
            TypeError: The view already has a sort.

        Example:
            >>> view = dataset.variants.sort("chrom", "pos", increasing=(True, False))
            >>> view.to_arrow(columns=["chrom", "pos"], limit=2)["pos"].to_pylist()
            [120, 100]
            >>> # iter_batches() and the default streaming to_records() ignore
            >>> # the sort; pass streaming=False to honor it.
            >>> top = list(view.to_records(limit=1, streaming=False))
        """
        for column in columns:
            if column not in _SCHEMA.names:
                raise ValueError(f"Not a ROAR variant column: {column!r}")
        return cast(Self, super().sort(*columns, increasing=increasing))

    def count_rows(self) -> int:
        """Count matching variants, using the summary for an unfiltered view.

        A view with no ``subset`` and no ``filter`` returns the summary's
        ``total_entity_count`` when it has one, without opening any Parquet
        file. Otherwise Arrow counts the selected files, applying the region
        union and any filter.

        Returns:
            The number of variants the view would return.

        Example:
            >>> dataset.variants.count_rows()
            8
            >>> dataset.variants.subset([GenomicInterval("chr2")]).count_rows()
            2
        """
        summary = self._variant_summary()
        if self._filter is None and summary is not None:
            if summary.total_entity_count is not None:
                return summary.total_entity_count
        return self._engine_for(summary).count_rows(self._filter)

    def _projected(self, columns: Sequence[str] | None) -> Self:
        if columns is None:
            return self
        names = tuple(columns)
        if isinstance(columns, str) or not names or len(set(names)) != len(names):
            raise ValueError(
                "columns must be a non-empty sequence of distinct variant column names"
            )
        for name in names:
            if name not in _SCHEMA.names:
                raise ValueError(f"Not a ROAR variant column: {name!r}")
        return self._copy(columns=names)

    def to_arrow(
        self, *, columns: Sequence[str] | None = None, limit: int | None = None
    ) -> pa.Table:
        """Materialize a projected Arrow table.

        Args:
            columns: Public columns, in the desired output order. Defaults to
                ``chrom``, ``pos``, ``genetic_entity_id``, ``ref``, ``alt``.
            limit: Optional row cap after filtering and sorting.

        Returns:
            The matching rows as an Arrow table.

        Raises:
            ValueError: ``columns`` is empty, has duplicates or names a column
                that is not a public variant column.

        Example:
            >>> table = dataset.variants.to_arrow(columns=["pos", "alt"], limit=3)
            >>> table.column_names
            ['pos', 'alt']
            >>> table.num_rows
            3
        """
        return self._projected(columns)._empiroar_arrow_table_for_integrations(limit)

    def iter_batches(
        self,
        *,
        batch_size: int | None = None,
        columns: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> Iterator[pa.RecordBatch]:
        """Stream projected Arrow batches in file and row order, without sorting.

        Args:
            batch_size: Maximum rows per batch; ``None`` uses Arrow's default.
            columns: Public columns in the desired output order.
            limit: Optional row cap after filtering.

        Returns:
            An iterator of Arrow record batches.

        Example:
            >>> view = dataset.variants.subset([GenomicInterval("1")])
            >>> for batch in view.iter_batches(batch_size=100_000, columns=["pos"]):
            ...     positions = batch["pos"].to_pylist()
        """
        view = self._projected(columns)
        view._maybe_warn_on_sorted_streaming()
        return view._engine.to_arrow_batches(view._filter, batch_size, limit)

    def _empiroar_dataset_handoff_for_integrations(self) -> EmpiroarArrowDatasetHandoff:
        return replace(
            super()._empiroar_dataset_handoff_for_integrations(),
            where_sql=self._selection._for_sql()
            if self._selection is not None
            else None,
            columns=self._columns,
            credential_provider=self._source.storage.polars_credential_provider(),
        )

    def _empiroar_filesystem_handoff_for_integrations(
        self,
    ) -> EmpiroarFilesystemHandoff:
        self._require_lazy_region_filters()
        return replace(
            super()._empiroar_filesystem_handoff_for_integrations(),
            where_sql=self._selection._for_sql()
            if self._selection is not None
            else None,
            columns=self._columns,
            exact_paths=True,
        )

    def _require_lazy_region_filters(self) -> None:
        if self._user_filter is not None:
            raise TypeError(
                "Lazy ROAR dataframe scans cannot translate an Arrow .filter(); "
                "use .subset() for regions or filter and limit the resulting frame."
            )

    # Pyright compares the added optional TypedDict key to the base's opaque
    # **kwargs, even though this accepts all the base keys with the same types.
    def to_pandas(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        limit: int | None = None,
        **pandas_options: Unpack[_VariantPandasKwargs],
    ) -> pd.DataFrame:
        """Eagerly read projected variants (install ``empiroar[pandas]``).

        Args:
            limit: Optional row cap after filtering and sorting; no default cap.
            **pandas_options: ``columns`` selects public columns in the desired
                output order. Other options go to Arrow's pandas conversion.

        Returns:
            A pandas DataFrame of the matching rows.

        Example:
            >>> df = dataset.variants.to_pandas(limit=3, columns=["pos", "alt"])
            >>> list(df["pos"])
            [14, 12, 2]
        """
        columns = pandas_options.pop("columns", None)
        return super(RoarVariantsAccessor, self._projected(columns)).to_pandas(
            limit=limit, **pandas_options
        )

    @overload
    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: Literal[True] = True,
        **scan_options: Unpack[_VariantScanKwargs],
    ) -> pl.LazyFrame: ...

    @overload
    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: Literal[False],
        columns: Sequence[str] | None = None,
    ) -> pl.DataFrame: ...

    @overload
    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: bool,
        **scan_options: Unpack[_VariantScanKwargs],
    ) -> pl.LazyFrame | pl.DataFrame: ...

    def to_polars(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        limit: int | None = None,
        *,
        columns: Sequence[str] | None = None,
        lazy: bool = True,
        **scan_options: Any,
    ) -> pl.LazyFrame | pl.DataFrame:
        """Scan the projected variant rows with the full region union.

        Args:
            limit: Optional row cap after filtering and sorting.
            columns: Public columns in the desired output order.
            lazy: Scan lazily; ``False`` materializes through Arrow instead.
            **scan_options: Options for the lazy Parquet scan, including storage
                credentials when needed by Polars.

        Returns:
            A ``LazyFrame`` by default, or a ``DataFrame`` when ``lazy=False``.
            The lazy scan reads only the selected files and applies the region
            union and ``limit`` in Polars; it refuses an Arrow ``.filter()``.

        Example:
            >>> lf = dataset.variants.subset([GenomicInterval("1")]).to_polars(
            ...     columns=["genetic_entity_id", "pos"]
            ... )
            >>> lf.filter(pl.col("pos") > 5).collect().height
            5
            >>> dataset.variants.to_polars(lazy=False, limit=2).height
            2
        """
        if lazy and self._user_filter is not None:
            # Leave dependency checks ahead of the error and preserve the
            # Arrow dataset handoff for consumers that do use Arrow filters.
            require_optional_dependency("polars", "to_polars()")
            self._require_lazy_region_filters()
        return super(RoarVariantsAccessor, self._projected(columns)).to_polars(
            limit=limit, lazy=lazy, **scan_options
        )

    def to_pyspark(
        self,
        spark: SparkSession | None = None,
        *,
        limit: int | None = None,
        uri_prefix: str | None = None,
        columns: Sequence[str] | None = None,
        **reader_options: str,
    ) -> DataFrame:
        """Build a lazy Spark frame over the selected files and rows.

        Args:
            spark: Configured Spark session, or ``None`` for the default.
            limit: Optional row cap after filtering and sorting.
            uri_prefix: Optional override for Spark's storage URI scheme.
            columns: Public columns in the desired output order.
            **reader_options: Options for Spark's Parquet reader.

        Returns:
            A lazy Spark DataFrame. Spark gives no row order unless the view
            was sorted with :meth:`sort`, which is applied before ``limit``.

        Raises:
            TypeError: The view has an Arrow ``.filter()``, which a Spark scan
                cannot translate; use :meth:`subset`.

        Example:
            >>> spark = get_spark_session()  # or your own configured session
            >>> view = dataset.variants.subset([GenomicInterval("1")]).sort("pos")
            >>> sdf = view.to_pyspark(spark, limit=3, columns=["pos", "alt"])
        """
        return super(RoarVariantsAccessor, self._projected(columns)).to_pyspark(
            spark, limit=limit, uri_prefix=uri_prefix, **reader_options
        )
