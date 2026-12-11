"""Dataframe conversions for the results types, as one mixin per required hook.

Each conversion needs one integration hook from its host class, and a host
inherits exactly the mixins whose hook it implements:

``ArrowDataFrameConversions`` (``to_pandas``, ``to_polars``)
    needs ``_empiroar_arrow_table_for_integrations``, which ``ResultsAccessor``,
    ``MetadataAccessor`` and ``ResultSet`` all implement.
``FilesystemDataFrameConversions`` (``to_pyspark``)
    needs ``_empiroar_filesystem_handoff_for_integrations``: Spark reads the
    parquet files itself, so there is no Arrow fallback. Only ``ResultsAccessor``
    has files to hand over, so ``MetadataAccessor`` and ``ResultSet`` have no
    ``to_pyspark`` (use ``to_pandas()`` with ``spark.createDataFrame``).

The methods here only choose the hook and delegate; the library-specific work
lives in ``empiroar.core.ext.{pandas,polars,pyspark}``. Those modules import the
libraries only when a conversion runs, so nothing here imports pandas, Polars or
PySpark at load.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Unpack, overload

from empiroar.core.ext import pandas as pandas_ext
from empiroar.core.ext import polars as polars_ext
from empiroar.core.ext import pyspark as pyspark_ext
from empiroar.core.ext.optional import require_optional_dependency
from empiroar.core.ext.pandas import ToPandasKwargs
from empiroar.core.ext.polars import ScanParquetKwargs
from empiroar.results.integration_protocols import SupportsArrowDatasetHandoff

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow
    from pyspark.sql import DataFrame, SparkSession

    from empiroar.results.integration_protocols import EmpiroarFilesystemHandoff


class ArrowDataFrameConversions:
    """Adds ``to_pandas`` and ``to_polars`` to a source with an Arrow hook.

    A host class must define
    ``_empiroar_arrow_table_for_integrations(limit)``. A host that also defines
    ``_empiroar_dataset_handoff_for_integrations`` (``ResultsAccessor``) gets a
    lazy parquet scan from ``to_polars``; any other host falls back to Arrow.
    """

    # The mixin adds no state, so a slotted host (``ResultSet``) stays slotted.
    __slots__ = ()

    if TYPE_CHECKING:

        def _empiroar_arrow_table_for_integrations(
            self, limit: int | None = None
        ) -> pyarrow.Table: ...

    def to_pandas(
        self,
        limit: int | None = None,
        **pandas_options: Unpack[ToPandasKwargs],
    ) -> pd.DataFrame:
        """Materialize this source into a pandas DataFrame via Arrow.

        Filters and sort are applied by the source. There is no implicit row
        limit: with ``limit=None`` the whole selection is materialized, so bound
        large selections with a filter or ``limit``.

        Args:
            limit: Optional row cap applied after sorting.
            **pandas_options: Forwarded unchanged to ``pyarrow.Table.to_pandas``;
                see the `pyarrow.Table.to_pandas documentation
                <https://arrow.apache.org/docs/python/generated/pyarrow.Table.html#pyarrow.Table.to_pandas>`_.

        Returns:
            A pandas DataFrame.

        Raises:
            ImportError: If pandas is not installed (``pip install
                "empiroar[pandas]"``). Raised before any data is read.

        Example:
            >>> df = gwas.results.filter(phenotypes("height")).to_pandas(limit=1000)
        """
        return pandas_ext.dataframe_from_arrow(
            lambda: self._empiroar_arrow_table_for_integrations(limit=limit),
            **pandas_options,
        )

    @overload
    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: Literal[True] = True,
        **scan_options: Unpack[ScanParquetKwargs],
    ) -> pl.LazyFrame: ...

    @overload
    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: Literal[False],
    ) -> pl.DataFrame: ...

    @overload
    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: bool,
        **scan_options: Unpack[ScanParquetKwargs],
    ) -> pl.LazyFrame | pl.DataFrame: ...

    def to_polars(
        self,
        limit: int | None = None,
        *,
        lazy: bool = True,
        **scan_options: Any,
    ) -> pl.LazyFrame | pl.DataFrame:
        """Convert this source into a Polars ``LazyFrame`` (default) or ``DataFrame``.

        ``lazy=True`` (the default) returns a ``pl.LazyFrame``. A results accessor
        scans its parquet files directly, so no Arrow table is materialized.
        Sources that only expose Arrow materialization (``MetadataAccessor``,
        ``ResultSet``) materialize first and wrap the result, which is lazy in
        API only. ``lazy=False`` returns an eager ``pl.DataFrame`` through the
        Arrow path.

        On the parquet scan, only the accessor's partition-level filter is applied
        (to prune files); other predicates are not pushed down, so re-apply them
        with ``.filter(...)`` on the returned frame. Sort and ``limit`` are
        applied to the frame, so ``limit`` is applied *before* any predicate you
        re-apply: to cap the rows that match such a predicate, leave ``limit``
        unset and call ``.head(n)`` after filtering.

        The scan returns the same frame as ``lazy=False``: the dataset schema's
        column order and dtypes, partition columns typed by the schema (``chrom=1``
        stays a string), files that lack a column read as nulls, and a sort puts NaN
        and then nulls last in both directions. Row order, including how a sort
        breaks ties, follows the same fragment order. Differences: remote paths
        are read with Polars' own credentials (pass ``storage_options`` or
        ``credential_provider``), and file dtypes may differ from the schema only
        by widening an integer or changing float precision (anything else raises
        ``SchemaError`` at ``collect()``). ``schema``, ``hive_schema`` and
        ``hive_partitioning`` come from the dataset schema and are rejected as
        scan options.

        Args:
            limit: Optional row cap applied after sorting.
            lazy: Return a ``LazyFrame`` when true, a ``DataFrame`` when false.
            **scan_options: Forwarded to ``polars.scan_parquet`` for the lazy
                parquet scan, replacing the schema-alignment defaults of the
                options they name (``cast_options``, ``missing_columns``,
                ``extra_columns``). Ignored by the Arrow fallback, and rejected with
                ``lazy=False``, which always reads through Arrow (casting to the
                dataset schema), so there is no scan to configure.

        Returns:
            ``pl.LazyFrame`` when ``lazy`` is true, otherwise ``pl.DataFrame``.

        Raises:
            ImportError: If Polars is not installed (``pip install
                "empiroar[polars]"``). Raised before any data is read.
            TypeError: If ``scan_options`` are given with ``lazy=False``.

        Example:
            >>> lf = gwas.results.sort("p_value").to_polars(limit=100)
            >>> df = gwas.results.to_polars(lazy=False, limit=100)
        """
        # Checked here as well as in the ext functions so that a missing Polars is
        # reported before argument validation, whichever mode was requested.
        require_optional_dependency("polars", "to_polars()")
        if not lazy:
            if scan_options:
                raise TypeError(
                    "to_polars(lazy=False) does not accept parquet scan options: "
                    f"{', '.join(sorted(scan_options))}"
                )
            return polars_ext.dataframe_from_arrow(
                lambda: self._empiroar_arrow_table_for_integrations(limit=limit)
            )
        if isinstance(self, SupportsArrowDatasetHandoff):
            return polars_ext.lazyframe_from_dataset_handoff(
                self._empiroar_dataset_handoff_for_integrations, limit, scan_options
            )
        return polars_ext.lazyframe_from_arrow(
            lambda: self._empiroar_arrow_table_for_integrations(limit=limit)
        )


class FilesystemDataFrameConversions:
    """Adds ``to_pyspark`` to a source with a filesystem handoff.

    A host must define ``_empiroar_filesystem_handoff_for_integrations``. Only
    ``ResultsAccessor`` does, which is why ``MetadataAccessor`` and ``ResultSet``
    inherit ``ArrowDataFrameConversions`` alone.
    """

    __slots__ = ()

    if TYPE_CHECKING:

        def _empiroar_filesystem_handoff_for_integrations(
            self,
        ) -> EmpiroarFilesystemHandoff: ...

    def to_pyspark(
        self,
        spark: SparkSession | None = None,
        *,
        limit: int | None = None,
        uri_prefix: str | None = None,
        **reader_options: str,
    ) -> DataFrame:
        """Build a lazy PySpark DataFrame that reads this source's parquet files.

        The returned DataFrame belongs to ``spark`` (or, when ``spark`` is
        ``None``, to the session returned by
        ``empiroar.core.ext.pyspark.get_spark_session``), so
        ``df.sparkSession is spark`` holds. No derived session is created and no
        Spark conf is mutated inside this call.

        empiroar writes every float column with BYTE_STREAM_SPLIT encoding
        (``crates/empiroar-parquet/src/options.rs``), which Spark's vectorized
        parquet reader cannot decode, and writes Hive partition columns as Utf8
        strings (``python/docs/empiroar/hive-partition-interop-contract.md``),
        which Spark's default partition type inference would re-type as integers.
        Both confs are runtime SQL confs read at execution time, so the session
        that executes the lazy DataFrame must have the entries of
        ``empiroar.core.ext.pyspark.REQUIRED_SPARK_CONFS`` set. A caller-supplied
        session is validated directly and the session built by
        ``get_spark_session`` is validated before it is returned; a misconfigured
        session raises ``ValueError`` naming each offending conf.

        Accessor filters provide partition pruning only and are not translated
        into Spark row predicates, so callers must re-apply non-partition
        predicates with ``df.filter(...)``. ``limit`` is applied before any such
        predicate, so to cap the rows that match one, leave ``limit`` unset and
        call ``df.limit(n)`` after filtering. A filter that does not prune
        partitions yields one reader path per partition directory; prefer
        partition-column filters or no filter at biobank scale.

        Args:
            spark: Caller-provided Spark session. When ``None``,
                ``get_spark_session`` builds one with ``SparkSession.builder
                .config(...).getOrCreate()``. ``getOrCreate()`` applies the
                required runtime confs to an already-active session in the
                process and returns that same object; pass your own session when
                you need ``master``, an app name, connector jars, or cloud
                credentials configured.
            limit: Optional row cap applied after sorting.
            uri_prefix: Optional storage URI prefix override.
            **reader_options: Options forwarded to Spark's parquet reader.

        Returns:
            A lazy PySpark DataFrame with sorting and optional limit applied.

        Raises:
            ImportError: If PySpark is not installed (``pip install
                "empiroar[pyspark]"``). Raised before any session setup or read.
            TypeError: If the source's engine has no filesystem handoff.
            ValueError: If managed reader options (``basePath``, ``path``,
                ``paths``) are supplied, or if ``spark`` is missing any required
                conf.

        Example:
            >>> sdf = gwas.results.filter(phenotypes("height")).to_pyspark()
        """
        return pyspark_ext.dataframe_from_handoff(
            self._empiroar_filesystem_handoff_for_integrations,
            spark,
            limit,
            uri_prefix,
            reader_options,
        )
