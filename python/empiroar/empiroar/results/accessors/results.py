"""Generic results accessors composing engines and record translators."""

from collections.abc import Callable, Iterator
from typing import Any, Generic
import pyarrow

from empiroar.core.logs import get_logger
from empiroar.results._dataframes import (
    ArrowDataFrameConversions,
    FilesystemDataFrameConversions,
)
from empiroar.results.engines._compile import compile_filter
from empiroar.results.engines.protocols import ResultsEngine
from empiroar.results.filters import Filter
from empiroar.results.integration_protocols import (
    EmpiroarArrowDatasetHandoff,
    EmpiroarFilesystemHandoff,
)
from empiroar.results.records.results import ResultSet, TRecord
from empiroar.results.sort import Sort, sort_from_columns
from empiroar.results.translators.protocols import RecordTranslator
from empiroar.core.settings import SETTINGS

logger = get_logger(__name__)


class ResultsAccessor(
    ArrowDataFrameConversions, FilesystemDataFrameConversions, Generic[TRecord]
):
    """Filtered, sorted view over a results dataset.

    Besides the typed readers (``take``, ``to_records``, ``to_result_sets``), an
    accessor converts to dataframe libraries with ``to_pandas``, ``to_polars`` and
    ``to_pyspark``. Each library is optional (``pip install "empiroar[pandas]"``
    and friends) and is imported only when its method is called.

    Example:
        >>> view = gwas.results.filter(phenotypes("height")).sort("p_value")
        >>> df = view.to_pandas(limit=1000)
        >>> lf = view.to_polars()
        >>> sdf = view.to_pyspark()
    """

    _frozen: bool = False

    def __init__(
        self,
        engine: ResultsEngine | Callable[[], ResultsEngine],
        translator: RecordTranslator[TRecord],
        filter: Filter | None = None,
        sort: Sort | None = None,
    ):
        """Bind an engine (or an unopened factory) and a record translator.

        Args:
            engine: Results engine or a factory resolved at read time.
            translator: Converts Arrow batches to typed records.
            filter: Optional filter applied by the engine.
            sort: Optional sort for non-streaming reads.
        """
        self._engine_or_factory = engine
        self._translator = translator
        self._filter = filter
        self._sort = sort
        self._frozen = True

    @property
    def _engine(self) -> ResultsEngine:
        # A descriptor-backed view resolves its files only for a terminal action.
        source = self._engine_or_factory
        return source() if callable(source) else source

    def __setattr__(self, name: str, value: Any):
        if self._frozen:
            raise TypeError(
                "ResultsAccessor is frozen; cannot set attributes after construction"
            )
        return object.__setattr__(self, name, value)

    @property
    def filter_spec(self) -> Filter | None:
        """Return the filter specification for the results accessor.
            Useful for inspecting any filter that has been applied to the results accessor.
        Returns:
            The filter specification for the results accessor.
        """
        return self._filter

    @property
    def sort_spec(self) -> Sort | None:
        """Return the sort specification for the results accessor.
        Useful for inspecting any sort that has been applied to the results accessor.

        Returns:
            The sort specification for the results accessor.
        """
        return self._sort

    def _empiroar_arrow_table_for_integrations(
        self,
        limit: int | None = None,
    ) -> pyarrow.Table:
        """This method is considered internal to empiroar and is not part of the public API.
        It is the single materialization path behind ``to_pandas`` and the eager ``to_polars``, and is also used by ``empiroar-viz``: an Arrow table with filters and sorting applied.

        Args:
            limit: Optional limit on the number of rows to return.

        Returns:
            An Arrow table with filters and sorting applied.
        """
        return self._engine.to_arrow_table(
            filter=self._filter, sort=self._sort, limit=limit
        )

    def _empiroar_dataset_handoff_for_integrations(
        self,
    ) -> EmpiroarArrowDatasetHandoff:
        engine = self._engine
        dataset = getattr(engine, "dataset", None)
        if dataset is None:
            msg = f"{type(engine).__name__} does not support Arrow dataset handoff"
            raise TypeError(msg)
        # Carry the storage scheme so consumers do not re-infer it from paths.
        # Engines are duck-typed for ``dataset``; not all expose ``storage``.
        storage = getattr(engine, "storage", None)
        uri_prefix = getattr(storage, "uri_prefix", None)
        return EmpiroarArrowDatasetHandoff(
            dataset=dataset,
            filter=compile_filter(self._filter),
            sort=self._sort,
            uri_prefix=uri_prefix,
        )

    def _empiroar_filesystem_handoff_for_integrations(
        self,
    ) -> EmpiroarFilesystemHandoff:
        """Return filesystem-backed results details for optional integrations.

        Returns:
            A filesystem handoff with the accessor's filter and sort state.
        """
        engine = self._engine
        filesystem = getattr(engine, "filesystem", None)
        root_prefix = getattr(engine, "root_path", None)
        if filesystem is None or root_prefix is None:
            msg = f"{type(engine).__name__} does not support filesystem handoff"
            raise TypeError(msg)
        storage = getattr(engine, "storage", None)
        return EmpiroarFilesystemHandoff(
            filesystem=filesystem,
            root_prefix=root_prefix,
            parquet_files=engine.list_files(self._filter),
            schema=engine.schema,
            filter=compile_filter(self._filter),
            sort=self._sort,
            limit=None,
            uri_prefix=getattr(storage, "uri_prefix", None),
        )

    def _mutate(
        self, filter: Filter | None = None, sort: Sort | None = None
    ) -> "ResultsAccessor[TRecord]":
        if self._filter is not None and filter is not None:
            raise TypeError(
                "ResultsAccessor already has a filter; combine predicates with "
                "and_(...) or or_(...) instead of chaining .filter()"
            )
        if self._sort is not None and sort is not None:
            raise TypeError(
                "ResultsAccessor already has a sort; pass all sort columns in one "
                "sort(...) call instead of chaining .sort()"
            )
        filter_spec = filter or self._filter
        sort_spec = sort or self._sort
        return ResultsAccessor(
            engine=self._engine_or_factory,
            translator=self._translator,
            filter=filter_spec,
            sort=sort_spec,
        )

    def _maybe_warn_on_sorted_streaming(self):
        if SETTINGS.warn_on_sorted_streaming and self._sort is not None:
            logger.warning(
                "Sorting cannot be applied when streaming results; ignoring sort."
            )

    def filter(self, filter: Filter) -> "ResultsAccessor[TRecord]":
        """Lazily apply a filter to the results dataset. Returns a copy of the ResultsAccessor with the filter applied.

        Args:
            filter: The filter to apply.

        Returns:
            A new ResultsAccessor with the filter applied.
        """
        if self._filter is not None:
            raise TypeError(
                "ResultsAccessor already has a filter; combine predicates with "
                "and_(...) or or_(...) instead of chaining .filter()"
            )
        return self._mutate(filter=filter)

    def sort(
        self,
        *columns: str,
        increasing: bool | tuple[bool, ...] = True,
    ) -> "ResultsAccessor[TRecord]":
        """Lazily apply a sort to the results dataset. Returns a copy of the ResultsAccessor with the sort applied.

        Args:
            columns: The columns to sort by.
            increasing: Whether to sort in ascending or descending order. If a tuple is provided, the length must match the number of columns.

        Returns:
            A new ResultsAccessor with the sort applied.
        """
        if self._sort is not None:
            raise TypeError(
                "ResultsAccessor already has a sort; pass all sort columns in one "
                "sort(...) call instead of chaining .sort()"
            )
        return self._mutate(sort=sort_from_columns(*columns, increasing=increasing))

    def list_files(self) -> list[str]:
        """Return the list of files matching the filter.

        Returns:
            The list of files matching the filter.
        """
        return self._engine.list_files(self._filter)

    def partitions(self) -> list[dict[str, str | None]]:
        """Return the list of partitions matching the filter.

        Partitions are returned as a list of dicts, where the keys are the partition columns and the values are the partition values. A value of `None` indicates the Hive null-partition sentinel.

        Returns:
            The list of partitions matching the filter.
        """
        return self._engine.partitions(self._filter)

    def count_rows(self) -> int:
        """Return the number of records matching the filter and sort.

        Returns:
            The number of records matching the filter and sort.
        """
        return self._engine.count_rows(self._filter)

    def take(
        self, limit: int | None = None, streaming: bool = True
    ) -> ResultSet[TRecord]:
        """Materialize a single ResultSet containing all records matching the filter and sort.

        **Note:** Sorting cannot be applied when streaming results. If `streaming=True` is requested for an accessor with a sort specification,
        the sort will be ignored and a warning will be logged (which can be disabled by setting the environment variable EMPIROAR_maybe_warn_on_sorted_streaming=false).
        If you need sorted results, use `streaming=False` or sort after collection in the target library.

        Args:
            limit: Optional limit on the number of records to return.
            streaming: Whether to stream the filtered dataset prior to creating the ResultSet, instead of materializing the entire filtered table in memory. Streaming may reduce memory usage for large or unfiltered datasets.

        Returns:
            A ResultSet containing all records matching the filter and sort, with an optional limit.
        """
        if not streaming:
            table = self._engine.to_arrow_table(
                filter=self._filter, sort=self._sort, limit=limit
            )
            batches = table.to_batches()
        else:
            self._maybe_warn_on_sorted_streaming()
            batches = self._engine.to_arrow_batches(
                filter=self._filter,
                limit=limit,
            )
        return ResultSet.union(
            ResultSet(records=list(self._translator.translate_batch(batch)))
            for batch in batches
        )

    def to_records(
        self, limit: int | None = None, streaming: bool = True
    ) -> Iterator[TRecord]:
        """Yield an iterator of result records matching the filter and sort.

        **Note:** Sorting cannot be applied when streaming results. If `streaming=True` is requested for an accessor with a sort specification,
        the sort will be ignored and a warning will be logged (which can be disabled by setting the environment variable EMPIROAR_maybe_warn_on_sorted_streaming=false).
        If you need sorted results, use `streaming=False` or sort after collection in the target library.

        Args:
            limit: Optional limit on the number of records to return.
            streaming: Whether to stream the filtered dataset prior to yielding the records, instead of materializing the entire filtered table in memory. Streaming may reduce memory usage for large or unfiltered datasets.

        Returns:
            An iterator of result records matching the filter and sort, with an optional limit.
        """
        for record_set in self.to_result_sets(limit=limit, streaming=streaming):
            yield from record_set

    def to_result_sets(
        self,
        limit: int | None = None,
        streaming: bool = True,
        max_batch_size: int | None = None,
    ) -> Iterator[ResultSet[TRecord]]:
        """Yield an iterator of result sets matching the filter and sort.

        **Note:** Sorting cannot be applied when streaming results. If `streaming=True` is requested for an accessor with a sort specification,
        the sort will be ignored and a warning will be logged (which can be disabled by setting the environment variable EMPIROAR_maybe_warn_on_sorted_streaming=false).
        If you need sorted results, use `streaming=False` or sort after collection in the target library.

        Args:
            limit: Optional limit on the total number of records to return.
            streaming: Whether to stream the filtered dataset prior to yielding the result sets, instead of materializing the entire filtered table in memory.
                Streaming may reduce memory usage for large or unfiltered datasets (especially when combined with a low max_batch_size), but in some cases it may be slower.

            max_batch_size: Optional max batch size to use when streaming the filtered dataset. Some batches may contain fewer records than the max batch size.
                Use a smaller max batch size with streaming to reduce memory usage for large or unfiltered datasets.

        Returns:
            An iterator ResultSet objects, each containing a batch of records matching the filter and sort,.
        """
        if not streaming:
            table = self._engine.to_arrow_table(
                filter=self._filter, sort=self._sort, limit=limit
            )
            for batch in table.to_batches(max_chunksize=max_batch_size):
                yield ResultSet(records=list(self._translator.translate_batch(batch)))
        else:
            self._maybe_warn_on_sorted_streaming()
            for batch in self._engine.to_arrow_batches(
                filter=self._filter,
                batch_size=max_batch_size,
                limit=limit,
            ):
                yield ResultSet(records=list(self._translator.translate_batch(batch)))
