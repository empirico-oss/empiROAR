"""Metadata accessor composing metadata engine and translator."""

from collections.abc import Iterator
from typing import Any, Generic, TypeVar

import pyarrow

from empiroar.results._dataframes import ArrowDataFrameConversions
from empiroar.results.engines.protocols import MetadataEngine
from empiroar.results.translators.protocols import MetadataTranslator

TMetadata = TypeVar("TMetadata")


class MetadataAccessor(ArrowDataFrameConversions, Generic[TMetadata]):
    """Run-metadata records of a result set.

    ``to_pandas`` and ``to_polars`` convert the metadata through Arrow. There is
    no ``to_pyspark``: metadata is not a partitioned parquet dataset. Polars'
    ``lazy=True`` materializes the table first and wraps it.

    For example, ``results.metadata.get("run001")`` selects one run envelope.
    """

    _frozen: bool = False

    def __init__(
        self,
        engine: MetadataEngine,
        translator: MetadataTranslator[TMetadata],
    ) -> None:
        """Compose storage-independent reading and typed translation.

        Args:
            engine: Reader for raw metadata records.
            translator: Translator for this metadata schema.
        """
        self._engine = engine
        self._translator = translator
        self._frozen = True

    def __setattr__(self, name: str, value: Any) -> None:
        if self._frozen:
            raise TypeError(
                "MetadataAccessor is frozen; cannot set attributes after construction"
            )
        object.__setattr__(self, name, value)

    def list_files(self) -> list[str]:
        """List metadata files; takes no arguments."""
        return self._engine.list_files()

    def get(self, run_id: str) -> TMetadata:
        """Read one typed metadata record.

        Args:
            run_id: Run whose metadata envelope to read.
        """
        return self._translator.translate(self._engine.get(run_id))

    def to_records(self) -> Iterator[TMetadata]:
        """Yield typed metadata records; takes no arguments."""
        for raw in self._engine.to_records():
            yield self._translator.translate(raw)

    def _empiroar_arrow_table_for_integrations(
        self,
        limit: int | None = None,
    ) -> pyarrow.Table:
        table = self._engine.to_arrow_table()
        if limit is None or table.num_rows <= limit:
            return table
        return table.slice(0, limit)
