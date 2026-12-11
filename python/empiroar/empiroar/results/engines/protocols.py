"""Engine protocols for record-agnostic IO."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol

import pyarrow

from empiroar.results.filters import Filter
from empiroar.results.sort import Sort

if TYPE_CHECKING:
    from empiroar.results.run_logs._reader import RunLogReader


class ResultsEngine(Protocol):
    @property
    def schema(self) -> pyarrow.Schema: ...

    def list_files(self, filter: Filter | None = None) -> list[str]: ...

    def partitions(
        self, filter: Filter | None = None
    ) -> list[dict[str, str | None]]: ...

    def count_rows(self, filter: Filter | None = None) -> int: ...

    def to_arrow_table(
        self,
        filter: Filter | None = None,
        sort: Sort | None = None,
        limit: int | None = None,
    ) -> pyarrow.Table: ...

    def to_arrow_batches(
        self,
        filter: Filter | None = None,
        batch_size: int | None = None,
        limit: int | None = None,
    ) -> Iterator[pyarrow.RecordBatch]: ...


class MetadataEngine(Protocol):
    def list_files(self) -> list[str]: ...

    def get(self, run_id: str) -> dict[str, object]: ...

    def to_records(self) -> Iterator[dict[str, object]]: ...

    def to_arrow_table(self) -> pyarrow.Table: ...


class LogsEngine(Protocol):
    def list_files(self) -> list[str]: ...

    def read(self, run_id: str) -> str: ...

    def open_reader(self, run_id: str) -> RunLogReader: ...
