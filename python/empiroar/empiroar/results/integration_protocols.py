"""Protocols for optional dataframe integration wheels."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pyarrow
import pyarrow.dataset
from pyarrow.dataset import Expression
from pyarrow.fs import FileSystem

from empiroar.results.sort import Sort


class SupportsArrowMaterialization(Protocol):
    def _empiroar_arrow_table_for_integrations(
        self,
        limit: int | None = None,
    ) -> pyarrow.Table: ...


@dataclass(frozen=True, slots=True)
class EmpiroarFilesystemHandoff:
    filesystem: FileSystem
    root_prefix: str
    parquet_files: list[str]
    schema: pyarrow.Schema
    filter: Expression | None
    sort: Sort | None
    limit: int | None
    # Scheme prefix (``"gs://"`` / ``"s3://"``) for remote paths; ``None`` for
    # local. Consumers prepend it to bucket-relative paths rather than re-inferring
    # the scheme.
    uri_prefix: str | None
    # ROAR file-range pruning can pick only some files in one Hive directory.
    exact_paths: bool = False
    where_sql: str | None = None
    columns: tuple[str, ...] | None = None


@runtime_checkable
class SupportsFilesystemHandoff(Protocol):
    def _empiroar_filesystem_handoff_for_integrations(
        self,
    ) -> EmpiroarFilesystemHandoff: ...


@dataclass(frozen=True, slots=True)
class EmpiroarArrowDatasetHandoff:
    dataset: pyarrow.dataset.Dataset
    filter: Expression | None
    sort: Sort | None
    # Scheme prefix (``"gs://"`` / ``"s3://"``) for remote datasets; ``None`` for
    # local. Consumers prepend it to bucket-relative fragment paths rather than
    # re-inferring the scheme.
    uri_prefix: str | None
    where_sql: str | None = None
    columns: tuple[str, ...] | None = None
    credential_provider: Callable[[], tuple[dict[str, str], int | None]] | None = None


@runtime_checkable
class SupportsArrowDatasetHandoff(Protocol):
    def _empiroar_dataset_handoff_for_integrations(
        self,
    ) -> EmpiroarArrowDatasetHandoff: ...
