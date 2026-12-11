"""Immutable resolved output location for analysis results (filesystem + schema)."""

import dataclasses
import io

import pyarrow
import pyarrow.ipc
from pyarrow.fs import FileSystem

import empiroar.core._empiroar as _ext
from empiroar.results.filesystem import ResultStorage


def ipc_bytes_to_schema(ipc_bytes: bytes) -> pyarrow.Schema:
    return pyarrow.ipc.open_stream(io.BytesIO(ipc_bytes)).schema


@dataclasses.dataclass(frozen=True, slots=True)
class ResultLocation:
    """Resolved GWAS/WGR output directory: original URI, storage, schema."""

    output_path: str
    storage: ResultStorage
    schema: pyarrow.Schema

    @property
    def filesystem(self) -> FileSystem:
        return self.storage.filesystem

    @property
    def root_prefix(self) -> str:
        return self.storage.root_prefix


def result_location_from_path(path: str, *, schema_ipc: bytes) -> ResultLocation:
    """Parse path into storage and attach the given Arrow schema (IPC stream bytes)."""
    spec = _ext.extract_filesystem_spec(path)
    storage = ResultStorage.create(spec)
    schema = ipc_bytes_to_schema(schema_ipc)
    return ResultLocation(output_path=path, storage=storage, schema=schema)
