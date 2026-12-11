"""Arrow-backed engines for parquet results and JSONL metadata."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pyarrow
import pyarrow.dataset
import pyarrow.fs
import pyarrow.json
from empiroar.results.engines._compile import compile_filter
from empiroar.results.exceptions import EmpiroarSchemaMismatchError
from empiroar.results.filesystem import ResultStorage
from empiroar.results.filters import Filter
from empiroar.results.sort import Sort

_SCHEMA_READ_ERRORS = (pyarrow.ArrowInvalid, pyarrow.ArrowTypeError)

# Mirrors `empiroar_storage::partition_encoding::HIVE_DEFAULT_PARTITION` (Rust).
# PyArrow's Hive partitioning reconstructs this sentinel as a null value in the
# dataset-level partition column; `partitions()` below bypasses the dataset for a
# cheap path-listing, so it must map the sentinel to `None` explicitly to keep
# the two APIs consistent.
HIVE_DEFAULT_PARTITION = "__HIVE_DEFAULT_PARTITION__"


def _schema_mismatch_from_arrow_read(
    exc: pyarrow.ArrowInvalid | pyarrow.ArrowTypeError,
) -> EmpiroarSchemaMismatchError:
    return EmpiroarSchemaMismatchError(
        f"Failed to read parquet with expected schema: {exc}"
    )


def _apply_sort(table: pyarrow.Table, sort: Sort | None) -> pyarrow.Table:
    if sort is None:
        return table
    return table.sort_by(sort.to_pa_sort_keys())


def _apply_limit(table: pyarrow.Table, limit: int | None) -> pyarrow.Table:
    if limit is None or table.num_rows <= limit:
        return table
    return table.slice(0, limit)


@dataclass(frozen=True, slots=True)
class ArrowParquetResultsEngine:
    """Scan result Parquet with a known logical schema.

    The default discovers a result tree. A reader with its own file catalog can
    instead pass ordered ``paths`` (including an empty selection) and restrict
    the physical read via ``columns``.

    Example:
        >>> engine = ArrowParquetResultsEngine(storage, schema, paths=paths)
        >>> engine.count_rows()
    """

    storage: ResultStorage
    schema: pyarrow.Schema
    paths: tuple[str, ...] | None = None
    columns: tuple[str, ...] | None = None

    @property
    def filesystem(self) -> pyarrow.fs.FileSystem:
        return self.storage.filesystem

    @property
    def root_path(self) -> str:
        return self.storage.root_prefix

    def _parquet_paths(self) -> list[str]:
        return (
            list(self.paths) if self.paths is not None else self.storage.parquet_paths()
        )

    @property
    def dataset(self) -> pyarrow.dataset.Dataset:
        return self._dataset()

    def _dataset(
        self,
        *,
        error_if_no_files: bool = True,
    ) -> pyarrow.dataset.FileSystemDataset:
        parquet_paths = self._parquet_paths()
        if self.paths is not None:
            return pyarrow.dataset.dataset(
                parquet_paths,
                filesystem=self.filesystem,
                partitioning="hive",
                partition_base_dir=self.root_path,
                schema=self.schema,
                format="parquet",
            )
        if not parquet_paths:
            if error_if_no_files:
                raise FileNotFoundError(
                    f"No .parquet files found in the output directory: {self.root_path}"
                )
            root_or_paths = self.root_path
        else:
            root_or_paths = parquet_paths

        return pyarrow.dataset.dataset(
            root_or_paths,
            filesystem=self.filesystem,
            partitioning="hive",
            schema=self.schema,
            format="parquet",
        )

    def list_files(self, filter: Filter | None = None) -> list[str]:
        """Return the list of files matching the filter.

        Args:
            filter: Filter to apply to the dataset.

        Returns:
            The list of files matching the filter, or an empty list if no files are found.
        """
        dataset = self._dataset(error_if_no_files=False)
        expr = compile_filter(filter)
        if expr is None:
            return list(dataset.files)
        paths = [
            frag.path
            for frag in dataset.get_fragments(filter=expr)
            if frag.path is not None
        ]
        return paths if self.paths is not None else sorted(set(paths))

    def partitions(self, filter: Filter | None = None) -> list[dict[str, str | None]]:
        """Return the list of partitions matching the filter.

        Args:
            filter: Optional filter to apply to the dataset.

        Returns:
            The list of partitions matching the filter.
            Returns an empty list if no partitions are found. A partition value
            equal to the Hive null sentinel (`__HIVE_DEFAULT_PARTITION__`) is
            mapped to `None`, matching PyArrow's dataset-level null semantics
            for Hive partitioning.
        """
        files = self.list_files(filter)
        seen: set[tuple[tuple[str, str | None], ...]] = set()
        result: list[dict[str, str | None]] = []
        for file_path in files:
            if file_path.startswith(self.root_path):
                relative = file_path[len(self.root_path) :].lstrip("/")
            else:
                relative = file_path
            partition_items: list[tuple[str, str | None]] = []
            for part in relative.split("/"):
                if "=" in part:
                    key, _, value = part.partition("=")
                    partition_items.append(
                        (key, None if value == HIVE_DEFAULT_PARTITION else value)
                    )
            if partition_items:
                key_tuple = tuple(partition_items)
                if key_tuple not in seen:
                    seen.add(key_tuple)
                    result.append(dict(partition_items))
        return result

    def count_rows(self, filter: Filter | None = None) -> int:
        """Return the number of records matching the filter.

        Args:
            filter: Filter to apply to the dataset.

        Returns:
            The number of records matching the filter.
        """
        dataset = self._dataset()
        return dataset.count_rows(filter=compile_filter(filter), **self._scan_options())

    def _scan_options(self) -> dict[str, Any]:
        if self.columns is None:
            return {}
        # Projected ROAR scans should not coalesce reads across genotype column
        # chunks. Keep prefetch bounded when streaming wide INFO fields.
        return {
            "fragment_scan_options": pyarrow.dataset.ParquetFragmentScanOptions(
                pre_buffer=False
            ),
            "batch_readahead": 1,
            "fragment_readahead": 1,
        }

    def to_arrow_table(
        self,
        filter: Filter | None = None,
        sort: Sort | None = None,
        limit: int | None = None,
    ) -> pyarrow.Table:
        """Materialize a table with filters and sorting applied.

        Args:
            filter: Filter to apply to the dataset.
            sort: Sort to apply to the dataset.
            limit: Limit the number of rows to return.

        Returns:
            A pyarrow.Table with the filters and sorting applied.

        Raises:
            EmpiroarSchemaMismatchError: If the schema of the dataset does not match the expected schema.
        """
        dataset = self._dataset()
        columns = self.columns
        if columns is not None and sort is not None:
            columns = tuple(dict.fromkeys((*columns, *sort.columns)))
        try:
            table = dataset.to_table(
                filter=compile_filter(filter),
                columns=list(columns) if columns is not None else None,
                **self._scan_options(),
            )
        except _SCHEMA_READ_ERRORS as exc:
            raise _schema_mismatch_from_arrow_read(exc) from exc
        table = _apply_sort(table, sort)
        if columns != self.columns and self.columns is not None:
            table = table.select(self.columns)
        return _apply_limit(table, limit)

    def to_arrow_batches(
        self,
        filter: Filter | None = None,
        batch_size: int | None = None,
        limit: int | None = None,
    ) -> Iterator[pyarrow.RecordBatch]:
        """Stream record batches after applying filters.

        This method avoids materializing the entire table in memory, which is useful for large datasets. Memory consumption can be limited by adjusting batch_size.

        Args:
            filter: Filter to apply to the dataset.
            batch_size: The number of rows to include in each batch.
            limit: Limit the number of rows to return.
        """
        dataset = self._dataset()
        rows_yielded = 0
        try:
            options = self._scan_options()
            if batch_size is not None:
                options["batch_size"] = batch_size
            batches = dataset.to_batches(
                filter=compile_filter(filter),
                columns=list(self.columns) if self.columns is not None else None,
                **options,
            )

            for batch in batches:
                if limit is not None:
                    remaining = limit - rows_yielded
                    if remaining <= 0:
                        break
                    if batch.num_rows > remaining:
                        yield batch.slice(0, remaining)
                        break
                yield batch
                rows_yielded += batch.num_rows
                if limit is not None and rows_yielded == limit:
                    break
        except _SCHEMA_READ_ERRORS as exc:
            raise _schema_mismatch_from_arrow_read(exc) from exc


@dataclass(frozen=True, slots=True)
class JsonlMetadataEngine:
    """Sidecars at ``{root_path}/metadata/{prefix}{run_id}.jsonl``.

    ``run_prefixes`` holds every file-name prefix one output root can carry
    for this analysis (meta writes one per aggregator method).
    """

    filesystem: pyarrow.fs.FileSystem
    root_path: str
    run_prefixes: tuple[str, ...]

    def _metadata_dir(self) -> str:
        return f"{self.root_path}/metadata"

    def list_files(self) -> list[str]:
        """Return the list of metadata files.

        Returns:
            The list of metadata files.
        """
        selector = pyarrow.fs.FileSelector(self._metadata_dir(), recursive=False)
        try:
            file_infos = self.filesystem.get_file_info(selector)
        except (FileNotFoundError, OSError):
            return []
        return [
            info.path
            for info in file_infos
            if info.type == pyarrow.fs.FileType.File
            and info.base_name.startswith(self.run_prefixes)
            and info.base_name.endswith(".jsonl")
        ]

    def _sidecar_path(self, run_id: str) -> str:
        candidates = [
            f"{self._metadata_dir()}/{prefix}{run_id}.jsonl"
            for prefix in self.run_prefixes
        ]
        if len(candidates) == 1:
            return candidates[0]
        present = [
            info.path
            for info in self.filesystem.get_file_info(candidates)
            if info.type == pyarrow.fs.FileType.File
        ]
        if len(present) > 1:
            raise ValueError(
                f"run_id {run_id!r} matches several metadata files: {present}"
            )
        if not present:
            raise FileNotFoundError(
                f"Metadata file not found for run_id {run_id}: tried {candidates}"
            )
        return present[0]

    def get(self, run_id: str) -> dict[str, object]:
        """Return the metadata for a given run_id as a dictionary.

        Args:
            run_id: The run_id to get the metadata for.

        Returns:
            The metadata for the given run_id.

        Raises:
            FileNotFoundError: No sidecar exists for ``run_id``.
            ValueError: Several prefixes have a sidecar for ``run_id``.
        """
        path = self._sidecar_path(run_id)
        try:
            with self.filesystem.open_input_file(path) as f:
                content = f.read().decode("utf-8")
        except (FileNotFoundError, OSError) as exc:
            raise FileNotFoundError(
                f"Metadata file not found for run_id {run_id}: {path}"
            ) from exc
        for line in content.splitlines():
            stripped = line.strip()
            if stripped:
                parsed: dict[str, Any] = json.loads(stripped)
                return parsed
        raise FileNotFoundError(
            f"Metadata file is empty or contains no valid JSON: {path}"
        )

    def to_records(self) -> Iterator[dict[str, object]]:
        """Yield an iterator of metadata records.

        This method reads each metadata file into a dictionary and yields it.

        Returns:
            An iterator of metadata records.
        """
        for path in self.list_files():
            with self.filesystem.open_input_file(path) as f:
                content = f.read().decode("utf-8")
            for line in content.splitlines():
                stripped = line.strip()
                if stripped:
                    yield json.loads(stripped)

    def to_arrow_table(self) -> pyarrow.Table:
        """Return a table with the metadata for all runs.

        Returns:
            A pyarrow.Table with the metadata for all runs.
        """
        files = self.list_files()
        if not files:
            return pyarrow.table({})
        tables: list[pyarrow.Table] = []
        for path in files:
            with self.filesystem.open_input_file(path) as f:
                buf = f.read()
            tables.append(pyarrow.json.read_json(io.BytesIO(buf)))
        if len(tables) == 1:
            return tables[0]
        return pyarrow.concat_tables(tables, promote_options="default")
