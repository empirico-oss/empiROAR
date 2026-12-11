"""Arrow parquet engine for LD outputs (single file or directory of shards).

LD outputs are not listed via the results object store the way GWAS/WGR
partitioned datasets are. The window LD report writes either a single
``.parquet`` file (default) or, when ``partition_shard_rows > 0``, a directory
of ``chrom=<C>/part-NNNN.parquet`` shards (Hive-partitioned by chromosome, with
each part file capped at ``partition_shard_rows`` rows). ``ld-clump`` writes one
``.clumps.parquet`` per ``(sample_set, phenotype)`` unit into an output
directory. This engine resolves any of these shapes through the PyArrow
filesystem (recursively collecting the parquet files under a directory) and
otherwise reuses :class:`ArrowParquetResultsEngine`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow.dataset
import pyarrow.fs

from empiroar.results.engines.arrow import ArrowParquetResultsEngine
from empiroar.results.filesystem import is_results_parquet


@dataclass(frozen=True, slots=True)
class LdParquetEngine(ArrowParquetResultsEngine):
    """Results engine for LD parquet (single file or directory of shards).

    When ``explicit_files`` is set, discovery is bypassed and exactly those
    files are read (already resolved to the PyArrow filesystem form). This is
    how ``ld-clump`` reads back only the units a single run wrote: at scale
    many runs share one output directory (like GWAS), so a recursive glob
    would count other runs' units — the run's persisted metadata envelope
    records each unit's written parquet path and
    :meth:`LdClumpResults.for_run` hands them here. When ``explicit_files``
    is ``None`` the engine falls back to recursively globbing the output
    directory (used by ``from_path`` and by the window LD report, which reads
    a single ``.parquet`` file or ``chrom=<C>/part-NNNN.parquet`` shards).

    An explicitly empty tuple is a recorded-empty run, not a missing one:
    :meth:`_dataset` builds a schema-correct empty dataset for it instead of
    letting the inherited branch raise on reads or — worse — substitute the
    whole output directory for ``list_files``, which would fold other runs'
    units into a run that wrote nothing.
    """

    explicit_files: tuple[str, ...] | None = None

    def _parquet_paths(self) -> list[str]:
        if self.explicit_files is not None:
            return list(self.explicit_files)
        fs = self.filesystem
        root = self.root_path
        info = fs.get_file_info(root)
        if info.type == pyarrow.fs.FileType.File:
            return [root]
        if info.type == pyarrow.fs.FileType.Directory:
            selector = pyarrow.fs.FileSelector(root, recursive=True)
            return sorted(
                entry.path
                for entry in fs.get_file_info(selector)
                if entry.type == pyarrow.fs.FileType.File
                and is_results_parquet(entry.path)
            )
        return []

    def _dataset(
        self, *, error_if_no_files: bool = True
    ) -> pyarrow.dataset.FileSystemDataset:
        # The empty-explicit branch must stay empty for every consumer
        # (files, fragments, partitions, filtered reads, count, batches,
        # schema) without ever touching the filesystem, so a run that
        # recorded no paths cannot leak another run's units by discovery.
        if self.explicit_files == ():
            return pyarrow.dataset.dataset(
                [],
                filesystem=self.filesystem,
                partitioning="hive",
                schema=self.schema,
                format="parquet",
            )
        # Two-arg super: `@dataclass(slots=True)` rebuilds the class, so the
        # zero-arg `super()` in this method would resolve against the
        # pre-slots class and fail at runtime ("obj must be an instance or
        # subtype of type").
        return super(LdParquetEngine, self)._dataset(
            error_if_no_files=error_if_no_files
        )
