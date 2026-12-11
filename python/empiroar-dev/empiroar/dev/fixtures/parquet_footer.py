"""Read Parquet footer metadata for genotype shard validation."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

FOOTER_COMPRESSION = {
    "zstd": "ZSTD",
    "uncompressed": "UNCOMPRESSED",
    "snappy": "SNAPPY",
}


def first_genotype_shard(dataset_root: Path) -> Path:
    parts = sorted(dataset_root.glob("chrom=*/part-*.parquet"))
    if not parts:
        msg = f"no genotype shards under {dataset_root}"
        raise AssertionError(msg)
    return parts[0]


def column_chunk_metadata(path: Path, column: str, *, row_group: int = 0):
    metadata = pq.read_metadata(path)
    row_group_meta = metadata.row_group(row_group)
    for index in range(row_group_meta.num_columns):
        chunk = row_group_meta.column(index)
        if chunk.path_in_schema == column:
            return chunk
    msg = f"column '{column}' not found in {path}"
    raise AssertionError(msg)


def column_compression(path: Path, column: str, *, row_group: int = 0) -> str:
    return column_chunk_metadata(path, column, row_group=row_group).compression


def column_encodings(path: Path, column: str, *, row_group: int = 0) -> set[str]:
    chunk = column_chunk_metadata(path, column, row_group=row_group)
    return set(chunk.encodings)
