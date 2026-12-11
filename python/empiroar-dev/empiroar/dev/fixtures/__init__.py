"""Shared test fixtures for the empiroar workspace (dev-only, not shipped)."""

from __future__ import annotations

from empiroar.dev.fixtures.generate_iter1_fixture import (
    ensure_parquet_results,
    has_parquet_results,
    write_iter1_gwas_fixture,
)
from empiroar.dev.fixtures.parquet_footer import (
    FOOTER_COMPRESSION,
    column_chunk_metadata,
    column_compression,
    column_encodings,
    first_genotype_shard,
)
from empiroar.dev.fixtures.plink_fixture import write_mini_plink

__all__ = [
    "ensure_parquet_results",
    "has_parquet_results",
    "write_iter1_gwas_fixture",
    "FOOTER_COMPRESSION",
    "column_chunk_metadata",
    "column_compression",
    "column_encodings",
    "first_genotype_shard",
    "write_mini_plink",
]
