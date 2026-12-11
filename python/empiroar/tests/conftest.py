"""Pytest fixtures for empiroar package tests."""

from __future__ import annotations

import pathlib

import pytest

import empiroar.core._empiroar as _ext
from empiroar.dev.fixtures import write_iter1_gwas_fixture
from empiroar.results.location import ipc_bytes_to_schema


@pytest.fixture(scope="session")
def iter1_gwas_fixture(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """GWAS output directory (3 phenotypes x 2 chroms x 1 sample_set, 18 rows).

    Generated once per session into a pytest tmp dir rather than cached in the
    source tree: the writer uses ``existing_data_behavior="delete_matching"`` with
    pyarrow's random UUID filenames, so an in-repo copy gets deleted and replaced
    on regeneration, dirtying the working tree.

    The files carry the column types the empiroar writer produces (the logical
    results schema), not the types pyarrow would infer from the Python rows:
    readers that apply the dataset schema strictly, like the lazy Polars scan,
    cannot cast an inferred ``int64`` column to ``uint32`` or a ``null`` column to
    ``string``.
    """
    schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
    return write_iter1_gwas_fixture(
        tmp_path_factory.mktemp("iter1_gwas"), schema=schema
    )


def _assert_no_dup_partition_cols(colnames: list[str]) -> None:
    """Assert partition columns appear exactly once and no column name repeats.

    Args:
        colnames: Column names as returned by a reader (order-independent).
    """
    assert len(colnames) == len(set(colnames)), f"duplicate columns: {colnames}"
    for column in ("sample_set_id", "phenotype_id", "chrom"):
        assert colnames.count(column) == 1, (
            f"{column} must appear exactly once, got {colnames}"
        )


@pytest.fixture(name="assert_no_dup_partition_cols")
def fixture_assert_no_dup_partition_cols():
    """Provide the shared partition-column assertion to integration tests."""
    return _assert_no_dup_partition_cols
