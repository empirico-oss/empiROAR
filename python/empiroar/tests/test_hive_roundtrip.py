"""Verify that common readers can read Empiroar's Hive-partitioned output."""

from __future__ import annotations

import pathlib

import pyarrow as pa
import pyarrow.dataset as pa_dataset
import pytest

pytest.importorskip("empiroar.core._empiroar")

import empiroar.core._empiroar as _ext
from empiroar.results import GwasResults
from empiroar.results.location import ipc_bytes_to_schema

EXPECTED_CHROMS = {"chr1", "chr2"}
EXPECTED_PHENOTYPES = {"phen1", "phen2", "phen3"}
EXPECTED_SAMPLE_SETS = {"EUR"}
EXPECTED_ROW_COUNT = 18


def _assert_no_dup_partition_cols(colnames: list[str]) -> None:
    """Assert partition columns appear exactly once and no column name repeats."""
    assert len(colnames) == len(set(colnames)), f"duplicate columns: {colnames}"
    for column in ("sample_set_id", "phenotype_id", "chrom"):
        assert colnames.count(column) == 1, (
            f"{column} must appear exactly once, got {colnames}"
        )


def _logical_schema() -> pa.Schema:
    """Return empiroar's full/logical GWAS results schema (partition cols included)."""
    return ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())


class TestPyArrowRoundtrip:
    """Raw PyArrow reads exercise the same call as arrow.py's production dataset path."""

    def test_reads_empiroar_hive_partitions(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        parquet_files = sorted(iter1_gwas_fixture.glob("*/*/*/*.parquet"))
        dataset = pa_dataset.dataset(
            [str(path) for path in parquet_files],
            partitioning="hive",
            partition_base_dir=str(iter1_gwas_fixture),
            schema=_logical_schema(),
            format="parquet",
        )
        table = dataset.to_table()

        _assert_no_dup_partition_cols(table.column_names)
        assert table.num_rows == EXPECTED_ROW_COUNT
        assert set(table.column("sample_set_id").to_pylist()) == EXPECTED_SAMPLE_SETS
        assert set(table.column("phenotype_id").to_pylist()) == EXPECTED_PHENOTYPES
        assert set(table.column("chrom").to_pylist()) == EXPECTED_CHROMS


class TestPolarsRoundtrip:
    """Routed through ``to_polars`` (hive scan_parquet path)."""

    def test_reads_empiroar_hive_partitions(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        pytest.importorskip("polars")
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        df = gwas.results.to_polars().collect()

        _assert_no_dup_partition_cols(df.columns)
        assert df.height == EXPECTED_ROW_COUNT
        assert set(df["sample_set_id"].to_list()) == EXPECTED_SAMPLE_SETS
        assert set(df["phenotype_id"].to_list()) == EXPECTED_PHENOTYPES
        assert set(df["chrom"].to_list()) == EXPECTED_CHROMS


class TestPandasRoundtrip:
    """Routed through ``to_pandas`` (Arrow-materialization path)."""

    def test_reads_empiroar_hive_partitions(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        pytest.importorskip("pandas")
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        df = gwas.results.to_pandas()

        _assert_no_dup_partition_cols(list(df.columns))
        assert len(df) == EXPECTED_ROW_COUNT
        assert set(df["sample_set_id"]) == EXPECTED_SAMPLE_SETS
        assert set(df["phenotype_id"]) == EXPECTED_PHENOTYPES
        assert set(df["chrom"]) == EXPECTED_CHROMS


class TestDuckDbRoundtrip:
    """Raw DuckDB read via ``read_parquet(..., hive_partitioning=true)``.

    Kept in its own class so ``importorskip("duckdb")`` only skips this
    reader when duckdb is unavailable, not the other three.
    """

    def test_reads_empiroar_hive_partitions(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        duckdb = pytest.importorskip("duckdb")

        con = duckdb.connect()
        relation = con.execute(
            "SELECT genetic_entity_id, phenotype_id, sample_set_id, chrom, p_value "
            f"FROM read_parquet('{iter1_gwas_fixture}/**/*.parquet', hive_partitioning=true) "
            "ORDER BY chrom"
        )
        rows = relation.fetchall()
        cols = [column[0] for column in con.description]

        _assert_no_dup_partition_cols(cols)
        pheno_idx = cols.index("phenotype_id")
        ssid_idx = cols.index("sample_set_id")
        chrom_idx = cols.index("chrom")
        assert len(rows) == EXPECTED_ROW_COUNT
        assert {row[pheno_idx] for row in rows} == EXPECTED_PHENOTYPES
        assert {row[ssid_idx] for row in rows} == EXPECTED_SAMPLE_SETS
        assert {row[chrom_idx] for row in rows} == EXPECTED_CHROMS
