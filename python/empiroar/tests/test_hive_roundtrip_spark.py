"""Verify that Spark can read Empiroar's Hive-partitioned output."""

from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession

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


@pytest.fixture(scope="module")
def spark_session():
    session = (
        SparkSession.builder.master("local[*]")
        .appName("hive-roundtrip")
        # keep the JVM lightweight for CI
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        # Spark's vectorized reader does not support BYTE_STREAM_SPLIT encoding.
        .config("spark.sql.parquet.enableVectorizedReader", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("WARN")
    yield session
    session.stop()


class TestSparkRoundtrip:
    """Spark partition discovery over Empiroar-written Parquet files."""

    @pytest.mark.integration
    def test_reads_empiroar_hive_partitions(
        self, spark_session, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        parquet_files = sorted(iter1_gwas_fixture.glob("*/*/*/*.parquet"))
        df = spark_session.read.option("basePath", str(iter1_gwas_fixture)).parquet(
            *[str(path) for path in parquet_files]
        )

        _assert_no_dup_partition_cols(df.columns)
        assert dict(df.dtypes)["chrom"] == "string"

        rows = df.select(
            "sample_set_id", "phenotype_id", "chrom", "genetic_entity_id", "p_value"
        ).collect()

        assert len(rows) == EXPECTED_ROW_COUNT
        assert {row["sample_set_id"] for row in rows} == EXPECTED_SAMPLE_SETS
        assert {row["phenotype_id"] for row in rows} == EXPECTED_PHENOTYPES
        assert {row["chrom"] for row in rows} == EXPECTED_CHROMS
