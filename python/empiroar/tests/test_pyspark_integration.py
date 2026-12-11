"""Integration coverage for ``ResultsAccessor.to_pyspark``."""

from __future__ import annotations

import contextlib
import pathlib

import pytest

pytest.importorskip("pyspark")

import pyarrow as pa
import pyarrow.parquet as pq
from packaging.version import Version
from pyspark.sql import SparkSession

from empiroar.core.ext.pyspark import REQUIRED_SPARK_CONFS, get_spark_session
from empiroar.core.ext.pyspark import _load_target, _qualify
from empiroar.results import GwasResults, LdPairsResults, filters


@pytest.fixture(scope="module")
def spark_session():
    """Return a correctly configured Spark session for to_pyspark.

    The two confs empiroar requires are sourced from
    ``empiroar.core.ext.pyspark.REQUIRED_SPARK_CONFS`` so the fixture and the
    integration share one source of truth. Most tests use this session; the
    misconfigured case is produced by :func:`misconfigure`, which temporarily
    flips a conf on this single session (only one SparkSession may exist per JVM
    and ``getOrCreate`` mutates the existing one, so a second session cannot be
    built).
    """
    builder = (
        SparkSession.builder.master("local[*]")
        .appName("pyspark-integration")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
    )
    for key, value in REQUIRED_SPARK_CONFS.items():
        builder = builder.config(key, value)
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("WARN")
    yield session
    session.stop()


@pytest.fixture
def misconfigure(spark_session):
    """Temporarily flip a required Spark conf on the shared session.

    Produces the misconfigured case by ``spark.conf.set`` on the single session
    and restoring the original value in teardown, rather than building a second
    session (impossible under the one-SparkSession-per-JVM rule).
    """

    @contextlib.contextmanager
    def _flip(key: str, bad_value: str = "true"):
        original = spark_session.conf.get(key)
        spark_session.conf.set(key, bad_value)
        try:
            yield spark_session
        finally:
            spark_session.conf.set(key, original)

    return _flip


def test_happy_path(
    spark_session, iter1_gwas_fixture: pathlib.Path, assert_no_dup_partition_cols
) -> None:
    """The integration reads Hive partitions and production float values."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    df = accessor.to_pyspark(spark_session)
    rows = df.orderBy("p_value").select("p_value").collect()
    assert len(rows) == 18
    assert_no_dup_partition_cols(df.columns)
    assert dict(df.dtypes)["chrom"] == "string"
    assert [row["p_value"] for row in rows][:2] == [0.01, 0.02]


def test_misconfigured_vectorized_reader_raises(
    spark_session, misconfigure, iter1_gwas_fixture: pathlib.Path
) -> None:
    """A caller session with the vectorized reader on is rejected, naming BYTE_STREAM_SPLIT."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    with misconfigure("spark.sql.parquet.enableVectorizedReader"):
        with pytest.raises(ValueError) as error:
            accessor.to_pyspark(spark_session)
    message = str(error.value)
    assert "spark.sql.parquet.enableVectorizedReader" in message
    assert "BYTE_STREAM_SPLIT" in message


def test_misconfigured_partition_inference_raises(
    spark_session, misconfigure, iter1_gwas_fixture: pathlib.Path
) -> None:
    """A caller session with partition type inference on is rejected by name."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    with misconfigure("spark.sql.sources.partitionColumnTypeInference.enabled"):
        with pytest.raises(ValueError) as error:
            accessor.to_pyspark(spark_session)
    message = str(error.value)
    assert "spark.sql.sources.partitionColumnTypeInference.enabled" in message
    # only the offending conf is reported as a failing-conf bullet; the
    # (still-correct) vectorized-reader conf appears only in the fix snippet,
    # not as a bullet.
    assert "- spark.sql.parquet.enableVectorizedReader" not in message


def test_vectorized_reader_regression_evidence(
    spark_session, misconfigure, iter1_gwas_fixture: pathlib.Path
) -> None:
    """Check the upstream reader behavior and the adapter's decoded float values."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    handoff = accessor._empiroar_filesystem_handoff_for_integrations()
    paths, base_path = _load_target(handoff.root_prefix, handoff.parquet_files, False)
    vectorized_values = None
    with misconfigure("spark.sql.parquet.enableVectorizedReader"):
        reader = spark_session.read.option("basePath", base_path).parquet(*paths)
        if Version(spark_session.version) >= Version("4.3"):
            # Spark 4.3 can decode BYTE_STREAM_SPLIT with the vectorized reader.
            # Assert all values rather than expecting this upstream limitation.
            vectorized_values = sorted(row["p_value"] for row in reader.collect())
        else:
            with pytest.raises(Exception) as error:
                reader.collect()
            message = f"{error.value} {error.value!r}"
            assert "BYTE_STREAM_SPLIT" in message
    rows = accessor.to_pyspark(spark_session).select("p_value").collect()
    assert len(rows) == 18
    assert min(row["p_value"] for row in rows) == 0.01
    if vectorized_values is not None:
        assert vectorized_values == sorted(row["p_value"] for row in rows)


def test_returned_dataframe_uses_caller_session(
    spark_session, iter1_gwas_fixture: pathlib.Path
) -> None:
    """The returned DataFrame belongs to the caller's session (no derived session)."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    df = accessor.to_pyspark(spark_session)
    assert df.sparkSession is spark_session


def test_get_spark_session_satisfies_required_confs(spark_session) -> None:
    """get_spark_session() reuses the active session and satisfies every required conf."""
    session = get_spark_session()
    assert session is spark_session
    for key, value in REQUIRED_SPARK_CONFS.items():
        assert session.conf.get(key).lower() == value.lower()


def test_to_pyspark_without_spark_argument(
    spark_session, iter1_gwas_fixture: pathlib.Path
) -> None:
    """accessor.to_pyspark() with no spark argument works end to end."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    rows = accessor.to_pyspark().select("p_value").collect()
    assert len(rows) == 18


def test_reader_paths_exclude_metadata_and_logs(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    """Reader paths omit non-result directories under a Hive result root."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    handoff = accessor._empiroar_filesystem_handoff_for_integrations()
    paths, _ = _load_target(handoff.root_prefix, handoff.parquet_files, False)
    assert all("metadata" not in path and "logs" not in path for path in paths)


def test_filter_pruning(spark_session, iter1_gwas_fixture: pathlib.Path) -> None:
    """Accessor partition pruning determines the directories Spark reads."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results.filter(
        filters.phenotypes("phen1")
    )
    handoff = accessor._empiroar_filesystem_handoff_for_integrations()
    paths, _ = _load_target(handoff.root_prefix, handoff.parquet_files, True)
    assert all("phenotype_id=phen1" in path for path in paths)
    rows = accessor.to_pyspark(spark_session).select("phenotype_id").collect()
    assert len(rows) == 6
    assert {row["phenotype_id"] for row in rows} == {"phen1"}


def test_sort(spark_session, iter1_gwas_fixture: pathlib.Path) -> None:
    """Accessor sorting is applied to the returned DataFrame."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results.sort("p_value")
    rows = accessor.to_pyspark(spark_session).select("p_value").collect()
    assert [row["p_value"] for row in rows] == sorted(row["p_value"] for row in rows)


def test_limit(spark_session, iter1_gwas_fixture: pathlib.Path) -> None:
    """The integration applies a limit after accessor sorting."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results.sort("p_value")
    rows = accessor.to_pyspark(spark_session, limit=2).select("p_value").collect()
    assert [row["p_value"] for row in rows] == [0.01, 0.02]


def test_empty_result(spark_session, iter1_gwas_fixture: pathlib.Path) -> None:
    """An empty pruned result uses the handoff schema without globbing."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    empty = accessor.filter(filters.phenotypes("does-not-exist")).to_pyspark(
        spark_session
    )
    assert empty.count() == 0
    assert set(empty.columns) == set(accessor._engine.schema.names)


def test_unpartitioned_ld_source(spark_session, tmp_path: pathlib.Path) -> None:
    """Flat LD parquet files are decoded without a Hive base path."""
    path = tmp_path / "pairs.parquet"
    schema = LdPairsResults.get_schema()
    pq.write_table(
        pa.Table.from_pylist(
            [{"variant1": "v1", "variant2": "v2", "r2": 0.5}], schema=schema
        ),
        path,
        column_encoding={"r2": "BYTE_STREAM_SPLIT"},
        use_dictionary=False,
    )
    accessor = LdPairsResults.from_path(str(path)).results
    handoff = accessor._empiroar_filesystem_handoff_for_integrations()
    paths, base_path = _load_target(handoff.root_prefix, handoff.parquet_files, False)
    assert paths == [str(path)]
    assert base_path is None
    assert accessor.to_pyspark(spark_session).select("r2").collect()[0]["r2"] == 0.5


def test_only_filesystem_backed_sources_have_to_pyspark(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    """ResultSet and MetadataAccessor are materialized, not filesystem-backed."""
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    assert not hasattr(gwas.results.take(1), "to_pyspark")
    assert not hasattr(gwas.metadata, "to_pyspark")


def test_rejects_managed_reader_options(
    spark_session, iter1_gwas_fixture: pathlib.Path
) -> None:
    """Reader options that would override the managed paths are rejected."""
    accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results
    for option in ("basePath", "path", "paths"):
        with pytest.raises(ValueError, match=option):
            accessor.to_pyspark(spark_session, **{option: "ignored"})


def test_load_target_hive_paths() -> None:
    """Hive layouts use glob or pruned leaf-directory reader paths."""
    root = "/results"
    files = [
        "/results/sample_set_id=EUR/phenotype_id=p/chrom=1/part.parquet",
        "/results/sample_set_id=EUR/phenotype_id=q/chrom=2/part.parquet",
    ]
    assert _load_target(root, files, False) == (["/results/sample_set_id=*"], root)
    assert _load_target(root, files, True) == (
        [
            "/results/sample_set_id=EUR/phenotype_id=p/chrom=1",
            "/results/sample_set_id=EUR/phenotype_id=q/chrom=2",
        ],
        root,
    )


def test_load_target_flat_directory_and_special_names() -> None:
    """Flat files stay explicit even when filenames contain equals signs."""
    root = "/results/"
    files = ["/results/a=1.parquet", "/results/another.parquet"]
    assert _load_target(root, files, False) == (sorted(files), None)
    assert _load_target(root, ["/results/part.parquet"], False) == (
        ["/results/part.parquet"],
        None,
    )


def test_load_target_normalizes_and_checks_containment() -> None:
    """Separator normalization retains root containment semantics."""
    assert _load_target("/results/", [r"/results\chrom=1\part.parquet"], False) == (
        ["/results/chrom=*"],
        "/results",
    )
    with pytest.raises(ValueError, match="not beneath"):
        _load_target("/results", ["/other/chrom=1/part.parquet"], False)


def test_load_target_rejects_mixed_layouts() -> None:
    """Mixed flat and Hive layouts fail rather than silently dropping files."""
    with pytest.raises(ValueError, match="must not mix"):
        _load_target(
            "/results",
            ["/results/chrom=1/part.parquet", "/results/part.parquet"],
            False,
        )


def test_load_target_uses_each_first_partition_key() -> None:
    """Unfiltered Hive reads retain every distinct top-level partition key."""
    assert _load_target(
        "/results",
        ["/results/chrom=1/a.parquet", "/results/sample_set_id=x/b.parquet"],
        False,
    ) == (["/results/chrom=*", "/results/sample_set_id=*"], "/results")


def test_load_target_empty() -> None:
    """An empty handoff has no reader paths or base path."""
    assert _load_target("/results", [], False) == ([], None)


def test_qualify_paths() -> None:
    """Path qualification preserves local paths and handles configured schemes."""
    assert _qualify("/results/part.parquet", None, None) == "/results/part.parquet"
    assert _qualify("bucket/results", "gs://", None) == "gs://bucket/results"
    assert _qualify("bucket/results", "s3://", None) == "s3a://bucket/results"
    assert _qualify("bucket/results", "s3://", "s3://") == "s3://bucket/results"
