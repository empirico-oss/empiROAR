"""End-to-end tests for ``to_polars`` on accessors and result sets."""

from __future__ import annotations

import pathlib
import shutil
from collections.abc import Callable

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("polars")

import polars as pl
from polars.testing import assert_frame_equal

from empiroar.dev.fixtures import write_iter1_gwas_fixture
from empiroar.results import GwasResults, filters
from empiroar.core.ext.polars import _parquet_paths_for_handoff
from empiroar.results.accessors.results import ResultsAccessor


class _FakeFragment:
    def __init__(self, path: str | None) -> None:
        self.path = path


class _FakeRemoteDataset:
    """Minimal duck-typed dataset with a non-local filesystem."""

    filesystem = object()  # not a pyarrow LocalFileSystem -> remote branch

    def __init__(self, paths: list[str | None]) -> None:
        self._paths = paths

    def get_fragments(self, filter: object | None = None) -> list[_FakeFragment]:
        return [_FakeFragment(p) for p in self._paths]


class TestParquetPathsSchemePreservation:
    def test_prepends_s3_scheme_from_uri_prefix(self) -> None:
        ds = _FakeRemoteDataset(["bucket/key/part=1/a.parquet", "bucket/key/b.parquet"])
        paths = _parquet_paths_for_handoff(ds, None, "s3://")  # type: ignore[arg-type]
        # Fragment order is kept: the Arrow path reads in it, and a sort's tie
        # order depends on it.
        assert paths == [
            "s3://bucket/key/part=1/a.parquet",
            "s3://bucket/key/b.parquet",
        ]

    def test_prepends_gs_scheme_from_uri_prefix(self) -> None:
        ds = _FakeRemoteDataset(["bucket/key/a.parquet"])
        paths = _parquet_paths_for_handoff(ds, None, "gs://")  # type: ignore[arg-type]
        assert paths == ["gs://bucket/key/a.parquet"]

    def test_preserves_fragment_that_already_has_scheme(self) -> None:
        ds = _FakeRemoteDataset(["s3://bucket/key/a.parquet"])
        paths = _parquet_paths_for_handoff(ds, None, "s3://")  # type: ignore[arg-type]
        assert paths == ["s3://bucket/key/a.parquet"]

    def test_none_prefix_on_unqualified_remote_path_raises(self) -> None:
        # A remote fragment without its own scheme needs uri_prefix to qualify it;
        # there is no default (the old ``or "gs://"`` fallback was removed).
        ds = _FakeRemoteDataset(["bucket/key/a.parquet"])
        with pytest.raises(ValueError, match="uri_prefix is required"):
            _parquet_paths_for_handoff(ds, None, None)  # type: ignore[arg-type]


def test_to_polars_eager_results_filter_sort(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = (
        gwas.results.filter(filters.phenotypes("phen1"))
        .sort("p_value")
        .to_polars(lazy=False)
    )
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 6
    assert (df["phenotype_id"] == "phen1").all()


def test_to_polars_eager_limit(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.to_polars(10, lazy=False)
    assert len(df) == 10


def test_to_polars_eager_metadata(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.metadata.to_polars(lazy=False)
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 2


def test_to_polars_eager_result_set(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    rs = gwas.results.take(3)
    df = rs.to_polars(lazy=False)
    assert isinstance(df, pl.DataFrame)
    assert len(df) == 3


def test_to_polars_eager_rejects_scan_options(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    with pytest.raises(TypeError, match="rechunk"):
        gwas.results.to_polars(lazy=False, rechunk=True)  # type: ignore[call-overload]


def test_to_polars_defaults_to_lazy(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    assert isinstance(gwas.results.to_polars(), pl.LazyFrame)
    assert isinstance(gwas.results.to_polars(lazy=True), pl.LazyFrame)
    assert isinstance(gwas.metadata.to_polars(), pl.LazyFrame)
    assert isinstance(gwas.results.take(3).to_polars(), pl.LazyFrame)


def test_to_polars_lazy_filter(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    lf = gwas.results.filter(filters.phenotypes("phen1")).to_polars()
    df = lf.collect()
    assert len(df) == 6
    assert (df["phenotype_id"] == "phen1").all()


def test_to_polars_lazy_sort(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    lf = gwas.results.filter(filters.phenotypes("phen1")).sort("p_value").to_polars()
    assert lf.collect()["p_value"].to_list() == [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]


def test_to_polars_lazy_sort_descending(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.sort("p_value", increasing=False).to_polars().collect()
    assert df["p_value"].to_list() == sorted(df["p_value"].to_list(), reverse=True)


def test_to_polars_lazy_sort_limit(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.sort("p_value").to_polars(limit=2).collect()
    assert len(df) == 2
    assert df["p_value"].to_list() == [0.01, 0.02]


def test_to_polars_lazy_forwards_scan_options(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.to_polars(row_index_name="row_nr").collect()
    assert df.columns[0] == "row_nr"
    assert df["row_nr"].to_list() == list(range(len(df)))


def test_to_polars_lazy_empty_filter_is_typed(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    """A filter matching no partition yields an empty frame with the full schema."""
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    accessor = gwas.results.filter(filters.phenotypes("does-not-exist"))
    df = accessor.to_polars().collect()
    assert df.height == 0
    assert set(df.columns) == set(accessor._engine.schema.names)  # type: ignore[attr-defined]


def test_to_polars_lazy_fallback_for_materialized_sources(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    assert gwas.results.take(3).to_polars().collect().height == 3
    assert gwas.results.take(3).to_polars(limit=1).collect().height == 1
    assert gwas.metadata.to_polars().collect().height == 2


def test_to_polars_lazy_does_not_materialize_arrow(
    iter1_gwas_fixture: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lazy accessor path scans parquet instead of building an Arrow table."""
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    accessor = gwas.results.filter(filters.phenotypes("phen1")).sort("p_value")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("lazy to_polars must not materialize an Arrow table")

    monkeypatch.setattr(
        ResultsAccessor, "_empiroar_arrow_table_for_integrations", forbidden
    )
    engine_type = type(accessor._engine)
    monkeypatch.setattr(engine_type, "to_arrow_table", forbidden)
    monkeypatch.setattr(engine_type, "to_arrow_batches", forbidden)
    lf = accessor.to_polars(limit=3)
    assert lf.collect().height == 3


# -- Parity of the lazy scan with the Arrow path ----------------------
#
# ``to_polars(lazy=False)`` reads through pyarrow and casts to the dataset
# schema; ``to_polars()`` scans parquet with Polars. Both must return the same
# frame for the same accessor. ``iter1_gwas_fixture`` writes its files with the
# production column types; with pyarrow-inferred types (int64, null) the scan
# cannot cast them to the dataset schema.


def _copy_tree(source: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    destination = tmp_path / "gwas"
    shutil.copytree(source, destination)
    return destination


def _assert_scan_matches_arrow(accessor: object) -> pl.DataFrame:
    """Assert the lazy scan equals the Arrow path (dtypes, order, rows); return it."""
    eager = accessor.to_polars(lazy=False)  # type: ignore[attr-defined]
    lazy = accessor.to_polars().collect()  # type: ignore[attr-defined]
    assert lazy.schema == eager.schema
    assert list(lazy.schema.items()) == list(eager.schema.items())
    assert_frame_equal(lazy, eager)
    return lazy


def test_scan_matches_arrow_on_fixture(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = _assert_scan_matches_arrow(gwas.results.sort("position"))
    assert df.height == 18
    # Partition columns follow the logical schema, not the end of the frame.
    assert df.columns[:4] == [
        "genetic_entity_id",
        "phenotype_id",
        "sample_set_id",
        "chrom",
    ]
    assert df.schema["position"] == pl.UInt32
    assert df.schema["aaf"] == pl.Float32


def test_scan_matches_arrow_with_filter_and_limit(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    accessor = gwas.results.filter(filters.phenotypes("phen2")).sort(
        "position", increasing=False
    )
    eager = accessor.to_polars(lazy=False, limit=4)
    lazy = accessor.to_polars(limit=4).collect()
    assert_frame_equal(lazy, eager)
    assert lazy.height == 4


def test_scan_keeps_numeric_partition_values_as_strings(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """``chrom=1`` must stay Utf8 (hive interop contract), not become an integer."""
    root = _copy_tree(iter1_gwas_fixture, tmp_path)
    for directory in list(root.rglob("chrom=chr*")):
        directory.rename(directory.with_name(directory.name.replace("=chr", "=")))
    gwas = GwasResults.from_path(str(root))
    df = _assert_scan_matches_arrow(gwas.results.sort("position"))
    assert df.schema["chrom"] == pl.String
    assert set(df["chrom"].to_list()) == {"1", "2"}


def _rewrite_one_file(
    root: pathlib.Path, edit: Callable[[pa.Table], pa.Table]
) -> pathlib.Path:
    """Replace the first parquet file under ``root`` with ``edit`` of its table."""
    path = sorted(root.rglob("*.parquet"))[0]
    pq.write_table(edit(pq.read_table(path)), path)
    return path


def test_scan_reads_files_missing_a_column(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """An older run that lacks a column reads as nulls, as on the Arrow path."""
    root = _copy_tree(iter1_gwas_fixture, tmp_path)
    # Not the first file Polars sees, which would define its schema without the
    # schema we pass; the lazy path must not depend on file order.
    paths = sorted(root.rglob("*.parquet"))
    for path in (paths[0], paths[-1]):
        table = pq.read_table(path).drop_columns(["odds_ratio", "aaf"])
        pq.write_table(table, path)
    gwas = GwasResults.from_path(str(root))
    df = _assert_scan_matches_arrow(gwas.results.sort("position"))
    assert df["aaf"].null_count() == 6
    assert df.schema["aaf"] == pl.Float32


def test_scan_casts_widened_and_float_precision_drift(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    root = _copy_tree(iter1_gwas_fixture, tmp_path)

    def drift(table: pa.Table) -> pa.Table:
        schema = table.schema
        table = table.set_column(
            schema.get_field_index("position"),
            "position",
            table["position"].cast(pa.uint16()),
        )
        return table.set_column(
            schema.get_field_index("aaf"), "aaf", table["aaf"].cast(pa.float64())
        )

    _rewrite_one_file(root, drift)
    gwas = GwasResults.from_path(str(root))
    df = _assert_scan_matches_arrow(gwas.results.sort("position"))
    assert df.schema["position"] == pl.UInt32
    assert df.schema["aaf"] == pl.Float32


@pytest.mark.parametrize("increasing", [True, False])
def test_scan_sort_places_nulls_and_nan_like_arrow(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path, increasing: bool
) -> None:
    """pyarrow keeps NaN then nulls last in both directions; Polars does not."""
    root = _copy_tree(iter1_gwas_fixture, tmp_path)

    def with_gaps(table: pa.Table) -> pa.Table:
        values = table["p_value"].to_pylist()
        values[0] = None
        values[1] = float("nan")
        return table.set_column(
            table.schema.get_field_index("p_value"),
            "p_value",
            pa.array(values, pa.float64()),
        )

    _rewrite_one_file(root, with_gaps)
    gwas = GwasResults.from_path(str(root))
    df = _assert_scan_matches_arrow(gwas.results.sort("p_value", increasing=increasing))
    tail = df["p_value"].to_list()[-2:]
    assert tail[0] != tail[0]  # NaN
    assert tail[1] is None


def test_scan_row_index_and_file_paths_columns_stay_outside_the_schema(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    names = gwas.results.to_polars(lazy=False).columns
    df = gwas.results.to_polars(
        row_index_name="row_nr", include_file_paths="src"
    ).collect()
    assert df.columns == ["row_nr", *names, "src"]


def test_scan_cast_options_override_is_respected(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A caller can opt back into strict dtypes; drift then fails the scan."""
    root = _copy_tree(iter1_gwas_fixture, tmp_path)
    _rewrite_one_file(
        root,
        lambda t: t.set_column(
            t.schema.get_field_index("aaf"), "aaf", t["aaf"].cast(pa.float64())
        ),
    )
    gwas = GwasResults.from_path(str(root))
    lazy = gwas.results.to_polars(cast_options=pl.ScanCastOptions())
    with pytest.raises(pl.exceptions.SchemaError):
        lazy.collect()


@pytest.mark.parametrize("column", ["chrom", "phenotype_id", "sample_set_id"])
@pytest.mark.parametrize("limit", [None, 5])
def test_scan_breaks_sort_ties_like_arrow(
    iter1_gwas_fixture: pathlib.Path, column: str, limit: int | None
) -> None:
    """Sorting on a partition key (all ties) keeps the same rows as the Arrow path."""
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    accessor = gwas.results.sort(column)
    assert_frame_equal(
        accessor.to_polars(limit=limit).collect(),
        accessor.to_polars(lazy=False, limit=limit),
    )


def test_scan_without_sort_returns_arrow_row_order(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    _assert_scan_matches_arrow(gwas.results)


def test_scan_ignores_columns_outside_the_schema(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    root = _copy_tree(iter1_gwas_fixture, tmp_path)
    _rewrite_one_file(
        root, lambda t: t.append_column("extra", pa.array([1] * t.num_rows))
    )
    gwas = GwasResults.from_path(str(root))
    df = _assert_scan_matches_arrow(gwas.results.sort("position"))
    assert "extra" not in df.columns


def test_scan_raises_on_file_dtype_that_cannot_widen(
    iter1_gwas_fixture: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """int64 into a uint32 column is a narrowing cast, which scans do not do."""
    root = _copy_tree(iter1_gwas_fixture, tmp_path)
    _rewrite_one_file(
        root,
        lambda t: t.set_column(
            t.schema.get_field_index("position"),
            "position",
            t["position"].cast(pa.int64()),
        ),
    )
    gwas = GwasResults.from_path(str(root))
    with pytest.raises(pl.exceptions.SchemaError, match="position"):
        gwas.results.to_polars().collect()


@pytest.mark.parametrize("option", ["schema", "hive_schema", "hive_partitioning"])
def test_scan_rejects_options_derived_from_the_dataset_schema(
    iter1_gwas_fixture: pathlib.Path, option: str
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    with pytest.raises(TypeError, match=option):
        gwas.results.to_polars(**{option: None})  # type: ignore[call-overload]


def test_scan_rejects_schema_owned_options_even_when_no_fragment_matches(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    accessor = gwas.results.filter(filters.phenotypes("does-not-exist"))
    with pytest.raises(TypeError, match="hive_partitioning"):
        accessor.to_polars(hive_partitioning=False)  # type: ignore[call-overload]


def test_eager_path_casts_files_written_with_inferred_types(
    tmp_path: pathlib.Path,
) -> None:
    """The Arrow path casts pyarrow-inferred int64/null files to the schema.

    ``iter1_gwas_fixture`` is written with production types, so this keeps the
    eager path's casting covered with files that do not match the schema.
    """
    root = write_iter1_gwas_fixture(tmp_path / "inferred")
    df = GwasResults.from_path(str(root)).results.to_polars(lazy=False)
    assert df.schema["position"] == pl.UInt32
    assert df.schema["aaf"] == pl.Float32
    assert df.schema["score_p_value"] == pl.Float64
