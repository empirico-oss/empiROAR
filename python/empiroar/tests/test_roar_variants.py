"""ROAR variant reads project columns and prune files before reading rows."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.fs
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.memory import MemoryFileSystem
from obstore.store import MemoryStore

import empiroar.core._empiroar as _ext
from empiroar.core import ConvertConfig, VariantFilterConfig
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import GenomicInterval, RoarDataset
from empiroar.results.filesystem import ResultStorage
from empiroar.results.filters import Filter

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


@pytest.fixture
def roar_root(tmp_path: Path) -> Path:
    """Write ROAR-style files and a summary in nonlexical partition order."""
    mappings: list[dict[str, object]] = []
    for chrom, part, positions in [
        ("chr2", 0, [14, 12]),
        ("chr1", 0, [2, 6, 10, 20]),
        ("chr1", 1, [100, 120]),
    ]:
        relative = f"chrom={chrom}/part-{part}.parquet"
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        n_rows = len(positions)
        pq.write_table(
            pa.table(
                {
                    "chrom": [chrom] * n_rows,
                    "pos": pa.array(positions, pa.uint32()),
                    "genetic_entity_id": [f"{chrom}:{pos}:A:G" for pos in positions],
                    "ref": ["A"] * n_rows,
                    "alt": ["G"] * n_rows,
                    "encoded_allele_is_alt": [True] * n_rows,
                    "encoded_allele_flip": [False] * n_rows,
                    "genotypes": [b"\x01\x02\x03"] * n_rows,
                }
            ),
            path,
            row_group_size=2,
        )
        mappings.append(
            {
                "chrom": chrom,
                "min_pos": min(positions),
                "max_pos": max(positions),
                "file_path": relative,
                "row_count": n_rows,
            }
        )
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "total_sample_count": 0,
                "total_entity_count": 8,
                "file_mappings": mappings,
                "genetic_entity_type": "variant",
            }
        )
    )
    return tmp_path


def test_construction_does_not_read_the_summary(tmp_path: Path) -> None:
    # A terminal read must fail, but even the malformed summary must not
    # matter while constructing a dataset, getting its view or subsetting.
    (tmp_path / "metadata.json").write_text("{")
    dataset = RoarDataset.from_path(str(tmp_path))
    selected = dataset.variants.subset([GenomicInterval("01", end=6)])
    with pytest.raises(ValueError):
        selected.count_rows()


def test_view_truthiness_does_not_touch_storage(tmp_path: Path) -> None:
    # `__len__` was removed: defining it made `if dataset.variants:` run a
    # summary read or scan, and on a missing dataset it would raise.
    view = RoarDataset.from_path(str(tmp_path / "missing.roar")).variants
    assert bool(view) is True
    assert not hasattr(view, "count")
    assert not hasattr(type(view), "__len__")


@pytest.mark.parametrize(
    ("chrom", "start", "end"),
    [("chrUn", None, None), ("1", 0, None), ("1", None, -1), ("1", 6, 2)],
)
def test_invalid_regions_are_rejected(
    chrom: str, start: int | None, end: int | None
) -> None:
    with pytest.raises(ValueError):
        GenomicInterval(chrom, start, end)


def test_region_validates_types_and_accepts_integer_scalars(roar_root: Path) -> None:
    np = pytest.importorskip("numpy")
    assert GenomicInterval("1", np.int64(10)).start == 10
    with pytest.raises(TypeError, match="chrom"):
        GenomicInterval(1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="GenomicInterval"):
        RoarDataset.from_path(str(roar_root)).variants.subset("chr1")  # type: ignore[arg-type]


def test_regions_are_unioned_without_reordering_rows(roar_root: Path) -> None:
    variants = RoarDataset.from_path(str(roar_root)).variants
    view = variants.subset(
        [
            GenomicInterval("01", 6, 10),
            GenomicInterval("chr1", end=6),
            GenomicInterval("2", 12),
        ]
    )
    assert view.to_arrow()["pos"].to_pylist() == [14, 12, 2, 6, 10]
    assert view.count_rows() == 5
    assert [r.pos for r in view.to_records()] == [14, 12, 2, 6, 10]
    with pytest.raises(TypeError, match="subset"):
        view.subset([GenomicInterval("1")])


def test_empty_union_has_defaults_without_opening_parquet(roar_root: Path) -> None:
    for path in roar_root.glob("chrom=*/*.parquet"):
        path.write_bytes(b"not parquet")
    view = RoarDataset.from_path(str(roar_root)).variants.subset([])
    assert view.count_rows() == 0
    table = view.to_arrow()
    assert table.num_rows == 0
    assert table.column_names == ["chrom", "pos", "genetic_entity_id", "ref", "alt"]


def test_projection_pruning_and_batch_streaming(roar_root: Path) -> None:
    # Prune a different chromosome, a disjoint file in the same chromosome,
    # and a file not committed into the summary at all.
    (roar_root / "chrom=chr2/part-0.parquet").write_bytes(b"not parquet")
    (roar_root / "chrom=chr1/part-1.parquet").write_bytes(b"not parquet")
    (roar_root / "chrom=chr1/unlisted.parquet").write_bytes(b"not parquet")
    view = RoarDataset.from_path(str(roar_root)).variants.subset(
        [GenomicInterval("1", 6, 10)]
    )
    assert len(view.list_files()) == 1
    assert view.count_rows() == 2
    columns = ["encoded_allele_flip", "pos", "info"]
    arrow = view.to_arrow(columns=columns)
    assert arrow.column_names == columns
    assert arrow["pos"].to_pylist() == [6, 10]
    assert arrow["encoded_allele_flip"].to_pylist() == [False, False]
    assert arrow["info"].to_pylist() == [None, None]
    batches = [
        b for b in view.iter_batches(batch_size=1, columns=columns) if b.num_rows
    ]
    assert [b.num_rows for b in batches] == [1, 1]
    assert pa.Table.from_batches(batches).equals(arrow)
    with pytest.raises(ValueError, match="genotypes"):
        view.to_arrow(columns=["genotypes"])


def test_count_uses_summary_without_opening_any_parquet(roar_root: Path) -> None:
    for path in roar_root.glob("chrom=*/*.parquet"):
        path.unlink()
    variants = RoarDataset.from_path(str(roar_root)).variants
    assert variants.count_rows() == 8


def test_summary_without_total_scans_only_committed_footers(roar_root: Path) -> None:
    summary = roar_root / "metadata.json"
    raw = json.loads(summary.read_text())
    del raw["total_entity_count"]
    summary.write_text(json.dumps(raw))
    (roar_root / "chrom=chr1/unlisted.parquet").write_bytes(b"not parquet")
    assert RoarDataset.from_path(str(roar_root)).variants.count_rows() == 8


def test_missing_summary_uses_partitions_and_footers(roar_root: Path) -> None:
    (roar_root / "metadata.json").unlink()
    dataset = RoarDataset.from_path(str(roar_root))
    assert dataset.summary is None
    assert dataset.variants.count_rows() == 8
    (roar_root / "chrom=chr2/part-0.parquet").write_bytes(b"not parquet")
    view = dataset.variants.subset([GenomicInterval("1", end=20)])
    assert view.count_rows() == 4
    assert view.to_arrow()["pos"].to_pylist() == [2, 6, 10, 20]


@pytest.mark.parametrize("with_summary", [True, False])
def test_subset_does_not_silently_skip_noncanonical_partitions(
    roar_root: Path, with_summary: bool
) -> None:
    summary = roar_root / "metadata.json"
    if with_summary:
        data = json.loads(summary.read_text())
        for mapping in data["file_mappings"]:
            if mapping["chrom"] == "chr1":
                mapping["chrom"] = "01"
                mapping["file_path"] = mapping["file_path"].replace("=chr1/", "=01/")
        summary.write_text(json.dumps(data))
    else:
        summary.unlink()
    (roar_root / "chrom=chr1").rename(roar_root / "chrom=01")
    variants = RoarDataset.from_path(str(roar_root)).variants
    assert variants.count_rows() == 8
    assert variants.subset([GenomicInterval("2")]).count_rows() == 2
    with pytest.raises(ValueError, match=r"non-canonical.*01"):
        variants.subset([GenomicInterval("1")]).count_rows()


def test_discovered_paths_follow_chromosome_and_numeric_part_order(
    roar_root: Path,
) -> None:
    (roar_root / "metadata.json").unlink()
    (roar_root / "chrom=chr1/part-0.parquet").rename(
        roar_root / "chrom=chr1/part-2.parquet"
    )
    (roar_root / "chrom=chr1/part-1.parquet").rename(
        roar_root / "chrom=chr1/part-10.parquet"
    )
    (roar_root / "chrom=chr10").mkdir()
    (roar_root / "chrom=chr10/part-0.parquet").write_bytes(
        (roar_root / "chrom=chr2/part-0.parquet").read_bytes()
    )
    paths = RoarDataset.from_path(str(roar_root)).variants.list_files()
    assert [Path(path).relative_to(roar_root).as_posix() for path in paths] == [
        "chrom=chr1/part-2.parquet",
        "chrom=chr1/part-10.parquet",
        "chrom=chr2/part-0.parquet",
        "chrom=chr10/part-0.parquet",
    ]


@pytest.mark.parametrize("kind", ["gene_burden", "composite"])
def test_non_variant_summary_refused_on_read(roar_root: Path, kind: str) -> None:
    summary = roar_root / "metadata.json"
    data = json.loads(summary.read_text())
    summary.write_text(json.dumps({**data, "genetic_entity_type": kind}))
    dataset = RoarDataset.from_path(str(roar_root))
    variants = dataset.variants
    with pytest.raises(ValueError, match=f"non-variant.*{kind}"):
        variants.count_rows()


def test_pandas_is_optional_and_does_not_preflight_a_count(
    roar_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    pytest.importorskip("pandas")
    summary = roar_root / "metadata.json"
    data = json.loads(summary.read_text())
    summary.write_text(json.dumps({**data, "total_entity_count": 100_000_000}))
    view = RoarDataset.from_path(str(roar_root)).variants
    assert view.to_pandas(columns=["pos"])["pos"].tolist() == [
        14,
        12,
        2,
        6,
        10,
        20,
        100,
        120,
    ]
    summary.write_text("{")
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match=r"empiroar\[pandas\]"):
        view.to_pandas()


def test_polars_projection_and_filter_precede_limit(roar_root: Path) -> None:
    pl = pytest.importorskip("polars")
    (roar_root / "chrom=chr1/part-1.parquet").write_bytes(b"not parquet")
    (roar_root / "chrom=chr2/part-0.parquet").write_bytes(b"not parquet")
    view = RoarDataset.from_path(str(roar_root)).variants.subset(
        [GenomicInterval("1", 6, 10)]
    )
    lf = view.to_polars(limit=2, columns=["genetic_entity_id"])
    assert isinstance(lf, pl.LazyFrame)
    assert "Parquet SCAN" in lf.explain()
    assert lf.collect().to_dict(as_series=False) == {
        "genetic_entity_id": ["chr1:6:A:G", "chr1:10:A:G"]
    }
    assert view.sort("pos", increasing=False).to_polars(limit=1).collect()[
        "pos"
    ].to_list() == [10]
    assert view.to_polars(lazy=False).equals(view.to_polars().collect())


def test_polars_refuses_a_filter_it_cannot_translate(roar_root: Path) -> None:
    pytest.importorskip("polars")
    view = RoarDataset.from_path(str(roar_root)).variants.filter(
        Filter(pa.dataset.field("pos") >= 100)
    )
    assert view.to_polars(lazy=False, limit=1)["pos"].to_list() == [100]
    with pytest.raises(TypeError, match=r"filter.*subset"):
        view.to_polars(limit=1)


def test_polars_aligns_legacy_info_fields(roar_root: Path) -> None:
    pytest.importorskip("polars")
    path = roar_root / "chrom=chr2/part-0.parquet"
    table = (
        pq.ParquetFile(path)
        .read()
        .append_column(
            "info",
            pa.array([{"genetic_entity_type": 0, "reference_alignment": "a"}] * 2),
        )
    )
    pq.write_table(table, path)
    view = RoarDataset.from_path(str(roar_root)).variants.subset([GenomicInterval("2")])
    assert (
        view.to_polars(columns=["info"])
        .collect()
        .equals(view.to_polars(columns=["info"], lazy=False))
    )


@pytest.fixture
def literal_roar_root(roar_root: Path) -> Path:
    """Use a valid path whose name would mean something different as a glob."""
    new_root = roar_root / "dataset[1].roar"
    parts = list(roar_root.iterdir())
    new_root.mkdir()
    for part in parts:
        part.rename(new_root / part.name)
    return new_root


def test_polars_reads_literal_file_paths(literal_roar_root: Path) -> None:
    pytest.importorskip("polars")
    view = RoarDataset.from_path(str(literal_roar_root)).variants
    assert view.to_polars(limit=1).collect()["pos"].to_list() == [14]


@pytest.fixture(scope="module")
def roar_spark() -> SparkSession:
    """Use a caller-owned Spark session, just like a notebook or cluster job."""
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    from empiroar.core.ext.pyspark import REQUIRED_SPARK_CONFS

    builder = SparkSession.builder.master("local[2]").appName("roar-variants")
    for key, value in REQUIRED_SPARK_CONFS.items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    yield spark
    spark.stop()


def test_spark_keeps_exact_paths_and_filters_before_limit(
    roar_root: Path, roar_spark: SparkSession
) -> None:
    (roar_root / "chrom=chr1/part-1.parquet").write_bytes(b"not parquet")
    (roar_root / "chrom=chr2/part-0.parquet").write_bytes(b"not parquet")
    view = RoarDataset.from_path(str(roar_root)).variants.subset(
        [GenomicInterval("1", 6, 10)]
    )
    sc = roar_spark.sparkContext
    sc.setJobGroup("test-roar-plan-only", "Build the ROAR variants frame")
    try:
        df = view.to_pyspark(roar_spark, limit=2, columns=["genetic_entity_id"])
        assert not sc.statusTracker().getJobIdsForGroup("test-roar-plan-only")
    finally:
        for key in (
            "spark.jobGroup.id",
            "spark.job.description",
            "spark.job.interruptOnCancel",
        ):
            sc.setLocalProperty(key, None)
    assert df.sparkSession is roar_spark
    assert df.columns == ["genetic_entity_id"]
    assert len(df.inputFiles()) == 1
    assert [r.genetic_entity_id for r in df.collect()] == ["chr1:6:A:G", "chr1:10:A:G"]
    with pytest.raises(TypeError, match=r"filter.*subset"):
        view.filter(Filter(pa.dataset.field("pos") >= 100)).to_pyspark(
            roar_spark, limit=1
        )


def test_spark_reads_literal_file_paths(
    literal_roar_root: Path, roar_spark: SparkSession
) -> None:
    view = RoarDataset.from_path(str(literal_roar_root)).variants
    assert view.to_pyspark(roar_spark).count() == 8


def test_dataset_logs_handle_empty_and_existing_logs(roar_root: Path) -> None:
    dataset = RoarDataset.from_path(str(roar_root))
    assert dataset.logs.list_files() == []
    log_path = roar_root / "logs" / "convert_run__small.log"
    log_path.parent.mkdir()
    log_path.write_text("hello\n")
    assert dataset.logs.list_files() == [str(log_path)]
    assert dataset.logs.read("small") == "hello\n"


def test_arrow_does_not_decode_genotype_pages(roar_root: Path) -> None:
    path = roar_root / "chrom=chr1/part-0.parquet"
    metadata = pq.read_metadata(path)
    data = bytearray(path.read_bytes())
    for i in range(metadata.num_row_groups):
        chunk = metadata.row_group(i).column(metadata.num_columns - 1)
        assert chunk.path_in_schema == "genotypes"
        offset = chunk.dictionary_page_offset or chunk.data_page_offset
        data[offset : offset + chunk.total_compressed_size] = bytes(
            chunk.total_compressed_size
        )
    path.write_bytes(data)
    with pytest.raises(OSError):
        pq.read_table(path, columns=["genotypes"])

    view = RoarDataset.from_path(str(roar_root)).variants.subset(
        [GenomicInterval("1", 6, 10)]
    )
    assert view.to_arrow()["pos"].to_pylist() == [6, 10]


@pytest.mark.parametrize(
    ("scheme", "uri"), [(_ext.Scheme.S3, "s3://"), (_ext.Scheme.Gcs, "gs://")]
)
def test_remote_dataset_uses_bucket_inclusive_summary_paths(
    roar_root: Path, scheme: _ext.Scheme, uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = MemoryFileSystem(skip_instance_cache=True)
    root = "bucket/roar"
    for path in roar_root.rglob("*"):
        if path.is_file():
            fs.pipe_file(
                f"{root}/{path.relative_to(roar_root).as_posix()}", path.read_bytes()
            )
    fs.pipe_file(f"{root}/logs/sample_run__small.log", b"log\n")
    store = MemoryStore()
    store.put("roar/metadata.json", (roar_root / "metadata.json").read_bytes())
    storage = replace(
        ResultStorage.from_local(str(roar_root)),
        filesystem=pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(fs)),
        root_prefix=root,
        _scheme=scheme,
        _bucket="bucket",
        _list_prefix="roar",
        _store=store,
    )

    def create_remote(spec: _ext._FilesystemSpec) -> ResultStorage:
        assert spec.scheme == scheme
        assert spec.bucket == "bucket"
        assert spec.root_prefix == "roar"
        return storage

    monkeypatch.setattr(ResultStorage, "create", staticmethod(create_remote))
    dataset = RoarDataset.from_path(f"{uri}{root}")
    assert dataset.variants.count_rows() == 8
    assert dataset.variants.subset([GenomicInterval("2")]).to_arrow()[
        "pos"
    ].to_pylist() == [14, 12]
    assert dataset.logs.read("small") == "log\n"


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        (
            "s3",
            {
                "aws_access_key_id": "fixture-key",
                "aws_secret_access_key": "fixture-secret",
            },
        ),
        ("gs", {"bearer_token": "fixture-token"}),
    ],
)
def test_polars_remote_uses_the_storage_credential_provider_unless_overridden(
    roar_root: Path,
    scheme: str,
    expected: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pl = pytest.importorskip("polars")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fixture-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fixture-secret")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.setenv("EMPIROAR_GCS_BEARER_TOKEN", "fixture-token")
    uri = f"{scheme}://bucket/roar"
    storage = ResultStorage.create(_ext.extract_filesystem_spec(uri))
    fs = MemoryFileSystem(skip_instance_cache=True)
    storage = replace(
        storage, filesystem=pyarrow.fs.PyFileSystem(pyarrow.fs.FSSpecHandler(fs))
    )
    monkeypatch.setattr(ResultStorage, "create", staticmethod(lambda _: storage))
    monkeypatch.setattr(
        ResultStorage,
        "read_output_bytes",
        lambda self, name: (roar_root / name).read_bytes(),
    )
    scan = pl.scan_parquet
    observed: list[dict[str, str]] = []

    def local_scan(paths, **options):
        provider = options.pop("credential_provider")
        observed.append(provider()[0])
        assert paths == [f"{uri}/chrom=chr2/part-0.parquet"]
        return scan([str(roar_root / "chrom=chr2/part-0.parquet")], **options)

    monkeypatch.setattr(pl, "scan_parquet", local_scan)
    view = RoarDataset.from_path(uri).variants.subset([GenomicInterval("2")])
    assert view.to_polars().collect()["pos"].to_list() == [14, 12]
    override = {"selected_by": "caller"}
    view.to_polars(credential_provider=lambda: (override, None)).collect()
    assert observed == [expected, override]


def test_convert_variant_view_matches_exported_bim_and_can_feed_variant_filter(
    tmp_path: Path,
) -> None:
    """Compare the native file writer/exporter with the projected Python view."""
    bed, bim, fam = write_mini_plink(tmp_path / "plink")
    raw = RoarDataset.from_run(
        ConvertConfig(
            str(tmp_path / "data.roar"),
            bed=str(bed),
            bim=str(bim),
            fam=str(fam),
            threads=1,
        ).run()
    )
    prefix = tmp_path / "export"
    ConvertConfig(str(prefix), input=raw, to="plink", threads=1).run()
    expected = []
    for line in prefix.with_suffix(".bim").read_text().splitlines():
        chrom, identifier, _, pos, alt, ref = line.split()
        expected.append((GenomicInterval(chrom).chrom, int(pos), identifier, ref, alt))
    observed = [
        (r.chrom, r.pos, r.genetic_entity_id, r.ref, r.alt)
        for r in raw.variants.to_records()
    ]
    assert observed == expected

    keep_id = expected[-1][2]
    extract = tmp_path / "extract.txt"
    extract.write_text(f"{keep_id}\n")
    filtered = RoarDataset.from_run(
        VariantFilterConfig(
            input=raw,
            output=str(tmp_path / "filtered.roar"),
            variant_list=str(extract),
            threads=1,
        ).run()
    )
    assert filtered.variants.count_rows() == 1
    assert filtered.variants.to_arrow(columns=["genetic_entity_id"]).to_pydict() == {
        "genetic_entity_id": [keep_id]
    }


def test_variant_views_see_a_summary_written_after_they_were_built(
    roar_root: Path,
) -> None:
    # An absent summary must not be pinned: the view built early picks up the
    # summary's entity count once metadata.json appears.
    summary = roar_root / "metadata.json"
    contents = summary.read_text()
    summary.unlink()
    dataset = RoarDataset.from_path(str(roar_root))
    variants = dataset.variants
    assert dataset.summary is None
    assert variants.count_rows() == 8

    raw = json.loads(contents)
    raw["total_entity_count"] = 123
    summary.write_text(json.dumps(raw))
    assert dataset.summary is not None
    assert variants.count_rows() == 123


def test_variant_views_share_one_source(roar_root: Path) -> None:
    variants = RoarDataset.from_path(str(roar_root)).variants
    views = [
        variants.subset([GenomicInterval("1")]),
        variants.filter(Filter(pa.dataset.field("pos") > 1)),
        variants.sort("pos"),
    ]
    assert all(view._source is variants._source for view in views)
