"""Tests for engines, accessors, and GwasResults integration."""

from __future__ import annotations

import logging
import pathlib
import tempfile

import pyarrow.fs as pa_fs
import pytest

import empiroar.core._empiroar as _ext
from empiroar.results import GwasResults, filters
from empiroar.results.accessors.logs import LogsAccessor
from empiroar.results.engines.arrow import (
    ArrowParquetResultsEngine,
    JsonlMetadataEngine,
)
from empiroar.results.engines.logs import FilesystemLogsEngine
from empiroar.results.filesystem import ResultStorage
from empiroar.results.integration_protocols import SupportsFilesystemHandoff
from empiroar.results.location import ipc_bytes_to_schema, result_location_from_path
from empiroar.results.records.results import GwasResultRecord, ResultSet
from empiroar.results.sort import sort_from_columns


def _arrow_engine(iter1_gwas_fixture: pathlib.Path) -> ArrowParquetResultsEngine:
    loc = result_location_from_path(
        str(iter1_gwas_fixture), schema_ipc=_ext.gwas_results_schema_ipc()
    )
    return ArrowParquetResultsEngine(storage=loc.storage, schema=loc.schema)


class TestGwasResultsIter1:
    def test_filter_sort_take(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        result_set = (
            gwas.results.filter(filters.phenotypes("phen1")).sort("p_value").take(5)
        )
        assert len(result_set) == 5
        assert all(isinstance(r, GwasResultRecord) for r in result_set)
        assert all(r.phenotype_id == "phen1" for r in result_set)

    def test_metadata_get_typed(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        meta = gwas.metadata.get("run001")
        assert meta.run_id == "run001"

    def test_metadata_union_schema_extra_field(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        table = gwas.metadata._empiroar_arrow_table_for_integrations()
        assert table.num_rows == 2
        assert "experiment_label" in table.column_names

    def test_logs_read(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        content = gwas.logs.read("run001")
        assert "Starting run" in content


class TestResultsAccessor:
    def test_frozen_accessor_rejects_attribute_assignment(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        with pytest.raises(TypeError, match="frozen"):
            gwas.results._filter = None  # noqa: SLF001

    def test_list_files_matches_engine(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        phen1_filter = filters.phenotypes("phen1")
        assert len(gwas.results.list_files()) == 6
        files = gwas.results.filter(phen1_filter).list_files()
        assert len(files) == 2
        assert all("phenotype_id=phen1" in f for f in files)

    def test_partitions_returns_hive_partition_keys(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        all_partitions = gwas.results.partitions()
        assert len(all_partitions) == 6
        assert all(
            {"phenotype_id", "chrom", "sample_set_id"} <= set(part.keys())
            for part in all_partitions
        )

        phen1_partitions = gwas.results.filter(filters.phenotypes("phen1")).partitions()
        assert len(phen1_partitions) == 2
        assert {part["phenotype_id"] for part in phen1_partitions} == {"phen1"}

    def test_count_rows_respects_filter(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        assert gwas.results.filter(filters.phenotypes("phen1")).count_rows() == 6

    def test_empiroar_dataset_handoff_for_integrations(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        handoff = gwas.results.filter(
            filters.phenotypes("phen1")
        )._empiroar_dataset_handoff_for_integrations()
        assert handoff.filter is not None
        assert handoff.sort is None
        assert handoff.dataset is not None
        # The handoff dataset is unfiltered: the filter lives in `handoff.filter`,
        # so integrations apply it themselves against all six fixture files.
        assert len(handoff.dataset.files) == 6

    def test_empiroar_filesystem_handoff_for_integrations(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        accessor = GwasResults.from_path(str(iter1_gwas_fixture)).results.sort(
            "p_value"
        )
        handoff = accessor.filter(
            filters.phenotypes("phen1")
        )._empiroar_filesystem_handoff_for_integrations()
        assert isinstance(accessor, SupportsFilesystemHandoff)
        assert handoff.filesystem is accessor._engine.filesystem
        assert handoff.root_prefix == str(iter1_gwas_fixture)
        assert len(handoff.parquet_files) == 2
        assert handoff.schema is not None
        assert handoff.filter is not None
        assert handoff.sort == accessor.sort_spec
        assert handoff.limit is None
        assert handoff.uri_prefix is None

    def test_empiroar_arrow_table_for_integrations(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        table = (
            gwas.results.filter(filters.phenotypes("phen1"))
            .sort("p_value")
            ._empiroar_arrow_table_for_integrations(limit=3)
        )
        assert table.num_rows == 3
        assert table.column("phenotype_id").to_pylist() == ["phen1", "phen1", "phen1"]
        assert table.column("p_value").to_pylist() == [0.01, 0.02, 0.03]

    def test_take_non_streaming_applies_sort(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        result_set = (
            gwas.results.filter(filters.phenotypes("phen1"))
            .sort("p_value")
            .take(5, streaming=False)
        )
        assert [record.p_value for record in result_set] == [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
        ]

    def test_take_streaming_honors_limit(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        result_set = gwas.results.take(4, streaming=True)
        assert len(result_set) == 4

    def test_take_non_streaming_honors_limit(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        result_set = gwas.results.sort("p_value").take(4, streaming=False)
        assert len(result_set) == 4
        assert [record.p_value for record in result_set] == [0.01, 0.02, 0.03, 0.04]

    def test_take_streaming_warns_when_sort_ignored(
        self,
        iter1_gwas_fixture: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from empiroar.results.accessors import results as results_module

        monkeypatch.setattr(
            "empiroar.results.accessors.results.SETTINGS.warn_on_sorted_streaming",
            True,
        )
        monkeypatch.setattr(results_module.logger, "propagate", True)
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        with caplog.at_level(
            logging.WARNING, logger="empiroar.results.accessors.results"
        ):
            gwas.results.sort("p_value").take(1, streaming=True)
        assert any(
            "ignoring sort" in record.message.lower() for record in caplog.records
        )

    def test_to_records_matches_take(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        accessor = gwas.results.filter(filters.phenotypes("phen1")).sort("p_value")
        records = list(accessor.to_records(limit=5, streaming=False))
        taken = accessor.take(5, streaming=False)
        assert len(records) == len(taken)
        assert all(isinstance(record, GwasResultRecord) for record in records)
        assert [record.p_value for record in records] == [
            record.p_value for record in taken
        ]

    def test_to_result_sets_respects_batch_size_and_limit(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        result_sets = list(
            gwas.results.to_result_sets(limit=5, max_batch_size=2, streaming=False)
        )
        assert all(isinstance(rs, ResultSet) for rs in result_sets)
        assert [len(rs) for rs in result_sets] == [2, 1, 2]
        assert sum(len(rs) for rs in result_sets) == 5

    def test_to_result_sets_streaming_yields_batches(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        result_sets = list(
            gwas.results.filter(filters.phenotypes("phen1")).to_result_sets(
                limit=5, max_batch_size=2, streaming=True
            )
        )
        assert len(result_sets) >= 1
        assert sum(len(rs) for rs in result_sets) == 5


class TestResultSetUnion:
    """Empty-identity and concatenation semantics at the ``take``/union boundary.

    ``take`` materializes by unioning one ``ResultSet`` per Arrow batch, so
    a zero-batch read — an empty recorded dataset, or a filter matching no
    rows of a real one — reaches ``union`` with nothing to merge: the empty
    identity is load-bearing, not a corner case.
    """

    def test_union_of_zero_result_sets_is_an_empty_result_set(self) -> None:
        empty = ResultSet.union([])
        assert isinstance(empty, ResultSet)
        assert len(empty) == 0
        assert empty.count_rows() == 0
        assert list(empty) == []
        assert empty.to_dicts() == []

    def test_union_of_an_empty_generator_is_an_empty_result_set(self) -> None:
        # ``take`` hands ``union`` a generator of per-batch sets; the empty
        # identity must hold for generators, not just sequences.
        empty = ResultSet.union(result_set for result_set in [])
        assert isinstance(empty, ResultSet)
        assert len(empty) == 0
        assert empty.to_dicts() == []

    def test_union_concatenates_batches_in_order(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        batch_sets = list(
            gwas.results.to_result_sets(max_batch_size=2, streaming=False)
        )
        assert len(batch_sets) > 1
        union = ResultSet.union(iter(batch_sets))
        assert [record.to_dict() for record in union] == [
            record.to_dict() for record in gwas.results.take(streaming=False)
        ]

    def test_union_keeps_duplicate_records(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        # Union is ordered concatenation, not a dedupe: a row appearing in
        # two inputs appears twice in the union.
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        first = gwas.results.take(2, streaming=False)
        assert len(first) == 2
        doubled = ResultSet.union([first, first])
        assert len(doubled) == 2 * len(first)
        assert list(doubled) == list(first) + list(first)

    @pytest.mark.parametrize(
        "streaming",
        [pytest.param(True, id="streaming"), pytest.param(False, id="materialized")],
    )
    def test_take_filtered_to_zero_rows_returns_empty_result_set(
        self, iter1_gwas_fixture: pathlib.Path, streaming: bool
    ) -> None:
        # A nonempty source filtered to no rows yields zero batches on both
        # paths; ``take`` must return its empty identity, not raise.
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        assert gwas.results.count_rows() == 18
        empty = gwas.results.filter(filters.phenotypes("no-such-phenotype")).take(
            streaming=streaming
        )
        assert isinstance(empty, ResultSet)
        assert len(empty) == 0
        assert empty.to_dicts() == []


class TestEngines:
    def test_arrow_engine_list_and_count(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        assert engine.count_rows(None) == 18
        files = engine.list_files(filters.phenotypes("phen1"))
        assert files
        assert engine.count_rows(filters.phenotypes("phen1")) == 6

    def test_arrow_engine_partitions(self, iter1_gwas_fixture: pathlib.Path) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        partitions = engine.partitions(filters.phenotypes("phen1"))
        assert len(partitions) == 2
        assert all(part["phenotype_id"] == "phen1" for part in partitions)

    def test_arrow_engine_to_arrow_table_sort_and_limit(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        table = engine.to_arrow_table(
            filter=filters.phenotypes("phen1"),
            sort=sort_from_columns("p_value"),
            limit=3,
        )
        assert table.num_rows == 3
        assert table.column("p_value").to_pylist() == [0.01, 0.02, 0.03]

    def test_arrow_engine_to_arrow_batches_limit(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        batches = list(engine.to_arrow_batches(None, batch_size=2, limit=5))
        assert sum(batch.num_rows for batch in batches) == 5
        assert all(batch.num_rows > 0 for batch in batches)

    def test_arrow_engine_to_arrow_batches_without_batch_size(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        batches = list(engine.to_arrow_batches(filters.phenotypes("phen1"), limit=6))
        assert sum(batch.num_rows for batch in batches) == 6

    def test_arrow_engine_empty_directory(self) -> None:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        with tempfile.TemporaryDirectory() as tmpdir:
            loc = result_location_from_path(
                tmpdir, schema_ipc=_ext.gwas_results_schema_ipc()
            )
            engine = ArrowParquetResultsEngine(storage=loc.storage, schema=schema)
            assert engine.list_files(None) == []
            assert engine.partitions(None) == []
            with pytest.raises(FileNotFoundError, match="No .parquet files"):
                engine.count_rows(None)

    def test_jsonl_metadata_engine(self, iter1_gwas_fixture: pathlib.Path) -> None:
        engine = JsonlMetadataEngine(
            filesystem=pa_fs.LocalFileSystem(),
            root_path=str(iter1_gwas_fixture),
            run_prefixes=("gwas_run__",),
        )
        assert len(engine.list_files()) == 2
        assert engine.get("run001")["run_id"] == "run001"

    def test_logs_engine(self, iter1_gwas_fixture: pathlib.Path) -> None:
        engine = FilesystemLogsEngine(
            filesystem=pa_fs.LocalFileSystem(),
            root_path=str(iter1_gwas_fixture),
        )
        assert len(engine.list_files()) == 1
        assert engine.read("run001") == "Starting run\nrun complete\n"
        assert engine.read("run001") == "Starting run\nrun complete\n"


class TestLogsEngineProductionNames:
    """The Layer-2 accessor surface: production ``_run__{id}.log`` naming with
    the legacy fallback, streaming through the shared reader."""

    def _engine(
        self, tmp_path: pathlib.Path
    ) -> tuple[FilesystemLogsEngine, pathlib.Path]:
        logs = tmp_path / "logs"
        logs.mkdir()
        return FilesystemLogsEngine(
            filesystem=pa_fs.LocalFileSystem(), root_path=str(tmp_path)
        ), logs

    def test_read_locates_the_production_name(self, tmp_path: pathlib.Path) -> None:
        engine, logs = self._engine(tmp_path)
        (logs / "gwas_run__r2.log").write_text("alpha\nbeta\n", encoding="utf-8")
        assert engine.read("r2") == "alpha\nbeta\n"

    def test_read_falls_back_to_the_legacy_name(self, tmp_path: pathlib.Path) -> None:
        engine, logs = self._engine(tmp_path)
        (logs / "old.log").write_text("legacy\n", encoding="utf-8")
        assert engine.read("old") == "legacy\n"

    def test_more_than_one_production_match_is_ambiguous(
        self, tmp_path: pathlib.Path
    ) -> None:
        engine, logs = self._engine(tmp_path)
        (logs / "gwas_run__r3.log").write_text("a\n", encoding="utf-8")
        (logs / "wgr_run__r3.log").write_text("b\n", encoding="utf-8")
        with pytest.raises(ValueError, match="r3"):
            engine.read("r3")

    def test_open_reader_streams_lines_through_the_reader(
        self, tmp_path: pathlib.Path
    ) -> None:
        engine, logs = self._engine(tmp_path)
        (logs / "gwas_run__r4.log").write_text("l1\nl2\npartial", encoding="utf-8")
        reader = engine.open_reader("r4")
        assert list(reader.snapshot()) == ["l1", "l2", "partial"]
        assert reader.status(step_terminal=True).availability is not None

    def test_iter_lines_matches_read_splitlines(self, tmp_path: pathlib.Path) -> None:
        engine, logs = self._engine(tmp_path)
        (logs / "gwas_run__r5.log").write_text("x\ny\nz\n", encoding="utf-8")
        accessor = LogsAccessor(engine)
        assert list(accessor.iter_lines("r5")) == ["x", "y", "z"]
        assert list(accessor.iter_lines("r5")) == engine.read("r5").splitlines()


class TestLogsEngineCloudSchemes:
    """Cloud result sets keep their ``gs://``/``s3://`` scheme.

    A remote ``ResultStorage`` filesystem reports ``type_name``
    ``py::fsspec+gs``/``py::fsspec+s3``, so the scheme must come from the
    storage's own prefix (with the fsspec-wrapped type name still recognized
    for engines built from a bare pyarrow filesystem) -- otherwise the bucket
    path is treated as a local path and cloud logs read as silent absence.
    """

    def test_fsspec_shaped_filesystem_still_maps_the_scheme(self) -> None:
        fsspec = pytest.importorskip("obstore.fsspec")
        from pyarrow.fs import FSSpecHandler, PyFileSystem

        filesystem = PyFileSystem(FSSpecHandler(fsspec.FsspecStore("gs")))
        assert filesystem.type_name == "py::fsspec+gs"
        engine = FilesystemLogsEngine(filesystem=filesystem, root_path="b/prefix")
        assert engine._to_uri("b/prefix/logs/gwas_run__r.log") == (
            "gs://b/prefix/logs/gwas_run__r.log"
        )

    def test_s3_shaped_filesystem_maps_the_s3_scheme(self) -> None:
        fsspec = pytest.importorskip("obstore.fsspec")
        from pyarrow.fs import FSSpecHandler, PyFileSystem

        filesystem = PyFileSystem(FSSpecHandler(fsspec.FsspecStore("s3")))
        engine = FilesystemLogsEngine(filesystem=filesystem, root_path="b/prefix")
        assert engine._to_uri("b/prefix/logs/wgr_run__r.log") == (
            "s3://b/prefix/logs/wgr_run__r.log"
        )

    def test_storage_derived_uri_prefix_wins_over_the_type_name(self) -> None:
        storage = ResultStorage.from_gcs(bucket="my-bucket", root_prefix="prefix")
        engine = FilesystemLogsEngine(
            filesystem=storage.filesystem,
            root_path=storage.root_prefix,
            uri_prefix=storage.uri_prefix,
        )
        assert engine.uri_prefix == "gs://"
        assert engine._to_uri("my-bucket/prefix/logs/gwas_run__r.log") == (
            "gs://my-bucket/prefix/logs/gwas_run__r.log"
        )

    def test_default_logs_engine_carries_the_storage_uri_prefix(self) -> None:
        """The production engine wiring derives the prefix from ResultStorage."""
        location = result_location_from_path(
            "gs://bucket/prefix", schema_ipc=_ext.gwas_results_schema_ipc()
        )
        engine = GwasResults._default_logs_engine(location)
        assert engine.uri_prefix == "gs://"
        assert engine._to_uri("bucket/prefix/logs/gwas_run__r.log") == (
            "gs://bucket/prefix/logs/gwas_run__r.log"
        )
