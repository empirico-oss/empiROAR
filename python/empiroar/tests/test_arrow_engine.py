"""Additional tests for empiroar.results.engines.arrow."""

from __future__ import annotations

import json
import pathlib
import tempfile
from unittest.mock import patch

import pyarrow.fs as pa_fs
import pytest

import empiroar.core._empiroar as _ext
from empiroar.results.engines.arrow import (
    ArrowParquetResultsEngine,
    JsonlMetadataEngine,
)
from empiroar.results.location import result_location_from_path


def _arrow_engine(iter1_gwas_fixture: pathlib.Path) -> ArrowParquetResultsEngine:
    loc = result_location_from_path(
        str(iter1_gwas_fixture), schema_ipc=_ext.gwas_results_schema_ipc()
    )
    return ArrowParquetResultsEngine(storage=loc.storage, schema=loc.schema)


class TestArrowParquetPartitions:
    def test_partitions_handles_paths_outside_root_prefix(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        external_path = "phenotype_id=phen1/chrom=chr1/sample_set_id=EUR/part-0.parquet"

        def list_files_outside_root(
            self: ArrowParquetResultsEngine,
            filter: object = None,
        ) -> list[str]:
            del self, filter
            return [external_path]

        with patch.object(
            ArrowParquetResultsEngine,
            "list_files",
            list_files_outside_root,
        ):
            partitions = engine.partitions(None)
        assert partitions == [
            {
                "phenotype_id": "phen1",
                "chrom": "chr1",
                "sample_set_id": "EUR",
            }
        ]

    def test_partitions_maps_hive_null_sentinel_to_none(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = _arrow_engine(iter1_gwas_fixture)
        sentinel_path = (
            "phenotype_id=phen1/chrom=__HIVE_DEFAULT_PARTITION__/"
            "sample_set_id=EUR/part-0.parquet"
        )

        def list_files_with_sentinel(
            self: ArrowParquetResultsEngine,
            filter: object = None,
        ) -> list[str]:
            del self, filter
            return [sentinel_path]

        with patch.object(
            ArrowParquetResultsEngine,
            "list_files",
            list_files_with_sentinel,
        ):
            partitions = engine.partitions(None)
        assert partitions == [
            {
                "phenotype_id": "phen1",
                "chrom": None,
                "sample_set_id": "EUR",
            }
        ]


class TestJsonlMetadataEngine:
    def test_list_files_returns_empty_when_metadata_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=tmpdir,
                run_prefixes=("gwas_run__",),
            )
            assert engine.list_files() == []

    def test_get_raises_when_metadata_file_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=tmpdir,
                run_prefixes=("gwas_run__",),
            )
            with pytest.raises(FileNotFoundError, match="Metadata file not found"):
                engine.get("missing-run")

    def test_get_raises_when_jsonl_has_no_valid_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            meta_dir = root / "metadata"
            meta_dir.mkdir()
            (meta_dir / "gwas_run__empty.jsonl").write_text("\n\n")
            engine = JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=str(root),
                run_prefixes=("gwas_run__",),
            )
            with pytest.raises(
                FileNotFoundError, match="empty or contains no valid JSON"
            ):
                engine.get("empty")

    def test_to_records_yields_parsed_objects(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = JsonlMetadataEngine(
            filesystem=pa_fs.LocalFileSystem(),
            root_path=str(iter1_gwas_fixture),
            run_prefixes=("gwas_run__",),
        )
        records = list(engine.to_records())
        assert len(records) == 2
        assert {record["run_id"] for record in records} == {"run001", "run002"}

    def test_to_arrow_table_empty_when_no_metadata_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=tmpdir,
                run_prefixes=("gwas_run__",),
            )
            table = engine.to_arrow_table()
            assert table.num_rows == 0
            assert table.num_columns == 0

    def test_to_arrow_table_returns_single_file_without_concat(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            meta_dir = root / "metadata"
            meta_dir.mkdir()
            (meta_dir / "gwas_run__solo.jsonl").write_text(
                json.dumps({"run_id": "solo", "note": "only run"}) + "\n"
            )
            engine = JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=str(root),
                run_prefixes=("gwas_run__",),
            )
            table = engine.to_arrow_table()
            assert table.num_rows == 1
            assert table.column("run_id").to_pylist() == ["solo"]

    def test_to_arrow_table_concatenates_multiple_files(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        engine = JsonlMetadataEngine(
            filesystem=pa_fs.LocalFileSystem(),
            root_path=str(iter1_gwas_fixture),
            run_prefixes=("gwas_run__",),
        )
        table = engine.to_arrow_table()
        assert table.num_rows == 2
        assert "run_id" in table.column_names

    def test_get_reads_first_non_empty_json_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            meta_dir = root / "metadata"
            meta_dir.mkdir()
            payload = {"run_id": "run-x", "note": "second line ignored"}
            (meta_dir / "gwas_run__run-x.jsonl").write_text(
                "\n"
                + json.dumps(payload)
                + "\n"
                + json.dumps({"run_id": "other"})
                + "\n"
            )
            engine = JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=str(root),
                run_prefixes=("gwas_run__",),
            )
            assert engine.get("run-x") == payload
