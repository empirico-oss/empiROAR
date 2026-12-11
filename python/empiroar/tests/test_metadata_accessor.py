"""Tests for empiroar.results.accessors.metadata."""

from __future__ import annotations

import pathlib

import pytest

from empiroar.results import GwasResults
from empiroar.results.records.metadata import GwasRunMetadata


class TestMetadataAccessor:
    def test_list_files_delegates_to_engine(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        files = gwas.metadata.list_files()
        assert len(files) == 2
        assert all(path.endswith(".jsonl") for path in files)

    def test_to_records_yields_typed_metadata(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        records = list(gwas.metadata.to_records())
        assert len(records) == 2
        assert all(isinstance(record, GwasRunMetadata) for record in records)
        run_ids = {record.run_id for record in records}
        assert run_ids == {"run001", "run002"}

    def test_arrow_table_limit_slices_rows(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        table = gwas.metadata._empiroar_arrow_table_for_integrations(limit=1)
        assert table.num_rows == 1

    def test_frozen_accessor_rejects_attribute_assignment(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        with pytest.raises(TypeError, match="frozen"):
            gwas.metadata._engine = None  # noqa: SLF001
