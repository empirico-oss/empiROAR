"""``RoarDataset.summary`` reads ``metadata.json`` through the shared storage bridge."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from fsspec.implementations.memory import MemoryFileSystem
from obstore.store import MemoryStore
from pyarrow.fs import FSSpecHandler, PyFileSystem

import empiroar.core._empiroar as _ext
from empiroar.results import RoarDataset
from empiroar.results.engines.roar import RoarDatasetSource
from empiroar.results.filesystem import ResultStorage
from empiroar.results.records.roar import RoarDatasetSummary


def _payload() -> dict[str, object]:
    return {
        "total_sample_count": 1,
        "total_entity_count": 7,
        "sample_ids": ["sample"],
        "file_mappings": [],
    }


def test_summary_is_typed_and_none_when_absent(tmp_path: Path) -> None:
    dataset = RoarDataset.from_path(str(tmp_path))
    assert dataset.summary is None

    (tmp_path / "metadata.json").write_text(json.dumps(_payload()))
    summary = dataset.summary
    assert isinstance(summary, RoarDatasetSummary)
    assert summary.total_entity_count == 7


def test_summary_is_none_when_the_dataset_root_is_missing(tmp_path: Path) -> None:
    assert RoarDataset.from_path(str(tmp_path / "never-written")).summary is None


def test_summary_is_not_read_on_construction(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text("{broken")
    dataset = RoarDataset.from_path(str(tmp_path))

    with pytest.raises(ValueError):
        dataset.summary


def test_present_summary_is_cached_and_absence_is_not(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    dataset = RoarDataset.from_path(str(tmp_path))
    # Absent at first, present later: a reader opened early must not stay summary-less.
    assert dataset.summary is None
    path.write_text(json.dumps(_payload()))
    first = dataset.summary
    assert first is not None

    path.write_text(json.dumps({**_payload(), "total_entity_count": 8}))
    assert dataset.summary is first
    assert first.total_entity_count == 7


def test_dataset_does_not_expose_run_metadata_yet(tmp_path: Path) -> None:
    # `metadata` is reserved for run-level envelopes, as on every other reader.
    assert not hasattr(RoarDataset.from_path(str(tmp_path)), "metadata")


@pytest.mark.parametrize("scheme", [_ext.Scheme.S3, _ext.Scheme.Gcs])
def test_summary_uses_bucket_inclusive_storage_path(
    tmp_path: Path, scheme: _ext.Scheme
) -> None:
    fs = MemoryFileSystem(skip_instance_cache=True)
    payload = json.dumps(_payload()).encode()
    fs.pipe_file("bucket/roar/metadata.json", payload)
    store = MemoryStore()
    store.put("roar/metadata.json", payload)
    storage = replace(
        ResultStorage.from_local(str(tmp_path)),
        filesystem=PyFileSystem(FSSpecHandler(fs)),
        root_prefix="bucket/roar",
        _scheme=scheme,
        _bucket="bucket",
        _list_prefix="roar",
        _store=store,
    )

    source = RoarDatasetSource("unused")
    source.storage = storage

    summary = source.summary()

    assert summary is not None
    assert summary.sample_ids == ["sample"]


def test_remote_summary_permission_failure_is_not_missing(tmp_path: Path) -> None:
    class DeniedFilesystem(MemoryFileSystem):
        def info(self, path: str, **kwargs):
            raise PermissionError("denied reading summary")

    class DeniedStore:
        def get(self, path: str):
            raise PermissionError("denied reading summary")

    storage = replace(
        ResultStorage.from_local(str(tmp_path)),
        filesystem=PyFileSystem(FSSpecHandler(DeniedFilesystem())),
        root_prefix="bucket/roar",
        _scheme=_ext.Scheme.S3,
        _bucket="bucket",
        _list_prefix="roar",
        _store=DeniedStore(),  # type: ignore[arg-type]
    )
    with pytest.raises(PermissionError, match="denied reading summary"):
        source = RoarDatasetSource("unused")
        source.storage = storage
        source.summary()


@pytest.mark.parametrize("error", [PermissionError("denied"), OSError("auth failed")])
def test_summary_does_not_swallow_storage_errors(error: OSError) -> None:
    class DeniedSource(RoarDatasetSource):
        @property
        def storage(self) -> ResultStorage:  # type: ignore[override]
            raise error

    with pytest.raises(type(error), match=str(error)):
        DeniedSource("unused").summary()


@pytest.mark.parametrize("content", ["[]", "{broken"])
def test_malformed_summary_is_not_treated_as_missing(
    tmp_path: Path, content: str
) -> None:
    (tmp_path / "metadata.json").write_text(content)

    with pytest.raises(ValueError):
        RoarDataset.from_path(str(tmp_path)).summary


def test_source_construction_does_no_io_and_missing_root_has_no_summary(
    tmp_path: Path,
) -> None:
    source = RoarDatasetSource(str(tmp_path / "never-written"))

    assert source.summary() is None
    with pytest.raises(FileNotFoundError):
        source.storage


def test_source_caches_storage_and_present_summary(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text(json.dumps(_payload()))
    source = RoarDatasetSource(str(tmp_path))

    assert source.storage is source.storage
    assert source.summary() is source.summary()


def test_dataset_logs_on_missing_root_is_empty(tmp_path: Path) -> None:
    dataset = RoarDataset.from_path(str(tmp_path / "never-written"))

    assert dataset.logs.list_files() == []
