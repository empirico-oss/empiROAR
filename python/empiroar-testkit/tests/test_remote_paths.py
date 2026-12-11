"""Regression tests: object-storage roots must survive path composition.

``pathlib.Path`` collapses the double slash in a URI authority, so
``Path("s3://bucket/history") / "runs"`` yields the *relative local* path
``s3:/bucket/history/runs``. Every root, output handle, and derived path in
testkit is therefore a :class:`upath.UPath`. These tests pin the observable
contract at each seam that composes or stringifies a configured root; none of
them touch the network, because the mangling happens purely in path arithmetic.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from deltalake import DeltaTable
from obstore.store import MemoryStore
import pytest
from pydantic import BaseModel, ValidationError
from upath import UPath

from empiroar.testkit.adapters.catalog import catalog_entries_from_settings
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import (
    DatasetCatalogEntry,
    DatasetRegistry,
    DatasetResolutionError,
)
from empiroar.testkit.core.history_schemas import RUNS_TABLE
from empiroar.testkit.core.interfaces import RunStatusRecord
from empiroar.testkit.core.paths import (
    GCS_BEARER_TOKEN_ENV,
    TestkitPath,
    ensure_dir,
    is_remote,
    local_path,
    protocol_of,
    storage_options_for,
    to_upath,
)
from empiroar.testkit.core.primitives import DatasetRef
from empiroar.testkit.core.run_metadata import (
    read_tool_runs_marker,
    write_tool_runs_marker,
)
from empiroar.testkit.dagster.addressing import (
    OutputAddressing,
    RETAINED_MARKER,
    is_output_retained,
    mark_output_retained,
    retained_marker_path,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.runtime_config import (
    HISTORY_STORE_ROOT_ENV,
    STORAGE_ROOT_ENV,
    TestkitRuntimeConfig,
)
from empiroar.testkit.dagster.sync import sync_history_store
from empiroar.testkit.settings import (
    CatalogDatasetEntrySettings,
    CatalogSettings,
    PathsSettings,
    TestkitSettings,
    configure_settings,
    settings_with_provenance,
)

S3_ROOT = "s3://example-bucket/regression"
GS_ROOT = "gs://example-bucket/regression"


# --------------------------------------------------------------------------
# core.paths primitives
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("s3://bucket/key", "s3"),
        ("gs://bucket/key", "gs"),
        ("gcs://bucket/key", "gcs"),
        ("S3://bucket/key", "s3"),
        ("/var/tmp/local", ""),
        ("relative/local", ""),
    ],
)
def test_protocol_of_classifies_uris_and_local_paths(value: str, expected: str) -> None:
    assert protocol_of(value) == expected


def test_protocol_of_accepts_path_and_upath_inputs() -> None:
    assert protocol_of(Path("/var/tmp/local")) == ""
    assert protocol_of(UPath("/var/tmp/local")) == ""
    assert protocol_of(UPath("s3://bucket/key")) == "s3"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("s3://bucket/key", True),
        ("gs://bucket/key", True),
        ("gcs://bucket/key", True),
        ("/var/tmp/local", False),
        ("s3:/bucket/key", False),
    ],
)
def test_is_remote(value: str, expected: bool) -> None:
    assert is_remote(value) is expected


def test_ensure_dir_skips_mkdir_on_remote_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3_path_type = type(UPath("s3://anything/key"))

    def _remote_touched(*args: object, **kwargs: object) -> None:
        raise AssertionError("remote root filesystem accessed during ensure_dir")

    monkeypatch.setattr(s3_path_type, "mkdir", _remote_touched)
    ensure_dir("s3://bucket/prefix/layout")


def test_ensure_dir_creates_local_directories(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "layout"
    ensure_dir(target)
    assert target.is_dir()


@pytest.mark.parametrize("root", [S3_ROOT, GS_ROOT, "gcs://example-bucket/regression"])
def test_to_upath_preserves_scheme_through_joins(root: str) -> None:
    path = to_upath(root) / "storage" / "gwas__raw" / "run-1"
    assert str(path) == f"{root}/storage/gwas__raw/run-1"


def test_to_upath_returns_local_pathlib_subclass() -> None:
    """Local paths must stay ``pathlib.Path`` so shutil/tarfile/pyarrow keep working."""
    path = to_upath("/var/tmp/local")
    assert isinstance(path, Path)
    assert str(path / "child") == "/var/tmp/local/child"


def test_to_upath_accepts_pathlib_input() -> None:
    assert to_upath(Path("/var/tmp/local")) == Path("/var/tmp/local")


def test_to_upath_preserves_caller_storage_options() -> None:
    configured = to_upath(S3_ROOT, anon=True)
    assert to_upath(configured) is configured
    assert (configured / "child").storage_options["anon"] is True


def test_storage_options_for_s3_defers_to_ambient_chain() -> None:
    assert storage_options_for("s3") == {}


def test_storage_options_for_gcs_wires_exported_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(GCS_BEARER_TOKEN_ENV, "bearer-token-value")
    options = storage_options_for("gs")
    assert options["token"].token == "bearer-token-value"
    # fsspec caches filesystem instances by storage_options, so the credentials
    # object must be stable across calls or every derived path spawns a new
    # GCSFileSystem.
    assert storage_options_for("gs")["token"] is options["token"]


def test_storage_options_for_gcs_without_token_falls_back_to_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(GCS_BEARER_TOKEN_ENV, raising=False)
    assert storage_options_for("gs") == {}


class _PathModel(BaseModel):
    path: TestkitPath | None = None


def _path_model(value: object) -> _PathModel:
    """Validate ``value`` the way a settings source would: as an untyped scalar."""
    return _PathModel.model_validate({"path": value})


def _paths_settings(**fields: object) -> PathsSettings:
    """Build ``PathsSettings`` from raw scalars, as YAML/env/CLI sources do."""
    return PathsSettings.model_validate(fields)


@pytest.mark.parametrize("root", [S3_ROOT, GS_ROOT])
def test_testkit_path_field_round_trips_uri(root: str) -> None:
    model = _path_model(root)
    assert str(model.path) == root
    # JSON mode must emit the URI string, not UPath's structured payload, or
    # settings display and provenance comparison break.
    assert model.model_dump(mode="json") == {"path": root}


def test_testkit_path_field_accepts_pathlib_path() -> None:
    assert _path_model(Path("/var/tmp/local")).path == Path("/var/tmp/local")


def test_testkit_path_field_rejects_non_path() -> None:
    with pytest.raises(ValidationError):
        _path_model(17)


# --------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------


def test_remote_root_derives_remote_child_paths() -> None:
    settings = TestkitSettings(paths=_paths_settings(root=S3_ROOT))
    assert str(settings.paths.storage_root) == f"{S3_ROOT}/storage"
    assert str(settings.paths.history_store_root) == f"{S3_ROOT}/history_store"
    assert str(settings.paths.reference_cache_dir) == f"{S3_ROOT}/reference_cache"


def test_explicit_remote_child_paths_survive_validation() -> None:
    settings = TestkitSettings(
        paths=_paths_settings(
            root=Path("/var/tmp/testkit"),
            storage_root=f"{S3_ROOT}/storage",
            history_store_root=f"{GS_ROOT}/history",
        )
    )
    assert str(settings.paths.storage_root) == f"{S3_ROOT}/storage"
    assert str(settings.paths.history_store_root) == f"{GS_ROOT}/history"
    # A local sibling stays local.
    assert settings.paths.reference_cache_dir == Path(
        "/var/tmp/testkit/reference_cache"
    )


def test_remote_roots_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESTKIT_PATHS__STORAGE_ROOT", f"{S3_ROOT}/storage")
    monkeypatch.setenv("TESTKIT_PATHS__HISTORY_STORE_ROOT", f"{S3_ROOT}/history")
    settings = TestkitSettings()
    assert str(settings.paths.storage_root) == f"{S3_ROOT}/storage"
    assert str(settings.paths.history_store_root) == f"{S3_ROOT}/history"


def test_remote_root_from_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(f"paths:\n  root: {S3_ROOT}\n", encoding="utf-8")
    monkeypatch.setenv("TESTKIT_SETTINGS_FILE", str(settings_file))
    settings = TestkitSettings()
    assert str(settings.paths.root) == S3_ROOT
    assert str(settings.paths.storage_root) == f"{S3_ROOT}/storage"


def test_expanduser_is_a_noop_for_remote_roots() -> None:
    """``expanduser`` must not rewrite a bucket URI into a local home path."""
    settings = TestkitSettings(paths=_paths_settings(root=S3_ROOT))
    assert str(settings.paths.root) == S3_ROOT


def test_provenance_reports_remote_roots_as_uri_strings() -> None:
    """Provenance display flattens settings via ``model_dump(mode="json")``.

    Without a string serializer on the path fields this yields UPath's structured
    ``{"path", "protocol", "storage_options"}`` payload instead of the URI.
    """
    configure_settings(settings=TestkitSettings(paths=_paths_settings(root=S3_ROOT)))
    provenance = settings_with_provenance()
    assert provenance["paths.root"].value == S3_ROOT
    assert provenance["paths.storage_root"].value == f"{S3_ROOT}/storage"
    assert provenance["paths.storage_root"].source == "derived"


def test_remote_catalog_convention_prefix_is_not_localized() -> None:
    entries = catalog_entries_from_settings(
        CatalogSettings(
            storage_prefix=f"{S3_ROOT}/catalog",
            datasets=[CatalogDatasetEntrySettings(alias="genetic", version="v2")],
        ),
        settings_dir=Path("/var/tmp/unused"),
    )
    assert entries[0].source == f"{S3_ROOT}/catalog/datasets/genetic/v2/"


# --------------------------------------------------------------------------
# output addressing
# --------------------------------------------------------------------------


@pytest.mark.parametrize("root", [S3_ROOT, GS_ROOT])
def test_output_addressing_locate_preserves_remote_root(root: str) -> None:
    addressing = OutputAddressing(storage_root=f"{root}/storage")
    located = addressing.locate("case/gwas_raw", "run-42")
    assert located == f"{root}/storage/case__gwas_raw/run-42"


def test_output_addressing_allocate_skips_mkdir_on_remote_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remote allocate must not touch the bucket during prefix creation."""
    addressing = OutputAddressing(storage_root=f"{S3_ROOT}/storage")
    s3_path_type = type(UPath("s3://anything/key"))

    def _remote_mkdir(*args: object, **kwargs: object) -> None:
        raise AssertionError("remote output root must not be mkdir'd during allocate")

    monkeypatch.setattr(s3_path_type, "mkdir", _remote_mkdir)

    allocated = addressing.allocate("case/gwas_raw", "run-42")
    assert allocated == f"{S3_ROOT}/storage/case__gwas_raw/run-42"


def test_retained_marker_path_preserves_remote_root() -> None:
    marker = retained_marker_path(f"{S3_ROOT}/storage/case__gwas_raw/run-42")
    assert str(marker) == f"{S3_ROOT}/storage/case__gwas_raw/run-42/{RETAINED_MARKER}"


# --------------------------------------------------------------------------
# history store
# --------------------------------------------------------------------------


@pytest.mark.parametrize("root", [S3_ROOT, GS_ROOT])
def test_history_store_table_path_preserves_remote_root(root: str) -> None:
    store = DeltaHistoryStore(root=f"{root}/history_store")
    assert str(store.root_path) == f"{root}/history_store"
    assert str(store.table_path("runs")) == f"{root}/history_store/runs"


# --------------------------------------------------------------------------
# runtime config
# --------------------------------------------------------------------------


def test_runtime_config_from_remote_settings() -> None:
    settings = TestkitSettings(paths=_paths_settings(root=S3_ROOT))
    config = TestkitRuntimeConfig.from_settings(settings)
    assert str(config.storage_root) == f"{S3_ROOT}/storage"
    assert str(config.history_root) == f"{S3_ROOT}/history_store"


def test_runtime_config_with_remote_string_overrides() -> None:
    settings = TestkitSettings(paths=_paths_settings(root=Path("/var/tmp/testkit")))
    config = TestkitRuntimeConfig.with_roots(
        storage_root=f"{S3_ROOT}/storage",
        history_root=f"{GS_ROOT}/history",
        settings=settings,
    )
    assert str(config.storage_root) == f"{S3_ROOT}/storage"
    assert str(config.history_root) == f"{GS_ROOT}/history"


def test_runtime_config_as_env_exports_uris() -> None:
    settings = TestkitSettings(paths=_paths_settings(root=S3_ROOT))
    env = TestkitRuntimeConfig.from_settings(settings).as_env()
    assert env[STORAGE_ROOT_ENV] == f"{S3_ROOT}/storage"
    assert env[HISTORY_STORE_ROOT_ENV] == f"{S3_ROOT}/history_store"


def test_runtime_config_env_round_trips_through_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``as_env`` output must rebuild the same roots in a child process."""
    settings = TestkitSettings(paths=_paths_settings(root=S3_ROOT))
    for key, value in TestkitRuntimeConfig.from_settings(settings).as_env().items():
        monkeypatch.setenv(key, value)
    rebuilt = TestkitRuntimeConfig.from_settings(TestkitSettings())
    assert str(rebuilt.storage_root) == f"{S3_ROOT}/storage"
    assert str(rebuilt.history_root) == f"{S3_ROOT}/history_store"


# --------------------------------------------------------------------------
# local behaviour is unchanged
# --------------------------------------------------------------------------


def test_local_roots_still_resolve_to_pathlib_paths(tmp_path: Path) -> None:
    settings = TestkitSettings(paths=_paths_settings(root=tmp_path))
    assert settings.paths.storage_root == tmp_path / "storage"
    assert isinstance(settings.paths.storage_root, Path)


def test_local_addressing_still_creates_directories(tmp_path: Path) -> None:
    addressing = OutputAddressing(storage_root=str(tmp_path))
    allocated = addressing.allocate("case/gwas_raw", "run-1")
    assert allocated == str(tmp_path / "case__gwas_raw" / "run-1")
    assert os.path.isdir(allocated)


# --------------------------------------------------------------------------
# real I/O over a non-local protocol
# --------------------------------------------------------------------------


def _memory_root(label: str) -> str:
    """Return a unique root on fsspec's in-memory filesystem.

    ``memory://`` exercises the same non-local UPath code path as ``s3://`` --
    scheme-preserving joins dispatching to an fsspec backend -- with no network,
    credentials, or ``pathlib.Path`` fallback involved. A local ``pathlib``
    implementation cannot satisfy these assertions at all.
    """
    return f"memory://{label}-{uuid4().hex}"


def test_addressing_performs_real_io_over_a_non_local_protocol() -> None:
    addressing = OutputAddressing(storage_root=_memory_root("storage"))
    allocated = addressing.allocate("case/gwas_raw", "run-9")

    assert allocated == f"{addressing.storage_root}/case__gwas_raw/run-9"
    assert to_upath(allocated).is_dir()
    assert is_output_retained(allocated) is False

    marker = mark_output_retained(allocated)
    assert is_output_retained(allocated) is True
    assert json.loads(marker.read_text())["retained_at"]

    log = to_upath(allocated) / "logs" / "tool.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("line1\n", encoding="utf-8")
    assert log.read_text(encoding="utf-8") == "line1\n"


def test_tool_runs_marker_round_trips_over_a_non_local_protocol() -> None:
    """The marker is the only way a check learns which runs an asset performed.

    Object-storage prefixes need not exist as directory objects before a child
    object is written. An ``is_dir()`` guard therefore returns False and silently
    skips the marker even though writing it is valid. Every reader then falls
    back to the single-sidecar contract, which turns a multi-call asset's
    aggregate into an ``AmbiguousRunMetadataError`` or, worse, one call's metrics
    standing in for the total.
    """
    root = _memory_root("tool-runs")

    marker = write_tool_runs_marker(root, ("run-a", "run-b"))

    assert marker is not None
    assert str(marker).startswith("memory://")
    assert json.loads(marker.read_text(encoding="utf-8")) == {
        "tool_run_ids": ["run-a", "run-b"]
    }
    assert read_tool_runs_marker(root) == ("run-a", "run-b")


def test_tool_runs_marker_propagates_backend_permission_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _memory_root("permission-denied")
    marker_type = type(to_upath(root) / ".testkit-tool-runs.json")

    def deny_write(*args: object, **kwargs: object) -> None:
        raise PermissionError("backend denied marker write")

    monkeypatch.setattr(marker_type, "write_text", deny_write)

    with pytest.raises(PermissionError, match="backend denied marker write"):
        write_tool_runs_marker(root, ("run-a",))


def test_tool_runs_marker_reads_as_unmarked_on_a_remote_root_without_one() -> None:
    """Absence stays ordinary rather than raising, remote included."""
    root = _memory_root("unmarked")
    to_upath(root).mkdir(parents=True, exist_ok=True)

    assert read_tool_runs_marker(root) == ()


def test_sync_history_store_copies_across_protocols(tmp_path: Path) -> None:
    """``shutil.copytree`` could not span filesystems; ``UPath.copy`` must."""
    source = DeltaHistoryStore(root=str(tmp_path / "history"))
    source.upsert_run_status(
        [
            RunStatusRecord(
                run_id="run-1",
                status="SUCCESS",
                started_at="2026-01-01T00:00:00Z",
                ended_at="2026-01-01T00:00:01Z",
                duration_seconds=1.0,
                retry_number=0,
                case_id="case-1",
                commit="abc123",
                pr_number=None,
                env_class="test",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={},
                failure_reason=None,
            )
        ]
    )

    destination = _memory_root("history")
    assert sync_history_store(
        source_root=source.root, destination_root=destination
    ) == [RUNS_TABLE.name]

    copied_root = to_upath(destination) / RUNS_TABLE.name
    assert (copied_root / "_delta_log").is_dir()
    assert any(path.suffix == ".parquet" for path in copied_root.iterdir())


def _upload_tree(store: MemoryStore, root: Path, prefix: str) -> None:
    """Upload every file under ``root`` into ``store`` below ``prefix``."""
    for path in sorted(root.rglob("*")):
        if path.is_file():
            store.put(f"{prefix}{path.relative_to(root).as_posix()}", path.read_bytes())


def test_sync_history_store_downloads_object_store_tables_concurrently(
    tmp_path: Path,
) -> None:
    """An ``s3://`` source mirrors through obstore with concurrent object GETs.

    The CI seed path pulls a shared S3 history store onto a local runner; the
    objects of every table must land with their relative layout intact, tables
    must be reported in registration order (not listing order), and objects
    outside the registered tables must be ignored.
    """
    source = DeltaHistoryStore(root=str(tmp_path / "history"))
    source.upsert_run_status(
        [
            RunStatusRecord(
                run_id="run-1",
                status="SUCCESS",
                started_at="2026-01-01T00:00:00Z",
                ended_at="2026-01-01T00:00:01Z",
                duration_seconds=1.0,
                retry_number=0,
                case_id="case-1",
                commit="abc123",
                pr_number=None,
                env_class="test",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={},
                failure_reason=None,
            )
        ]
    )
    store = MemoryStore()
    _upload_tree(store, tmp_path / "history", "history/")
    store.put("history/metrics/_delta_log/00000000000000000000.json", b'{"commit": 0}')
    store.put("history/metrics/part-00000.snappy.parquet", b"metrics-parquet")
    # A file named like a table (no nested objects) and a stray prefix are not
    # tables and must not be mirrored.
    store.put("history/baselines", b"orphan-file")
    store.put("history/stray/notes.txt", b"not a history table")
    destination = tmp_path / "destination"

    with patch(
        "empiroar.testkit.dagster.sync._object_store_for_uri", return_value=store
    ):
        copied = sync_history_store(
            source_root="s3://bucket/history",
            destination_root=destination,
        )

    assert copied == ["runs", "metrics"]
    assert DeltaTable(str(destination / "runs")).version() == 0
    assert (
        destination / "metrics" / "part-00000.snappy.parquet"
    ).read_bytes() == b"metrics-parquet"
    assert not (destination / "stray").exists()
    assert not (destination / "baselines").exists()


def test_sync_history_store_replaces_existing_local_object_store_tables(
    tmp_path: Path,
) -> None:
    """A stale local table is removed before the fresh objects land."""
    store = MemoryStore()
    store.put("history/runs/_delta_log/00000000000000000000.json", b'{"commit": 0}')
    destination = tmp_path / "destination"
    stale = destination / "runs" / "part-stale.parquet"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")

    with patch(
        "empiroar.testkit.dagster.sync._object_store_for_uri", return_value=store
    ):
        copied = sync_history_store(
            source_root="s3://bucket/history",
            destination_root=destination,
        )

    assert copied == ["runs"]
    assert not stale.exists()
    assert (
        destination / "runs" / "_delta_log" / "00000000000000000000.json"
    ).read_bytes() == b'{"commit": 0}'


def test_sync_history_store_with_no_table_objects_copies_nothing(
    tmp_path: Path,
) -> None:
    """An object-store source without any table still creates the destination."""
    store = MemoryStore()
    store.put("history/stray/notes.txt", b"not a history table")
    destination = tmp_path / "destination"

    with patch(
        "empiroar.testkit.dagster.sync._object_store_for_uri", return_value=store
    ):
        copied = sync_history_store(
            source_root="s3://bucket/history",
            destination_root=destination,
        )

    assert copied == []
    assert destination.is_dir()


# --------------------------------------------------------------------------
# local-only operations reject remote paths loudly
# --------------------------------------------------------------------------


def test_local_path_returns_pathlib_path_for_local_input(tmp_path: Path) -> None:
    resolved = local_path(tmp_path, purpose="test")
    assert isinstance(resolved, Path)
    assert resolved == tmp_path


@pytest.mark.parametrize("value", [S3_ROOT, GS_ROOT, "memory://bucket/key"])
def test_local_path_rejects_non_local_input(value: str) -> None:
    with pytest.raises(ValueError, match="archive extraction requires a local path"):
        local_path(value, purpose="archive extraction")


def test_remote_reference_cache_root_is_rejected_with_a_named_setting() -> None:
    """The reference cache exists to bring data local; a bucket cannot serve."""
    settings = TestkitSettings(paths=_paths_settings(root=S3_ROOT))
    catalog = DatasetCatalogRegistry().register(
        DatasetCatalogEntry(
            alias="genetic",
            version="v1",
            kind="directory",
            source="s3://source-bucket/genetic/",
            source_mode="explicit",
        )
    )
    registry = DatasetRegistry(
        catalog,
        cache_root=settings.paths.reference_cache_dir,
    )
    with pytest.raises(DatasetResolutionError, match="reference_cache_dir"):
        registry.resolve(DatasetRef.parse("genetic@v1"))
