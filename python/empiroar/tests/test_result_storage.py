"""Tests for ResultStorage listing and path mapping."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import empiroar.core._empiroar as _ext
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
from obstore.store import MemoryStore
from boto3.session import Session
from botocore.credentials import RefreshableCredentials
from empiroar.results.filesystem import ResultStorage, is_results_parquet
from empiroar.results.location import result_location_from_path
from empiroar.utils.credentials_provider import Boto3CredentialProvider


class _FakeListingStore:
    """Object-store double whose ``list`` serves fixed keys or raises.

    Stands in for the obstore ``ObjectStore`` so listing behavior can be
    pinned without cloud credentials: ``iter_objects`` only needs ``list`` to
    yield Arrow record batches carrying a ``path`` column, which this double
    produces from a plain key list.
    """

    def __init__(
        self, keys: list[str] | None = None, error: Exception | None = None
    ) -> None:
        self._keys = keys or []
        self._error = error

    def list(
        self, prefix: str | None, *, chunk_size: int = 1000, return_arrow: bool = True
    ) -> Iterator[pa.RecordBatch]:
        """Serve one batch of the fixed keys, or raise the injected error."""
        if self._error is not None:
            raise self._error
        yield pa.record_batch({"path": pa.array(self._keys, type=pa.string())})


class TestIsResultsParquet:
    def test_accepts_hive_partition_parquet(self) -> None:
        assert is_results_parquet("phenotype_id=phen1/chrom=1/data.parquet")

    def test_rejects_metadata_and_logs_trees(self) -> None:
        assert not is_results_parquet("metadata/gwas_run__run001.jsonl")
        assert not is_results_parquet("logs/run001.log")
        assert not is_results_parquet("metadata/extra.parquet")

    def test_rejects_resource_profile_timeseries(self) -> None:
        assert not is_results_parquet("resource-profile-timeseries.parquet")


class TestResultStorageLocal:
    def test_parquet_paths_lists_fixture_files(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        storage = result_location_from_path(
            str(iter1_gwas_fixture), schema_ipc=_ext.gwas_results_schema_ipc()
        ).storage
        paths = storage.parquet_paths()
        assert paths
        assert all(path.endswith(".parquet") for path in paths)
        assert all(str(iter1_gwas_fixture) in path for path in paths)
        assert storage.parquet_paths() == paths

    def test_parquet_paths_excludes_non_results_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            partition_dir = root / "phenotype_id=phen1"
            partition_dir.mkdir(parents=True)
            pq.write_table(pa.table({"p_value": [0.1]}), partition_dir / "data.parquet")
            (root / "metadata").mkdir()
            pq.write_table(pa.table({"x": [1]}), root / "metadata" / "extra.parquet")
            (root / "logs").mkdir()
            (root / "logs" / "run.log").write_text("log", encoding="utf-8")
            pq.write_table(
                pa.table({"t": [1]}), root / "resource-profile-timeseries.parquet"
            )

            storage = ResultStorage.create(_ext.extract_filesystem_spec(str(root)))
            paths = storage.parquet_paths()
            assert len(paths) == 1
            assert paths[0].endswith("phenotype_id=phen1/data.parquet")

    def test_iter_objects_yields_arrow_batches_with_object_meta_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            partition_dir = root / "phenotype_id=phen1"
            partition_dir.mkdir(parents=True)
            pq.write_table(pa.table({"p_value": [0.1]}), partition_dir / "data.parquet")

            storage = ResultStorage.create(_ext.extract_filesystem_spec(str(root)))
            batches = list(storage.iter_objects())
            assert batches
            assert batches[0].column_names == [
                "path",
                "last_modified",
                "size",
                "e_tag",
                "version",
            ]
            assert batches[0]["path"].to_pylist() == ["phenotype_id=phen1/data.parquet"]


class TestGcsPathMapping:
    def test_from_gcs_maps_store_paths_to_pyarrow_paths(self) -> None:
        storage = ResultStorage.from_gcs(bucket="my-bucket", root_prefix="some/prefix")
        assert storage.root_prefix == "my-bucket/some/prefix"
        assert storage._to_filesystem_path("some/prefix/part=data/file.parquet") == (
            "my-bucket/some/prefix/part=data/file.parquet"
        )

    def test_from_gcs_uses_bearer_provider_when_env_token_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EMPIROAR_GCS_BEARER_TOKEN", "test-token")
        storage = ResultStorage.from_gcs(bucket="my-bucket", root_prefix="prefix")
        assert storage._store is not None
        cred = storage._store.credential_provider()  # type: ignore[union-attr]
        assert cred["token"] == "test-token"

    def test_uri_prefix_is_gs(self) -> None:
        storage = ResultStorage.from_gcs(bucket="my-bucket")
        assert storage.uri_prefix == "gs://"


class TestS3PathMapping:
    def test_from_s3_maps_store_paths_to_pyarrow_paths(self) -> None:
        storage = ResultStorage.from_s3(bucket="my-bucket", root_prefix="some/prefix")
        assert storage.root_prefix == "my-bucket/some/prefix"
        assert storage._to_filesystem_path("some/prefix/part=data/file.parquet") == (
            "my-bucket/some/prefix/part=data/file.parquet"
        )

    def test_from_s3_wires_the_boto3_credential_provider(self) -> None:
        # S3 still resolves from the ambient AWS chain, but via boto3: obstore's
        # own `from_env` default cannot refresh an SSO/assumed-role session, so
        # the provider is wired explicitly and shared with the testkit's S3Store.
        storage = ResultStorage.from_s3(bucket="my-bucket", root_prefix="prefix")
        assert storage._scheme == _ext.Scheme.S3
        assert storage._store is not None
        assert isinstance(
            getattr(storage._store, "credential_provider", None),
            Boto3CredentialProvider,
        )

    def test_refreshable_s3_credentials_report_their_expiry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expiry = datetime.now(timezone.utc) + timedelta(hours=1)

        def forbid_early_refresh():
            raise AssertionError("The credentials are still fresh")

        creds = RefreshableCredentials(
            "fixture-key",
            "fixture-secret",
            "fixture-token",
            expiry,
            forbid_early_refresh,
            "test",
        )
        monkeypatch.setattr(Session, "get_credentials", lambda self: creds)
        storage = ResultStorage.from_s3(bucket="my-bucket")
        provider = storage.polars_credential_provider()
        assert provider is not None
        _, expires_at = provider()
        assert expires_at == int(expiry.timestamp())

    def test_uri_prefix_is_s3(self) -> None:
        storage = ResultStorage.from_s3(bucket="my-bucket")
        assert storage.uri_prefix == "s3://"

    def test_create_dispatches_s3_spec(self) -> None:
        spec = _ext.extract_filesystem_spec("s3://my-bucket/some/prefix")
        assert spec.scheme == _ext.Scheme.S3
        storage = ResultStorage.create(spec)
        assert storage._scheme == _ext.Scheme.S3
        assert storage.uri_prefix == "s3://"
        assert storage.root_prefix == "my-bucket/some/prefix"


class TestFilesystemSpecUriPrefix:
    """The Rust ``Scheme`` is the single source of truth for scheme prefixes."""

    def test_spec_carries_scheme(self) -> None:
        assert _ext.extract_filesystem_spec("gs://b/p").scheme == _ext.Scheme.Gcs
        assert _ext.extract_filesystem_spec("s3://b/p").scheme == _ext.Scheme.S3

    def test_scheme_uri_prefix(self) -> None:
        assert _ext.extract_filesystem_spec("gs://b/p").scheme.uri_prefix == "gs://"
        assert _ext.extract_filesystem_spec("s3://b/p").scheme.uri_prefix == "s3://"

    def test_spec_scheme_is_local_for_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = _ext.extract_filesystem_spec(tmpdir)
            assert spec.scheme == _ext.Scheme.Local
            assert spec.scheme.uri_prefix is None

    def test_create_sources_uri_prefix_from_spec(self) -> None:
        spec = _ext.extract_filesystem_spec("s3://my-bucket/prefix")
        assert ResultStorage.create(spec).uri_prefix == spec.scheme.uri_prefix


class TestLocalUriPrefix:
    def test_uri_prefix_is_none_for_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = ResultStorage.create(_ext.extract_filesystem_spec(tmpdir))
            assert storage.uri_prefix is None


class TestIterOutputRelativePaths:
    """The output-relative listing keys behind run-scoped partition records.

    Remote keys arrive bucket-excluded and list-prefix-inclusive; local (and
    remote bucket-root) keys are already output-relative. The reader layer
    needs one shape — keys relative to the output root — so the mapping is
    pinned here for every prefix shape.
    """

    def test_local_keys_are_output_relative(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            partition = root / "sample_set_id=a" / "chrom=1"
            partition.mkdir(parents=True)
            (partition / "prune.in").write_text("member", encoding="utf-8")

            storage = ResultStorage.create(_ext.extract_filesystem_spec(str(root)))
            assert list(storage.iter_output_relative_paths()) == [
                "sample_set_id=a/chrom=1/prune.in"
            ]

    def test_remote_prefix_is_stripped_and_sibling_prefixes_never_leak(
        self,
    ) -> None:
        # A fake remote (MemoryStore swapped in): segment-based listing
        # returns only keys under out/prune, so the sibling prefixes seeded
        # below can never surface, and what does surface is stripped of the
        # bucket-excluded list prefix.
        store = MemoryStore()
        store.put("out/prune/sample_set_id=a/chrom=1/prune.in", b"member")
        store.put("out/prune2/other", b"member")
        store.put("out/prunex", b"member")
        storage = dataclasses.replace(
            ResultStorage.from_s3(bucket="bkt", root_prefix="out/prune"), _store=store
        )
        assert list(storage.iter_output_relative_paths()) == [
            "sample_set_id=a/chrom=1/prune.in"
        ]

    def test_remote_bucket_root_keys_are_unchanged(self) -> None:
        # A bucket-root output has an empty list prefix; its keys are already
        # output-relative, so they are yielded verbatim.
        store = MemoryStore()
        store.put("sample_set_id=a/chrom=1/prune.in", b"member")
        storage = dataclasses.replace(
            ResultStorage.from_gcs(bucket="bkt"), _store=store
        )
        assert list(storage.iter_output_relative_paths()) == [
            "sample_set_id=a/chrom=1/prune.in"
        ]

    def test_root_and_directory_placeholders_are_skipped(self) -> None:
        # Object stores may list the output root object itself and directory
        # placeholders as keys; neither names a member, so both are skipped.
        storage = dataclasses.replace(
            ResultStorage.from_s3(bucket="bkt", root_prefix="out/prune"),
            _store=_FakeListingStore(keys=["out/prune", "out/prune/", "out/prune/a/x"]),
        )
        assert list(storage.iter_output_relative_paths()) == ["a/x"]

    def test_a_key_outside_the_list_prefix_violates_the_listing_contract(
        self,
    ) -> None:
        # A store that returns keys outside the requested prefix breaks the
        # contract every caller of this method relies on; that must fail
        # loudly, naming the key and the prefix, rather than yield garbage.
        storage = dataclasses.replace(
            ResultStorage.from_s3(bucket="bkt", root_prefix="out/prune"),
            _store=_FakeListingStore(keys=["other/x"]),
        )
        with pytest.raises(RuntimeError, match="other/x.*out/prune"):
            list(storage.iter_output_relative_paths())

    def test_listing_errors_propagate(self) -> None:
        # Authorization and other listing failures are the caller's to see:
        # no translation, no suppression.
        denied = RuntimeError("listing denied")
        storage = dataclasses.replace(
            ResultStorage.from_s3(bucket="bkt", root_prefix="out/prune"),
            _store=_FakeListingStore(error=denied),
        )
        with pytest.raises(RuntimeError, match="listing denied"):
            list(storage.iter_output_relative_paths())


class TestLogsStoreSurface:
    """The dedicated logs store: a retry-bounded construction and the key mapping."""

    def test_create_with_retry_config_builds_a_gcs_store_without_io(self) -> None:
        spec = _ext.extract_filesystem_spec("gs://bucket/root")
        storage = ResultStorage.create(spec, retry_config={"max_retries": 0})
        assert storage._scheme == _ext.Scheme.Gcs
        assert storage.store is storage._store
        assert storage.store is not None

    def test_from_gcs_accepts_retry_config(self) -> None:
        storage = ResultStorage.from_gcs(
            bucket="bucket", root_prefix="root", retry_config={"max_retries": 0}
        )
        assert storage._list_prefix == "root"
        assert storage.store is not None
