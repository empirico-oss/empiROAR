"""Unit tests for dataset registry resolution."""

from __future__ import annotations

import io
import tarfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from obstore.exceptions import GenericError, PermissionDeniedError, PreconditionError
from obstore.store import MemoryStore, ObjectStore
from upath import UPath
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest

if TYPE_CHECKING:
    from obstore import GetOptions

from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import (
    DatasetCatalogEntry,
    DatasetKind,
    DatasetRegistry,
    DatasetResolutionError,
    DownloadRetryPolicy,
    ResolvedDataset,
    _cache_destination_lock,
    _dataset_cache_dir,
    _object_store_for_uri,
    dataset_slots_from_inputs,
)
from empiroar.testkit.core.primitives import DatasetRef, OutputSpec, ToolExecution
from empiroar.testkit.settings import ReferenceSettings


def _catalog(
    entries: Mapping[str, DatasetCatalogEntry] | Iterable[DatasetCatalogEntry],
) -> DatasetCatalogRegistry:
    """Build the ``CatalogResolver`` ``DatasetRegistry`` requires from test entries.

    ``DatasetRegistry`` takes a resolver rather than a container so that
    ``core.datasets`` never imports ``core.catalog_registry``; tests adapt their
    literal entries here.
    """
    return DatasetCatalogRegistry().register_many(entries)


def _archive_bytes(member_name: str, data: bytes = b"fixture") -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=member_name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return payload.getvalue()


def _linked_archive_bytes(member_name: str, link_type: bytes) -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=member_name)
        info.type = link_type
        info.linkname = "target"
        tar.addfile(info)
    return payload.getvalue()


def _object_meta(path: str) -> dict[str, object]:
    return {"path": path}


@dataclass(frozen=True)
class _FakeGetResult:
    """Minimal stand-in for ``obstore.GetResult`` holding one materialized range."""

    payload: bytes

    def bytes(self) -> bytes:
        return self.payload


class _FakeObjectStore:
    """In-memory ``obstore`` double for the surface :class:`DatasetRegistry` uses.

    The registry downloads objects as bounded byte ranges, so the double serves
    real ranges out of ``objects`` (recording each one) rather than replaying a
    canned chunk iterator, and enforces ``if_match`` against ``_etag`` so version
    pinning is exercised.

    ``read_errors`` and ``list_errors`` are consumed one entry per call, where
    ``None`` lets that call succeed; this places a failure on a chosen chunk or
    listing attempt. ``list_pages_before_error`` decides how many pages a failing
    listing yields first, since a paginated listing can also die mid-stream.
    """

    def __init__(
        self,
        objects: Mapping[str, bytes] | None = None,
        *,
        list_pages: Sequence[Sequence[Mapping[str, object]]] | None = None,
        read_errors: Sequence[Exception | None] = (),
        list_errors: Sequence[Exception | None] = (),
        list_pages_before_error: int = 0,
    ) -> None:
        self._objects = dict(objects or {})
        self._list_pages = list_pages
        self._read_errors = list(read_errors)
        self._list_errors = list(list_errors)
        self._list_pages_before_error = list_pages_before_error
        self.reads: list[tuple[str, int, int]] = []
        self.heads: list[str] = []
        self.list_prefixes: list[str] = []

    def list(self, *, prefix: str) -> Iterator[Sequence[Mapping[str, object]]]:
        self.list_prefixes.append(prefix)
        error = self._next_error(self._list_errors)
        pages = (
            list(self._list_pages)
            if self._list_pages is not None
            else [
                [
                    {"path": key, "size": len(payload), "e_tag": self._etag(key)}
                    for key, payload in sorted(self._objects.items())
                    if key.startswith(prefix)
                ]
            ]
        )
        return self._paginate(pages, error)

    def _paginate(
        self,
        pages: Sequence[Sequence[Mapping[str, object]]],
        error: Exception | None,
    ) -> Iterator[Sequence[Mapping[str, object]]]:
        for index, page in enumerate(pages):
            if error is not None and index == self._list_pages_before_error:
                raise error
            yield page
        if error is not None and self._list_pages_before_error >= len(pages):
            raise error

    def head(self, *, path: str) -> Mapping[str, object]:
        self.heads.append(path)
        return {
            "path": path,
            "size": len(self._payload(path)),
            "e_tag": self._etag(path),
        }

    def get(self, *, path: str, options: Mapping[str, object]) -> _FakeGetResult:
        error = self._next_error(self._read_errors)
        if error is not None:
            raise error
        if_match = options.get("if_match")
        if if_match is not None and if_match != self._etag(path):
            raise PreconditionError(f"{path} entity tag changed")
        start, end = cast(tuple[int, int], options["range"])
        self.reads.append((path, start, end))
        return _FakeGetResult(self._payload(path)[start:end])

    def _payload(self, path: str) -> bytes:
        try:
            return self._objects[path]
        except KeyError as exc:
            raise FileNotFoundError(path) from exc

    def _etag(self, path: str) -> str:
        return f"etag-{path}"

    @staticmethod
    def _next_error(errors: list[Exception | None]) -> Exception | None:
        return errors.pop(0) if errors else None


def test_dataset_entry_requires_non_empty_source() -> None:
    with pytest.raises(ValueError, match="non-empty source"):
        DatasetCatalogEntry(alias="x", source="  ")


def test_cache_lock_rejects_windows_before_importing_posix_locking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("empiroar.testkit.core.datasets.os.name", "nt")

    with pytest.raises(DatasetResolutionError, match="local POSIX filesystem"):
        with _cache_destination_lock(UPath(tmp_path / "dataset")):
            pass


def test_remote_file_source_downloads_to_cache(tmp_path: Path) -> None:
    version = "v1"
    mock_store = _FakeObjectStore(
        {"reference_data/results.parquet": b"remote-bytes"},
    )

    registry = DatasetRegistry(
        _catalog(
            {
                "gwas-ref": DatasetCatalogEntry(
                    alias="gwas-ref",
                    version=version,
                    source="s3://bucket/reference_data/results.parquet",
                    kind="file",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )
    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("gwas-ref@v1"))

    assert mock_store.reads == [("reference_data/results.parquet", 0, 12)]
    assert (
        resolved.path == tmp_path / "cache" / version / "gwas-ref" / "results.parquet"
    )
    assert resolved.path.read_bytes() == b"remote-bytes"


def test_concurrent_remote_materialization_downloads_once_and_leaves_no_partial_files(
    tmp_path: Path,
) -> None:
    """One cache destination is materialized once even when callers race."""

    class _BlockingStore(_FakeObjectStore):
        def __init__(self) -> None:
            super().__init__({"reference_data/results.parquet": b"remote-bytes"})
            self.started = threading.Event()
            self.release = threading.Event()
            self.read_count = 0

        def get(self, *, path: str, options: Mapping[str, object]) -> _FakeGetResult:
            self.read_count += 1
            self.started.set()
            assert self.release.wait(timeout=5)
            return super().get(path=path, options=options)

    store = _BlockingStore()
    registry = DatasetRegistry(
        _catalog(
            {
                "gwas-ref": DatasetCatalogEntry(
                    alias="gwas-ref",
                    version="v1",
                    source="s3://bucket/reference_data/results.parquet",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )
    resolutions = []

    def resolve() -> None:
        resolutions.append(
            registry.resolve_with_cache_status(DatasetRef.parse("gwas-ref@v1"))
        )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri", return_value=store
    ):
        first = threading.Thread(target=resolve)
        second = threading.Thread(target=resolve)
        first.start()
        assert store.started.wait(timeout=5)
        second.start()
        store.release.set()
        first.join(timeout=5)
        second.join(timeout=5)

    assert not first.is_alive()
    assert not second.is_alive()
    assert store.read_count == 1
    assert {resolution.cache_hit for resolution in resolutions} == {False, True}
    assert resolutions[0].resolved.path == resolutions[1].resolved.path
    assert resolutions[0].resolved.path.read_bytes() == b"remote-bytes"
    assert not list(resolutions[0].resolved.path.parent.glob("*.partial*"))


def test_cache_status_distinguishes_first_hit_and_forced_refresh(
    tmp_path: Path,
) -> None:
    store = _FakeObjectStore({"reference_data/results.parquet": b"remote-bytes"})
    entry = DatasetCatalogEntry(
        alias="gwas-ref",
        version="v1",
        source="s3://bucket/reference_data/results.parquet",
    )
    cached = DatasetRegistry(
        _catalog({"gwas-ref": entry}), cache_root=tmp_path / "cache"
    )
    refreshed = DatasetRegistry(
        _catalog({"gwas-ref": entry}),
        cache_root=tmp_path / "cache",
        reference_settings=ReferenceSettings(force_download=True),
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri", return_value=store
    ):
        first = cached.resolve_with_cache_status(DatasetRef.parse("gwas-ref@v1"))
        second = cached.resolve_with_cache_status(DatasetRef.parse("gwas-ref@v1"))
        forced = refreshed.resolve_with_cache_status(DatasetRef.parse("gwas-ref@v1"))

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert forced.cache_hit is False
    assert len(store.reads) == 2


@pytest.mark.parametrize("store_class", ["S3Store", "GCSStore"])
def test_object_stores_bound_request_timeouts_and_enable_retries(
    store_class: str,
) -> None:
    """Both stores get the same bounded timeouts and an explicit retry config.

    Regression guard for two production download failures: GCS overriding only
    ``connect_timeout`` keeps the 30 second default *overall* request timeout,
    and S3 stretching that overall timeout to 600s in the hope that a whole
    object lands inside one request. Requests must be bounded to one chunk, so
    the per-request budget is small, ``read_timeout`` detects a
    stalled socket, and the retry window stays under the documented 5 minute
    credential ceiling.
    """
    scheme = "s3" if store_class == "S3Store" else "gcs"
    with patch(f"empiroar.testkit.core.datasets.{store_class}") as store_factory:
        _object_store_for_uri(scheme, "bucket", "token")

    assert store_factory.call_args.kwargs["client_options"] == {
        "connect_timeout": "30s",
        "timeout": "120s",
        "read_timeout": "30s",
    }
    retry_config = store_factory.call_args.kwargs["retry_config"]
    assert retry_config["max_retries"] == 10
    assert retry_config["retry_timeout"] < timedelta(minutes=5)


def test_remote_archive_source_extracts_to_cache(tmp_path: Path) -> None:
    version = "v1"
    archive = _archive_bytes("results.parquet", b"remote")
    mock_store = _FakeObjectStore(
        {"reference_data/gwas_default.tar.gz": archive},
    )

    registry = DatasetRegistry(
        _catalog(
            {
                "gwas-ref": DatasetCatalogEntry(
                    alias="gwas-ref",
                    version=version,
                    source="s3://bucket/reference_data/gwas_default.tar.gz",
                    kind="archive",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )
    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("gwas-ref@v1"))

    assert mock_store.reads == [("reference_data/gwas_default.tar.gz", 0, len(archive))]
    extract_dir = tmp_path / "cache" / version / "gwas-ref" / "gwas_default.tar.gz"
    assert resolved.path == extract_dir
    assert (resolved.path / "results.parquet").read_bytes() == b"remote"


def test_remote_directory_source_downloads_prefix(tmp_path: Path) -> None:
    version = "v3"
    mock_store = _FakeObjectStore(
        {
            "reference_data/genetic.roar/metadata.json": b"metadata",
            "reference_data/genetic.roar/chrom=chr21/part-0.parquet": b"part",
        }
    )

    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version=version,
                    source="gs://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )
    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v3"))

    assert mock_store.list_prefixes == ["reference_data/genetic.roar/"]
    dest = tmp_path / "cache" / version / "e2e-genetic" / "genetic.roar"
    assert resolved.path == dest
    assert (dest / "metadata.json").read_bytes() == b"metadata"
    assert (dest / "chrom=chr21" / "part-0.parquet").read_bytes() == b"part"
    # Sizes come from the listing, so a prefix download issues no per-object head.
    assert mock_store.heads == []


def test_remote_directory_source_empty_prefix_raises(tmp_path: Path) -> None:
    mock_store = _FakeObjectStore(list_pages=[])

    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version="v3",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )
    with (
        patch(
            "empiroar.testkit.core.datasets._object_store_for_uri",
            return_value=mock_store,
        ),
        pytest.raises(DatasetResolutionError, match="Could not resolve dataset"),
    ):
        registry.resolve(DatasetRef.parse("e2e-genetic@v3"))


@pytest.mark.parametrize(
    "object_key",
    [
        "other-prefix/payload.txt",
        "reference_data/genetic.roar/../escaped.txt",
        "reference_data/genetic.roar//absolute.txt",
        "reference_data/genetic.roar/./payload.txt",
        123,
    ],
    ids=["outside-prefix", "traversal", "absolute-suffix", "dot", "non-string"],
)
def test_remote_directory_rejects_unsafe_object_keys_before_writing(
    object_key: object, tmp_path: Path
) -> None:
    prefix = "reference_data/genetic.roar"
    dest = UPath(tmp_path / "staging")
    mock_store = _FakeObjectStore(list_pages=[[{"path": object_key}]])
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version="v3",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )
    with pytest.raises(DatasetResolutionError, match="unsafe object key"):
        registry._download_prefix(cast(ObjectStore, mock_store), prefix, dest)

    assert mock_store.reads == []
    assert not (tmp_path / "escaped.txt").exists()
    assert not dest.exists()


@pytest.fixture()
def registry(tmp_path: Path) -> DatasetRegistry:
    return DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version="v3",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )


def test_remote_directory_ignores_paginated_directory_markers(
    registry: DatasetRegistry,
    tmp_path: Path,
) -> None:
    prefix = "reference_data/genetic.roar/"
    payload_key = prefix + "chrom=21/part.parquet"
    mock_store = _FakeObjectStore(
        {payload_key: b"payload"},
        list_pages=[
            [_object_meta(prefix), _object_meta(prefix + "chrom=21/")],
            [_object_meta(payload_key), _object_meta(prefix + "chrom=22/")],
        ],
    )
    dest = UPath(tmp_path / "staging")
    registry._download_prefix(cast(ObjectStore, mock_store), prefix, dest)

    assert (dest / "chrom=21" / "part.parquet").read_bytes() == b"payload"
    assert [read[0] for read in mock_store.reads] == [payload_key]


def test_remote_directory_marker_only_prefix_is_empty(
    registry: DatasetRegistry, tmp_path: Path
) -> None:
    prefix = "reference_data/genetic.roar/"
    mock_store = _FakeObjectStore(
        list_pages=[
            [_object_meta(prefix)],
            [_object_meta(prefix + "chrom=21/")],
        ]
    )
    with pytest.raises(DatasetResolutionError, match="no objects found"):
        registry._download_prefix(
            cast(ObjectStore, mock_store), prefix, UPath(tmp_path / "staging")
        )

    assert mock_store.reads == []


def test_remote_source_uses_cache_without_redownload(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    version = "v1"
    cached = cache_root / version / "gwas-ref" / "results.parquet"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"cached")
    registry = DatasetRegistry(
        _catalog(
            {
                "gwas-ref": DatasetCatalogEntry(
                    alias="gwas-ref",
                    version=version,
                    source="s3://bucket/reference_data/results.parquet",
                )
            }
        ),
        cache_root=cache_root,
    )

    mock_store = _FakeObjectStore()

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("gwas-ref@v1"))

    assert mock_store.reads == []
    assert mock_store.heads == []
    assert resolved.path == cached


_REMOTE_KEY = "reference_data/results.parquet"


def _remote_file_registry(cache_root: Path, **kwargs: object) -> DatasetRegistry:
    """Registry with one explicit remote file entry (``gwas-ref@v1``)."""
    return DatasetRegistry(
        _catalog(
            {
                "gwas-ref": DatasetCatalogEntry(
                    alias="gwas-ref",
                    source=f"s3://bucket/{_REMOTE_KEY}",
                    kind="file",
                )
            }
        ),
        cache_root=cache_root,
        **cast(dict, kwargs),
    )


def _resolve_remote_file(
    registry: DatasetRegistry, store: _FakeObjectStore
) -> ResolvedDataset:
    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=store,
    ):
        return registry.resolve(DatasetRef.parse("gwas-ref@v1"))


def test_object_download_requests_bounded_ranges(tmp_path: Path) -> None:
    """One object is fetched as several bounded ranged GETs, not one open-ended body.

    Regression guard for production ``Generic S3 error: HTTP error: request or
    response body error`` (``kind: Timeout``, ``source: Body``) failures: a single
    unbounded GET had to deliver a multi-gigabyte reference dataset inside the
    client's request timeout, and the object store cannot retry a body that has
    already started streaming.
    """
    payload = bytes(range(10))
    store = _FakeObjectStore({_REMOTE_KEY: payload})
    registry = _remote_file_registry(tmp_path / "cache", chunk_bytes=4)

    resolved = _resolve_remote_file(registry, store)

    assert store.reads == [
        (_REMOTE_KEY, 0, 4),
        (_REMOTE_KEY, 4, 8),
        (_REMOTE_KEY, 8, 10),
    ]
    assert resolved.path.read_bytes() == payload


def test_directory_download_against_real_object_store(tmp_path: Path) -> None:
    """The ranged download path runs against a real ``obstore`` implementation.

    The in-memory double cannot catch a drift in ``obstore``'s own contract (the
    ``head``/``get_range`` keyword names, ``ObjectMeta`` keys, or the buffer type
    ranged reads return), which is exactly what broke silently in production.
    """
    store = MemoryStore()
    payload = bytes(range(256)) * 40
    store.put("reference_data/genetic.roar/chrom=21/part.parquet", payload)
    store.put("reference_data/genetic.roar/metadata.json", b"{}")
    store.put("reference_data/genetic.roar/_SUCCESS", b"")
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
        chunk_bytes=1024,
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=store,
    ):
        resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v1"))

    assert (resolved.path / "chrom=21" / "part.parquet").read_bytes() == payload
    assert (resolved.path / "metadata.json").read_bytes() == b"{}"
    # A zero-size listing entry must still produce an (empty) file.
    assert (resolved.path / "_SUCCESS").read_bytes() == b""


def test_empty_object_downloads_without_requesting_a_range(tmp_path: Path) -> None:
    """A zero-length object is materialized without a zero-length ranged GET.

    S3 rejects an empty range, so the chunk loop must not issue one.
    """
    store = _FakeObjectStore({_REMOTE_KEY: b""})
    registry = _remote_file_registry(tmp_path / "cache")

    resolved = _resolve_remote_file(registry, store)

    assert store.reads == []
    assert resolved.path.read_bytes() == b""


def test_range_timeout_is_retried_without_restarting_the_object(
    tmp_path: Path,
) -> None:
    """A body timeout costs one chunk, not the whole download.

    The failure lands on the *second* range so the test also proves the first,
    already-written chunk is kept rather than re-fetched.
    """
    payload = bytes(range(10))
    store = _FakeObjectStore(
        {_REMOTE_KEY: payload},
        read_errors=[None, GenericError("HTTP error: request or response body error")],
    )
    delays: list[float] = []
    registry = _remote_file_registry(
        tmp_path / "cache",
        chunk_bytes=4,
        retry_policy=DownloadRetryPolicy(sleep=delays.append),
    )

    resolved = _resolve_remote_file(registry, store)

    assert resolved.path.read_bytes() == payload
    # Only the failed range is re-requested; the first chunk is not fetched twice.
    assert store.reads == [
        (_REMOTE_KEY, 0, 4),
        (_REMOTE_KEY, 4, 8),
        (_REMOTE_KEY, 8, 10),
    ]
    assert delays == [1.0]


def test_exhausted_retries_name_the_dataset_and_source(tmp_path: Path) -> None:
    """A download that keeps failing reports which dataset it was resolving.

    A bare ``obstore`` error names neither the alias nor the URI, which is the
    context needed to tell a bad catalog entry apart from a flaky transfer.
    """
    store = _FakeObjectStore(
        {_REMOTE_KEY: b"payload"},
        read_errors=[GenericError("body timeout") for _ in range(3)],
    )
    delays: list[float] = []
    registry = _remote_file_registry(
        tmp_path / "cache",
        retry_policy=DownloadRetryPolicy(max_attempts=3, sleep=delays.append),
    )

    with pytest.raises(DatasetResolutionError) as exc_info:
        _resolve_remote_file(registry, store)

    message = str(exc_info.value)
    assert "gwas-ref" in message
    assert _REMOTE_KEY in message
    assert delays == [1.0, 2.0]
    cached = tmp_path / "cache" / "v1" / "gwas-ref"
    assert list(cached.glob("*.partial.*")) == []


def test_permission_error_is_not_retried(tmp_path: Path) -> None:
    """Credentials that cannot read the object fail on the first attempt."""
    store = _FakeObjectStore(
        {_REMOTE_KEY: b"payload"},
        read_errors=[PermissionDeniedError("denied") for _ in range(5)],
    )
    delays: list[float] = []
    registry = _remote_file_registry(
        tmp_path / "cache",
        retry_policy=DownloadRetryPolicy(sleep=delays.append),
    )

    with pytest.raises(DatasetResolutionError, match="denied"):
        _resolve_remote_file(registry, store)

    assert delays == []


def test_short_object_download_is_rejected(tmp_path: Path) -> None:
    """A transfer shorter than the reported object size never becomes a cache hit.

    Without this check a truncated download is renamed into the cache and every
    later run reuses the corrupt copy.
    """

    class _OverstatedSizeStore(_FakeObjectStore):
        def head(self, *, path: str) -> Mapping[str, object]:
            self.heads.append(path)
            return {"path": path, "size": 64}

    store = _OverstatedSizeStore({_REMOTE_KEY: b"payload"})
    registry = _remote_file_registry(tmp_path / "cache")

    with pytest.raises(DatasetResolutionError, match="incomplete download"):
        _resolve_remote_file(registry, store)

    assert not (tmp_path / "cache" / "v1" / "gwas-ref" / "results.parquet").exists()


def test_object_replaced_mid_download_is_rejected(tmp_path: Path) -> None:
    """Ranges are pinned to one version, so a rewrite fails instead of mixing bytes.

    Independent ranged requests, unlike a single streamed response, could each
    read a different version of a key that is republished mid-download and
    assemble a file that never existed. Every range carries ``if_match``, so the
    rewrite surfaces as a resolution error and nothing is promoted into the cache.
    """
    inner = MemoryStore()
    inner.put(_REMOTE_KEY, b"original-payload")

    class _RewriteAfterFirstRange:
        """Republishes the object once the first range has been served."""

        def __init__(self) -> None:
            self.reads = 0

        def head(self, *, path: str) -> Mapping[str, object]:
            return inner.head(path=path)

        def get(self, *, path: str, options: GetOptions) -> object:
            result = inner.get(path=path, options=options)
            self.reads += 1
            if self.reads == 1:
                inner.put(path, b"republished-data")
            return result

    store = _RewriteAfterFirstRange()
    registry = _remote_file_registry(tmp_path / "cache", chunk_bytes=4)

    with (
        patch(
            "empiroar.testkit.core.datasets._object_store_for_uri",
            return_value=store,
        ),
        pytest.raises(DatasetResolutionError, match="replaced while it was being"),
    ):
        registry.resolve(DatasetRef.parse("gwas-ref@v1"))

    assert not (tmp_path / "cache" / "v1" / "gwas-ref" / "results.parquet").exists()


def test_stale_listing_entity_tag_is_rejected(tmp_path: Path) -> None:
    """A prefix download pins ranges to the version the listing reported."""
    key = "reference_data/genetic.roar/part.parquet"
    store = _FakeObjectStore(
        {key: b"payload"},
        list_pages=[[{"path": key, "size": 7, "e_tag": "stale-etag"}]],
    )
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )

    with (
        patch(
            "empiroar.testkit.core.datasets._object_store_for_uri",
            return_value=store,
        ),
        pytest.raises(DatasetResolutionError, match="replaced while it was being"),
    ):
        registry.resolve(DatasetRef.parse("e2e-genetic@v1"))


def test_listing_failure_after_a_page_restarts_the_listing(tmp_path: Path) -> None:
    """A page that fails mid-pagination restarts the listing rather than resolution."""
    key = "reference_data/genetic.roar/part.parquet"
    store = _FakeObjectStore(
        {key: b"part"},
        list_errors=[GenericError("connection reset")],
        list_pages_before_error=1,
    )
    delays: list[float] = []
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
        retry_policy=DownloadRetryPolicy(sleep=delays.append),
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=store,
    ):
        resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v1"))

    assert (resolved.path / "part.parquet").read_bytes() == b"part"
    assert len(store.list_prefixes) == 2
    assert delays == [1.0]


def test_listing_failure_is_retried_from_the_first_page(tmp_path: Path) -> None:
    """A failed listing page restarts the listing instead of failing resolution.

    Pagination cannot be resumed mid-stream, and listing happens before any bytes
    are written, so a whole-listing retry is both safe and cheap.
    """
    key = "reference_data/genetic.roar/part.parquet"
    store = _FakeObjectStore(
        {key: b"part"},
        list_errors=[GenericError("connection reset")],
    )
    delays: list[float] = []
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    source="s3://bucket/reference_data/genetic.roar",
                    kind="directory",
                )
            }
        ),
        cache_root=tmp_path / "cache",
        retry_policy=DownloadRetryPolicy(sleep=delays.append),
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=store,
    ):
        resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v1"))

    assert (resolved.path / "part.parquet").read_bytes() == b"part"
    assert len(store.list_prefixes) == 2
    assert delays == [1.0]


def test_retry_policy_backoff_grows_and_is_capped() -> None:
    delays: list[float] = []
    policy = DownloadRetryPolicy(
        max_attempts=5,
        initial_backoff_seconds=1.0,
        max_backoff_seconds=3.0,
        sleep=delays.append,
    )
    attempts: list[int] = []

    def _operation() -> str:
        attempts.append(len(attempts) + 1)
        if len(attempts) < 5:
            raise GenericError("body timeout")
        return "downloaded"

    assert policy.run(_operation, on_retry=lambda *_: None) == "downloaded"
    assert delays == [1.0, 2.0, 3.0, 3.0]


def test_retry_policy_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError, match="max_attempts must be >= 1"):
        DownloadRetryPolicy(max_attempts=0)


@pytest.mark.parametrize("kind", ["file", "directory", "archive"])
def test_explicit_local_sources_are_returned_in_place(
    kind: DatasetKind, tmp_path: Path
) -> None:
    source = tmp_path / f"explicit-{kind}"
    source.mkdir() if kind == "directory" else source.write_bytes(b"payload")
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=str(source),
                    kind=kind,
                    source_mode="explicit",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )

    assert registry.resolve(DatasetRef.parse("fixture@v1")).path == source
    assert not (tmp_path / "cache").exists()


def test_convention_local_file_discovers_direct_payload_in_place(
    tmp_path: Path,
) -> None:
    prefix = tmp_path / "datasets" / "fixture" / "v1"
    prefix.mkdir(parents=True)
    payload = prefix / "actual-name.parquet"
    payload.write_bytes(b"payload")
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"{prefix}/",
                    kind="file",
                    source_mode="convention",
                )
            }
        )
    )

    assert registry.resolve(DatasetRef.parse("fixture@v1")).path == payload


def test_convention_local_directory_is_returned_in_place(tmp_path: Path) -> None:
    prefix = tmp_path / "datasets" / "fixture" / "v1"
    nested = prefix / "chrom=21" / "part.parquet"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"payload")
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"{prefix}/",
                    kind="directory",
                    source_mode="convention",
                )
            }
        )
    )

    assert registry.resolve(DatasetRef.parse("fixture@v1")).path == prefix


def test_convention_local_archive_extracts_to_cache(tmp_path: Path) -> None:
    prefix = tmp_path / "datasets" / "fixture" / "v1"
    prefix.mkdir(parents=True)
    (prefix / "payload.tar.gz").write_bytes(_archive_bytes("nested/data.txt"))
    cache = tmp_path / "cache"
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"{prefix}/",
                    kind="archive",
                    source_mode="convention",
                )
            }
        ),
        cache_root=cache,
    )

    resolved = registry.resolve(DatasetRef.parse("fixture@v1"))
    assert resolved.path == cache / "v1" / "fixture"
    assert (resolved.path / "nested" / "data.txt").read_bytes() == b"fixture"


def test_convention_local_archive_cache_hit_does_not_access_source(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    completed = cache / "v1" / "fixture"
    completed.mkdir(parents=True)
    (completed / "data.txt").write_bytes(b"cached")
    missing_prefix = tmp_path / "missing" / "datasets" / "fixture" / "v1"
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"{missing_prefix}/",
                    kind="archive",
                    source_mode="convention",
                )
            }
        ),
        cache_root=cache,
    )

    resolved = registry.resolve(DatasetRef.parse("fixture@v1"))
    assert resolved.path == completed
    assert (resolved.path / "data.txt").read_bytes() == b"cached"


@pytest.mark.parametrize("kind", ["file", "archive"])
def test_convention_remote_single_payload_uses_discovered_basename(
    kind: DatasetKind, tmp_path: Path
) -> None:
    prefix = "catalog/datasets/fixture/v1/"
    object_key = prefix + ("actual.parquet" if kind == "file" else "actual.tar.gz")
    payload = b"payload" if kind == "file" else _archive_bytes("data.txt")
    mock_store = _FakeObjectStore(
        {object_key: payload},
        list_pages=[
            [_object_meta(prefix)],
            [_object_meta(object_key)],
        ],
    )
    cache = tmp_path / "cache"
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"s3://bucket/{prefix}",
                    kind=kind,
                    source_mode="convention",
                )
            }
        ),
        cache_root=cache,
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("fixture@v1"))

    expected = cache / "v1" / "fixture"
    if kind == "file":
        expected /= "actual.parquet"
        assert expected.read_bytes() == b"payload"
    else:
        assert (expected / "data.txt").read_bytes() == b"fixture"
    assert resolved.path == expected
    assert [read[0] for read in mock_store.reads] == [object_key]


def test_convention_remote_directory_preserves_paginated_nested_tree(
    tmp_path: Path,
) -> None:
    prefix = "catalog/datasets/fixture/v1/"
    mock_store = _FakeObjectStore(
        {
            prefix + "metadata.json": b"metadata",
            prefix + "chrom=21/part.parquet": b"part",
        },
        list_pages=[
            [_object_meta(prefix), _object_meta(prefix + "metadata.json")],
            [_object_meta(prefix + "chrom=21/part.parquet")],
        ],
    )
    cache = tmp_path / "cache"
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"gs://bucket/{prefix}",
                    kind="directory",
                    source_mode="convention",
                )
            }
        ),
        cache_root=cache,
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("fixture@v1"))

    expected = cache / "v1" / "fixture"
    assert resolved.path == expected
    assert (expected / "metadata.json").read_bytes() == b"metadata"
    assert (expected / "chrom=21" / "part.parquet").read_bytes() == b"part"


@pytest.mark.parametrize(
    ("kind", "objects"),
    [
        ("file", []),
        ("file", ["b.parquet", "a.parquet"]),
        ("file", ["nested/a.parquet"]),
        ("archive", ["payload.tar.gz", "payload.sha256"]),
        ("archive", ["payload.zip"]),
        ("archive", ["nested/payload.tar.gz"]),
    ],
)
def test_convention_remote_discovery_fails_closed_with_context(
    kind: DatasetKind, objects: list[str], tmp_path: Path
) -> None:
    prefix = "catalog/datasets/fixture/v7/"
    mock_store = _FakeObjectStore(
        list_pages=[
            [_object_meta(prefix)],
            [_object_meta(prefix + name) for name in objects],
        ]
    )
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    version="v7",
                    source=f"s3://bucket/{prefix}",
                    kind=kind,
                    source_mode="convention",
                )
            }
        ),
        cache_root=tmp_path / "cache",
    )

    with (
        patch(
            "empiroar.testkit.core.datasets._object_store_for_uri",
            return_value=mock_store,
        ),
        pytest.raises(DatasetResolutionError) as exc_info,
    ):
        registry.resolve(DatasetRef.parse("fixture@v7"))

    message = str(exc_info.value)
    assert "fixture" in message
    assert "v7" in message
    assert prefix in message
    assert repr(sorted(objects)) in message
    assert mock_store.reads == []


def test_convention_local_file_rejects_nested_payload_with_context(
    tmp_path: Path,
) -> None:
    prefix = tmp_path / "datasets" / "fixture" / "v1"
    nested = prefix / "nested" / "payload.parquet"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"payload")
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"{prefix}/",
                    kind="file",
                    source_mode="convention",
                )
            }
        )
    )

    with pytest.raises(DatasetResolutionError) as exc_info:
        registry.resolve(DatasetRef.parse("fixture@v1"))

    message = str(exc_info.value)
    assert "fixture" in message
    assert "v1" in message
    assert str(prefix) in message
    assert "nested/payload.parquet" in message


def test_convention_local_directory_rejects_empty_prefix(tmp_path: Path) -> None:
    prefix = tmp_path / "datasets" / "fixture" / "v1"
    prefix.mkdir(parents=True)
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"{prefix}/",
                    kind="directory",
                    source_mode="convention",
                )
            }
        )
    )

    with pytest.raises(DatasetResolutionError, match=r"fixture.*v1.*empty"):
        registry.resolve(DatasetRef.parse("fixture@v1"))


def test_force_download_failure_preserves_completed_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    completed = cache / "v1" / "fixture" / "payload.parquet"
    completed.parent.mkdir(parents=True)
    completed.write_bytes(b"completed")
    mock_store = _FakeObjectStore()
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source="s3://bucket/payload.parquet",
                )
            }
        ),
        cache_root=cache,
        reference_settings=ReferenceSettings(force_download=True),
    )

    with (
        patch(
            "empiroar.testkit.core.datasets._object_store_for_uri",
            return_value=mock_store,
        ),
        pytest.raises(DatasetResolutionError, match="Could not resolve dataset"),
    ):
        registry.resolve(DatasetRef.parse("fixture@v1"))

    assert completed.read_bytes() == b"completed"
    assert not list(completed.parent.glob(".payload.parquet.partial.*"))


def test_force_download_replaces_complete_convention_file_cache(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    completed = cache / "v1" / "fixture"
    completed.mkdir(parents=True)
    (completed / "old-name.parquet").write_bytes(b"old")
    prefix = "catalog/datasets/fixture/v1/"
    mock_store = _FakeObjectStore({prefix + "new-name.parquet": b"new"})
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"s3://bucket/{prefix}",
                    source_mode="convention",
                )
            }
        ),
        cache_root=cache,
        reference_settings=ReferenceSettings(force_download=True),
    )

    with patch(
        "empiroar.testkit.core.datasets._object_store_for_uri",
        return_value=mock_store,
    ):
        resolved = registry.resolve(DatasetRef.parse("fixture@v1"))

    assert resolved.path == completed / "new-name.parquet"
    assert resolved.path.read_bytes() == b"new"
    assert not (completed / "old-name.parquet").exists()


def test_remote_source_rejects_cache_destination_outside_root(tmp_path: Path) -> None:
    cache = tmp_path / "cache"

    with pytest.raises(DatasetResolutionError, match="outside cache root"):
        _dataset_cache_dir("../../outside", "fixture", "s3://bucket/data", UPath(cache))

    assert not cache.exists()


@pytest.mark.parametrize("kind", ["file", "directory", "archive"])
@pytest.mark.parametrize("basename", [".", ".."])
def test_explicit_remote_source_rejects_unsafe_cache_leaf_before_store_creation(
    kind: DatasetKind,
    basename: str,
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    alias_payload = cache / "v1" / "fixture" / "existing.txt"
    sibling_payload = cache / "v1" / "sibling" / "existing.txt"
    alias_payload.parent.mkdir(parents=True)
    sibling_payload.parent.mkdir(parents=True)
    alias_payload.write_bytes(b"alias")
    sibling_payload.write_bytes(b"sibling")
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source=f"s3://bucket/{basename}",
                    kind=kind,
                )
            }
        ),
        cache_root=cache,
        reference_settings=ReferenceSettings(force_download=True),
    )

    with (
        patch("empiroar.testkit.core.datasets._object_store_for_uri") as store_factory,
        pytest.raises(DatasetResolutionError, match="unsafe explicit remote source"),
    ):
        registry.resolve(DatasetRef.parse("fixture@v1"))

    store_factory.assert_not_called()
    assert alias_payload.read_bytes() == b"alias"
    assert sibling_payload.read_bytes() == b"sibling"


@pytest.mark.parametrize(
    "archive",
    [
        _archive_bytes("../outside.txt"),
        _archive_bytes("/absolute.txt"),
        _linked_archive_bytes("symlink", tarfile.SYMTYPE),
        _linked_archive_bytes("hardlink", tarfile.LNKTYPE),
    ],
    ids=["traversal", "absolute", "symlink", "hardlink"],
)
def test_archive_rejects_unsafe_members_before_extracting(
    archive: bytes, tmp_path: Path
) -> None:
    mock_store = _FakeObjectStore({"payload.tar.gz": archive})
    cache = tmp_path / "cache"
    registry = DatasetRegistry(
        _catalog(
            {
                "fixture": DatasetCatalogEntry(
                    alias="fixture",
                    source="s3://bucket/payload.tar.gz",
                    kind="archive",
                )
            }
        ),
        cache_root=cache,
    )

    with (
        patch(
            "empiroar.testkit.core.datasets._object_store_for_uri",
            return_value=mock_store,
        ),
        pytest.raises(DatasetResolutionError, match="unsafe archive member"),
    ):
        registry.resolve(DatasetRef.parse("fixture@v1"))

    assert not (cache / "v1" / "fixture" / "payload.tar.gz").exists()
    assert not (tmp_path / "outside.txt").exists()


def test_dataset_slots_from_inputs_extracts_dollar_refs() -> None:
    slots = dataset_slots_from_inputs(
        {
            "genetic": "$genetic",
            "roar": "@roar_dataset",
            "sample_set": "$sample_set",
        }
    )
    assert slots == {"genetic": "genetic", "sample_set": "sample_set"}


def test_local_override_skips_download(
    repository_catalog_registry: Callable[..., DatasetRegistry],
    settings_dataset_refs: dict[str, DatasetRef],
    tmp_path: Path,
) -> None:
    """An override keyed by bare alias wins over the catalog source.

    The ref comes from the same settings ``default_input_mapping`` the fixture
    builds its catalog from, so renumbering a dataset version in
    ``testkit.settings.yaml`` cannot silently strand this test on a ref the
    catalog does not register (the failure mode when e2e datasets are
    renumbered to ``v1``).
    """
    genetic = settings_dataset_refs["genetic"]
    override = tmp_path / "genetic.roar"
    override.mkdir()
    registry = repository_catalog_registry(
        local_overrides={genetic.alias: str(override)}
    )
    resolved = registry.resolve(genetic)
    assert resolved.path == override
    assert resolved.dataset_id == genetic.alias
    assert resolved.version == genetic.version


def test_local_override_by_full_ref_string(
    repository_catalog_registry: Callable[..., DatasetRegistry],
    settings_dataset_refs: dict[str, DatasetRef],
    tmp_path: Path,
) -> None:
    phenotype = settings_dataset_refs["phenotype_bt"]
    override = tmp_path / "pheno.parquet"
    override.touch()
    registry = repository_catalog_registry(
        local_overrides={str(phenotype): str(override)},
    )
    resolved = registry.resolve(phenotype)
    assert resolved.path == override


def test_local_source_used_in_place(tmp_path: Path) -> None:
    genetic = tmp_path / "data" / "input" / "imputed_gt.chr21.roar"
    genetic.mkdir(parents=True)
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version="v3",
                    source="data/input/imputed_gt.chr21.roar",
                    kind="directory",
                )
            }
        ),
        repo_root=tmp_path,
    )
    resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v3"))
    # Local source is used in place (no copy into the cache).
    assert resolved.path == genetic


def test_absolute_local_source_used_in_place(tmp_path: Path) -> None:
    genetic = tmp_path / "abs" / "genetic.roar"
    genetic.mkdir(parents=True)
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version="v3",
                    source=str(genetic),
                    kind="directory",
                )
            }
        ),
    )
    resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v3"))
    assert resolved.path == genetic


def test_annotate_tool_execution_records_dataset_provenance(
    repository_catalog_registry: Callable[..., DatasetRegistry],
    settings_dataset_refs: dict[str, DatasetRef],
    tmp_path: Path,
) -> None:
    genetic_ref = settings_dataset_refs["genetic"]
    phenotype_ref = settings_dataset_refs["phenotype_bt"]
    genetic = tmp_path / "genetic.roar"
    genetic.mkdir()
    phenotype = tmp_path / "pheno.parquet"
    phenotype.touch()
    registry = repository_catalog_registry(
        local_overrides={
            genetic_ref.alias: str(genetic),
            phenotype_ref.alias: str(phenotype),
        }
    )
    execution = ToolExecution(
        tool="convert",
        inputs={"genetic": "$genetic"},
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
    )
    case_datasets = {"genetic": genetic_ref, "phenotype_bt": phenotype_ref}
    annotated, paths = registry.annotate_tool_execution(execution, case_datasets)
    # Only the slot the tool actually consumes is recorded as provenance.
    assert annotated.datasets_used == {"genetic": genetic_ref}
    assert paths == {"genetic": genetic}
    assert annotated.tool == "convert"


def test_annotate_tool_execution_wgr_records_multiple_datasets(
    repository_catalog_registry: Callable[..., DatasetRegistry],
    settings_dataset_refs: dict[str, DatasetRef],
    tmp_path: Path,
) -> None:
    phenotype_ref = settings_dataset_refs["phenotype_bt"]
    roar = tmp_path / "roar"
    roar.mkdir()
    pheno = tmp_path / "pheno.parquet"
    pheno.touch()
    registry = repository_catalog_registry(
        local_overrides={phenotype_ref.alias: str(pheno)}
    )
    execution = ToolExecution(
        tool="wgr",
        inputs={"roar": "@roar_dataset", "phenotype_bt": "$phenotype_bt"},
        emits=(OutputSpec("loco_offsets", "loco_offsets"),),
    )
    case_datasets = {"phenotype_bt": phenotype_ref}
    annotated, paths = registry.annotate_tool_execution(execution, case_datasets)
    # ``@`` upstream refs are left alone; only ``$`` dataset slots are resolved.
    assert annotated.datasets_used == {"phenotype_bt": phenotype_ref}
    assert paths == {"phenotype_bt": pheno}


def test_unknown_dataset_id_raises(
    repository_catalog_registry: Callable[..., DatasetRegistry],
) -> None:
    registry = repository_catalog_registry()
    from empiroar.testkit.core.catalog_registry import DatasetCatalogEntryNotFoundError

    with pytest.raises(DatasetCatalogEntryNotFoundError, match="unknown dataset"):
        registry.resolve(DatasetRef.parse("missing-dataset@v1"))


def test_dagster_resource_local_override(tmp_path: Path) -> None:
    from empiroar.testkit.dagster.resources import (
        DatasetEntryConfig,
        DatasetRegistryResource,
    )

    override = tmp_path / "local-genetic.roar"
    override.mkdir()
    resource = DatasetRegistryResource(
        catalog=[
            DatasetEntryConfig(
                alias="e2e-genetic",
                source="missing/genetic.roar",
                version="v3",
                kind="directory",
            )
        ],
        local_overrides={"e2e-genetic": str(override)},
    )
    resolved_path = resource.resolve_path("e2e-genetic@v3")
    assert resolved_path == str(override)


def test_dagster_catalog_config_round_trips_sibling_versions() -> None:
    from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
    from empiroar.testkit.dagster.resources import (
        DatasetRegistryResource,
        catalog_config_from_entries,
    )

    entries = {
        ("fixture", "v1"): DatasetCatalogEntry(
            alias="fixture",
            version="v1",
            source="s3://bucket/catalog/datasets/fixture/v1/",
            kind="file",
            source_mode="convention",
        ),
        ("fixture", "v2"): DatasetCatalogEntry(
            alias="fixture",
            version="v2",
            source="s3://bucket/fixture-v2.tar.gz",
            kind="archive",
            source_mode="explicit",
        ),
    }

    resource = DatasetRegistryResource(catalog=catalog_config_from_entries(entries))
    registry = cast(DatasetCatalogRegistry, resource._registry()._catalog)
    round_tripped = registry.as_catalog()

    assert round_tripped == entries


def test_dataset_registry_resource_defaults_to_empty_catalog_without_case_imports() -> (
    None
):
    from empiroar.testkit.dagster.resources import DatasetRegistryResource

    resource = DatasetRegistryResource()
    assert resource.catalog == []
    from empiroar.testkit.core.catalog_registry import DatasetCatalogEntryNotFoundError

    with pytest.raises(DatasetCatalogEntryNotFoundError, match="unknown dataset"):
        resource.resolve("e2e-genetic@v3")


def test_core_datasets_module_has_no_case_catalog() -> None:
    from empiroar.testkit.core import datasets as datasets_module

    source = Path(datasets_module.__file__).read_text(encoding="utf-8")
    assert "default_catalog_entries" not in source
    assert "e2e-genetic" not in source


def test_dagster_resource_provenance_for_execution(tmp_path: Path) -> None:
    from empiroar.testkit.dagster.resources import (
        DatasetEntryConfig,
        DatasetRegistryResource,
    )

    genetic = tmp_path / "genetic.roar"
    genetic.mkdir()
    resource = DatasetRegistryResource(
        catalog=[
            DatasetEntryConfig(
                alias="e2e-genetic",
                source="missing/genetic.roar",
                version="v3",
                kind="directory",
            )
        ],
        local_overrides={"e2e-genetic": str(genetic)},
    )
    execution = ToolExecution(
        tool="convert",
        inputs={"genetic": "$genetic"},
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
    )
    provenance = resource.provenance_for_execution(
        execution,
        {"genetic": "e2e-genetic@v3"},
    )
    assert provenance == {"genetic": {"id": "e2e-genetic", "version": "v3"}}


def test_dataset_env_var_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    genetic = tmp_path / "genetic.roar"
    genetic.mkdir()
    monkeypatch.setenv("TESTKIT_DATASETS__E2E-GENETIC", str(genetic))
    registry = DatasetRegistry(
        _catalog(
            {
                "e2e-genetic": DatasetCatalogEntry(
                    alias="e2e-genetic",
                    version="v3",
                    source="missing/path.roar",
                    kind="directory",
                )
            }
        )
    )
    resolved = registry.resolve(DatasetRef.parse("e2e-genetic@v3"))
    assert resolved.path == genetic


def test_empiroar_tool_resource_seeds_from_settings() -> None:
    from empiroar.testkit.dagster.resources import empiroar_tool_from_settings
    from empiroar.testkit.settings import (
        EmpiroarSettings,
        TestkitSettings,
        configure_settings,
        reset_settings,
    )

    reset_settings()
    configure_settings(
        settings=TestkitSettings(
            empiroar=EmpiroarSettings(
                mechanism="cli",
                bin="/tmp/empiroar",
                build_profile="release",
                feature_flags="mkl",
            )
        )
    )
    resource = empiroar_tool_from_settings()
    assert resource.mechanism == "cli"
    assert resource.empiroar_bin == "/tmp/empiroar"
    assert resource.build_profile == "release"
    assert resource.feature_flags == "mkl"


def test_dataset_registry_resource_repo_root_follows_settings_file(
    tmp_path: Path,
) -> None:
    """Relative local ``source`` paths resolve against the settings file directory.

    Regression guard: ``dataset_registry_from_settings`` must pass
    ``repo_root``. Without it, registrar-added rows with relative sources fall
    back to the workspace root and diverge from ``catalog_entries_from_settings(...,
    settings_dir=project_root())`` used at definitions build time.
    """
    from empiroar.testkit.dagster.resources import (
        DatasetEntryConfig,
        dataset_registry_from_settings,
    )
    from empiroar.testkit.settings import (
        PathsSettings,
        TestkitSettings,
        configure_settings,
        reset_settings,
    )

    settings_dir = tmp_path / "project"
    fixture = settings_dir / "fixtures" / "payload.parquet"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"fixture")

    reset_settings()
    try:
        configure_settings(
            settings=TestkitSettings(
                paths=PathsSettings(root=UPath(tmp_path / "testkit"))
            ),
            settings_file=settings_dir / "testkit.settings.yaml",
        )
        resource = dataset_registry_from_settings(
            catalog=[
                DatasetEntryConfig(
                    alias="fixture",
                    version="v1",
                    source="fixtures/payload.parquet",
                )
            ],
        )

        assert resource.repo_root == str(settings_dir)
        assert resource.resolve("fixture@v1").path == fixture
    finally:
        reset_settings()


def test_empiroar_tool_resource_explicit_override_beats_settings() -> None:
    from empiroar.testkit.dagster.resources import (
        EmpiroarToolResource,
        empiroar_tool_from_settings,
    )
    from empiroar.testkit.settings import (
        EmpiroarSettings,
        TestkitSettings,
        configure_settings,
        reset_settings,
    )

    reset_settings()
    configure_settings(
        settings=TestkitSettings(empiroar=EmpiroarSettings(build_profile="dev"))
    )
    resource = empiroar_tool_from_settings(build_profile="release")
    assert isinstance(resource, EmpiroarToolResource)
    assert resource.build_profile == "release"


def test_default_repo_root_resolves_to_repository_root() -> None:
    """``_default_repo_root()`` walks from its own ``__file__`` to the repo root.

    Regression guard for the PEP 420 renesting of ``empiroar_testkit`` into
    ``empiroar/testkit``: the positional ``parents[N]`` index must track the
    package depth, and a stale value fails silently by resolving relative
    dataset ``source:`` paths against the wrong directory. Asserting the
    result contains known repo-root markers keeps the constant honest without
    coupling to a specific directory name.
    """
    import empiroar.testkit.core.datasets as datasets_module
    from empiroar.testkit.core.datasets import _default_repo_root

    # The walk is defined against the source layout. When the suite runs against
    # installed wheels, the module lives in site-packages and there is no repository
    # above it to find, so the depth constant cannot be checked from here.
    module_path = Path(datasets_module.__file__).resolve()
    if "site-packages" in module_path.parts:
        pytest.skip(f"empiroar.testkit is installed ({module_path}), not a checkout")

    repo_root = _default_repo_root()

    assert (repo_root / "Cargo.toml").is_file()
    assert (repo_root / ".justfile").is_file()
