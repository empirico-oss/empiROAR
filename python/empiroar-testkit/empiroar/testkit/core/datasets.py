"""Dataset catalog resolution and ToolExecution provenance."""

from __future__ import annotations

from io import BytesIO
import os
import re
import shutil
import tarfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, cast, runtime_checkable

from upath import UPath

from empiroar.utils.credentials_provider import Boto3CredentialProvider

from empiroar.testkit.core.dataset_identity import (
    dataset_env_var,
    validate_dataset_identity_segment,
)
from empiroar.testkit.core.logs import get_logger
from empiroar.testkit.core.paths import PathLike, is_local, local_path, to_upath
from empiroar.testkit.core.primitives import (
    DatasetRef,
    ToolExecution,
    is_input_dataset_ref,
)

from obstore.exceptions import (
    AlreadyExistsError,
    BaseError as ObjectStoreError,
    InvalidPathError,
    NotModifiedError,
    NotSupportedError,
    PermissionDeniedError,
    PreconditionError,
    UnauthenticatedError,
    UnknownConfigurationKeyError,
)
from obstore.store import GCSStore, ObjectStore, S3Store

if TYPE_CHECKING:
    from obstore import GetOptions
    from obstore.store import ClientConfig, GCSCredentialProvider, RetryConfig

DatasetKind = Literal["file", "directory", "archive"]
DatasetSourceMode = Literal["explicit", "convention"]

_DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024
"""Bytes requested per ranged GET while materializing one remote object.

Every range is a separate short-lived request, so the client timeouts below bound
a *chunk* rather than a whole multi-gigabyte object, and a failed range costs one
chunk instead of the entire download.
"""

_PROGRESS_LOG_BYTES = 512 * 1024 * 1024
"""Bytes downloaded between progress log lines for one object."""

_CLIENT_OPTIONS: ClientConfig = {
    "connect_timeout": "30s",
    # Overall per-request budget. Only meaningful because requests are bounded to
    # _DOWNLOAD_CHUNK_BYTES; an unbounded GET of a large object cannot state a
    # sane value here and dies with a body timeout mid-stream.
    "timeout": "120s",
    # Resets after every successful read, so a slow-but-progressing transfer
    # survives while a genuinely stalled socket still fails fast enough to retry.
    "read_timeout": "30s",
}

_RETRY_CONFIG: RetryConfig = {
    "max_retries": 10,
    # Kept under the 5 minute ceiling the object store documents for retries,
    # while leaving room for several attempts at the per-request timeout above.
    "retry_timeout": timedelta(minutes=4),
}

_FATAL_STORE_ERRORS = (
    AlreadyExistsError,
    InvalidPathError,
    NotModifiedError,
    NotSupportedError,
    PermissionDeniedError,
    PreconditionError,
    UnauthenticatedError,
    UnknownConfigurationKeyError,
)
"""Object store errors that a retry cannot change (missing objects raise ``FileNotFoundError``)."""


@runtime_checkable
class ReferenceDefaults(Protocol):
    """Remote dataset download defaults supplied by the settings layer."""

    force_download: bool = False
    gcs_bearer_token: str | None = None


_S3_URI_RE = re.compile(r"s3://([^/]+)/(.+)")
_GCS_URI_RE = re.compile(r"gs://([^/]+)/(.+)")


def _is_s3_uri(path: str) -> bool:
    return path.startswith("s3://")


def _is_gcs_uri(path: str) -> bool:
    return path.startswith("gs://")


def _is_remote_uri(path: str) -> bool:
    return _is_s3_uri(path) or _is_gcs_uri(path)


def _source_basename(source: str) -> str:
    """Return the trailing path segment of a source URI or local path."""
    return source.rstrip("/").rsplit("/", 1)[-1]


def _explicit_remote_source_basename(source: str) -> str:
    basename = _source_basename(source)
    if not basename or basename in {".", ".."} or "\\" in basename:
        raise DatasetResolutionError(
            f"unsafe explicit remote source basename {basename!r} in {source!r}; "
            "expected a non-empty safe leaf segment"
        )
    return basename


def _parse_object_uri(uri: str) -> tuple[str, str, str]:
    if match := _S3_URI_RE.match(uri):
        return "s3", match.group(1), match.group(2)
    if match := _GCS_URI_RE.match(uri):
        return "gcs", match.group(1), match.group(2)
    msg = f"unsupported remote object URI: {uri!r}"
    raise ValueError(msg)


def _gcs_credential_provider(
    bearer_token: str | None,
) -> GCSCredentialProvider | None:
    token = (bearer_token or "").strip()
    if not token:
        return None
    return cast(
        "GCSCredentialProvider",
        {
            "token": token,
            "expires_at": datetime.now(timezone.utc) + timedelta(hours=1),
        },
    )


def _object_store_for_uri(
    scheme: str,
    bucket: str,
    gcs_bearer_token: str | None,
) -> ObjectStore:
    if scheme == "s3":
        return S3Store(
            bucket=bucket,
            credential_provider=Boto3CredentialProvider(),
            client_options=_CLIENT_OPTIONS,
            retry_config=_RETRY_CONFIG,
        )
    elif scheme == "gcs":
        return GCSStore(
            bucket=bucket,
            credential_provider=_gcs_credential_provider(gcs_bearer_token),
            client_options=_CLIENT_OPTIONS,
            retry_config=_RETRY_CONFIG,
        )
    else:
        raise ValueError(f"Unsupported remote object URI scheme: {scheme!r}")


def _dataset_cache_dir(
    version: str,
    dataset_id: str,
    source: str,
    cache_root: UPath | None,
) -> UPath:
    """Return the local cache path a remote dataset is materialized into.

    Layout is ``{cache_root}/{version}/{dataset_id}/{basename}`` so that the
    resolved path preserves the source basename (and thus its ``.roar`` /
    ``.parquet`` suffix), while namespacing by dataset id avoids collisions
    between two ids that share a basename.
    """
    if cache_root is None:
        msg = "cache_root is required for remote dataset materialization"
        raise ValueError(msg)
    namespace = _contained_cache_path(cache_root, version, dataset_id)
    destination = _contained_cache_path(
        cache_root,
        version,
        dataset_id,
        _explicit_remote_source_basename(source),
    )
    if destination.parent != namespace:
        raise DatasetResolutionError(
            f"cache destination {destination} is not an exact child of dataset "
            f"cache directory {namespace}"
        )
    return destination


def _convention_cache_dir(
    version: str,
    dataset_id: str,
    cache_root: UPath | None,
) -> UPath:
    if cache_root is None:
        msg = "cache_root is required for convention dataset materialization"
        raise ValueError(msg)
    return _contained_cache_path(cache_root, version, dataset_id)


def _contained_cache_path(root: UPath, *parts: str) -> UPath:
    resolved_root = _require_local_cache_root(root).expanduser().resolve()
    candidate = resolved_root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise DatasetResolutionError(
            f"cache destination {candidate} is outside cache root {resolved_root}"
        ) from exc
    return candidate


def _require_local_cache_root(root: UPath) -> UPath:
    """Reject a non-local reference cache root.

    The reference cache exists to bring remote datasets *down* to a path the
    empiroar binary can open, and its integrity guarantees (atomic sibling
    rename, traversal containment via ``resolve()``, tar extraction) are
    local-filesystem operations. Failing here names the misconfigured setting
    instead of surfacing an opaque fsspec error midway through a download.
    """
    if not is_local(root):
        raise DatasetResolutionError(
            f"reference cache root must be a local directory, got {str(root)!r}; "
            "set paths.reference_cache_dir (TESTKIT_PATHS__REFERENCE_CACHE_DIR) "
            "to a local path"
        )
    return root


def _remove_path(path: UPath) -> None:
    if path.is_dir():
        shutil.rmtree(local_path(path, purpose="cache cleanup"))
    elif path.exists():
        path.unlink()


def _staging_path(dest: UPath, purpose: str) -> UPath:
    """Return a unique sibling staging path for one cache materialization."""
    return dest.parent / f".{dest.name}.{purpose}.{os.getpid()}.{uuid.uuid4().hex}"


@contextmanager
def _cache_destination_lock(dest: UPath) -> Iterator[None]:
    """Serialize one destination on a local POSIX cache filesystem."""
    if os.name == "nt":
        raise DatasetResolutionError(
            "reference cache locking requires a local POSIX filesystem"
        )
    import fcntl

    lock_path = dest.parent / f".{dest.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with local_path(lock_path, purpose="dataset cache lock").open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _ListedObject:
    """One object discovered by a prefix listing, with the version to download."""

    key: str
    relative: str
    size: int | None
    e_tag: str | None

    @classmethod
    def from_meta(
        cls, key: str, relative: str, meta: Mapping[str, object]
    ) -> _ListedObject:
        size = meta.get("size")
        e_tag = meta.get("e_tag")
        return cls(
            key=key,
            relative=relative,
            size=size if isinstance(size, int) else None,
            e_tag=e_tag if isinstance(e_tag, str) else None,
        )


@dataclass(frozen=True, slots=True)
class DownloadRetryPolicy:
    """Attempt schedule applied to a single object store request.

    The object store client retries a request it never got a response body for,
    but a transfer that fails *after* the body started streaming (the
    ``HttpError { kind: Timeout, source: Body }`` class of failure) surfaces to
    the caller, and its own ``retry_timeout`` stops retrying once enough wall
    clock has elapsed. This policy is the outer, coarse-grained retry that turns
    such a failure into a fresh request instead of a failed test run.

    ``sleep`` is injected so tests exercise the schedule without waiting.
    """

    max_attempts: int = 5
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            msg = f"max_attempts must be >= 1, got {self.max_attempts}"
            raise ValueError(msg)

    def run(
        self,
        operation: Callable[[], _T],
        *,
        on_retry: Callable[[int, float, Exception], None],
    ) -> _T:
        """Call ``operation`` until it succeeds, a fatal error is raised, or attempts run out.

        Args:
            operation: Idempotent object store request to execute.
            on_retry: Notified with ``(attempt, delay_seconds, error)`` before each
                backoff so the caller can report progress.

        Returns:
            The value produced by the first successful ``operation`` call.
        """
        for attempt in range(1, self.max_attempts + 1):
            try:
                return operation()
            except ObjectStoreError as exc:
                if isinstance(exc, _FATAL_STORE_ERRORS) or attempt == self.max_attempts:
                    raise
                delay = self._backoff_seconds(attempt)
                on_retry(attempt, delay, exc)
                self.sleep(delay)
        msg = "retry loop exhausted without returning or raising"
        raise AssertionError(msg)

    def _backoff_seconds(self, attempt: int) -> float:
        growth = self.initial_backoff_seconds * (2 ** (attempt - 1))
        return min(growth, self.max_backoff_seconds)


@dataclass(frozen=True, slots=True)
class ResolvedDataset:
    dataset_id: str
    version: str | None
    path: UPath

    @property
    def ref(self) -> DatasetRef:
        return DatasetRef(alias=self.dataset_id, version=self.version)


@dataclass(frozen=True, slots=True)
class ResolvedDatasetCacheStatus:
    """A resolved dataset and whether its completed cache entry was reused."""

    resolved: ResolvedDataset
    cache_hit: bool


@dataclass(frozen=True, slots=True)
class DatasetCatalogEntry:
    """A single catalog dataset keyed by alias and version.

    ``source`` is a fully-qualified location: an ``s3://`` / ``gs://`` URI for a
    remote dataset, or a local (absolute or repo-relative) filesystem path.
    Remote sources are downloaded into the local cache; local sources are used
    in place. ``version`` is never composed into the remote URI but is composed
    into the local cache path.

    ``kind`` controls how a remote source is materialized:

    * ``file`` (default) — a single object, downloaded verbatim.
    * ``directory`` — a prefix with many objects (for example a ``.roar`` or
      ``.parquet`` dataset); every object under the prefix is downloaded,
      preserving the relative tree.
    * ``archive`` — a single ``.tar.gz`` object, extracted after download.
    """

    alias: str
    source: str
    version: str = "v1"
    kind: DatasetKind = "file"
    source_mode: DatasetSourceMode = "explicit"

    @property
    def env_var(self) -> str:
        """Auto-derived ``TESTKIT_DATASETS__{ALIAS}`` env var for introspection."""
        return dataset_env_var(self.alias)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "alias",
            validate_dataset_identity_segment(self.alias, field="alias"),
        )
        object.__setattr__(
            self,
            "version",
            validate_dataset_identity_segment(self.version, field="version"),
        )
        if not self.source or not self.source.strip():
            msg = (
                f"dataset catalog entry {self.alias!r} must declare a non-empty source"
            )
            raise ValueError(msg)


class DatasetResolutionError(RuntimeError):
    """Raised when a dataset id cannot be resolved to a local path."""


_REMOTE_SOURCE_ERRORS = (FileNotFoundError, DatasetResolutionError, ObjectStoreError)
"""Failures a remote materialization re-raises with dataset and source context.

Bare object store errors name neither the dataset nor its URI, which is exactly
the context needed to tell a wrong catalog entry apart from a flaky transfer.
"""


def _remote_source_error(
    entry: DatasetCatalogEntry,
    cause: BaseException,
) -> DatasetResolutionError:
    return DatasetResolutionError(
        f"Could not resolve dataset {entry.alias!r} source {entry.source!r} "
        f"({entry.kind}): {cause}"
    )


class CatalogResolver(Protocol):
    """Maps a :class:`DatasetRef` to the catalog entry that describes its source.

    The abstraction :class:`DatasetRegistry` depends on, so that dataset
    *resolution* (this module) never depends on any concrete *catalog* container.
    :class:`~empiroar.testkit.core.catalog_registry.DatasetCatalogRegistry` is the
    production implementation; tests may substitute any object with this method.
    """

    def resolve_ref(self, ref: DatasetRef) -> DatasetCatalogEntry: ...


class DatasetRegistry:
    """Resolve :class:`~empiroar.testkit.core.primitives.DatasetRef` values to local paths.

    Core, Dagster-free resolver used by :class:`~empiroar.testkit.dagster.resources.DatasetRegistryResource`
    and tests. A test case declares dataset slots (for example ``genetic: my-dataset@v1``); tool
    ``ToolExecution.inputs`` reference those slots with ``$`` prefixes. At materialization time
    the registry turns each ref into a filesystem path and can record provenance on the execution.

    Resolution for a single ref proceeds in order:

    1. **Catalog selection** — delegated to the injected :class:`CatalogResolver`; exact refs
       select one tuple; unversioned refs require one version.
    2. **Local override** — ``local_overrides``, keyed by alias or full ``alias@version``.
    3. **Catalog entry materialization**, using:
       a. ``env_var`` when the variable is set and non-empty.
       b. ``source`` — a remote ``s3://`` / ``gs://`` URI is materialized into the local
          cache (``{cache_root}/{version}/{id}/{basename}``) according to the entry's
          ``kind``; a local path is used in place when it exists.

    Overrides bypass env vars, source resolution, and settings entirely.
    """

    def __init__(
        self,
        catalog: CatalogResolver,
        *,
        local_overrides: Mapping[str, PathLike] | None = None,
        repo_root: PathLike | None = None,
        cache_root: PathLike | None = None,
        reference_settings: ReferenceDefaults | None = None,
        retry_policy: DownloadRetryPolicy | None = None,
        chunk_bytes: int = _DOWNLOAD_CHUNK_BYTES,
    ) -> None:
        """Configure catalog lookup and optional resolution overrides.

        Args:
            catalog: Version-aware catalog resolver, normally a
                :class:`~empiroar.testkit.core.catalog_registry.DatasetCatalogRegistry`.
            local_overrides: Force specific local paths, keyed by alias or
                ``alias@version``. Used in CI and local dev to avoid downloads.
            repo_root: Base directory for relative local ``source`` paths. Defaults to the
                empiroar workspace root when ``None``.
            cache_root: Directory remote sources are materialized into (``{version}/{id}``
                subdirs under this root).
            reference_settings: Remote download defaults (force re-download, GCS token).
            retry_policy: Attempt schedule applied to each object store request.
            chunk_bytes: Bytes requested per ranged GET when downloading an object.
        """
        self._catalog = catalog
        self._local_overrides = {
            key: to_upath(value) for key, value in (local_overrides or {}).items()
        }
        self._repo_root = to_upath(repo_root) if repo_root is not None else None
        self._cache_root = to_upath(cache_root) if cache_root is not None else None
        self._reference_settings = reference_settings
        self._retry_policy = retry_policy or DownloadRetryPolicy()
        if chunk_bytes < 1:
            msg = f"chunk_bytes must be >= 1, got {chunk_bytes}"
            raise ValueError(msg)
        self._chunk_bytes = chunk_bytes
        self._logger = get_logger(__name__)

    @property
    def _force_download(self) -> bool:
        return (
            self._reference_settings.force_download
            if self._reference_settings is not None
            else False
        )

    def _gcs_bearer_token(self) -> str | None:
        return (
            self._reference_settings.gcs_bearer_token
            if self._reference_settings is not None
            else None
        )

    def resolve(self, ref: DatasetRef) -> ResolvedDataset:
        """Resolve a dataset reference to a local path.

        Exact refs select their tuple; unversioned refs require a sole registered
        version. The returned :class:`ResolvedDataset` retains persisted
        ``dataset_id`` provenance naming.

        Args:
            ref: Dataset alias and optional version to resolve.

        Returns:
            The resolved dataset id, version, and local filesystem path.

        Raises:
            DatasetResolutionError: If the id is absent from the catalog, a remote
                source requires a version but none is available, or no source yields
                a path.
        """
        return self.resolve_with_cache_status(ref).resolved

    def resolve_with_cache_status(self, ref: DatasetRef) -> ResolvedDatasetCacheStatus:
        """Resolve ``ref`` and atomically report whether it reused a cache entry."""
        entry = self._catalog.resolve_ref(ref)
        override = self._lookup_override(ref)
        if override is not None:
            return ResolvedDatasetCacheStatus(
                resolved=ResolvedDataset(entry.alias, entry.version, override),
                cache_hit=False,
            )
        if os.environ.get(entry.env_var, "").strip():
            path = self._resolve_entry(entry, entry.version)
            return ResolvedDatasetCacheStatus(
                resolved=ResolvedDataset(entry.alias, entry.version, path),
                cache_hit=False,
            )
        cache_dest = self._cache_destination(entry)
        if cache_dest is None:
            path = self._resolve_entry(entry, entry.version)
            return ResolvedDatasetCacheStatus(
                resolved=ResolvedDataset(entry.alias, entry.version, path),
                cache_hit=False,
            )
        with _cache_destination_lock(cache_dest):
            cache_hit = not self._force_download and self._completed_cache_exists(
                entry, cache_dest
            )
            path = self._resolve_entry(entry, entry.version)
        return ResolvedDatasetCacheStatus(
            resolved=ResolvedDataset(entry.alias, entry.version, path),
            cache_hit=cache_hit,
        )

    def _cache_destination(self, entry: DatasetCatalogEntry) -> UPath | None:
        if entry.source_mode == "convention":
            if _is_remote_uri(entry.source) or entry.kind == "archive":
                return _convention_cache_dir(
                    entry.version, entry.alias, self._cache_root
                )
            return None
        if _is_remote_uri(entry.source):
            return _dataset_cache_dir(
                entry.version, entry.alias, entry.source, self._cache_root
            )
        return None

    @staticmethod
    def _completed_cache_exists(entry: DatasetCatalogEntry, dest: UPath) -> bool:
        if not dest.exists():
            return False
        if entry.source_mode != "convention" or entry.kind != "file":
            return True
        return len([path for path in dest.iterdir() if path.is_file()]) == 1

    def resolve_paths(
        self,
        datasets: Mapping[str, DatasetRef],
    ) -> dict[str, ResolvedDataset]:
        """Resolve a mapping of slot or parameter names to dataset refs.

        Convenience wrapper around :meth:`resolve` for case-level ``datasets`` dicts
        keyed by slot name (for example ``{"genetic": DatasetRef(...)}``).

        Args:
            datasets: Names mapped to dataset refs to resolve.

        Returns:
            The same keys mapped to :class:`ResolvedDataset` values.

        Raises:
            DatasetResolutionError: Propagated from :meth:`resolve` for any ref that
                cannot be resolved.
        """
        return {name: self.resolve(ref) for name, ref in datasets.items()}

    def annotate_tool_execution(
        self,
        execution: ToolExecution,
        case_datasets: Mapping[str, DatasetRef],
    ) -> tuple[ToolExecution, dict[str, UPath]]:
        """Resolve ``$``-prefixed dataset inputs and record provenance on the execution.

        Tool inputs that reference a case dataset slot (e.g. ``"$genetic"``) are looked
        up in ``case_datasets``, resolved to local paths via :meth:`resolve`, and
        recorded on a copy of ``execution`` in ``datasets_used``. Upstream ``@`` refs
        are left unchanged.

        Returns the annotated execution and a map from input parameter name to resolved
        path for callers that need filesystem paths (e.g. tool invocation).

        Raises:
            DatasetResolutionError: If a ``$`` ref names a slot missing from
                ``case_datasets``, or if a referenced dataset cannot be resolved.
        """
        datasets_used: dict[str, DatasetRef] = {}
        input_paths: dict[str, UPath] = {}

        for input_name, input_ref in execution.inputs.items():
            if not is_input_dataset_ref(input_ref):
                continue
            slot = input_ref[1:]
            if slot not in case_datasets:
                msg = (
                    f"tool {execution.tool!r} input {input_name!r} references "
                    f"unknown dataset slot {slot!r}"
                )
                raise DatasetResolutionError(msg)
            dataset_ref = case_datasets[slot]
            resolved = self.resolve(dataset_ref)
            datasets_used[slot] = dataset_ref
            input_paths[input_name] = resolved.path

        annotated = replace(execution, datasets_used=dict(datasets_used))
        return annotated, input_paths

    def _lookup_override(self, ref: DatasetRef) -> UPath | None:
        for key in (str(ref), ref.alias):
            override = self._local_overrides.get(key)
            if override is not None:
                return override
        return None

    def _resolve_entry(self, entry: DatasetCatalogEntry, version: str | None) -> UPath:
        catalog_env_path = os.environ.get(entry.env_var, "").strip()

        if catalog_env_path:
            return to_upath(catalog_env_path)

        if (
            entry.source_mode == "convention"
            and entry.kind == "archive"
            and not _is_remote_uri(entry.source)
        ):
            cached = _convention_cache_dir(entry.version, entry.alias, self._cache_root)
            if cached.exists() and not self._force_download:
                return cached

        if _is_remote_uri(entry.source):
            return self._resolve_remote_source(entry, version)

        local_path = self._local_source_path(entry.source)
        if local_path.exists():
            if entry.source_mode == "convention":
                return self._resolve_local_convention(entry, local_path)
            return local_path

        msg = (
            f"Catalog entry {entry.alias!r} does not specify a valid source for resolution; "
            "path to load must be provided via env var or source"
        )
        raise DatasetResolutionError(msg)

    def _local_source_path(self, source: str) -> UPath:
        """Resolve a local source path against the configured repository root."""
        candidate = to_upath(source)
        if not candidate.is_absolute():
            repo_root = self._repo_root or _default_repo_root()
            candidate = repo_root / source
        return candidate

    def _resolve_local_convention(
        self, entry: DatasetCatalogEntry, prefix: UPath
    ) -> UPath:
        if not prefix.is_dir():
            raise self._discovery_error(entry, str(prefix), [])
        candidates = sorted(
            path.relative_to(prefix).as_posix()
            for path in prefix.rglob("*")
            if path.is_file()
        )
        if entry.kind == "directory":
            if not candidates:
                raise DatasetResolutionError(
                    f"dataset {entry.alias!r}@{entry.version!r} convention prefix "
                    f"{str(prefix)!r} is empty; candidates={candidates!r}"
                )
            return prefix

        payload = self._convention_payload(entry, str(prefix), candidates)
        source = prefix / payload
        if entry.kind == "file":
            return source

        dest = _convention_cache_dir(entry.version, entry.alias, self._cache_root)
        force_download = self._force_download
        if dest.exists() and not force_download:
            return dest
        self._extract_local_archive(source, dest)
        return dest

    def _resolve_remote_source(
        self,
        entry: DatasetCatalogEntry,
        version: str | None,
    ) -> UPath:
        """Materialize a remote ``s3://`` / ``gs://`` source into the local cache."""
        if version is None:
            msg = f"dataset {entry.alias!r} requires a version for remote source resolution"
            raise DatasetResolutionError(msg)

        if entry.source_mode == "convention":
            try:
                return self._resolve_remote_convention(entry, version)
            except _REMOTE_SOURCE_ERRORS as exc:
                raise _remote_source_error(entry, exc) from exc

        local_path = _dataset_cache_dir(
            version, entry.alias, entry.source, self._cache_root
        )
        if local_path.exists() and not self._force_download:
            return local_path
        self._logger.debug(
            f"Downloading source dataset {entry.source} to {local_path} for key {entry.alias}"
        )
        try:
            self._download_source(entry.source, entry.kind, local_path)
        except _REMOTE_SOURCE_ERRORS as exc:
            raise _remote_source_error(entry, exc) from exc
        return local_path

    def _resolve_remote_convention(
        self, entry: DatasetCatalogEntry, version: str
    ) -> UPath:
        dest = _convention_cache_dir(version, entry.alias, self._cache_root)
        if dest.exists() and not self._force_download:
            if entry.kind != "file":
                return dest
            cached = sorted(path for path in dest.iterdir() if path.is_file())
            if len(cached) == 1:
                return cached[0]

        scheme, bucket, key = _parse_object_uri(entry.source)
        store = _object_store_for_uri(
            scheme,
            bucket,
            self._gcs_bearer_token(),
        )
        prefix = key.rstrip("/") + "/"
        candidates = self._list_object_candidates(store, prefix)
        if entry.kind == "directory":
            if not candidates:
                raise DatasetResolutionError(
                    f"dataset {entry.alias!r}@{entry.version!r} convention prefix "
                    f"{prefix!r} is empty; candidates={candidates!r}"
                )
            self._materialize_store_source(store, prefix, "directory", dest)
            return dest

        payload = self._convention_payload(entry, prefix, candidates)
        object_key = prefix + payload
        if entry.kind == "file":
            basename = PurePosixPath(payload).name
            self._materialize_convention_file(store, object_key, dest, basename)
            return dest / basename
        self._materialize_store_source(store, object_key, entry.kind, dest)
        return dest

    def _list_object_candidates(self, store: ObjectStore, prefix: str) -> list[str]:
        return sorted(listed.relative for listed in self._list_prefix(store, prefix))

    def _convention_payload(
        self,
        entry: DatasetCatalogEntry,
        prefix: str,
        candidates: list[str],
    ) -> str:
        valid = (
            len(candidates) == 1 and "/" not in candidates[0] and candidates[0] != ""
        )
        if entry.kind == "archive":
            valid = valid and candidates[0].endswith(".tar.gz")
        if not valid:
            raise self._discovery_error(entry, prefix, candidates)
        return candidates[0]

    @staticmethod
    def _discovery_error(
        entry: DatasetCatalogEntry,
        prefix: str,
        candidates: list[str],
    ) -> DatasetResolutionError:
        return DatasetResolutionError(
            f"dataset {entry.alias!r}@{entry.version!r} convention prefix "
            f"{prefix!r} requires exactly one direct {entry.kind} payload; "
            f"candidates={sorted(candidates)!r}"
        )

    def _download_source(self, source: str, kind: DatasetKind, dest: UPath) -> None:
        """Download a remote source into ``dest`` according to ``kind``.

        Downloads into a sibling temporary directory and atomically renames it into
        place so an interrupted download never leaves a partial cache entry that
        looks complete on a later run.
        """
        scheme, bucket, key = _parse_object_uri(source)
        store = _object_store_for_uri(
            scheme,
            bucket,
            self._gcs_bearer_token(),
        )
        self._materialize_store_source(store, key, kind, dest)

    def _materialize_store_source(
        self,
        store: ObjectStore,
        key: str,
        kind: DatasetKind,
        dest: UPath,
    ) -> None:
        """Materialize one object-store key through sibling staging."""

        staging = _staging_path(dest, "partial")
        _remove_path(staging)
        staging.parent.mkdir(parents=True, exist_ok=True)

        try:
            if kind == "archive":
                self._download_archive(store, key, staging)
            elif kind == "directory":
                self._download_prefix(store, key, staging)
            else:
                self._stream_object(store, key, staging)

            self._replace_completed_cache(staging, dest)
        finally:
            _remove_path(staging)

    @staticmethod
    def _replace_completed_cache(staging: UPath, dest: UPath) -> None:
        backup = dest.parent / f".{dest.name}.previous"
        _remove_path(backup)
        if dest.exists():
            dest.replace(backup)
        try:
            staging.replace(dest)
        except BaseException:
            if backup.exists():
                backup.replace(dest)
            raise
        _remove_path(backup)

    def _extract_local_archive(self, source: UPath, dest: UPath) -> None:
        staging = _staging_path(dest, "partial")
        _remove_path(staging)
        staging.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._extract_archive_bytes(source.read_bytes(), staging)
            self._replace_completed_cache(staging, dest)
        finally:
            _remove_path(staging)

    def _materialize_convention_file(
        self,
        store: ObjectStore,
        key: str,
        dest: UPath,
        basename: str,
    ) -> None:
        staging = _staging_path(dest, "partial")
        _remove_path(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            self._stream_object(store, key, staging / basename)
            self._replace_completed_cache(staging, dest)
        finally:
            _remove_path(staging)

    def _download_archive(self, store: ObjectStore, key: str, dest: UPath) -> None:
        archive = _staging_path(dest, "download")
        try:
            self._stream_object(store, key, archive)
            self._extract_local_archive(archive, dest)
        finally:
            _remove_path(archive)

    def _stream_object(
        self,
        store: ObjectStore,
        key: str,
        dest: UPath,
        *,
        size: int | None = None,
        e_tag: str | None = None,
    ) -> None:
        """Download an object into a local file as bounded, individually retried ranges.

        A single unbounded ``get`` has to deliver the whole object inside the HTTP
        client's request timeout, so a multi-gigabyte reference dataset on a slow
        link fails with ``Generic S3 error: HTTP error: request or response body
        error`` (``kind: Timeout``, ``source: Body``) after minutes of transfer,
        and the object store cannot retry a body that already started streaming.
        Ranged GETs keep every request small enough for a defensible timeout, and
        a failed range is re-fetched instead of restarting the object.

        Unlike one streamed response, independent ranges could straddle two
        versions of a key that is rewritten mid-download, so every range is
        pinned to the entity tag the size was read with. A rewrite therefore
        fails the download instead of assembling a file from mixed versions.

        Args:
            store: Object store to read from.
            key: Object key to download.
            dest: Local file the object is written to.
            size: Object size when already known from a listing, which avoids a
                per-object ``head`` request.
            e_tag: Entity tag observed with ``size``; ranges are pinned to it.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        if size is None:
            size, e_tag = self._object_identity(store, key)
        self._logger.debug(f"Downloading {key} ({size} bytes) to {dest}")
        written = 0
        next_progress = _PROGRESS_LOG_BYTES
        with dest.open("wb") as output:
            for start in range(0, size, self._chunk_bytes):
                end = min(start + self._chunk_bytes, size)
                chunk = self._fetch_range(store, key, start, end, e_tag)
                output.write(chunk)
                written += len(chunk)
                if written >= next_progress:
                    self._logger.info(
                        f"Downloaded {written}/{size} bytes ({written / size:.0%}) of {key}"
                    )
                    next_progress += _PROGRESS_LOG_BYTES
        if written != size:
            msg = (
                f"incomplete download of {key!r}: wrote {written} bytes, "
                f"object reports {size} bytes"
            )
            raise DatasetResolutionError(msg)

    def _object_identity(self, store: ObjectStore, key: str) -> tuple[int, str | None]:
        """Return the ``(size, e_tag)`` a download of ``key`` is pinned to."""
        meta = self._request(store.head, f"head {key}", path=key)
        size = meta.get("size")
        if not isinstance(size, int) or size < 0:
            msg = f"object {key!r} metadata does not report a usable size: {meta!r}"
            raise DatasetResolutionError(msg)
        e_tag = meta.get("e_tag")
        return size, e_tag if isinstance(e_tag, str) else None

    def _fetch_range(
        self,
        store: ObjectStore,
        key: str,
        start: int,
        end: int,
        e_tag: str | None,
    ) -> memoryview:
        options: GetOptions = {"range": (start, end)}
        if e_tag is not None:
            options["if_match"] = e_tag
        try:
            result = self._request(
                store.get,
                f"bytes {start}-{end} of {key}",
                path=key,
                options=options,
            )
        except PreconditionError as exc:
            msg = (
                f"object {key!r} was replaced while it was being downloaded "
                f"(entity tag {e_tag!r} no longer matches); nothing was cached, "
                "so re-running fetches the new version"
            )
            raise DatasetResolutionError(msg) from exc
        return memoryview(result.bytes())

    def _request(
        self,
        operation: Callable[..., _T],
        description: str,
        **kwargs: object,
    ) -> _T:
        """Run one object store request under the configured retry policy."""

        def _on_retry(attempt: int, delay: float, error: Exception) -> None:
            self._logger.warning(
                f"Object store request failed ({description}) on attempt {attempt}"
                f"/{self._retry_policy.max_attempts}: {error}; retrying in {delay:.1f}s"
            )

        return self._retry_policy.run(lambda: operation(**kwargs), on_retry=_on_retry)

    def _extract_archive_bytes(self, payload: bytes, dest: UPath) -> None:
        with tarfile.open(fileobj=BytesIO(payload), mode="r:gz") as tar:
            members = tar.getmembers()
            for member in members:
                member_path = PurePosixPath(member.name)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or member.issym()
                    or member.islnk()
                ):
                    raise DatasetResolutionError(
                        f"unsafe archive member {member.name!r}"
                    )
            dest.mkdir(parents=True, exist_ok=True)
            tar.extractall(
                path=local_path(dest, purpose="archive extraction"),
                members=members,
                filter="data",
            )

    def _download_prefix(self, store: ObjectStore, key: str, dest: UPath) -> None:
        prefix = key.rstrip("/") + "/"
        resolved_dest = dest.resolve()
        objects: list[tuple[_ListedObject, UPath]] = []
        for listed in self._list_prefix(store, prefix):
            target = (resolved_dest / listed.relative).resolve()
            try:
                target.relative_to(resolved_dest)
            except ValueError as exc:
                raise DatasetResolutionError(
                    f"unsafe object key {listed.key!r}: destination escapes staging"
                ) from exc
            objects.append((listed, target))
        if not objects:
            msg = f"no objects found under prefix {prefix!r}"
            raise DatasetResolutionError(msg)
        resolved_dest.mkdir(parents=True, exist_ok=True)
        for listed, target in objects:
            self._stream_object(
                store,
                listed.key,
                target,
                size=listed.size,
                e_tag=listed.e_tag,
            )

    def _list_prefix(self, store: ObjectStore, prefix: str) -> list[_ListedObject]:
        """List one prefix, retrying the whole listing on a transient failure.

        Listing is collected eagerly under the retry policy because a paginated
        stream cannot be resumed mid-iteration: a failed page restarts the whole
        listing rather than aborting a download that has not started yet. Size and
        entity tag come from the listing, so a prefix download needs no ``head``
        per object while still pinning its ranged reads to one version.
        """

        def _collect() -> list[_ListedObject]:
            entries: list[_ListedObject] = []
            for batch in store.list(prefix=prefix):
                for meta in batch:
                    object_key, relative = _validated_relative_object_key(
                        meta.get("path"), prefix
                    )
                    if not relative or object_key.endswith("/"):
                        continue
                    entries.append(_ListedObject.from_meta(object_key, relative, meta))
            return entries

        return self._request(_collect, f"list {prefix}")


def _validated_relative_object_key(
    raw_object_key: object,
    prefix: str,
) -> tuple[str, str]:
    if not isinstance(raw_object_key, str) or not raw_object_key.startswith(prefix):
        raise DatasetResolutionError(
            f"unsafe object key {raw_object_key!r}: expected exact prefix {prefix!r}"
        )
    relative = raw_object_key[len(prefix) :]
    if not relative:
        return raw_object_key, relative
    is_marker = relative.endswith("/")
    parts = relative.split("/")
    path_parts = parts[:-1] if is_marker else parts
    if (
        relative.startswith("/")
        or "\\" in relative
        or any(part in {"", ".", ".."} for part in path_parts)
    ):
        raise DatasetResolutionError(
            f"unsafe object key {raw_object_key!r}: invalid relative path"
        )
    return raw_object_key, relative


def dataset_slots_from_inputs(inputs: Mapping[str, str]) -> dict[str, str]:
    """Map tool input parameter names to dataset slot names for ``$`` refs."""
    return {
        param: ref[1:] for param, ref in inputs.items() if is_input_dataset_ref(ref)
    }


def _default_repo_root() -> UPath:
    return to_upath(__file__).resolve().parents[5]
