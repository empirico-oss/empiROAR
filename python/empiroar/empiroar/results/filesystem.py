"""Storage bridge: maps a _FilesystemSpec to PyArrow I/O and obstore listing."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

from arro3.core import RecordBatch
from obstore.fsspec import FsspecStore
from obstore.store import GCSStore, LocalStore, ObjectStore, S3Store
from pyarrow.fs import FSSpecHandler, FileSystem, LocalFileSystem, PyFileSystem

import empiroar.core._empiroar as _ext
from empiroar.core.logs import get_logger
from empiroar.utils.credentials_provider import Boto3CredentialProvider

logger = get_logger(__name__)

if TYPE_CHECKING:
    from obstore.store import (
        ClientConfig,
        GCSCredential,
        GCSCredentialProvider,
        RetryConfig,
    )

    from empiroar.core._empiroar import Scheme, _FilesystemSpec

_EXCLUDED_PATH_SEGMENTS = frozenset({"metadata", "logs"})
_EXCLUDED_BASENAMES = frozenset({"resource-profile-timeseries.parquet"})
EMPIROAR_GCS_BEARER_TOKEN_ENV = "EMPIROAR_GCS_BEARER_TOKEN"


def _env_bearer_gcs_credential_provider() -> GCSCredential:
    """Re-read bearer token on each fetch (matches Rust object_store provider)."""
    token = os.environ.get(EMPIROAR_GCS_BEARER_TOKEN_ENV, "").strip()
    if not token:
        raise RuntimeError(
            f"{EMPIROAR_GCS_BEARER_TOKEN_ENV} is unset or empty; "
            "export a token from gcloud or workload identity"
        )
    return {
        "token": token,
        "expires_at": datetime.now(timezone.utc) + timedelta(hours=1),
    }


def _gcs_credential_provider() -> GCSCredentialProvider | None:
    if os.environ.get(EMPIROAR_GCS_BEARER_TOKEN_ENV, "").strip():
        return _env_bearer_gcs_credential_provider
    return None


def _normalize_list_prefix(prefix: str) -> str:
    return prefix.strip("/")


def is_results_parquet(store_path: str) -> bool:
    if not store_path.endswith(".parquet"):
        return False
    parts = store_path.replace("\\", "/").split("/")
    if any(part in _EXCLUDED_PATH_SEGMENTS for part in parts):
        return False
    return parts[-1] not in _EXCLUDED_BASENAMES


@dataclass(frozen=True, slots=True)
class ResultStorage:
    """Resolved output storage: PyArrow filesystem for reads and obstore for listing."""

    filesystem: FileSystem
    root_prefix: str
    _scheme: Scheme
    _bucket: str | None
    _store: ObjectStore
    _list_prefix: str

    @property
    def uri_prefix(self) -> str | None:
        """Scheme prefix for this backend's paths (sourced from Rust ``Scheme::uri_prefix``).

        ``None`` for local; ``"gs://"`` for GCS; ``"s3://"`` for S3. Delegates to
        the native ``Scheme`` — the single source of truth for scheme literals —
        rather than re-encoding them here. Consumers that need scheme-qualified
        URIs (e.g. the polars integration) read this rather than re-inferring the
        scheme from path strings.
        """
        return self._scheme.uri_prefix

    @property
    def store(self) -> ObjectStore:
        """The underlying obstore object store, for direct keyed reads.

        The readers that need per-request control (`get_range`, `head`,
        `list` with a deadline) use this accessor rather than reaching into
        the private `_store`: `ResultStorage` owns the construction and the
        credential conventions, and the store is the thing handed out.
        """
        return self._store

    def polars_credential_provider(
        self,
    ) -> Callable[[], tuple[dict[str, str], int | None]] | None:
        """Adapt the configured storage provider to Polars' refresh callback.

        When the store uses ambient credentials rather than an explicit
        provider, leave their resolution to Polars' ambient chain.
        """
        store = self._store
        if isinstance(store, S3Store) and isinstance(
            aws := store.credential_provider, Boto3CredentialProvider
        ):

            def aws_credentials() -> tuple[dict[str, str], int | None]:
                credential = aws()
                options = {
                    "aws_access_key_id": credential["access_key_id"],
                    "aws_secret_access_key": credential["secret_access_key"],
                }
                if (token := credential.get("token")) is not None:
                    options["aws_session_token"] = token
                expiry = credential.get("expires_at")
                return options, int(expiry.timestamp()) if expiry is not None else None

            return aws_credentials
        if (
            isinstance(store, GCSStore)
            and store.credential_provider is _env_bearer_gcs_credential_provider
        ):

            def gcs_credentials() -> tuple[dict[str, str], int | None]:
                credential = _env_bearer_gcs_credential_provider()
                expiry = credential.get("expires_at")
                return {"bearer_token": credential["token"]}, (
                    int(expiry.timestamp()) if expiry is not None else None
                )

            return gcs_credentials
        return None

    def _to_filesystem_path(self, store_path: str) -> str:
        if self._scheme == _ext.Scheme.Local:
            path = Path(store_path)
            if path.is_absolute():
                return str(path)
            return str(Path(self.root_prefix) / path)
        if self._bucket is None:
            raise RuntimeError(f"{self._scheme!r} storage is missing bucket")
        return f"{self._bucket}/{store_path.lstrip('/')}"

    def resolve_output_relative(self, relative_path: str) -> str:
        """Resolve a path relative to the output root to a PyArrow filesystem path.

        ``root_prefix`` is already the PyArrow filesystem root for both schemes
        (an absolute local directory, or ``{bucket}/{prefix}`` for remote), so a
        path recorded relative to the run's output directory joins onto it
        directly. An absolute local path is returned unchanged, so callers may
        pass either form.
        """
        if self._scheme == _ext.Scheme.Local and Path(relative_path).is_absolute():
            return str(Path(relative_path))
        return f"{self.root_prefix.rstrip('/')}/{relative_path.lstrip('/')}"

    def read_output_bytes(self, relative_path: str) -> bytes:
        """Read a small object without treating a permission failure as absent.

        Args:
            relative_path: Key relative to the output root, without a bucket.

        The object store does a direct GET. The Arrow fsspec bridge instead
        checks ``isfile()`` before opening, which can swallow provider errors.
        """
        key = (
            f"{self._list_prefix}/{relative_path}"
            if self._list_prefix
            else relative_path
        )
        return bytes(self._store.get(key).bytes())

    def iter_objects(self, *, prefix: str | None = None) -> Iterator[RecordBatch]:
        """Yield object-listing batches under ``prefix`` (default: the result root list prefix).

        Each batch is an Arrow ``RecordBatch`` with columns ``path``, ``last_modified``,
        ``size``, ``e_tag``, and ``version``. Callers should read only the columns they need.
        """
        list_prefix = _normalize_list_prefix(
            prefix if prefix is not None else self._list_prefix
        )
        yield from self._store.list(
            list_prefix if list_prefix else None,
            chunk_size=1000,
            return_arrow=True,
        )

    def iter_output_relative_paths(self) -> Iterator[str]:
        """Yield listing keys relative to the output root, list prefix stripped.

        Listing keys are bucket-excluded and carry the output's list prefix
        on remote stores (``out/prune/sample_set_id=a/...`` for a root of
        ``s3://bkt/out/prune``), while a local root — or a remote bucket
        root, whose empty list prefix means the keys are already
        bucket-relative — lists keys that are already output-relative. This
        method yields one shape for every scheme: the key with the
        bucket-excluded ``_list_prefix`` (and its separator) removed.

        Filesystem paths stay bucket-inclusive: resolve a yielded key with
        :meth:`resolve_output_relative`, never by string-concatenating the
        listing prefix. The root object itself and directory placeholders
        (keys equal to the prefix, or to ``prefix + "/"``) name no member
        and are skipped.

        Yields:
            Each listed key, relative to the output root.

        Raises:
            RuntimeError: If a store returns a key that does not carry the
                requested list prefix — a violation of the listing contract
                every consumer of this method relies on.
            Exception: Whatever the backing store raises — authorization and
                other listing failures propagate untranslated.
        """
        for batch in self.iter_objects():
            for key in batch["path"].to_pylist():
                if self._list_prefix == "":
                    # Local root or remote bucket root: keys are already
                    # output-relative. An empty key would be a placeholder.
                    if key:
                        yield key
                    continue
                if key == self._list_prefix:
                    # The root object itself.
                    continue
                separator = self._list_prefix + "/"
                if not key.startswith(separator):
                    raise RuntimeError(
                        f"object listing returned key {key!r} outside the "
                        f"output list prefix {self._list_prefix!r}; this "
                        "violates the backing store's listing contract"
                    )
                relative = key[len(separator) :]
                # An empty remainder is a directory placeholder.
                if relative:
                    yield relative

    def parquet_paths(self) -> list[str]:
        """Filesystem-relative parquet paths for ``pyarrow.dataset``."""
        paths: list[str] = []
        for batch in self.iter_objects():
            for store_path in batch["path"].to_pylist():
                if is_results_parquet(store_path):
                    paths.append(self._to_filesystem_path(store_path))
        return paths

    @classmethod
    def from_local(cls, root_prefix: str) -> ResultStorage:
        """Construct storage for a local empiroar output directory."""
        logger.debug(f"Building local result storage for root prefix: {root_prefix}")
        root = Path(root_prefix)
        return cls(
            filesystem=LocalFileSystem(),
            root_prefix=str(root),
            _scheme=_ext.Scheme.Local,
            _bucket=None,
            _store=LocalStore(prefix=root),
            _list_prefix="",
        )

    @classmethod
    def _from_remote(
        cls,
        *,
        scheme: Scheme,
        bucket: str,
        root_prefix: str,
        store: ObjectStore,
        fsspec_store: FsspecStore,
    ) -> ResultStorage:
        """Shared construction for bucket-backed remote storage.

        Wraps a caller-built fsspec ``obstore`` store in a PyArrow filesystem and
        assembles the dataclass. ``from_gcs``/``from_s3`` differ only in scheme, the
        concrete obstore stores, and whether a credential provider is wired; the
        ``FsspecStore`` is constructed by each caller with its literal protocol so
        the per-scheme obstore overloads type-check, and everything downstream is
        shared here. The ``scheme`` is stored as the single scheme discriminant;
        the ``uri_prefix`` property derives from it (Rust ``Scheme::uri_prefix``).
        """
        pa_root = f"{bucket}/{root_prefix}" if root_prefix else bucket
        list_prefix = _normalize_list_prefix(root_prefix)
        logger.debug(
            f"Building {scheme!r} result storage for bucket={bucket!r} "
            f"list_prefix={list_prefix!r} pyarrow_root={pa_root!r}"
        )
        pa_fs = PyFileSystem(FSSpecHandler(fsspec_store))  # pyright: ignore[reportAbstractUsage]
        return cls(
            filesystem=pa_fs,
            root_prefix=pa_root,
            _scheme=scheme,
            _bucket=bucket,
            _store=store,
            _list_prefix=list_prefix,
        )

    @classmethod
    def from_gcs(
        cls,
        *,
        bucket: str,
        root_prefix: str = "",
        client_options: ClientConfig | None = None,
        retry_config: RetryConfig | None = None,
    ) -> ResultStorage:
        """Construct storage for a GCS empiroar output prefix.

        The scheme (and its ``uri_prefix``) is sourced from the native
        ``Scheme.Gcs`` rather than re-encoded here. ``retry_config`` is
        forwarded to the native store; ``None`` keeps obstore's defaults so
        existing result readers are unchanged.
        """
        credential_provider = _gcs_credential_provider()
        return cls._from_remote(
            scheme=_ext.Scheme.Gcs,
            bucket=bucket,
            root_prefix=root_prefix,
            store=GCSStore(
                bucket=bucket,
                client_options=client_options,
                credential_provider=credential_provider,
                retry_config=retry_config,
            ),
            fsspec_store=FsspecStore(
                "gs",
                client_options=client_options,
                credential_provider=credential_provider,
            ),
        )

    @classmethod
    def from_s3(
        cls,
        *,
        bucket: str,
        root_prefix: str = "",
        client_options: ClientConfig | None = None,
        retry_config: RetryConfig | None = None,
    ) -> ResultStorage:
        """Construct storage for an S3 empiroar output prefix.

        Credentials resolve from the ambient AWS chain (env vars, shared config,
        instance/role profile), but through boto3 rather than obstore's own
        resolver: :class:`~empiroar.utils.credentials_provider.Boto3CredentialProvider`
        is wired onto the store so SSO/assumed-role sessions that boto3 can refresh
        keep working, which obstore's built-in ``from_env`` default does not cover.
        The scheme (and its ``uri_prefix``) is sourced from the native
        ``Scheme.S3``. ``retry_config`` is forwarded to the native store;
        ``None`` keeps obstore's defaults.
        """
        credential_provider = Boto3CredentialProvider()
        return cls._from_remote(
            scheme=_ext.Scheme.S3,
            bucket=bucket,
            root_prefix=root_prefix,
            store=S3Store(
                bucket=bucket,
                client_options=client_options,
                credential_provider=credential_provider,
                retry_config=retry_config,
            ),
            fsspec_store=FsspecStore(
                "s3",
                client_options=client_options,
                credential_provider=credential_provider,
            ),
        )

    @classmethod
    def create(
        cls, spec: _FilesystemSpec, *, retry_config: RetryConfig | None = None
    ) -> ResultStorage:
        """Construct storage from a path spec returned by ``extract_filesystem_spec``.

        ``retry_config`` overrides the native store's retry policy (the
        dedicated logs store passes ``{"max_retries": 0}`` so the reader's
        own deadline-aware loop owns retries); ``None`` keeps obstore's
        defaults for ordinary result readers.
        """
        if spec.scheme == _ext.Scheme.Local:
            return cls.from_local(spec.root_prefix)
        if spec.scheme == _ext.Scheme.Gcs:
            if not spec.bucket:
                raise ValueError("bucket is required for GCS paths")
            return cls.from_gcs(
                bucket=spec.bucket,
                root_prefix=spec.root_prefix,
                client_options=cast("ClientConfig | None", spec.client_options),
                retry_config=retry_config,
            )
        if spec.scheme == _ext.Scheme.S3:
            if not spec.bucket:
                raise ValueError("bucket is required for S3 paths")
            return cls.from_s3(
                bucket=spec.bucket,
                root_prefix=spec.root_prefix,
                client_options=cast("ClientConfig | None", spec.client_options),
                retry_config=retry_config,
            )
        raise ValueError(f"Unsupported filesystem scheme: {spec.scheme!r}")
