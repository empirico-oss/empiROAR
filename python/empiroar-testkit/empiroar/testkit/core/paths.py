"""UPath-backed path handling for testkit roots, output handles, and caches.

``pathlib.Path`` normalizes away the double slash in a URI authority, so
``Path("s3://bucket/history") / "runs"`` silently becomes the *relative local*
path ``s3:/bucket/history/runs``. Every downstream ``str()`` of that value then
addresses a directory named ``s3:`` under the current working directory instead
of the bucket. Testkit therefore uses :class:`upath.UPath` for every configured
root and derived path:

* Local paths stay ``pathlib.Path`` subclasses (``PosixUPath``), so ``mkdir``,
  ``rglob``, ``open``, ``shutil``, ``tarfile``, and pyarrow keep working
  unchanged.
* Remote paths (``s3://``, ``gs://``) keep their scheme through joins and
  ``str()``, and dispatch real filesystem calls through fsspec.

Remote credentials resolve from the ambient environment rather than being
threaded through call sites: Dagster resource config is restricted to JSON
primitives, so roots cross the resource boundary as plain strings and
``storage_options`` cannot ride along. :func:`storage_options_for` is the single
place that re-derives them.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, TypeAlias

from pydantic import BeforeValidator, PlainSerializer
from upath import UPath

# Accepted inputs for path coercion. ``UPath`` is spelled out because remote
# UPath flavours are not ``os.PathLike`` -- they deliberately have no
# ``__fspath__``, since a bucket URI is not a local filesystem path.
PathLike: TypeAlias = "str | os.PathLike[str] | UPath"

S3_PROTOCOLS = frozenset({"s3", "s3a"})
GCS_PROTOCOLS = frozenset({"gs", "gcs"})
REMOTE_PROTOCOLS = S3_PROTOCOLS | GCS_PROTOCOLS

# Same env var as ``empiroar.results.filesystem`` so a single exported token
# serves result reads and testkit's own storage/history roots.
GCS_BEARER_TOKEN_ENV = "EMPIROAR_GCS_BEARER_TOKEN"


def protocol_of(value: PathLike) -> str:
    """Return the fsspec protocol for ``value``, or ``""`` for local paths.

    Args:
        value: Path or URI to inspect.

    Returns:
        Lowercase scheme (``"s3"``, ``"gs"``, ...) or ``""`` when the value
        names a local filesystem path.
    """
    if isinstance(value, UPath):
        # PosixUPath/WindowsUPath report "" or "file"; normalize both to local.
        protocol = value.protocol
        return "" if protocol == "file" else protocol
    text = value if isinstance(value, str) else os.fspath(value)
    scheme, separator, _ = text.partition("://")
    return scheme.lower() if separator else ""


def is_remote(value: PathLike) -> bool:
    """Return whether ``value`` addresses object storage rather than local disk."""
    return protocol_of(value) in REMOTE_PROTOCOLS


def ensure_dir(value: PathLike) -> UPath:
    """Create ``value`` when it is local; object-store prefixes need no marker.

    ``mkdir(parents=True)`` on ``s3://`` walks up to the bucket and can attempt
    ``s3:CreateBucket`` when the role lacks ``HeadBucket``.
    """
    path = to_upath(value)
    if not is_remote(path):
        path.mkdir(parents=True, exist_ok=True)
    return path


def is_local(value: PathLike) -> bool:
    """Return whether ``value`` addresses the local filesystem.

    Local paths are the only ones that support ``pathlib``-only operations such
    as ``expanduser``, ``resolve``, ``shutil`` calls, and ``os.PathLike``
    conversion; ``UPath`` models them as ``pathlib.Path`` subclasses.
    """
    return protocol_of(value) == ""


@lru_cache(maxsize=8)
def _gcs_bearer_credentials(token: str) -> Any:
    """Wrap a raw bearer token in google-auth credentials.

    Cached on the token so repeated ``to_upath`` calls reuse one credentials
    object. fsspec keys its filesystem instance cache on ``storage_options``, so
    handing out a fresh credentials object per call would spawn a new
    ``GCSFileSystem`` -- and a new connection pool -- for every derived path.
    """
    from google.oauth2.credentials import Credentials

    return Credentials(token=token)


def storage_options_for(protocol: str) -> dict[str, Any]:
    """Return fsspec ``storage_options`` for ``protocol`` from the environment.

    S3 is left to the ambient botocore chain (env vars, shared config,
    instance/role profile), matching ``empiroar.results.filesystem.from_s3`` and
    the Rust ``configure_s3_builder`` default. GCS honours an explicit bearer
    token when exported, otherwise falls back to application default
    credentials.

    Args:
        protocol: Scheme returned by :func:`protocol_of`.

    Returns:
        Keyword arguments to pass to :class:`upath.UPath`. Empty for local paths
        and for backends that need no explicit configuration.
    """
    if protocol in GCS_PROTOCOLS:
        token = os.environ.get(GCS_BEARER_TOKEN_ENV, "").strip()
        if token:
            return {"token": _gcs_bearer_credentials(token)}
    return {}


def local_path(value: PathLike, *, purpose: str) -> Path:
    """Return ``value`` as a local :class:`pathlib.Path`, rejecting remote URIs.

    Some operations are local by construction and cannot be lifted to object
    storage: ``os.access`` on an executable, a subprocess working directory,
    ``shutil.rmtree``, ``tarfile`` extraction. Routing them through this function
    makes the constraint explicit in both the type system (callers get a real
    ``Path``) and the error message, instead of letting a remote URI reach a
    stdlib call that would silently treat ``s3:`` as a directory name.

    Args:
        value: Path or URI to narrow.
        purpose: Short description of the operation, used in the error message.

    Returns:
        The equivalent local ``pathlib.Path``.

    Raises:
        ValueError: If ``value`` names a remote location.
    """
    path = to_upath(value)
    if not isinstance(path, Path):
        raise ValueError(f"{purpose} requires a local path, got {str(path)!r}")
    return path


def to_upath(value: PathLike, **storage_options: Any) -> UPath:
    """Coerce ``value`` to a :class:`~upath.UPath`, preserving any URI scheme.

    An input that is already a ``UPath`` is returned unchanged so
    caller-configured ``storage_options`` (which propagate through ``/``,
    ``.parent``, and ``.joinpath``) survive re-coercion.

    Args:
        value: Path, URI, or existing ``UPath``.
        **storage_options: Explicit fsspec options that override the
            environment-derived defaults from :func:`storage_options_for`.

    Returns:
        ``PosixUPath`` for local paths, or the scheme-specific flavour
        (``S3Path``, ``GCSPath``, ...) for remote URIs.
    """
    if isinstance(value, UPath) and not storage_options:
        return value
    protocol = protocol_of(value)
    options = {**storage_options_for(protocol), **storage_options}
    text = value if isinstance(value, (str, UPath)) else os.fspath(value)
    return UPath(text, **options)


def _validate_upath(value: object) -> object:
    """Pydantic ``BeforeValidator``: accept str/PathLike/UPath, emit ``UPath``.

    ``UPath``'s own pydantic schema is an ``is_instance`` check, which rejects
    plain ``pathlib.Path`` inputs. Testkit settings are populated from YAML, env
    vars, CLI args, and Python callers that legitimately pass ``Path``, so
    coercion happens here and non-path types fall through to pydantic for the
    normal validation error.
    """
    if value is None or isinstance(value, UPath):
        return value
    if isinstance(value, (str, os.PathLike)):
        return to_upath(value)
    return value


TestkitPath = Annotated[
    UPath,
    BeforeValidator(_validate_upath),
    # Round-trip as the URI string. Without this a UPath field serializes to
    # ``{"path": ..., "protocol": ..., "storage_options": ...}``, which would
    # break settings display, provenance comparison, and YAML round-tripping.
    PlainSerializer(str, return_type=str, when_used="json"),
]
"""Pydantic annotation for a testkit-configurable path."""
