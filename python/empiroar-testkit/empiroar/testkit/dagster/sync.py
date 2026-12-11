"""History store and baseline sync helpers."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import obstore
from deltalake import DeltaTable
from deltalake.exceptions import TableNotFoundError

from empiroar.testkit.core.datasets import (
    _object_store_for_uri,
    _validated_relative_object_key,
)
from empiroar.testkit.core.history_schemas import HISTORY_STORE_TABLES
from empiroar.testkit.core.logs import get_logger
from empiroar.testkit.core.paths import (
    GCS_BEARER_TOKEN_ENV,
    PathLike,
    is_local,
    local_path,
    protocol_of,
    to_upath,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore

if TYPE_CHECKING:
    from collections.abc import Sequence

    from obstore.store import ObjectStore
    from upath import UPath

_LOGGER = get_logger(__name__)

_DOWNLOAD_CONCURRENCY = 16
"""Objects fetched at once when mirroring an object-store history root.

A history store is many small parquet and commit-log objects, so a sequential
copy is latency-bound; overlapping the GETs is what uses the available
bandwidth. The bound also caps peak memory, because each in-flight object is
streamed in chunks rather than buffered whole.
"""

_OBJECT_STORE_SCHEMES = {"s3": "s3", "s3a": "s3", "gs": "gcs", "gcs": "gcs"}
"""fsspec schemes that have an ``obstore`` backend, normalized for the factory."""

_TABLE_NAMES = frozenset(table.name for table in HISTORY_STORE_TABLES)


def sync_history_store(
    *,
    source_root: PathLike,
    destination_root: PathLike,
) -> list[str]:
    """Mirror every present history table from one root to another.

    Either root may be local or an object-storage URI, including a mix of the
    two (the common case: pulling a shared ``s3://`` history store down for local
    inspection). ``UPath.copy`` streams recursively through the fsspec layer, so
    it spans protocols; ``shutil.copytree`` could not.

    An S3 or GCS source with a local destination -- the CI seed path -- is
    mirrored through obstore's async API with the objects of all tables
    downloaded concurrently. Every other protocol combination keeps the
    sequential fsspec copy.

    Args:
        source_root: History store root to read from.
        destination_root: History store root to write to. Created if absent.

    Returns:
        Names of the tables that were copied, in registration order.
    """
    source = to_upath(source_root)
    destination = to_upath(destination_root)
    destination.mkdir(parents=True, exist_ok=True)
    store_and_prefix = _object_store_source_for(source)
    if store_and_prefix is not None and is_local(destination):
        store, prefix = store_and_prefix
        return asyncio.run(
            _mirror_via_object_store(
                store,
                prefix,
                local_path(destination, purpose="history store sync"),
            )
        )
    return _copy_via_fsspec(source, destination)


def verify_history_store_readable(root: PathLike) -> list[str]:
    history_store = DeltaHistoryStore(root=str(to_upath(root)))
    readable: list[str] = []
    for table in history_store.table_schemas():
        table_path = history_store.table_path(table.name)
        try:
            DeltaTable(str(table_path))
        except TableNotFoundError:
            continue
        else:
            readable.append(table.name)
    return readable


def _copy_via_fsspec(source: UPath, destination: UPath) -> list[str]:
    """Copy each present table one at a time through the fsspec layer."""
    copied: list[str] = []
    for table in HISTORY_STORE_TABLES:
        source_table = source / table.name
        if not source_table.exists():
            continue
        dest_table = destination / table.name
        if dest_table.exists():
            # UPath.copy refuses an existing directory target, and a Delta table
            # left half-overwritten would have a mixed commit log.
            dest_table.rmdir(recursive=True)
        source_table.copy(dest_table)
        copied.append(table.name)
    return copied


def _object_store_source_for(source: UPath) -> tuple[ObjectStore, str] | None:
    """Return ``(obstore backend, key prefix)`` for a remote source, else ``None``.

    Only S3 and GCS have obstore backends; every other scheme (local paths and
    fsspec-only stores such as ``memory://``) keeps the sequential fsspec copy.
    Credentials resolve from the ambient environment, matching how the fsspec
    layer and the Rust result writer already behave.
    """
    scheme = _OBJECT_STORE_SCHEMES.get(protocol_of(source))
    if scheme is None:
        return None
    _, _, remainder = str(source).partition("://")
    bucket, _, prefix = remainder.partition("/")
    if not bucket:
        return None
    store = _object_store_for_uri(
        scheme,
        bucket,
        os.environ.get(GCS_BEARER_TOKEN_ENV, "").strip() or None,
    )
    return store, prefix


async def _mirror_via_object_store(
    store: ObjectStore,
    prefix: str,
    destination: Path,
) -> list[str]:
    """Download every present table into the local destination concurrently."""
    objects_by_table = await _list_table_objects(store, prefix)
    copied: list[str] = []
    downloads: list[tuple[str, Path]] = []
    for table in HISTORY_STORE_TABLES:
        entries = objects_by_table.get(table.name)
        if not entries:
            continue
        copied.append(table.name)
        _LOGGER.debug(
            f"Downloading {len(entries)} objects for history table {table.name!r}"
        )
        table_dir = destination / table.name
        if table_dir.exists():
            # A Delta table left half-overwritten would have a mixed commit log.
            shutil.rmtree(table_dir)
        for key, relative in entries:
            downloads.append((key, table_dir / relative))
    await _download_objects(store, downloads)
    return copied


async def _list_table_objects(
    store: ObjectStore,
    prefix: str,
) -> dict[str, list[tuple[str, str]]]:
    """Group the objects under one source root by their history table.

    A single paginated listing replaces the per-table existence probes and hands
    every downloader its key list in one round of API calls. Keys outside the
    registered tables (or files named exactly like one) are ignored: only table
    directories are mirrored.
    """
    root_prefix = f"{prefix.rstrip('/')}/" if prefix else ""
    grouped: dict[str, list[tuple[str, str]]] = {}
    async for batch in store.list(prefix=root_prefix):
        for meta in batch:
            key, relative = _validated_relative_object_key(
                meta.get("path"), root_prefix
            )
            if not relative or relative.endswith("/"):
                continue
            table, _, nested = relative.partition("/")
            if table in _TABLE_NAMES and nested:
                grouped.setdefault(table, []).append((key, nested))
    return grouped


async def _download_objects(
    store: ObjectStore,
    downloads: Sequence[tuple[str, Path]],
) -> None:
    """Fetch every ``(key, local destination)`` pair with bounded concurrency."""
    semaphore = asyncio.Semaphore(_DOWNLOAD_CONCURRENCY)

    async def download(key: str, dest: Path) -> None:
        async with semaphore:
            result = await obstore.get_async(store, key)
            # Local file writes block; move them off the event loop so one slow
            # flush cannot stall the other in-flight downloads.
            output = await asyncio.to_thread(_open_output, dest)
            try:
                async for chunk in result:
                    await asyncio.to_thread(output.write, chunk)
            finally:
                await asyncio.to_thread(output.close)

    tasks = [asyncio.create_task(download(key, dest)) for key, dest in downloads]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _open_output(dest: Path) -> BinaryIO:
    """Create the destination's parent directories and open the file for writing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest.open("wb")
