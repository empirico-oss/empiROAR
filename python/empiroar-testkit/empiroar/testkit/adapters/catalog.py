"""Settings -> core domain adapters for the dataset catalog.

``catalog_entries_from_settings`` converts validated settings rows into
concrete ``DatasetCatalogEntry`` objects. It is a settings -> domain adapter,
not domain logic, so it lives here rather than in ``core/``. Keeping it out of
``core/catalog_registry.py`` removes the bidirectional layer cycle between
``settings`` and ``core`` (``settings`` imports ``core.dataset_identity``;
``core.catalog_registry`` previously imported ``settings.CatalogSettings``).
"""

from __future__ import annotations

from upath import UPath

from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.core.paths import PathLike, is_remote, to_upath
from empiroar.testkit.settings import CatalogSettings


def _resolve_local(source: str, settings_dir: UPath) -> str:
    path = to_upath(source).expanduser()
    return str(path if path.is_absolute() else settings_dir / path)


def catalog_entries_from_settings(
    catalog: CatalogSettings,
    *,
    settings_dir: PathLike,
) -> tuple[DatasetCatalogEntry, ...]:
    """Convert validated settings rows into concrete core catalog entries."""
    base_dir = to_upath(settings_dir)
    entries: list[DatasetCatalogEntry] = []
    for row in catalog.datasets:
        if row.source is not None:
            source = (
                row.source
                if is_remote(row.source)
                else _resolve_local(row.source, base_dir)
            )
            source_mode = "explicit"
        else:
            prefix = catalog.storage_prefix
            if prefix is None:
                raise ValueError(
                    "catalog storage_prefix is required for convention dataset "
                    f"{row.alias!r}@{row.version!r}"
                )
            resolved_prefix = (
                prefix if is_remote(prefix) else _resolve_local(prefix, base_dir)
            )
            source = (
                f"{resolved_prefix.rstrip('/')}/datasets/{row.alias}/{row.version}/"
            )
            source_mode = "convention"
        entries.append(
            DatasetCatalogEntry(
                alias=row.alias,
                version=row.version,
                kind=row.kind,
                source=source,
                source_mode=source_mode,
            )
        )
    return tuple(entries)
