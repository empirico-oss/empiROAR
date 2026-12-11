"""Version-aware dataset catalog registry and settings conversion."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.core.primitives import DatasetRef

CatalogKey = tuple[str, str]


class DatasetCatalogEntryNotFoundError(LookupError):
    """Raised when a dataset catalog entry is not registered."""


class AmbiguousVersionError(LookupError):
    """Raised when an unversioned reference matches multiple versions."""


def _entry_values(
    entries: Iterable[DatasetCatalogEntry] | Mapping[Any, DatasetCatalogEntry],
) -> Iterable[DatasetCatalogEntry]:
    return entries.values() if isinstance(entries, Mapping) else entries


@dataclass(frozen=True, slots=True)
class DatasetCatalogRegistry:
    """Registry keyed by exact ``(alias, version)`` tuples."""

    _entries: dict[CatalogKey, DatasetCatalogEntry] = field(
        default_factory=dict, repr=False, compare=False, init=False
    )

    def register(
        self, entry: DatasetCatalogEntry, overwrite: bool = False
    ) -> DatasetCatalogRegistry:
        """Register one exact alias/version key."""
        key = (entry.alias, entry.version)
        if key in self._entries and not overwrite:
            raise ValueError(
                f"dataset catalog entry {entry.alias!r}@{entry.version!r} "
                "is already registered"
            )
        self._entries[key] = entry
        return self

    def register_if_absent(self, entry: DatasetCatalogEntry) -> DatasetCatalogRegistry:
        """Register one entry without replacing an exact existing key."""
        self._entries.setdefault((entry.alias, entry.version), entry)
        return self

    def register_many(
        self,
        entries: Iterable[DatasetCatalogEntry] | Mapping[Any, DatasetCatalogEntry],
        overwrite: bool = False,
    ) -> DatasetCatalogRegistry:
        """Register iterable entries or mapping values."""
        for entry in _entry_values(entries):
            self.register(entry, overwrite=overwrite)
        return self

    def register_many_if_absent(
        self,
        entries: Iterable[DatasetCatalogEntry] | Mapping[Any, DatasetCatalogEntry],
    ) -> DatasetCatalogRegistry:
        """Register iterable entries or mapping values without replacement."""
        for entry in _entry_values(entries):
            self.register_if_absent(entry)
        return self

    def resolve_ref(self, ref: DatasetRef) -> DatasetCatalogEntry:
        """Resolve an exact ref or the sole registered version for an alias."""
        if ref.version is not None:
            key = (ref.alias, ref.version)
            try:
                return self._entries[key]
            except KeyError:
                raise DatasetCatalogEntryNotFoundError(
                    f"unknown dataset catalog entry {ref}"
                ) from None

        matches = [
            entry for (alias, _), entry in self._entries.items() if alias == ref.alias
        ]
        if not matches:
            raise DatasetCatalogEntryNotFoundError(
                f"unknown dataset catalog entry {ref.alias!r}"
            )
        if len(matches) > 1:
            versions = sorted(entry.version for entry in matches)
            raise AmbiguousVersionError(
                f"dataset alias {ref.alias!r} has multiple versions {versions!r}; "
                "use alias@version"
            )
        return matches[0]

    def get(self, alias: str, version: str | None = None) -> DatasetCatalogEntry:
        """Resolve an alias with an optional exact version."""
        return self.resolve_ref(DatasetRef(alias=alias, version=version))

    def as_catalog(self) -> dict[CatalogKey, DatasetCatalogEntry]:
        """Return a lossless copy keyed by alias/version tuples."""
        return dict(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[CatalogKey]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)
