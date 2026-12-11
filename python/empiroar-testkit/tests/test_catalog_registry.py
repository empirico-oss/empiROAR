from __future__ import annotations

import pytest

from empiroar.testkit.core.catalog_registry import (
    AmbiguousVersionError,
    DatasetCatalogEntryNotFoundError,
    DatasetCatalogRegistry,
)
from empiroar.testkit.core.datasets import DatasetCatalogEntry, DatasetRegistry
from empiroar.testkit.core.primitives import DatasetRef


def _entry(
    alias: str, version: str, source: str = "/tmp/source"
) -> DatasetCatalogEntry:
    return DatasetCatalogEntry(alias=alias, version=version, source=source)


def test_registry_preserves_sibling_versions_and_resolves_exact_ref() -> None:
    v1 = _entry("genetic", "v1")
    v2 = _entry("genetic", "v2")
    registry = DatasetCatalogRegistry().register_many([v1, v2])

    assert registry.resolve_ref(DatasetRef.parse("genetic@v2")) == v2
    assert registry.as_catalog() == {("genetic", "v1"): v1, ("genetic", "v2"): v2}
    assert list(registry) == [("genetic", "v1"), ("genetic", "v2")]


def test_registry_resolves_unversioned_ref_when_only_one_version_exists() -> None:
    entry = _entry("genetic", "v3")
    registry = DatasetCatalogRegistry().register(entry)
    assert registry.resolve_ref(DatasetRef.parse("genetic")) == entry


def test_registry_rejects_ambiguous_unversioned_ref_with_sorted_versions() -> None:
    registry = DatasetCatalogRegistry().register_many(
        [_entry("genetic", "v2"), _entry("genetic", "v1")]
    )
    with pytest.raises(AmbiguousVersionError, match=r"genetic.*\['v1', 'v2'\]"):
        registry.resolve_ref(DatasetRef.parse("genetic"))


def test_registry_reports_missing_exact_and_unversioned_refs() -> None:
    registry = DatasetCatalogRegistry().register(_entry("genetic", "v1"))
    with pytest.raises(DatasetCatalogEntryNotFoundError, match="genetic@v2"):
        registry.resolve_ref(DatasetRef.parse("genetic@v2"))
    with pytest.raises(DatasetCatalogEntryNotFoundError, match="phenotype"):
        registry.resolve_ref(DatasetRef.parse("phenotype"))


def test_registry_collision_and_overwrite_are_exact_key_only() -> None:
    original = _entry("genetic", "v1", "/tmp/original")
    replacement = _entry("genetic", "v1", "/tmp/replacement")
    sibling = _entry("genetic", "v2", "/tmp/sibling")
    registry = DatasetCatalogRegistry().register_many([original, sibling])

    with pytest.raises(ValueError, match="genetic.*v1.*already registered"):
        registry.register(replacement)

    registry.register(replacement, overwrite=True)
    assert registry.as_catalog() == {
        ("genetic", "v1"): replacement,
        ("genetic", "v2"): sibling,
    }


def test_bulk_registration_uses_mapping_values_not_external_keys() -> None:
    entry = _entry("genetic", "v1")
    registry = DatasetCatalogRegistry().register_many({"wrong-key": entry})
    assert registry.as_catalog() == {("genetic", "v1"): entry}


def test_absent_registration_never_overwrites_exact_key() -> None:
    original = _entry("genetic", "v1", "/tmp/original")
    replacement = _entry("genetic", "v1", "/tmp/replacement")
    sibling = _entry("genetic", "v2", "/tmp/sibling")
    registry = DatasetCatalogRegistry().register(original)

    registry.register_many_if_absent([replacement, sibling])
    assert registry.as_catalog() == {
        ("genetic", "v1"): original,
        ("genetic", "v2"): sibling,
    }


def test_dataset_identity_exposes_alias_without_id_compatibility() -> None:
    ref = DatasetRef.parse("genetic@v1")
    entry = _entry("genetic", "v1")
    assert ref.alias == "genetic"
    assert entry.alias == "genetic"
    assert not hasattr(ref, "id")
    assert not hasattr(entry, "id")


@pytest.mark.parametrize(
    "segment",
    ["", " ", ".", "..", "nested/path", r"nested\path", "/absolute"],
)
def test_core_catalog_entry_rejects_unsafe_identity_segments(segment: str) -> None:
    with pytest.raises(ValueError, match="safe non-empty path segment"):
        DatasetCatalogEntry(alias=segment, version="v1", source="/tmp/source")
    with pytest.raises(ValueError, match="safe non-empty path segment"):
        DatasetCatalogEntry(alias="fixture", version=segment, source="/tmp/source")


@pytest.mark.parametrize(
    "spec",
    ["", " ", ".", "..", "nested/path", r"nested\path", "/absolute", "fixture@.."],
)
def test_dataset_ref_rejects_unsafe_identity_segments(spec: str) -> None:
    with pytest.raises(ValueError, match="safe non-empty path segment"):
        DatasetRef.parse(spec)


def test_dataset_registry_uses_catalog_resolution_and_selected_version(
    tmp_path,
) -> None:
    v1_path = tmp_path / "v1.parquet"
    v2_path = tmp_path / "v2.parquet"
    v1_path.touch()
    v2_path.touch()
    catalog = DatasetCatalogRegistry().register_many(
        [
            _entry("genetic", "v1", str(v1_path)),
            _entry("genetic", "v2", str(v2_path)),
        ]
    )
    registry = DatasetRegistry(catalog)

    resolved = registry.resolve(DatasetRef.parse("genetic@v2"))
    assert resolved.dataset_id == "genetic"
    assert resolved.version == "v2"
    assert resolved.path == v2_path


def test_dataset_registry_propagates_unversioned_ambiguity() -> None:
    catalog = DatasetCatalogRegistry().register_many(
        [_entry("genetic", "v1"), _entry("genetic", "v2")]
    )
    registry = DatasetRegistry(catalog)
    with pytest.raises(AmbiguousVersionError):
        registry.resolve(DatasetRef.parse("genetic"))


def test_local_override_does_not_bypass_exact_catalog_selection(tmp_path) -> None:
    override = tmp_path / "genetic.parquet"
    override.touch()
    registry = DatasetRegistry(
        DatasetCatalogRegistry(), local_overrides={"genetic": override}
    )
    with pytest.raises(DatasetCatalogEntryNotFoundError):
        registry.resolve(DatasetRef.parse("genetic@v1"))
