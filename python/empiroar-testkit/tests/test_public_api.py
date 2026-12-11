"""Regression tests for the supported dataset catalog import surface."""

from __future__ import annotations


def test_dataset_catalog_models_are_exported_from_public_api() -> None:
    from empiroar.testkit import (
        AmbiguousVersionError,
        CatalogDatasetEntrySettings,
        CatalogSettings,
        DatasetCatalogEntry,
        DatasetCatalogRegistry,
        DatasetRef,
    )
    from empiroar.testkit.core.catalog_registry import (
        AmbiguousVersionError as CoreAmbiguousVersionError,
    )
    from empiroar.testkit.core.datasets import (
        DatasetCatalogEntry as CoreDatasetCatalogEntry,
    )
    from empiroar.testkit.core.catalog_registry import (
        DatasetCatalogRegistry as CoreDatasetCatalogRegistry,
    )
    from empiroar.testkit.core.primitives import DatasetRef as CoreDatasetRef
    from empiroar.testkit.settings import (
        CatalogDatasetEntrySettings as SettingsCatalogDatasetEntrySettings,
    )
    from empiroar.testkit.settings import CatalogSettings as SettingsCatalogSettings

    assert CatalogDatasetEntrySettings is SettingsCatalogDatasetEntrySettings
    assert CatalogSettings is SettingsCatalogSettings
    assert DatasetRef is CoreDatasetRef
    assert DatasetCatalogEntry is CoreDatasetCatalogEntry
    assert DatasetCatalogRegistry is CoreDatasetCatalogRegistry
    assert AmbiguousVersionError is CoreAmbiguousVersionError
