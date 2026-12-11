"""Shared testkit runtime roots and Dagster resource wiring."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any

from upath import UPath

from empiroar.testkit.adapters.catalog import catalog_entries_from_settings
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
)
from empiroar.testkit.dagster.io import OutputIOManager
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.resources import (
    catalog_config_from_entries,
    dataset_registry_from_settings,
    empiroar_tool_from_settings,
)
from empiroar.testkit.plugins import TestkitPlugins
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import TestkitSettings, get_settings, project_root

STORAGE_ROOT_ENV = "TESTKIT_PATHS__STORAGE_ROOT"
HISTORY_STORE_ROOT_ENV = "TESTKIT_PATHS__HISTORY_STORE_ROOT"


@dataclass(frozen=True, slots=True)
class TestkitRuntimeConfig:
    """Filesystem roots that configure a testkit Dagster runtime.

    Attributes:
        storage_root: Root for persisted tool output blobs. Each materialized
            asset run is written under
            ``{storage_root}/{asset_key}/{run_id}/`` via
            :class:`~empiroar.testkit.dagster.addressing.OutputAddressing`.
            Override with ``TESTKIT_PATHS__STORAGE_ROOT`` or settings. May be a
            local directory or an object-storage URI (``s3://``, ``gs://``).
        history_root: Root for the Delta-backed history store (run
            metadata, metrics, check results, baselines). Override with
            ``TESTKIT_PATHS__HISTORY_STORE_ROOT`` or settings.
    """

    storage_root: UPath
    history_root: UPath

    @classmethod
    def from_settings(
        cls, settings: TestkitSettings | None = None
    ) -> TestkitRuntimeConfig:
        """Build a config from resolved :class:`~empiroar.testkit.settings.TestkitSettings`."""
        resolved = settings or get_settings()
        paths = resolved.paths
        storage_root = paths.storage_root
        history_root = paths.history_store_root
        assert storage_root is not None and history_root is not None, (
            "Unexpected error: storage and history store roots must be set"
        )
        return cls(
            storage_root=storage_root,
            history_root=history_root,
        )

    @classmethod
    def with_roots(
        cls,
        *,
        storage_root: PathLike | None = None,
        history_root: PathLike | None = None,
        settings: TestkitSettings | None = None,
    ) -> TestkitRuntimeConfig:
        """Return a config with selective root overrides."""
        base = cls.from_settings(settings)
        return cls(
            storage_root=(
                to_upath(storage_root)
                if storage_root is not None
                else base.storage_root
            ),
            history_root=(
                to_upath(history_root)
                if history_root is not None
                else base.history_root
            ),
        )

    def as_env(self) -> dict[str, str]:
        """Export roots as environment variables for child processes."""
        return {
            STORAGE_ROOT_ENV: str(self.storage_root),
            HISTORY_STORE_ROOT_ENV: str(self.history_root),
        }


@dataclass(frozen=True, slots=True)
class TestkitRuntime:
    """Fully wired testkit runtime for Dagster materializations."""

    config: TestkitRuntimeConfig
    addressing: OutputAddressing
    history: DeltaHistoryStore
    baseline_registry: DeltaBaselineRegistry
    resources: dict[str, object]
    default_input_mapping: Mapping[str, str] = field(default_factory=dict)


def _catalog_from_settings(settings: TestkitSettings) -> DatasetCatalogRegistry:
    """Build the dataset catalog declared by settings.

    The same construction `build_definitions` performs, factored out so a caller
    that does not already hold a registry gets the settings' catalog instead of an
    empty one.
    """
    registry = DatasetCatalogRegistry()
    if settings.catalog is not None:
        registry.register_many(
            catalog_entries_from_settings(
                settings.catalog,
                settings_dir=project_root(),
            )
        )
    return registry


def build_testkit_runtime(
    *,
    storage_root: PathLike | None = None,
    history_root: PathLike | None = None,
    settings: TestkitSettings | None = None,
    catalog: DatasetCatalogRegistry | Mapping[Any, DatasetCatalogEntry] | None = None,
    plugins: TestkitPlugins | None = None,
) -> TestkitRuntime:
    """Construct a :class:`TestkitRuntime` with shared Dagster resources."""
    resolved_settings = settings or get_settings()
    resolved_plugins = plugins or resolve_plugins(resolved_settings)
    config = TestkitRuntimeConfig.with_roots(
        storage_root=storage_root,
        history_root=history_root,
        settings=resolved_settings,
    )
    addressing = OutputAddressing(storage_root=str(config.storage_root))
    history_store = DeltaHistoryStore(root=str(config.history_root))
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    if catalog is None:
        # Fall back to the catalog the settings already declare, rather than to an
        # empty one. With `catalog=None` no dataset is resolvable, so every dataset
        # ref fails at materialization with
        # `unknown dataset catalog entry <alias>@<version>` -- including refs the
        # settings define and `build_definitions` validates. Every CLI entry point
        # (`testkit run`, `history`, ...) calls this without a catalog, so
        # `testkit run --in-process` could not resolve a single dataset.
        catalog = _catalog_from_settings(resolved_settings)
    catalog_entries = (
        catalog.as_catalog() if isinstance(catalog, DatasetCatalogRegistry) else catalog
    )
    output_io = OutputIOManager(
        output_addressing=addressing,
        history_store=history_store,
    )
    output_io.set_readers(resolved_plugins.readers)
    resources = {
        "empiroar_tool": empiroar_tool_from_settings(resolved_settings),
        "dataset_registry": dataset_registry_from_settings(
            resolved_settings,
            catalog=catalog_config_from_entries(catalog_entries or {}),
        ),
        "output_addressing": addressing,
        "history_store": history_store,
        "baseline_registry": baseline_registry,
        "output_io": output_io,
    }
    return TestkitRuntime(
        config=config,
        addressing=addressing,
        history=history_store,
        baseline_registry=baseline_registry,
        resources=resources,
        default_input_mapping=(
            dict(resolved_settings.catalog.default_input_mapping)
            if resolved_settings.catalog is not None
            else {}
        ),
    )
