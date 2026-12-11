"""Framework-owned Dagster definitions."""

from __future__ import annotations

from collections.abc import Mapping

import dagster as dg

from empiroar.testkit.adapters.catalog import catalog_entries_from_settings
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.case_config import CaseConfig
from empiroar.testkit.core.primitives import DatasetRef, TestCase, finalize_test_case
from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry
from empiroar.testkit.dagster.component import TestkitComponent
from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from empiroar.testkit.plugins import (
    TestkitPlugins,
    resolve_plugins,
    validate_plugin_case_configs,
)
from empiroar.testkit.settings import TestkitSettings, get_settings, project_root


def build_definitions(
    settings: TestkitSettings,
    plugins: TestkitPlugins,
) -> dg.Definitions:
    """Build Dagster definitions from explicit settings and plugins."""
    catalog = DatasetCatalogRegistry()
    if settings.catalog is not None:
        catalog.register_many(
            catalog_entries_from_settings(
                settings.catalog,
                settings_dir=project_root(),
            )
        )

    if settings.catalog is not None:
        for ref in settings.catalog.default_input_mapping.values():
            catalog.resolve_ref(DatasetRef.parse(ref))

    default_input_mapping = (
        settings.catalog.default_input_mapping if settings.catalog is not None else {}
    )
    # Runs for containers assembled by a caller as well as for resolve_plugins
    # output, so an unknown check name fails here rather than mid-materialization.
    validate_plugin_case_configs(plugins)
    cases = _merged_test_cases(
        default_input_mapping,
        strategies=plugins.strategies,
        checks=plugins.checks,
        provider_cases=plugins.test_cases,
        provider_case_configs=plugins.case_configs,
    )
    # Thread the caller's container: build_testkit_runtime resolves its own
    # otherwise, which runs every provider factory a second time per build and
    # hands OutputIOManager readers from a container the assets never saw.
    runtime = build_testkit_runtime(settings=settings, catalog=catalog, plugins=plugins)
    return TestkitComponent.from_test_cases(cases, runtime).build(plugins=plugins)


def _merged_test_cases(
    default_input_mapping: Mapping[str, str],
    *,
    strategies: InvocationStrategyRegistry,
    checks: Mapping[str, type] | None = None,
    provider_cases: tuple[TestCase, ...] = (),
    provider_case_configs: tuple[CaseConfig, ...] = (),
) -> list[TestCase]:
    cases = list(
        finalize_test_case(case, default_input_mapping) for case in provider_cases
    )
    for case_config in provider_case_configs:
        resolved = case_config.resolve_strategy_refs(strategies)
        cases.append(
            resolved.to_test_case(
                strategies,
                default_input_mapping=default_input_mapping,
                checks=checks,
            )
        )

    names = [case.name for case in cases]
    seen: set[str] = set()
    duplicates: set[str] = set()
    for name in names:
        if name in seen:
            duplicates.add(name)
        seen.add(name)
    if duplicates:
        ordered = ", ".join(sorted(duplicates))
        msg = f"duplicate test case names: {ordered}"
        raise ValueError(msg)
    return cases


def load_defs() -> dg.Definitions:
    """Build Dagster definitions from resolved settings and plugins."""
    settings = get_settings()
    return build_definitions(settings, resolve_plugins(settings))


def __getattr__(name: str) -> object:
    if name == "defs":
        return load_defs()
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return ["defs", "load_defs"]
