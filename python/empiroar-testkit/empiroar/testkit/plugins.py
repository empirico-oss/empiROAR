"""Per-build plugins container holding resolved providers and settings defaults."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import importlib
from types import ModuleType
from typing import Any, TypeVar

from upath import UPath

from empiroar.testkit.core.checks.policy import DEFAULT_CHECK_TYPES
from empiroar.testkit.core.config_builders import (
    ConfigBuilderMetadata,
    ConfigBuilderRegistry,
    GwasConfigBuilder,
)
from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.readers import DEFAULT_READERS, ReaderFactory
from empiroar.testkit.core.strategy_registry import (
    InvocationStrategyRegistry,
    StrategyKey,
)
from empiroar.testkit.settings import EmpiroarSettings, TestkitSettings, project_root
from empiroar.testkit.core.case_config import CaseConfig, load_case_configs_from_paths
from empiroar.testkit.core.primitives import TestCase
from empiroar.testkit.core.strategy_loader import (
    iter_invocation_strategy_classes,
    load_invocation_strategies_from_modules,
)
from empiroar.testkit.core.checks.base import Check
from empiroar.testkit.core import invokers
from empiroar.testkit.core.invokers import InvocationStrategy
from empiroar.testkit.provider import (
    TestkitDefinitions,
    accepts_positional_arguments,
    checked_reader,
    describe_provider,
    strategy_key,
    validate_check_class,
    validate_gwas_config_builder,
    validate_strategy,
)
from empiroar.testkit.settings import get_settings

KeyT = TypeVar("KeyT")


@dataclass(frozen=True, slots=True)
class TestkitPlugins:
    """Resolved registries and defaults for a single definitions build.

    Attributes:
        strategies: Invocation strategy registry keyed by ``(tool, name)``.
        config_builders: GWAS config-builder registry keyed by ``(tool, name)``.
        checks: Mapping of check type name to check class.
        readers: Mapping of output type name to reader factory.
        empiroar_defaults: Resolved ``empiroar`` settings block, used as the
            fallback for invocation defaults in the core layer instead of
            reading the settings singleton.
    """

    strategies: InvocationStrategyRegistry
    config_builders: ConfigBuilderRegistry
    checks: Mapping[str, type[Check]]
    readers: Mapping[str, ReaderFactory]
    empiroar_defaults: EmpiroarSettings
    test_cases: tuple[TestCase, ...] = ()
    case_configs: tuple[CaseConfig, ...] = ()


def _provider_object(setting_key: str, ref: str) -> object:
    try:
        module_name, attribute = ref.split(":", maxsplit=1)
        module = importlib.import_module(module_name)
        obj: object = module
        for part in attribute.split("."):
            obj = getattr(obj, part)
        return obj
    except (ImportError, AttributeError, ValueError) as exc:
        raise ValueError(
            f"{setting_key} provider {ref!r} could not be resolved: {exc}"
        ) from exc


def _provider_module(setting_key: str, ref: str) -> ModuleType:
    try:
        return importlib.import_module(ref)
    except ImportError as exc:
        raise ValueError(
            f"{setting_key} provider {ref!r} could not be resolved: {exc}"
        ) from exc


def _fresh_strategies() -> InvocationStrategyRegistry:
    registry = InvocationStrategyRegistry()
    load_invocation_strategies_from_modules([invokers], registry=registry)
    return registry


def _fresh_config_builders() -> ConfigBuilderRegistry:
    return ConfigBuilderRegistry()


@contextmanager
def _registration_errors(context: str) -> Iterator[None]:
    """Attribute a registry rejection to the provider that caused it."""
    try:
        yield
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{context} could not be registered: {exc}") from exc


@dataclass(slots=True)
class _ResolutionAccumulator:
    """Registries plus per-name provenance for one ``resolve_plugins`` call.

    Provenance is what makes the collision rule expressible. Two providers
    claiming one check name, reader output type, config-builder name, or strategy
    ``(tool, variant)`` is an error naming both; silently taking the last one
    (what ``dict.update`` did for ``providers.checks`` and ``providers.readers``)
    is the bug class the provider design exists to remove.

    Built-in names deliberately carry *no* provenance, which is exactly what
    keeps shadowing a built-in default allowed: the first provider to claim a
    built-in name finds no owner recorded and wins. A second provider then finds
    the first and fails. Built-in *strategies* stay protected because the
    strategy registry itself rejects a duplicate key, as it always has.
    """

    strategies: InvocationStrategyRegistry = field(default_factory=_fresh_strategies)
    config_builders: ConfigBuilderRegistry = field(
        default_factory=_fresh_config_builders
    )
    checks: dict[str, type[Check]] = field(
        default_factory=lambda: dict(DEFAULT_CHECK_TYPES)
    )
    readers: dict[str, ReaderFactory] = field(
        default_factory=lambda: dict(DEFAULT_READERS)
    )
    test_cases: list[TestCase] = field(default_factory=list)
    case_configs: list[CaseConfig] = field(default_factory=list)
    _check_sources: dict[str, str] = field(default_factory=dict)
    _reader_sources: dict[str, str] = field(default_factory=dict)
    _config_builder_sources: dict[str, str] = field(default_factory=dict)
    _strategy_sources: dict[StrategyKey, str] = field(default_factory=dict)

    def register_strategy(
        self, strategy: InvocationStrategy[Any], *, source: str
    ) -> None:
        tool, variant = strategy_key(strategy)
        self._claim(
            self._strategy_sources,
            StrategyKey(tool=tool, name=variant),
            label=f"invocation strategy ({tool!r}, {variant!r})",
            source=source,
        )
        self.strategies.register(strategy)

    def register_check(self, check: type[Check], *, name: str, source: str) -> None:
        self._claim(
            self._check_sources,
            name,
            label=f"check type {name!r}",
            source=source,
        )
        self.checks[name] = check

    def register_reader(
        self, factory: ReaderFactory, *, output_type: str, source: str
    ) -> None:
        self._claim(
            self._reader_sources,
            output_type,
            label=f"reader for output type {output_type!r}",
            source=source,
        )
        self.readers[output_type] = factory

    def register_gwas_config_builder(
        self,
        builder: GwasConfigBuilder,
        *,
        name: str,
        source: str,
        metadata: ConfigBuilderMetadata | None = None,
    ) -> None:
        self._claim(
            self._config_builder_sources,
            name,
            label=f"gwas config builder {name!r}",
            source=source,
        )
        self.config_builders.register_gwas(name, builder, metadata=metadata)

    @staticmethod
    def _claim(
        sources: dict[KeyT, str],
        key: KeyT,
        *,
        label: str,
        source: str,
    ) -> None:
        owner = sources.get(key)
        if owner is not None:
            raise ValueError(f"{label} is already registered by {owner}")
        sources[key] = source

    def into_plugins(self, *, empiroar_defaults: EmpiroarSettings) -> TestkitPlugins:
        return TestkitPlugins(
            strategies=self.strategies,
            config_builders=self.config_builders,
            checks=self.checks,
            readers=self.readers,
            empiroar_defaults=empiroar_defaults,
            test_cases=tuple(self.test_cases),
            case_configs=tuple(self.case_configs),
        )


def _register_check_ref(ref: str, *, accumulator: _ResolutionAccumulator) -> None:
    """Resolve one ``providers.checks`` ref onto ``accumulator``.

    The predicate itself lives in ``provider.validate_check_class`` so the ref
    path and ``TestkitDefinitions`` cannot drift; only the error-message context
    differs.
    """
    context = f"providers.checks provider {ref!r}"
    provider = _provider_object("providers.checks", ref)
    check = validate_check_class(provider, context=context)
    with _registration_errors(context):
        accumulator.register_check(check, name=check.__name__, source=context)


def _register_strategy_ref(ref: str, *, accumulator: _ResolutionAccumulator) -> None:
    """Resolve one ``providers.strategies`` ref onto ``accumulator``.

    A bare module name is a module scan; a ``module:attr`` ref must be an
    ``InvocationStrategy`` subclass (validated by ``provider.validate_strategy``,
    shared with ``TestkitDefinitions``). The scan registers through the
    accumulator too, so a scan and an explicit ref to one of the scanned classes
    still collide by name and each names the other.
    """
    if ":" not in ref:
        source = f"providers.strategies module scan {ref!r}"
        module = _provider_module("providers.strategies", ref)
        try:
            for strategy_cls in iter_invocation_strategy_classes(module):
                accumulator.register_strategy(strategy_cls(), source=source)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{source} failed: {exc}") from exc
        return

    context = f"providers.strategies provider {ref!r}"
    provider = _provider_object("providers.strategies", ref)
    strategy = validate_strategy(provider, context=context)
    with _registration_errors(context):
        accumulator.register_strategy(strategy, source=context)


def _register_config_builder_ref(
    name: str,
    ref: str,
    *,
    accumulator: _ResolutionAccumulator,
) -> None:
    """Resolve one ``providers.gwas_config_builders`` ref onto ``accumulator``."""
    context = f"providers.gwas_config_builders {name!r} provider {ref!r}"
    provider = _provider_object("providers.gwas_config_builders", ref)
    builder = validate_gwas_config_builder(provider, context=context)
    with _registration_errors(context):
        accumulator.register_gwas_config_builder(builder, name=name, source=context)


def _register_reader_ref(
    output_type: str,
    ref: str,
    *,
    accumulator: _ResolutionAccumulator,
) -> None:
    """Resolve one ``providers.readers`` ref onto ``accumulator``."""
    context = f"providers.readers {output_type!r} provider {ref!r}"
    provider = _provider_object("providers.readers", ref)
    factory = checked_reader(provider, context=context)
    with _registration_errors(context):
        accumulator.register_reader(factory, output_type=output_type, source=context)


def _register_case_ref(ref: str, *, accumulator: _ResolutionAccumulator) -> None:
    """Resolve one ``providers.cases`` ref onto ``accumulator``."""
    provider = _provider_object("providers.cases", ref)
    if not callable(provider):
        raise ValueError(f"providers.cases provider {ref!r} must be callable")
    case = provider()
    if not isinstance(case, TestCase):
        raise ValueError(f"providers.cases provider {ref!r} must return TestCase")
    accumulator.test_cases.append(case)


def _definitions_bundle(ref: str) -> TestkitDefinitions:
    """Resolve one ``providers.definitions`` ref to a bundle.

    Both accepted forms are explicit: the bundle instance, or a zero-argument
    callable returning one (called exactly once, here). The callable form is what
    keeps importing a provider module inert -- no bundle is constructed until the
    framework asks for one. A bare module ref is deliberately not supported: "the
    bundle in this module" would reintroduce sensitivity to what a module happens
    to export.
    """
    context = f"providers.definitions provider {ref!r}"
    expected = (
        f"{context} must be a TestkitDefinitions or a zero-argument callable "
        "returning one, got "
    )
    provider = _provider_object("providers.definitions", ref)
    if isinstance(provider, TestkitDefinitions):
        return provider
    if not callable(provider) or not accepts_positional_arguments(provider, 0):
        raise ValueError(f"{expected}{describe_provider(provider)}")
    try:
        produced = provider()
    except Exception as exc:
        raise ValueError(f"{context} could not be called: {exc}") from exc
    if not isinstance(produced, TestkitDefinitions):
        raise ValueError(f"{expected}{describe_provider(produced)}")
    return produced


def _definitions_base_dir(ref: str) -> UPath:
    """Return the directory of the module that defined a bundle.

    Relative ``case_files`` inside a bundle resolve from here, so a distribution
    ships its own YAML without the consuming settings file knowing its layout.
    (Explicit ``providers.case_files`` keep resolving from ``project_root()``:
    that path is authored in the settings file, where the project root is the
    only base the author can predict.)
    """
    module_name = ref.split(":", maxsplit=1)[0]
    module = _provider_module("providers.definitions", module_name)
    module_file = getattr(module, "__file__", None)
    if module_file is None:
        raise ValueError(
            f"providers.definitions provider {ref!r} declares relative case_files "
            f"but module {module_name!r} has no file location to resolve them from"
        )
    return to_upath(module_file).parent


def _apply_definitions(
    definitions: TestkitDefinitions,
    *,
    ref: str,
    accumulator: _ResolutionAccumulator,
) -> None:
    """Fold one resolved bundle into ``accumulator``."""
    source = f"providers.definitions provider {ref!r}"
    accumulator.test_cases.extend(definitions.cases)
    if definitions.case_files:
        base_dir = _definitions_base_dir(ref)
        try:
            accumulator.case_configs.extend(
                load_case_configs_from_paths(
                    list(definitions.case_files), base_dir=base_dir
                )
            )
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"{source} case_files could not be loaded from {base_dir}: {exc}"
            ) from exc
    with _registration_errors(source):
        for strategy in definitions.strategies:
            accumulator.register_strategy(strategy, source=source)
        for name, check in definitions.checks.items():
            accumulator.register_check(check, name=name, source=source)
        for name, registered in definitions.gwas_config_builders.items():
            accumulator.register_gwas_config_builder(
                registered.builder,
                name=name,
                source=source,
                metadata=registered.metadata,
            )
        for output_type, factory in definitions.readers.items():
            accumulator.register_reader(factory, output_type=output_type, source=source)


def resolve_plugins(settings: TestkitSettings | None = None) -> TestkitPlugins:
    """Build a fresh :class:`TestkitPlugins` container for one definitions build."""

    resolved = settings if settings is not None else get_settings()
    accumulator = _ResolutionAccumulator()

    # Bundles are folded in first, in declared order, so a collision between a
    # bundle and a per-entity ref always reads the same way round.
    for ref in resolved.providers.definitions:
        _apply_definitions(_definitions_bundle(ref), ref=ref, accumulator=accumulator)
    for ref in resolved.providers.cases:
        _register_case_ref(ref, accumulator=accumulator)
    if resolved.providers.case_files:
        # Relative case-file paths resolve from the project root (the directory
        # holding the discovered settings file), which is what the docs promise
        # and what the settings file author can predict. Resolving from
        # Path.cwd() broke every invocation from another working directory.
        base_dir = project_root()
        try:
            accumulator.case_configs.extend(
                load_case_configs_from_paths(
                    resolved.providers.case_files, base_dir=base_dir
                )
            )
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"providers.case_files could not be loaded from {base_dir}: {exc}"
            ) from exc
    for ref in resolved.providers.strategies:
        _register_strategy_ref(ref, accumulator=accumulator)
    for ref in resolved.providers.checks:
        _register_check_ref(ref, accumulator=accumulator)
    for name, ref in resolved.providers.gwas_config_builders.items():
        _register_config_builder_ref(name, ref, accumulator=accumulator)
    for output_type, ref in resolved.providers.readers.items():
        _register_reader_ref(output_type, ref, accumulator=accumulator)
    plugins = accumulator.into_plugins(empiroar_defaults=resolved.empiroar)
    validate_plugin_case_configs(plugins)
    return plugins


def validate_case_configs(
    case_configs: Iterable[CaseConfig],
    *,
    checks: Mapping[str, type[Check]],
) -> None:
    """Validate every case config's check names against ``checks``.

    Build-time check-name validation is the compensation for deleting the
    parse-time pydantic validator, so it has to run on every path that can
    reach a build: ``resolve_plugins`` (and therefore
    ``testkit settings validate``), the definitions builder, and
    ``TestkitComponent.build``. They all call this one function so the rule
    cannot drift between them.

    Raises:
        ValueError: naming the case and listing the known check types.
    """
    for case_config in case_configs:
        try:
            case_config.validate_checks(checks=checks)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"case {case_config.name!r}: {exc}") from exc


def validate_plugin_case_configs(plugins: TestkitPlugins) -> None:
    """Validate a container's case configs against its own resolved checks."""
    validate_case_configs(plugins.case_configs, checks=plugins.checks)
