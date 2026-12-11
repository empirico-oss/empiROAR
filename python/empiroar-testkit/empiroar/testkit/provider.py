"""Provider-supplied testkit definition bundles and their validation rules.

A distribution that ships testkit content (cases, YAML case files, invocation
strategies, checks, GWAS config builders, output readers) declares all of it in
one :class:`TestkitDefinitions` value next to the code that owns it, instead of
one ``module:attribute`` settings ref per entity.

Layering: this module may import from ``empiroar.testkit.core`` only. It must
not import ``dagster``, ``empiroar.testkit.settings``, or
``empiroar.testkit.plugins`` or ``empiroar.testkit.dagster`` -- ``plugins.py``
imports this module, so those imports would create an import cycle or drag
Dagster into YAML settings parsing.
``tests/test_provider_definitions.py`` asserts both halves of that rule.

The validation helpers here are the single implementation of every provider
predicate: ``plugins.py`` resolves a ``module:attribute`` ref and then calls the
same helper the bundle constructor calls, passing its own ``context`` string so
the error message still names the settings key and the ref. Duplicating the
predicates was how the ref path and the bundle path would drift.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from upath import UPath

from empiroar.core import GwasConfig

from empiroar.testkit.core.checks.base import Check, CheckModel, OutputReader
from empiroar.testkit.core.config_builders import (
    GwasConfigBuilder,
    RegisteredConfigBuilder,
)
from empiroar.testkit.core.invokers import InvocationStrategy
from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.core.primitives import TestCase
from empiroar.testkit.core.readers import ReaderFactory

# Accepted (pre-normalization) shapes for each bundle field. Authors write these;
# ``TestkitDefinitions`` attributes hold the normalized forms declared on the
# class, which is why ``__init__`` is written out rather than generated.
StrategyInput = "type[InvocationStrategy[Any]] | InvocationStrategy[Any]"
ConfigBuilderInput = "GwasConfigBuilder | RegisteredConfigBuilder[GwasConfig, Any]"

GwasRegisteredBuilder = RegisteredConfigBuilder[GwasConfig, Any]


def describe_provider(obj: object) -> str:
    """Name what a provider entry actually is, for error messages."""
    if isinstance(obj, type):
        return f"class {obj.__module__}:{obj.__qualname__}"
    return f"{type(obj).__module__}:{type(obj).__qualname__} instance"


def accepts_positional_arguments(provider: object, count: int) -> bool:
    """Report whether ``provider`` can be called with ``count`` positional args.

    Builtins without an introspectable signature are accepted: a false rejection
    of a legitimate provider is worse than deferring the failure to call time.
    """
    try:
        signature = inspect.signature(cast(Callable[..., object], provider))
    except (TypeError, ValueError):
        return True
    try:
        signature.bind(*(object() for _ in range(count)))
    except TypeError:
        return False
    return True


def validate_check_class(obj: object, *, context: str) -> type[Check]:
    """Type-check a check provider entry *without constructing it*.

    Instantiating the class here would break every legitimate parameterized
    check: required fields arrive from the YAML ``CheckConfig.params``, which do
    not exist yet at provider-resolution time, and constructing merely to
    type-check also runs constructor side effects. ``build_check_instance``
    validates the parameters later, where they are available.

    Args:
        obj: Candidate check class.
        context: Error-message prefix naming the entry (settings key and ref, or
            bundle field and key).

    Returns:
        The validated check class.

    Raises:
        ValueError: If ``obj`` is not a ``CheckModel`` subclass implementing the
            ``Check`` protocol methods.
    """
    if not isinstance(obj, type) or not issubclass(obj, CheckModel):
        raise ValueError(
            f"{context} must be a CheckModel subclass, got {describe_provider(obj)}"
        )
    missing = [
        attribute
        for attribute in ("applies_to", "evaluate")
        if not callable(getattr(obj, attribute, None))
    ]
    if missing:
        raise ValueError(
            f"{context} does not implement the Check interface; "
            f"missing: {', '.join(missing)}"
        )
    return cast(type[Check], obj)


def validate_strategy(obj: object, *, context: str) -> InvocationStrategy[Any]:
    """Coerce a strategy provider entry to a registrable strategy instance.

    A class is constructed with ``()``; an instance passes through. The subclass
    test precedes construction because an unrelated class would leak a raw
    ``AttributeError`` from registration (``pathlib:Path`` reported "type object
    'PosixPath' has no attribute 'tool_name'") that named neither the setting nor
    the ref.

    Args:
        obj: Strategy class or instance.
        context: Error-message prefix naming the entry.

    Returns:
        A strategy instance.

    Raises:
        ValueError: If ``obj`` is not an ``InvocationStrategy`` subclass or
            instance, or if constructing the class fails.
    """
    if isinstance(obj, InvocationStrategy):
        return obj
    if not isinstance(obj, type) or not issubclass(obj, InvocationStrategy):
        raise ValueError(
            f"{context} must be an InvocationStrategy subclass, "
            f"got {describe_provider(obj)}"
        )
    try:
        return obj()
    except Exception as exc:
        raise ValueError(f"{context} could not be constructed: {exc}") from exc


def validate_gwas_config_builder(obj: object, *, context: str) -> GwasConfigBuilder:
    """Check that a GWAS config-builder entry is callable as the builder protocol.

    A GWAS config builder is called as ``builder(build_context, params)``, so a
    callable that cannot accept two positional arguments is rejected here rather
    than accepted and failed mid-build. ``builtins:len`` would otherwise
    register happily.

    Args:
        obj: Candidate builder callable.
        context: Error-message prefix naming the entry.

    Returns:
        The builder, typed as a ``GwasConfigBuilder``.

    Raises:
        ValueError: If ``obj`` cannot be called with two positional arguments.
    """
    if not callable(obj) or not accepts_positional_arguments(obj, 2):
        raise ValueError(
            f"{context} must be callable as builder(build_context, params), "
            f"got {describe_provider(obj)}"
        )
    return cast(GwasConfigBuilder, obj)


def checked_reader(factory: object, *, context: str) -> ReaderFactory:
    """Wrap a reader factory so the object it produces is type-checked.

    A reader factory's return type is not knowable at resolution time (any
    one-argument callable has the right shape -- ``builtins:len`` did), so the
    wrapper validates the produced object against ``OutputReader``. Without it
    the mismatch surfaced as an unrelated attribute error deep inside check
    evaluation.

    Args:
        factory: Candidate ``factory(path) -> OutputReader`` callable.
        context: Error-message prefix naming the entry, used both for the
            resolution-time rejection and for the deferred product check.

    Returns:
        A reader factory that validates its own product.

    Raises:
        ValueError: If ``factory`` cannot be called with one positional argument.
    """
    if not callable(factory) or not accepts_positional_arguments(factory, 1):
        raise ValueError(
            f"{context} must be callable as factory(path), "
            f"got {describe_provider(factory)}"
        )
    resolved = cast(ReaderFactory, factory)

    def read(path: str) -> OutputReader:
        produced = resolved(path)
        if not isinstance(produced, OutputReader):
            raise TypeError(
                f"{context} produced {describe_provider(produced)}, which is not "
                "an OutputReader (needs output_path)"
            )
        return produced

    return read


def _duplicates(keys: Iterable[object]) -> list[str]:
    seen: set[object] = set()
    duplicated: set[object] = set()
    for key in keys:
        if key in seen:
            duplicated.add(key)
        seen.add(key)
    return sorted(repr(key) for key in duplicated)


def strategy_key(strategy: InvocationStrategy[Any]) -> tuple[str, str]:
    """Return the ``(tool, variant)`` registry key a strategy registers under."""
    return (type(strategy).tool_name(), strategy.spec.variant)


def _normalized_cases(cases: Iterable[TestCase]) -> tuple[TestCase, ...]:
    resolved = tuple(cases)
    # Same rule and message shape as the definitions builder, raised where the
    # author can see which bundle owns the collision.
    duplicated = _duplicates(case.name for case in resolved)
    if duplicated:
        raise ValueError(
            "TestkitDefinitions.cases duplicate test case names: "
            + ", ".join(duplicated)
        )
    return resolved


def _normalized_case_files(case_files: Iterable[PathLike]) -> tuple[UPath, ...]:
    # Left unresolved: the resolver applies the defining module's directory as
    # the base for relative entries, which this module cannot know.
    return tuple(to_upath(path) for path in case_files)


def _normalized_strategies(
    strategies: Iterable[type[InvocationStrategy[Any]] | InvocationStrategy[Any]],
) -> tuple[InvocationStrategy[Any], ...]:
    resolved = tuple(
        validate_strategy(
            strategy, context=f"TestkitDefinitions.strategies entry {index}"
        )
        for index, strategy in enumerate(strategies)
    )
    duplicated = _duplicates(strategy_key(strategy) for strategy in resolved)
    if duplicated:
        raise ValueError(
            "TestkitDefinitions.strategies duplicate invocation strategy keys: "
            + ", ".join(duplicated)
        )
    return resolved


def _normalized_checks(
    checks: Iterable[type[Check]] | Mapping[str, type[Check]],
) -> Mapping[str, type[Check]]:
    if isinstance(checks, Mapping):
        # Narrowing a union of Iterable/Mapping leaves the key type ambiguous to a
        # type checker; the mapping form is name -> class by construction.
        named = cast(Mapping[str, type[Check]], checks)
        return {
            name: validate_check_class(
                check, context=f"TestkitDefinitions.checks entry {name!r}"
            )
            for name, check in named.items()
        }
    resolved: dict[str, type[Check]] = {}
    for index, check in enumerate(checks):
        validated = validate_check_class(
            check, context=f"TestkitDefinitions.checks entry {index}"
        )
        name = validated.__name__
        if name in resolved:
            raise ValueError(
                f"TestkitDefinitions.checks entry {index} registers check type "
                f"{name!r} a second time; use the mapping form to register a "
                "class under a different name"
            )
        resolved[name] = validated
    return resolved


def _normalized_config_builder(
    value: GwasConfigBuilder | GwasRegisteredBuilder,
    *,
    name: str,
    context: str,
) -> GwasRegisteredBuilder:
    if isinstance(value, RegisteredConfigBuilder):
        registered = cast(GwasRegisteredBuilder, value)
        if registered.name != name:
            # Two sources of truth for one name is a trap: the registry would key
            # the builder by the mapping key while every message named the other.
            raise ValueError(
                f"{context} has name {registered.name!r}, which does not match "
                f"its mapping key {name!r}"
            )
        if registered.tool != "gwas":
            raise ValueError(
                f"{context} has tool {registered.tool!r}; "
                "gwas_config_builders entries must declare tool 'gwas'"
            )
        validate_gwas_config_builder(registered.builder, context=context)
        return registered
    return RegisteredConfigBuilder(
        name=name,
        tool="gwas",
        builder=validate_gwas_config_builder(value, context=context),
    )


def _normalized_config_builders(
    builders: Mapping[str, GwasConfigBuilder | GwasRegisteredBuilder],
) -> Mapping[str, GwasRegisteredBuilder]:
    return {
        name: _normalized_config_builder(
            value,
            name=name,
            context=f"TestkitDefinitions.gwas_config_builders entry {name!r}",
        )
        for name, value in builders.items()
    }


def _normalized_readers(
    readers: Mapping[str, ReaderFactory],
) -> Mapping[str, ReaderFactory]:
    return {
        output_type: checked_reader(
            factory,
            context=f"TestkitDefinitions.readers entry {output_type!r}",
        )
        for output_type, factory in readers.items()
    }


@dataclass(frozen=True, slots=True, init=False)
class TestkitDefinitions:
    """One provider's testkit contributions, normalized and validated once.

    Attributes hold the normalized forms; ``__init__`` accepts the wider authoring
    shapes and is written out (rather than dataclass-generated) so both the
    authoring signature and the stored types are exact:

    | Field | Accepts | Attribute holds |
    |---|---|---|
    | ``cases`` | iterable of ``TestCase`` | ``tuple[TestCase, ...]`` |
    | ``case_files`` | iterable of path-likes | ``tuple[UPath, ...]`` (unresolved) |
    | ``strategies`` | iterable of strategy classes or instances | ``tuple[InvocationStrategy, ...]`` |
    | ``checks`` | iterable of check classes, or name -> class | name -> class |
    | ``gwas_config_builders`` | name -> callable or ``RegisteredConfigBuilder`` | name -> ``RegisteredConfigBuilder`` |
    | ``readers`` | output type -> factory | output type -> product-checked factory |

    Validation happens here, at the site the author controls, so a non-check in
    ``checks`` or a two-argument-incompatible config builder names the offending
    entry instead of failing later inside a build.

    Relative ``case_files`` stay unresolved: the resolver joins them against the
    directory of the module that defined the bundle, so a distribution can ship
    its own YAML without the consuming settings file knowing its layout.
    """

    cases: tuple[TestCase, ...]
    case_files: tuple[UPath, ...]
    strategies: tuple[InvocationStrategy[Any], ...]
    checks: Mapping[str, type[Check]]
    gwas_config_builders: Mapping[str, GwasRegisteredBuilder]
    readers: Mapping[str, ReaderFactory]

    def __init__(
        self,
        *,
        cases: Iterable[TestCase] = (),
        case_files: Iterable[PathLike] = (),
        strategies: Iterable[
            type[InvocationStrategy[Any]] | InvocationStrategy[Any]
        ] = (),
        checks: Iterable[type[Check]] | Mapping[str, type[Check]] = (),
        gwas_config_builders: Mapping[str, GwasConfigBuilder | GwasRegisteredBuilder]
        | None = None,
        readers: Mapping[str, ReaderFactory] | None = None,
    ) -> None:
        object.__setattr__(self, "cases", _normalized_cases(cases))
        object.__setattr__(self, "case_files", _normalized_case_files(case_files))
        object.__setattr__(self, "strategies", _normalized_strategies(strategies))
        object.__setattr__(self, "checks", _normalized_checks(checks))
        object.__setattr__(
            self,
            "gwas_config_builders",
            _normalized_config_builders(gwas_config_builders or {}),
        )
        object.__setattr__(self, "readers", _normalized_readers(readers or {}))

    def merge(self, *others: TestkitDefinitions) -> TestkitDefinitions:
        """Compose sub-bundles into one, rejecting any duplicate key.

        A large distribution builds its bundle from per-case bundles. Two
        sub-bundles claiming the same check name, reader output type, config
        builder name, strategy ``(tool, variant)``, or case name is an error for
        the same reason two providers colliding is: silent last-wins on a name
        key is the bug class the provider design exists to remove.

        Args:
            *others: Bundles to fold into a copy of this one.

        Returns:
            The merged bundle.

        Raises:
            ValueError: Naming the kind and key that more than one bundle claims.
        """
        bundles = (self, *others)
        for kind, keys in (
            ("case name", [case.name for b in bundles for case in b.cases]),
            (
                "invocation strategy key",
                [strategy_key(s) for b in bundles for s in b.strategies],
            ),
            ("check type", [name for b in bundles for name in b.checks]),
            (
                "gwas config builder",
                [name for b in bundles for name in b.gwas_config_builders],
            ),
            ("reader output type", [name for b in bundles for name in b.readers]),
        ):
            duplicated = _duplicates(keys)
            if duplicated:
                raise ValueError(
                    f"TestkitDefinitions.merge: {kind} "
                    f"{', '.join(duplicated)} is provided by more than one bundle"
                )
        merged_checks: dict[str, type[Check]] = {}
        merged_builders: dict[str, GwasRegisteredBuilder] = {}
        merged_readers: dict[str, ReaderFactory] = {}
        for bundle in bundles:
            merged_checks.update(bundle.checks)
            merged_builders.update(bundle.gwas_config_builders)
            merged_readers.update(bundle.readers)
        return TestkitDefinitions(
            cases=tuple(case for bundle in bundles for case in bundle.cases),
            case_files=tuple(path for bundle in bundles for path in bundle.case_files),
            strategies=tuple(
                strategy for bundle in bundles for strategy in bundle.strategies
            ),
            checks=merged_checks,
            gwas_config_builders=merged_builders,
            readers=merged_readers,
        )
