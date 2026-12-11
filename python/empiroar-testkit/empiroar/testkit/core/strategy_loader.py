"""Discover and register invocation strategies from Python modules."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Sequence
from types import ModuleType
from typing import TypeGuard

from empiroar.testkit.core.invokers import (
    BaseConvertInvocationStrategy,
    BaseGwasInvocationStrategy,
    BaseMetaInvocationStrategy,
    BasePhenoAssocInvocationStrategy,
    BaseWgrInvocationStrategy,
    InvocationStrategy,
)
from empiroar.testkit.core.strategy_registry import (
    InvocationStrategyRegistry,
)

_SKIP_STRATEGY_CLASSES: frozenset[type[object]] = frozenset(
    {
        InvocationStrategy,
        BaseConvertInvocationStrategy,
        BaseWgrInvocationStrategy,
        BaseGwasInvocationStrategy,
        BaseMetaInvocationStrategy,
        BasePhenoAssocInvocationStrategy,
    }
)


def _is_discoverable_strategy_class(
    obj: object,
    *,
    module_name: str,
) -> TypeGuard[type[InvocationStrategy]]:
    if not inspect.isclass(obj):
        return False
    if obj in _SKIP_STRATEGY_CLASSES:
        return False
    if not issubclass(obj, InvocationStrategy):
        return False
    if inspect.isabstract(obj):
        return False
    if obj.__module__ != module_name:
        return False
    return hasattr(obj, "spec")


def iter_invocation_strategy_classes(
    module: ModuleType,
) -> tuple[type[InvocationStrategy], ...]:
    """Return concrete strategy classes defined in ``module`` (not re-exports)."""
    discovered: list[type[InvocationStrategy]] = []
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if _is_discoverable_strategy_class(obj, module_name=module.__name__):
            discovered.append(obj)
    return tuple(
        sorted(
            discovered, key=lambda cls: (cls.spec.tool, cls.spec.variant, cls.__name__)
        )
    )


def _resolve_strategy_module(module: ModuleType | str) -> ModuleType:
    if isinstance(module, ModuleType):
        return module
    return importlib.import_module(module)


def load_invocation_strategies_from_modules(
    modules: Sequence[ModuleType | str],
    *,
    registry: InvocationStrategyRegistry | None = None,
) -> InvocationStrategyRegistry:
    """Register default instances for each concrete strategy class in ``modules``.

    Each class is instantiated with ``()`` and registered under
    ``(spec.tool, spec.variant)``. Registration is explicit at call time — modules
    are not mutated and import side effects are avoided unless the caller imports
    them first.
    """
    target = registry if registry is not None else InvocationStrategyRegistry()
    for module in modules:
        resolved_module = _resolve_strategy_module(module)
        for strategy_cls in iter_invocation_strategy_classes(resolved_module):
            target.register(strategy_cls())
    return target
