"""Tests for invocation strategy module loading."""

from __future__ import annotations

import types

import pytest

import sample_strategies
from empiroar.testkit.core import invokers as invokers_module
from empiroar.testkit.core.invokers import ConvertDefaultInvocationStrategy
from empiroar.testkit.core.strategy_loader import (
    iter_invocation_strategy_classes,
    load_invocation_strategies_from_modules,
)
from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry


def test_iter_invocation_strategy_classes_finds_strategies() -> None:
    classes = iter_invocation_strategy_classes(sample_strategies)
    names = {cls.__name__ for cls in classes}
    assert names == {
        "ConvertInvocationStrategy",
        "GwasInvocationStrategy",
        "WgrInvocationStrategy",
    }


def test_iter_invocation_strategy_classes_finds_default_strategies() -> None:
    classes = iter_invocation_strategy_classes(invokers_module)
    names = {cls.__name__ for cls in classes}
    assert names == {
        "ConvertDefaultInvocationStrategy",
        "GwasDefaultInvocationStrategy",
        "MetaDefaultInvocationStrategy",
        "PhenoAssocDefaultInvocationStrategy",
        "WgrDefaultInvocationStrategy",
    }


def test_load_invocation_strategies_from_modules_registers_keys() -> None:
    registry = InvocationStrategyRegistry()
    load_invocation_strategies_from_modules(
        [invokers_module, sample_strategies],
        registry=registry,
    )
    assert ("convert", "default") in registry
    assert ("gwas", "sample") in registry
    assert isinstance(
        registry.resolve("convert", "default"),
        ConvertDefaultInvocationStrategy,
    )


def test_load_invocation_strategies_from_modules_skips_reexported_classes() -> None:
    proxy = types.ModuleType("proxy_strategies")
    proxy.__dict__["GwasInvocationStrategy"] = sample_strategies.GwasInvocationStrategy

    classes = iter_invocation_strategy_classes(proxy)
    assert classes == ()


def test_load_invocation_strategies_from_modules_rejects_duplicate_keys() -> None:
    registry = InvocationStrategyRegistry()
    load_invocation_strategies_from_modules([invokers_module], registry=registry)
    with pytest.raises(ValueError, match=r"already registered"):
        registry.register(ConvertDefaultInvocationStrategy())
