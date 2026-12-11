"""Unit tests for ToolSpec, as_tool_execution, params_from, and register(strategy)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import ClassVar

import pytest

from empiroar.core import GwasConfig

from empiroar.testkit.core.invokers import (
    BaseGwasInvocationStrategy,
    GwasDefaultInvocationStrategy,
    NoParams,
    ToolSpec,
    gwas_config_for_invocation,
)
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution
from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry


@dataclass(frozen=True, slots=True)
class _FixtureParams:
    threads: int = 8


@dataclass(frozen=True, slots=True)
class _FixtureGwasStrategy(BaseGwasInvocationStrategy):
    tool_defaults: _FixtureParams = field(default_factory=_FixtureParams)
    tool_emits: tuple[OutputSpec, ...] | None = None
    tool_inputs: Mapping[str, str] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="fixture",
        inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        reads_axes=frozenset({"trait_count"}),
        params_type=_FixtureParams,
    )

    def build_configs(self, ctx):
        yield gwas_config_for_invocation(ctx.exe, ctx.out_dir)


def test_as_tool_execution_round_trips_params() -> None:
    exe = _FixtureGwasStrategy().as_tool_execution(params={"threads": 16})
    assert exe.tool == "gwas"
    assert exe.strategy == "fixture"
    assert exe.config["params"] == {"threads": 16}
    assert exe.inputs["genetic"] == "$genetic"
    assert exe.emits == (OutputSpec("gwas_results", "gwas_results"),)


def test_params_from_rehydrates_typed_params() -> None:
    strategy = _FixtureGwasStrategy()
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(),
        config={"params": {"threads": 12}},
    )
    params = strategy.params_from(exe)
    assert isinstance(params, _FixtureParams)
    assert params.threads == 12


def test_params_from_merges_partial_over_instance_defaults() -> None:
    strategy = _FixtureGwasStrategy(tool_defaults=_FixtureParams(threads=4))
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(),
        config={"params": {"threads": 12}},
    )
    params = strategy.params_from(exe)
    assert params.threads == 12


def test_as_tool_execution_uses_instance_overrides() -> None:
    strategy = _FixtureGwasStrategy(
        tool_emits=(OutputSpec("gwas_branch", "gwas_results"),),
        tool_inputs={"genetic": "$custom_genetic"},
        execution_label="branch_a",
    )
    exe = strategy.as_tool_execution()
    assert exe.emits == (OutputSpec("gwas_branch", "gwas_results"),)
    assert exe.inputs["genetic"] == "$custom_genetic"
    assert exe.config["execution_label"] == "branch_a"


def test_as_tool_execution_kwargs_override_instance_fields() -> None:
    strategy = _FixtureGwasStrategy(execution_label="instance_label")
    exe = strategy.as_tool_execution(execution_label="kwarg_label")
    assert exe.config["execution_label"] == "kwarg_label"


def test_params_from_rejects_unknown_keys() -> None:
    strategy = _FixtureGwasStrategy()
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(),
        config={"params": {"threads": 4, "unknown": 1}},
    )
    with pytest.raises(TypeError):
        strategy.params_from(exe)


def test_default_strategy_factory_requires_explicit_emits() -> None:
    strategy = GwasDefaultInvocationStrategy()
    exe_without_inputs = strategy.as_tool_execution(
        emits=(OutputSpec("gwas_results", "gwas_results"),),
    )
    assert exe_without_inputs.inputs == {}

    with pytest.raises(ValueError, match="requires explicit emits="):
        strategy.as_tool_execution(inputs={"genetic": "$genetic"})

    exe = strategy.as_tool_execution(
        inputs={"genetic": "$genetic"},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config_extra={"gwas_config": GwasConfig("/g", "/p", "/out", phenotypes=["y"])},
    )
    assert exe.strategy == "default"
    assert exe.config["params"] == {}


def test_from_strategy_delegates_to_as_tool_execution() -> None:
    strategy = _FixtureGwasStrategy()
    assert ToolExecution.from_strategy(strategy, params={"threads": 4}) == (
        strategy.as_tool_execution(params={"threads": 4})
    )


def test_register_strategy_derives_tool_and_name_from_spec() -> None:
    registry = InvocationStrategyRegistry()
    strategy = _FixtureGwasStrategy()
    registry.register(strategy)
    assert ("gwas", "fixture") in registry
    assert registry.resolve("gwas", "fixture") is strategy


def test_no_params_asdict_is_empty() -> None:
    assert asdict(NoParams()) == {}
