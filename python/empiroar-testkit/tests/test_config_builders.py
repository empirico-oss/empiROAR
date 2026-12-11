"""Unit tests for config builder registry."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from empiroar.core import GwasConfig

from empiroar.testkit.core.config_builders import (
    ConfigBuilderMetadata,
    ConfigBuilderNotFoundError,
    ConfigBuilderRegistry,
    build_context_with_merged_axes,
    merge_axis_values,
    register_gwas_config_builder,
)
from empiroar.testkit.core.invokers import BuildContext
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution
from empiroar.testkit.core.value_objects import CodeVersion


def _gwas_ctx(*, axis_values: dict[str, str] | None = None) -> BuildContext:
    config: dict[str, object] = {"params": {}}
    if axis_values is not None:
        config["axis_values"] = axis_values
    exe = ToolExecution(
        tool="gwas",
        inputs={"genetic": "$genetic"},
        emits=(OutputSpec("gwas_results"),),
        config=config,
    )
    return BuildContext(
        exe=exe,
        out_dir="/out",
        code_version=CodeVersion(commit="", tool_version=""),
    )


def test_register_and_resolve_gwas_builder() -> None:
    registry = ConfigBuilderRegistry()

    def builder(ctx: BuildContext, params: object) -> Iterable[GwasConfig]:
        yield GwasConfig("/g", "/p", "/out")

    registry.register_gwas("fixture", builder)
    registered = registry.resolve_gwas("fixture")
    assert registered.name == "fixture"
    assert registered.metadata == ConfigBuilderMetadata()


def test_duplicate_registration_raises() -> None:
    registry = ConfigBuilderRegistry()

    def builder(ctx: BuildContext, params: object) -> Iterable[GwasConfig]:
        yield GwasConfig("/g", "/p", "/out")

    registry.register_gwas("dup", builder)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_gwas("dup", builder)


def test_unknown_builder_lists_known_names() -> None:
    registry = ConfigBuilderRegistry()
    registry.register_gwas("alpha", lambda ctx, params: ())
    with pytest.raises(ConfigBuilderNotFoundError, match="known gwas builders: alpha"):
        registry.resolve_gwas("missing")


def test_register_gwas_config_builder_decorator_registers_on_local_registry() -> None:
    local_registry = ConfigBuilderRegistry()

    @register_gwas_config_builder(
        "decorated_fixture",
        metadata=ConfigBuilderMetadata(description="test"),
        registry=local_registry,
    )
    def decorated_builder(ctx: BuildContext, params: object) -> Iterable[GwasConfig]:
        yield GwasConfig("/g", "/p", "/out")

    registered = local_registry.resolve_gwas("decorated_fixture")
    assert registered.metadata.description == "test"
    assert list(decorated_builder(_gwas_ctx(), object()))[0].output == "/out"
    assert local_registry.resolve_gwas("decorated_fixture") is registered


def test_merge_axis_values_prefers_grid() -> None:
    merged = merge_axis_values(
        {"trait_suite": "bt"},
        {"trait_suite": "qt", "trait_count": "single"},
    )
    assert merged == {"trait_suite": "bt", "trait_count": "single"}


def test_build_context_with_merged_axes() -> None:
    ctx = _gwas_ctx(axis_values={"trait_suite": "bt"})
    merged_ctx = build_context_with_merged_axes(
        ctx,
        {"trait_count": "single", "ancestry_count": "multi"},
    )
    assert merged_ctx.axis_values == {
        "trait_suite": "bt",
        "trait_count": "single",
        "ancestry_count": "multi",
    }
