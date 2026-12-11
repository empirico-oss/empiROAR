"""Synthetic invocation strategies for framework tests.

Minimal ``sample``-variant strategies subclassing the framework bases, so
framework tests exercise grid expansion, case building, component wiring, and
strategy loading without importing the downstream e2e case distribution. The
classes are *defined* here (not re-exported) so ``strategy_loader``'s
``obj.__module__ != module_name`` filter discovers them.

These mirror only the ``spec`` shape the framework tests assert against
(inputs/emits/reads_axes/variant), with ``build_configs`` delegating to the
synthetic :mod:`sample_config` helpers. They register under the test-only
``sample`` variant, which keeps them distinct from any strategy a downstream
 distribution registers, so framework tests can resolve them through a local
 provider container without shadowing downstream strategies.

The fixtures are intentionally synthetic: two-sample fan-out for convert (the
framework's multi-config path), a single ``trait`` axis for wgr/gwas, and
simple ``$source`` / ``$phenotype`` / ``$offsets`` slots. The three-population
PLINK slot construction, BT/QT phenotype routing, and real ROAR naming live in
the e2e distribution.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from empiroar.core import ConvertConfig, GwasConfig, WgrConfig

from sample_config import build_convert_config, build_wgr_config
from empiroar.testkit.core.config_builders import build_context_with_merged_axes
from empiroar.testkit.core.invokers import (
    BaseConvertInvocationStrategy,
    BaseGwasInvocationStrategy,
    BaseWgrInvocationStrategy,
    BuildContext,
    ToolSpec,
    _composite_run_ref,
)
from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.params import ConvertParams, GwasParams, WgrParams
from empiroar.testkit.core.primitives import OutputSpec

SAMPLE_VARIANT = "sample"

# Synthetic two-sample fan-out for the convert strategy (the framework's
# multi-config path). Distinct from the e2e three-population PLINK slots.
SAMPLE_CONVERT_SOURCES: tuple[str, ...] = ("source_a", "source_b")
SAMPLE_SLOTS: tuple[str, ...] = ("source", "phenotype")
# The single axis the wgr/gwas strategies read (distinct from e2e axis names).
SAMPLE_TRAIT_AXIS = "trait"


def _convert_input_refs() -> dict[str, str]:
    return {slot: f"${slot}" for slot in SAMPLE_SLOTS}


def _wgr_input_refs() -> dict[str, str]:
    return {"roar": "@roar_dataset", **_convert_input_refs()}


def _gwas_input_refs() -> dict[str, str]:
    return {
        "roar": "@roar_dataset",
        "offsets": "@loco_offsets",
        **_convert_input_refs(),
    }


def shared_tool_inputs() -> dict[str, str]:
    """Synthetic input refs shared by wgr/gwas (used by dual-branch tests)."""
    return dict(_convert_input_refs())


def wgr_inputs() -> dict[str, str]:
    return _wgr_input_refs()


def gwas_inputs() -> dict[str, str]:
    return _gwas_input_refs()


@dataclass(frozen=True, slots=True)
class ConvertInvocationStrategy(BaseConvertInvocationStrategy):
    tool_defaults: ConvertParams = field(default_factory=ConvertParams)
    tool_emits: tuple[OutputSpec, ...] | None = None
    tool_inputs: Mapping[str, str] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="convert",
        variant=SAMPLE_VARIANT,
        inputs=_convert_input_refs(),
        emits=(OutputSpec("roar_dataset"),),
        reads_axes=frozenset(),
        params_type=ConvertParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[ConvertConfig]:
        # Two synthetic convert configs: exercises the framework's multi-config
        # fan-out (one invoke call per config) without e2e PLINK slot routing.
        for source in SAMPLE_CONVERT_SOURCES:
            yield build_convert_config(
                out_dir=f"{ctx.out_dir.rstrip('/')}/{source}",
                source_path=ctx.upstream_path("source"),
            )

    def compose_ref(self, refs: list[RunRef], *, ctx: BuildContext) -> RunRef:
        return _composite_run_ref(
            refs=refs,
            out_dir=ctx.out_dir,
            code_version=ctx.code_version,
            tool=ctx.exe.tool,
        )


@dataclass(frozen=True, slots=True)
class WgrInvocationStrategy(BaseWgrInvocationStrategy):
    tool_defaults: WgrParams = field(default_factory=WgrParams)
    tool_emits: tuple[OutputSpec, ...] | None = None
    tool_inputs: Mapping[str, str] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="wgr",
        variant=SAMPLE_VARIANT,
        inputs=_wgr_input_refs(),
        emits=(OutputSpec("loco_offsets"),),
        reads_axes=frozenset({SAMPLE_TRAIT_AXIS}),
        params_type=WgrParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[WgrConfig]:
        trait_type = ctx.axis_values.get(SAMPLE_TRAIT_AXIS, "binary")
        yield build_wgr_config(
            roar_root=ctx.upstream_path("roar"),
            loco_root=ctx.out_dir,
            phenotype_data=ctx.upstream_path("phenotype"),
            sample_set_id="sample",
            trait_type=trait_type,
        )

    def compose_ref(self, refs: list[RunRef], *, ctx: BuildContext) -> RunRef:
        return _composite_run_ref(
            refs=refs,
            out_dir=ctx.out_dir,
            code_version=ctx.code_version,
            tool=ctx.exe.tool,
        )


@dataclass(frozen=True, slots=True)
class GwasInvocationStrategy(BaseGwasInvocationStrategy):
    config_builder: str = "sample_pipeline"
    tool_defaults: GwasParams = field(default_factory=GwasParams)
    tool_emits: tuple[OutputSpec, ...] | None = None
    tool_inputs: Mapping[str, str] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant=SAMPLE_VARIANT,
        inputs=_gwas_input_refs(),
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset({SAMPLE_TRAIT_AXIS}),
        params_type=GwasParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        builder_name = ctx.exe.config.get("config_builder", self.config_builder)
        if not isinstance(builder_name, str) or not builder_name:
            msg = (
                "gwas ToolExecution.config must include a non-empty "
                "'config_builder' string"
            )
            raise ValueError(msg)
        if ctx.config_builders is None:
            msg = (
                "GwasInvocationStrategy.build_configs requires a config-builder "
                "registry on BuildContext; the build path must thread "
                "plugins.config_builders"
            )
            raise ValueError(msg)
        registered = ctx.config_builders.resolve_gwas(builder_name)
        merged_ctx = build_context_with_merged_axes(
            ctx,
            registered.metadata.axis_defaults,
        )
        params = self.params_from(merged_ctx.exe)
        yield from registered.builder(merged_ctx, params)
