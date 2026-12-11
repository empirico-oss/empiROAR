"""Unit tests for TestCase construction and from_strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import pytest

from sample_strategies import (
    ConvertInvocationStrategy,
    GwasInvocationStrategy,
)
from empiroar.testkit.core.invokers import (
    BaseGwasInvocationStrategy,
    BaseWgrInvocationStrategy,
    ToolSpec,
    gwas_config_for_invocation,
    wgr_config_for_invocation,
)
from empiroar.testkit.core.primitives import (
    Axis,
    DatasetRef,
    Grid,
    OutputSpec,
    TestCase,
    ToolExecution,
    finalize_test_case,
)


@dataclass(frozen=True, slots=True)
class _FixtureParams:
    threads: int = 8


@dataclass(frozen=True, slots=True)
class _FixtureGwasStrategy(BaseGwasInvocationStrategy):
    tool_defaults: _FixtureParams = field(default_factory=_FixtureParams)
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="fixture",
        inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        reads_axes=frozenset({"trait_count", "fallback_regime"}),
        params_type=_FixtureParams,
    )

    def build_configs(self, ctx):
        yield gwas_config_for_invocation(ctx.exe, ctx.out_dir)


@dataclass(frozen=True, slots=True)
class _FixtureWgrStrategy(BaseWgrInvocationStrategy):
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="wgr",
        variant="fixture_wgr",
        inputs={"roar": "$genetic"},
        emits=(OutputSpec("loco_offsets", "loco_offsets"),),
        reads_axes=frozenset({"trait_count"}),
    )

    def build_configs(self, ctx):
        yield wgr_config_for_invocation(ctx.exe, ctx.out_dir)


def _datasets() -> dict[str, DatasetRef]:
    return {
        "genetic": DatasetRef.parse("genetic@v1"),
        "phenotype": DatasetRef.parse("phenotype@v1"),
    }


def _wgr_executions(
    *,
    emit_names: tuple[str, str],
    labels: tuple[str, str],
) -> tuple[ToolExecution, ToolExecution]:
    return (
        ToolExecution(
            tool="wgr",
            inputs={"roar": "$genetic"},
            emits=(OutputSpec(emit_names[0], "loco_offsets"),),
            config={"execution_label": labels[0]},
        ),
        ToolExecution(
            tool="wgr",
            inputs={"roar": "$genetic"},
            emits=(OutputSpec(emit_names[1], "loco_offsets"),),
            config={"execution_label": labels[1]},
        ),
    )


def test_from_strategies_happy_path() -> None:
    strategy = _FixtureGwasStrategy()
    grid = Grid(
        axes=(
            Axis("trait_count", values=("single",), tools=("gwas",)),
            Axis("fallback_regime", values=("all-firth",), tools=("gwas",)),
        ),
    )
    case = TestCase.from_strategies(
        name="fixture_case",
        strategies=(strategy,),
        datasets=_datasets(),
        grid=grid,
        labels={"suite": "unit"},
        description="fixture",
    )

    assert case.name == "fixture_case"
    assert case.labels == {"suite": "unit"}
    assert case.description == "fixture"
    assert case.grid is grid
    assert len(case.tool_executions) == 1
    exe = case.tool_executions[0]
    assert exe.tool == "gwas"
    assert exe.strategy == "fixture"
    assert exe.inputs["genetic"] == "$genetic"


def test_from_strategies_missing_required_slot_raises() -> None:
    strategy = _FixtureGwasStrategy()
    with pytest.raises(ValueError, match="requires dataset slots.*phenotype"):
        TestCase.from_strategies(
            name="bad_slots",
            strategies=(strategy,),
            datasets={"genetic": DatasetRef.parse("genetic@v1")},
        )


def test_from_strategies_allows_empty_datasets_as_deferred_sentinel() -> None:
    case = TestCase.from_strategies(
        name="deferred_slots",
        strategies=(_FixtureGwasStrategy(),),
        datasets={},
    )

    assert case.datasets == {}


def test_from_strategies_axis_not_in_reads_axes_raises() -> None:
    strategy = _FixtureGwasStrategy()
    grid = Grid(
        axes=(Axis("ancestry_count", values=("single",), tools=("gwas",)),),
    )
    with pytest.raises(ValueError, match="axis 'ancestry_count'"):
        TestCase.from_strategies(
            name="bad_axis",
            strategies=(strategy,),
            datasets=_datasets(),
            grid=grid,
        )


def _minimal_gwas_inputs() -> dict[str, str]:
    return {"genetic": "$genetic", "phenotype": "$phenotype", "offsets": "@loco"}


def test_strategy_rejects_axis_not_in_reads_axes() -> None:
    strategy = GwasInvocationStrategy(
        config_builder="sample_pipeline",
        tool_inputs=_minimal_gwas_inputs(),
    )
    grid = Grid(
        axes=(Axis("unknown_axis", values=("x",), tools=("gwas",)),),
    )
    with pytest.raises(ValueError, match="strategy 'GwasInvocationStrategy'"):
        TestCase.from_strategies(
            name="bad_pipeline_axis",
            strategies=(strategy,),
            datasets=_datasets(),
            grid=grid,
        )


def test_selected_gwas_builder_does_not_override_strategy_reads_axes() -> None:
    strategy = GwasInvocationStrategy(
        config_builder="full_pop_fixture",
        tool_inputs=_minimal_gwas_inputs(),
    )
    grid = Grid(
        axes=(Axis("fallback_regime", values=("all-firth",), tools=("gwas",)),),
    )
    with pytest.raises(
        ValueError, match="fallback_regime.*strategy 'GwasInvocationStrategy'"
    ):
        TestCase.from_strategies(
            name="sparse_grid",
            strategies=(strategy,),
            datasets=_datasets(),
            grid=grid,
        )


def test_convert_strategy_only_requires_sample_slots() -> None:
    """The sample convert strategy requires only the synthetic source/phenotype slots.

    Replaces the e2e three-population PLINK slot assertion (nine pop slots) with
    the minimal synthetic slot set the framework fixture actually needs.
    """
    strategy = ConvertInvocationStrategy()
    datasets = {
        slot: DatasetRef.parse(f"{slot}@v1") for slot in ("source", "phenotype")
    }
    case = TestCase.from_strategies(
        name="convert_only",
        strategies=(strategy,),
        datasets=datasets,
    )
    assert case.tool_executions[0].tool == "convert"


def test_from_strategies_serializes_instance_overrides() -> None:
    strategy = _FixtureGwasStrategy(
        tool_defaults=_FixtureParams(threads=16),
        tool_emits=(OutputSpec("gwas_branch", "gwas_results"),),
        execution_label="gwas_a",
    )
    case = TestCase.from_strategies(
        name="instance_overrides",
        strategies=(strategy,),
        datasets=_datasets(),
    )
    exe = case.tool_executions[0]
    assert exe.config["params"]["threads"] == 16
    assert exe.emits[0].name == "gwas_branch"
    assert exe.config["execution_label"] == "gwas_a"


def test_test_case_rejects_unknown_dataset_slot() -> None:
    with pytest.raises(ValueError, match="unknown dataset slot 'missing'"):
        TestCase(
            name="bad_slot",
            datasets={"genetic": DatasetRef.parse("genetic@v1")},
            tool_executions=(
                ToolExecution(
                    tool="wgr",
                    inputs={"roar": "$missing"},
                    emits=(OutputSpec("loco_offsets", "loco_offsets"),),
                ),
            ),
        )


def test_test_case_allows_empty_datasets_as_deferred_sentinel() -> None:
    case = TestCase(
        name="deferred_slot",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )

    assert case.datasets == {}


def test_empty_datasets_still_validate_unrelated_case_invariants() -> None:
    with pytest.raises(ValueError, match="duplicate emit name"):
        TestCase(
            name="deferred_duplicate_emits",
            datasets={},
            tool_executions=_wgr_executions(
                emit_names=("shared_emit", "shared_emit"),
                labels=("wgr_a", "wgr_b"),
            ),
        )


def test_finalize_test_case_applies_defaults_to_empty_datasets() -> None:
    authored = TestCase(
        name="deferred_slot",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )

    finalized = finalize_test_case(authored, {"genetic": "fixture@v2"})

    assert finalized.datasets == {"genetic": DatasetRef.parse("fixture@v2")}
    assert authored.datasets == {}


def test_finalize_test_case_does_not_merge_defaults_into_explicit_mapping() -> None:
    authored = TestCase(
        name="explicit_mapping",
        datasets={"genetic": DatasetRef.parse("genetic@v1")},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )

    finalized = finalize_test_case(authored, {"phenotype": "phenotype@v1"})

    assert finalized.datasets == authored.datasets


def test_finalize_test_case_rejects_empty_defaults_for_required_slot() -> None:
    authored = TestCase(
        name="unresolved_slot",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )

    with pytest.raises(ValueError, match="unknown dataset slot 'genetic'"):
        finalize_test_case(authored, {})


def test_finalize_test_case_allows_empty_no_slot_case() -> None:
    authored = TestCase(
        name="no_slots",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="gwas",
                inputs={},
                emits=(OutputSpec("gwas_results", "gwas_results"),),
            ),
        ),
    )

    assert finalize_test_case(authored, {}).datasets == {}


def test_test_case_rejects_duplicate_emit_names() -> None:
    with pytest.raises(ValueError, match="duplicate emit name"):
        TestCase(
            name="dup_emits",
            datasets=_datasets(),
            tool_executions=_wgr_executions(
                emit_names=("shared_emit", "shared_emit"),
                labels=("wgr_a", "wgr_b"),
            ),
        )


def test_test_case_rejects_duplicate_execution_identity() -> None:
    with pytest.raises(ValueError, match="duplicate execution identity"):
        TestCase(
            name="dup_labels",
            datasets=_datasets(),
            tool_executions=_wgr_executions(
                emit_names=("loco_a", "loco_b"),
                labels=("same_label", "same_label"),
            ),
        )


def test_test_case_emit_specs_by_name_indexes_outputs() -> None:
    case = TestCase(
        name="emit_index",
        datasets=_datasets(),
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
            ToolExecution(
                tool="gwas",
                inputs={"offsets": "@loco_offsets"},
                emits=(OutputSpec("gwas_results", "gwas_results"),),
            ),
        ),
    )
    emit_specs = case.emit_specs_by_name()
    assert set(emit_specs) == {"loco_offsets", "gwas_results"}
    assert emit_specs["gwas_results"].output_type == "gwas_results"
