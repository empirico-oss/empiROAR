"""Unit tests for per-tool grid expansion."""

from __future__ import annotations

import pytest

from sample_strategies import (
    ConvertInvocationStrategy,
    GwasInvocationStrategy,
    WgrInvocationStrategy,
    gwas_inputs,
)
from empiroar.testkit.core.primitives import (
    Axis,
    AxisValueError,
    DatasetRef,
    Grid,
    OutputSpec,
    TestCase as CaseDefinition,
    ToolExecution,
    derive_asset_key,
)


def test_dataset_ref_parse_id_at_version() -> None:
    ref = DatasetRef.parse("e2e-genetic@v3")
    assert ref.alias == "e2e-genetic"
    assert ref.version == "v3"
    assert str(ref) == "e2e-genetic@v3"


def test_dataset_ref_parse_bare_id() -> None:
    ref = DatasetRef.parse("local-fixture")
    assert ref.alias == "local-fixture"
    assert ref.version is None


def test_grid_expansion_rejects_unresolved_empty_dataset_sentinel() -> None:
    case = CaseDefinition(
        name="unresolved",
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
        case.expand_test_case()


def test_derive_asset_key_is_stable_and_sorted() -> None:
    axes = {
        "trait_suite": Axis("trait_suite", values=("bt",), tools=("gwas",), label=""),
        "fallback_regime": Axis(
            "fallback_regime", values=("all-firth",), tools=("gwas",), label=""
        ),
        "trait_count": Axis(
            "trait_count", values=("multi",), tools=("gwas",), label="trait"
        ),
        "ancestry_count": Axis(
            "ancestry_count", values=("single",), tools=("gwas",), label="ancestry"
        ),
    }
    key = derive_asset_key(
        "sample_case",
        "gwas",
        {
            "trait_suite": "bt",
            "fallback_regime": "all-firth",
            "trait_count": "multi",
            "ancestry_count": "single",
        },
        axes=axes,
    )
    assert key == ("sample_case/gwas[single_ancestry,all-firth,multi_trait,bt]")


def test_axis_asset_key_segment_uses_label_or_name() -> None:
    assert (
        Axis(
            "trait_count", values=("single",), tools=("wgr",), label="trait"
        ).asset_key_segment("single")
        == "single_trait"
    )
    assert (
        Axis("trait_suite", values=("bt",), tools=("wgr",), label="").asset_key_segment(
            "bt"
        )
        == "bt"
    )
    assert (
        Axis("trait_count", values=("single",), tools=("wgr",)).asset_key_segment(
            "single"
        )
        == "single_trait_count"
    )


def test_dual_branch_expansion_disambiguates_duplicate_tools(
    sample_dataset_refs: dict[str, DatasetRef],
) -> None:
    case = CaseDefinition.from_strategies(
        name="dual_branch",
        strategies=(
            ConvertInvocationStrategy(),
            WgrInvocationStrategy(
                execution_label="loco_a",
                tool_emits=(OutputSpec("loco_offsets_a", "loco_offsets"),),
            ),
            WgrInvocationStrategy(
                execution_label="loco_b",
                tool_emits=(OutputSpec("loco_offsets_b", "loco_offsets"),),
            ),
            GwasInvocationStrategy(
                execution_label="gwas_a",
                tool_inputs={**gwas_inputs(), "offsets": "@loco_offsets_a"},
                tool_emits=(OutputSpec("gwas_results_a", "gwas_results"),),
            ),
            GwasInvocationStrategy(
                execution_label="gwas_b",
                tool_inputs={**gwas_inputs(), "offsets": "@loco_offsets_b"},
                tool_emits=(OutputSpec("gwas_results_b", "gwas_results"),),
            ),
        ),
        datasets=sample_dataset_refs,
        grid=Grid(
            axes=(
                Axis("trait", values=("single",), tools=("wgr", "gwas"), label="trait"),
            ),
        ),
    )
    expanded = case.expand_test_case()

    wgr_assets = [asset for asset in expanded.assets if asset.tool == "wgr"]
    gwas_assets = [asset for asset in expanded.assets if asset.tool == "gwas"]
    assert len(wgr_assets) == 2
    assert len(gwas_assets) == 2

    wgr_keys = {asset.asset_key for asset in wgr_assets}
    assert wgr_keys == {
        "dual_branch/wgr:loco_a[single_trait]",
        "dual_branch/wgr:loco_b[single_trait]",
    }

    gwas_by_label = {
        asset.tool_execution.config["execution_label"]: asset for asset in gwas_assets
    }
    assert gwas_by_label["gwas_a"].upstream_keys["offsets"] == (
        "dual_branch/wgr:loco_a[single_trait]"
    )
    assert gwas_by_label["gwas_b"].upstream_keys["offsets"] == (
        "dual_branch/wgr:loco_b[single_trait]"
    )


def test_axis_rejects_out_of_declared_subset_value() -> None:
    axis = Axis("trait_count", values=("single", "multi"), tools=("wgr",))
    with pytest.raises(AxisValueError, match="outside the declared subset"):
        axis.validate_value("triplet")


def test_grid_rejects_exclusion_with_unknown_axis() -> None:
    axis = Axis("trait_count", values=("single", "multi"), tools=("wgr",))
    with pytest.raises(ValueError, match="unknown axis"):
        Grid(axes=(axis,), exclude=({"missing_axis": "single"},))


def test_grid_rejects_exclusion_with_undeclared_axis_value() -> None:
    axis = Axis("trait_count", values=("single", "multi"), tools=("wgr",))
    with pytest.raises(AxisValueError, match="outside the declared subset"):
        Grid(axes=(axis,), exclude=({"trait_count": "triplet"},))


def test_case_without_grid_expands_one_asset_per_tool() -> None:
    case = CaseDefinition(
        name="smoke",
        datasets={"genetic": DatasetRef.parse("fixture@v1")},
        tool_executions=(
            ToolExecution(
                tool="convert",
                inputs={"genetic": "$genetic"},
                emits=(OutputSpec("roar_dataset"),),
            ),
            ToolExecution(
                tool="gwas",
                inputs={"roar": "@roar_dataset"},
                emits=(OutputSpec("gwas_results"),),
            ),
        ),
    )
    expanded = case.expand_test_case()
    assert [asset.tool for asset in expanded.assets] == ["convert", "gwas"]
    assert expanded.assets[1].upstream_keys["roar"] == "smoke/convert"
