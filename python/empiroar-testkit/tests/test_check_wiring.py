"""Tests for output-type resolution and also_consumes Dagster wiring."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import dagster as dg


from empiroar.results import GwasResults
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.checks.policy import resolve_default_check_specs
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.primitives import (
    Axis,
    CheckSpec,
    DatasetRef,
    Grid,
    OutputSpec,
    TestCase,
    resolved_output_key,
    ToolExecution,
    resolve_peer_emit_asset_key,
)
from empiroar.testkit.core.run_metadata import write_tool_runs_marker
from empiroar.testkit.core.value_objects import CheckResult
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
    baseline_record_from_handle,
)
from empiroar.testkit.dagster.checks import (
    _execute_assessment,
    _load_baseline_reader,
)
from empiroar.testkit.dagster.component import (
    _build_case_definitions,
    _emit_specs_for_expanded,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from gwas_raw_asset import GWAS_ASSET_KEY


class _PeerPresenceCheck(CheckModel):
    peer_output: str = "loco_offsets"
    output_key: str = "gwas_results_a"
    name: str = "requires_peer"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "gwas_results"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        if self.peer_output not in ctx.outputs:
            return CheckResult.fail(
                details={"error": f"missing peer {self.peer_output!r}"},
            )
        return CheckResult.success()


@dataclass
class _StubReader:
    output_path: str
    metadata: object | None = None


def _mini_case_with_alias_and_peer() -> TestCase:
    return TestCase(
        name="alias-peer",
        datasets={"genetic": DatasetRef.parse("fixture@v1")},
        grid=Grid(
            axes=(
                Axis(
                    "trait_count",
                    values=("single",),
                    tools=("wgr", "gwas"),
                    label="trait",
                ),
            ),
        ),
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
            ToolExecution(
                tool="gwas",
                inputs={"offsets": "@loco_offsets"},
                emits=(OutputSpec("gwas_results_a", "gwas_results"),),
            ),
        ),
        checks=(
            CheckSpec(
                name="requires_peer",
                check=_PeerPresenceCheck(),
                kind="assessment",
                primary_output="gwas_results_a",
                also_consumes=("loco_offsets",),
            ),
        ),
    )


def test_resolve_default_check_specs_preserves_aliased_emit_name() -> None:
    specs = resolve_default_check_specs(
        OutputSpec(name="gwas_results_a", output_type="gwas_results")
    )
    assert {spec.name for spec in specs} == {"pvalues_align", "perf_within_baseline"}
    for spec in specs:
        assert spec.primary_output == "gwas_results_a"
        assert resolved_output_key(spec.check, spec.primary_output) == "gwas_results_a"


def test_output_spec_effective_output_type_uses_declared_type() -> None:
    emit_spec = OutputSpec("gwas_results_a", "gwas_results")
    assert emit_spec.effective_output_type() == "gwas_results"


def test_resolve_peer_emit_asset_key_aligns_on_shared_axes() -> None:
    case = _mini_case_with_alias_and_peer()
    expanded = case.expand_test_case()
    emit_specs = _emit_specs_for_expanded(expanded)
    assert emit_specs["gwas_results_a"].effective_output_type() == "gwas_results"

    gwas_asset = next(asset for asset in expanded.assets if asset.tool == "gwas")
    peer_key = resolve_peer_emit_asset_key(
        expanded,
        "loco_offsets",
        relative_to=gwas_asset,
    )
    assert peer_key == "alias-peer/wgr[single_trait]"


def test_load_baseline_reader_uses_output_type(
    iter1_gwas_fixture: Path,
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline"
    shutil.copytree(iter1_gwas_fixture, baseline)
    reader = _load_baseline_reader(
        baseline_record_from_handle(
            asset_key="gwas",
            env_class=EnvironmentClass.from_agreed_output(
                GwasResults.from_path(str(baseline))
            ).name,
            build_profile="dev",
            kind="correctness",
            blessed_run_id="baseline",
            output_handle=str(baseline),
        ),
        "gwas_results",
    )
    assert reader is not None
    assert isinstance(reader, GwasResults)


def test_execute_assessment_with_aliased_primary_output_loads_baseline(
    iter1_gwas_fixture: Path,
    tmp_path: Path,
) -> None:
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    shutil.copytree(iter1_gwas_fixture, current)
    shutil.copytree(iter1_gwas_fixture, baseline)
    write_tool_runs_marker(current, ("run001", "run002"))

    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    env_class = EnvironmentClass.from_agreed_output(
        GwasResults.from_path(str(baseline))
    ).name
    baseline_registry.promote(
        baseline_record_from_handle(
            asset_key="gwas",
            env_class=env_class,
            build_profile="dev",
            kind="correctness",
            blessed_run_id="baseline",
            output_handle=str(baseline),
        )
    )

    result = _execute_assessment(
        cast(dg.AssetCheckExecutionContext, _FakeCheckContext()),
        EmpiroarToolResource(mechanism="pyo3", build_profile="dev"),
        baseline_registry=baseline_registry,
        history_store=history_store,
        primary=OutputHandle(
            root_dir=str(current),
            output_type="gwas_results",
            run_id="current",
            tool="gwas",
        ),
        spec=CheckSpec(
            name="pvalues_align",
            check=PValueConcordance(output_key="gwas_results_a"),
            kind="assessment",
            primary_output="gwas_results_a",
            compare_to_baseline=True,
        ),
        asset_key=GWAS_ASSET_KEY,
        primary_output_type="gwas_results",
        peer_outputs={},
    )
    assert result.passed is True


def test_build_defs_wires_also_consumes_additional_ins() -> None:
    expanded = _mini_case_with_alias_and_peer().expand_test_case()
    _, checks, _ = _build_case_definitions(expanded)
    peer_check = next(
        check
        for check in checks
        if dg.AssetCheckKey(
            dg.AssetKey(["alias_peer", "gwas_single_trait"]),
            "requires_peer",
        )
        in check.check_keys
    )
    node_def = peer_check.node_def
    input_names = {name for name in node_def.input_dict}
    assert "loco_offsets" in input_names


def test_execute_assessment_populates_also_consumes_outputs(tmp_path: Path) -> None:
    """Exercise peer wiring without inheriting a previous run's Delta history.

    Args:
        tmp_path: Fresh history roots, because assessment execution persists
            a check record even though the output readers here are stubs.
    """
    result = _execute_assessment(
        cast(dg.AssetCheckExecutionContext, _FakeCheckContext()),
        EmpiroarToolResource(mechanism="pyo3", build_profile="dev"),
        baseline_registry=DeltaBaselineRegistry(
            history_store=DeltaHistoryStore(root=str(tmp_path / "baseline-history"))
        ),
        history_store=DeltaHistoryStore(root=str(tmp_path / "history")),
        primary=_StubReader("/tmp/current"),
        spec=CheckSpec(
            name="requires_peer",
            check=_PeerPresenceCheck(),
            kind="assessment",
            primary_output="gwas_results_a",
            also_consumes=("loco_offsets",),
        ),
        asset_key=dg.AssetKey(["alias_peer", "gwas_single_trait"]),
        primary_output_type="gwas_results",
        peer_outputs={"loco_offsets": _StubReader("/tmp/peer")},
    )
    assert result.passed is True


class _FakeCheckContext:
    class _Run:
        run_id = "check-run"

    run = _Run()
