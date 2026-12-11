"""Tests for testkit promote command and promote→rerun check binding."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import dagster as dg
from empiroar.testkit.dagster.runtime_config import TestkitRuntime
import polars as pl
import pytest


from empiroar.results import GwasResults
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.primitives import (
    OutputSpec,
    TestCase,
    ToolExecution,
)
from empiroar.testkit.core.history_schemas import BASELINES_TABLE
from empiroar.testkit.core.interfaces import CheckResultRecord, OutputHandleRecord
from empiroar.testkit.dagster.addressing import (
    OutputAddressing,
    is_output_retained,
)
from empiroar.testkit.dagster.baseline import DeltaBaselineRegistry
from empiroar.testkit.dagster.checks import (
    BLESSED_CORRECTNESS_BASELINE_KEY,
    BLESSED_PERFORMANCE_BASELINE_KEY,
)
from empiroar.testkit.cli.main import main as cli_main
from empiroar.testkit.dagster.component import (
    TestkitComponent,
    asset_key_from_string,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.promote import (
    PromoteRequest,
    baseline_kinds_for_output_type,
    promote_baseline,
    promote_run_tool_executions,
    resolve_output_type_from_definitions,
)
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from empiroar.testkit.dagster.runner import RunOutcome, materializable_assets
from fixture_run_metadata import collapse_to_single_sidecar


def _env_class_name(root: Path) -> str:
    return EnvironmentClass.from_agreed_output(GwasResults.from_path(str(root))).name


@dataclass
class FixtureEmpiroarTool:
    fixture_root: Path
    base: EmpiroarToolResource

    def code_version(self):
        return self.base.code_version()

    def run(
        self,
        exe: ToolExecution,
        out_dir: str,
        strategy: object,
        context: dg.AssetExecutionContext | None = None,
        config_builders: object = None,
    ) -> RunRef:
        del context, exe, strategy, config_builders
        dest = Path(out_dir)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.fixture_root, dest)
        run_id = collapse_to_single_sidecar(dest, run_id=dest.name)
        code_version = self.code_version()
        return RunRef(
            run_id=run_id,
            output_path=str(dest),
            code_version=code_version,
            tool="gwas",
        )


def _single_gwas_case() -> TestCase:
    return TestCase(
        name="promote-gwas",
        labels={"suite": "promote"},
        tool_executions=(
            ToolExecution(
                tool="gwas",
                inputs={},
                emits=(OutputSpec("gwas_results", "gwas_results"),),
            ),
        ),
        checks=(),
    )


def _fixture_resources(
    testkit_runtime: TestkitRuntime,
    *,
    fixture_root: Path,
    build_profile: str = "dev",
) -> dict[str, Any]:
    resources = dict(testkit_runtime.resources)
    resources["empiroar_tool"] = FixtureEmpiroarTool(
        fixture_root=fixture_root,
        base=EmpiroarToolResource(mechanism="pyo3", build_profile=build_profile),
    )
    return resources


def _check_evaluation(
    result: dg.ExecuteInProcessResult,
    check_name: str,
) -> dg.AssetCheckEvaluation:
    for event in result.all_events:
        if event.event_type_value != "ASSET_CHECK_EVALUATION":
            continue
        data = event.event_specific_data
        if isinstance(data, dg.AssetCheckEvaluation) and data.check_name == check_name:
            return data
    raise AssertionError(f"no asset check evaluation for {check_name!r}")


def test_promote_writes_baselines_row_with_provenance(
    iter1_gwas_fixture: Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    tool_assets = list(built.assets or [])
    materialize_result = dg.materialize(
        materializable_assets(tool_assets), resources=resources
    )
    assert materialize_result.success
    run_id = materialize_result.run_id
    assert run_id is not None

    asset_key = "promote_gwas/gwas"
    promote_result = promote_baseline(
        PromoteRequest(
            asset_key=asset_key,
            kind="correctness",
            run_id=run_id,
            output_type="gwas_results",
        ),
        baseline_registry=cast(DeltaBaselineRegistry, resources["baseline_registry"]),
        output_addressing=cast(OutputAddressing, resources["output_addressing"]),
        history_store=cast(DeltaHistoryStore, resources["history_store"]),
    )
    assert is_output_retained(promote_result.output_handle)

    baselines = pl.read_delta(
        str(
            cast(DeltaHistoryStore, resources["history_store"]).table_path(
                BASELINES_TABLE.name
            )
        )
    )
    assert baselines.height == 1
    row = baselines.row(0, named=True)
    assert row["asset_key"] == asset_key
    assert row["kind"] == "correctness"
    assert row["blessed_run_id"] == run_id
    assert row["env_class"] == _env_class_name(iter1_gwas_fixture)
    assert row["build_profile"] == "dev"
    assert row["output_handle"] == promote_result.output_handle


def test_component_emits_correctness_and_perf_checks(
    testkit_runtime: TestkitRuntime,
) -> None:
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    check_keys = {
        check_key
        for check in built.asset_checks or []
        for check_key in check.check_keys
    }
    asset_key = asset_key_from_string("promote-gwas/gwas")
    assert dg.AssetCheckKey(asset_key, "pvalues_align") in check_keys
    assert dg.AssetCheckKey(asset_key, "perf_within_baseline") in check_keys


def test_promote_then_subsequent_run_pass_fail_skip(
    iter1_gwas_fixture: Path,
    tmp_path: Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    tool_assets = list(built.assets or [])
    checks = list(built.asset_checks or [])
    asset_key = asset_key_from_string("promote-gwas/gwas")
    env_class = _env_class_name(iter1_gwas_fixture)

    first = dg.materialize(materializable_assets(tool_assets), resources=resources)
    assert first.success
    run_id = first.run_id
    assert run_id is not None

    before_promote = dg.materialize(
        materializable_assets(tool_assets + checks), resources=resources
    )
    assert before_promote.success
    pvalues_before = _check_evaluation(before_promote, "pvalues_align")
    perf_before = _check_evaluation(before_promote, "perf_within_baseline")
    assert pvalues_before.passed is True
    assert perf_before.passed is True
    assert pvalues_before.description == "no baseline"
    assert perf_before.description == "no baseline"

    baseline_registry = cast(DeltaBaselineRegistry, resources["baseline_registry"])
    addressing = cast(OutputAddressing, resources["output_addressing"])
    history_store = cast(DeltaHistoryStore, resources["history_store"])
    storage_asset_key = "promote_gwas/gwas"

    promote_baseline(
        PromoteRequest(
            asset_key=storage_asset_key,
            kind="correctness",
            run_id=run_id,
            output_type="gwas_results",
        ),
        baseline_registry=baseline_registry,
        output_addressing=addressing,
        history_store=history_store,
    )
    promote_baseline(
        PromoteRequest(
            asset_key=storage_asset_key,
            kind="performance",
            run_id=run_id,
            output_type="gwas_results",
        ),
        baseline_registry=baseline_registry,
        output_addressing=addressing,
        history_store=history_store,
    )

    pass_result = dg.materialize(
        materializable_assets(tool_assets + checks), resources=resources
    )
    assert pass_result.success
    assert _check_evaluation(pass_result, "pvalues_align").passed is True
    assert _check_evaluation(pass_result, "perf_within_baseline").passed is True

    materialization = _asset_materialization(pass_result, asset_key)
    assert BLESSED_CORRECTNESS_BASELINE_KEY in materialization.metadata
    assert BLESSED_PERFORMANCE_BASELINE_KEY in materialization.metadata
    blessed = json.loads(
        materialization.metadata[BLESSED_CORRECTNESS_BASELINE_KEY].value  # type: ignore[union-attr]
    )
    assert blessed["blessed_run_id"] == run_id
    assert blessed["env_class"] == env_class

    fail_tool = cast(FixtureEmpiroarTool, resources["empiroar_tool"])
    perturbed_root = tmp_path / "perturbed"
    shutil.copytree(iter1_gwas_fixture, perturbed_root)
    _perturb_p_values(perturbed_root, delta=0.01)
    fail_tool.fixture_root = perturbed_root

    fail_result = dg.materialize(
        materializable_assets(tool_assets + checks), resources=resources
    )
    assert fail_result.success
    assert _check_evaluation(fail_result, "pvalues_align").passed is False
    assert _check_evaluation(fail_result, "perf_within_baseline").passed is True


def test_baseline_kinds_for_output_type() -> None:
    assert baseline_kinds_for_output_type("gwas_results") == (
        "correctness",
        "performance",
    )
    assert baseline_kinds_for_output_type("loco_offsets") == ("performance",)
    assert baseline_kinds_for_output_type("unknown_output") == ()


def test_resolve_output_type_from_definitions_requires_metadata(
    testkit_runtime: TestkitRuntime,
) -> None:
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    assert (
        resolve_output_type_from_definitions(built, "promote_gwas/gwas")
        == "gwas_results"
    )

    @dg.asset(key="missing_output_type")
    def _asset_without_output_type() -> None:
        return None

    defs = dg.Definitions(assets=[_asset_without_output_type])
    with pytest.raises(ValueError, match="missing output_type"):
        resolve_output_type_from_definitions(defs, "missing_output_type")

    with pytest.raises(ValueError, match="asset not found"):
        resolve_output_type_from_definitions(built, "does_not_exist/gwas")


def test_promote_run_tool_executions_promotes_all_default_kinds(
    iter1_gwas_fixture: Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    tool_assets = list(built.assets or [])
    materialize_result = dg.materialize(
        materializable_assets(tool_assets), resources=resources
    )
    assert materialize_result.success
    run_id = materialize_result.run_id
    assert run_id is not None

    outcome = promote_run_tool_executions(
        run_id,
        definitions=built,
        baseline_registry=cast(DeltaBaselineRegistry, resources["baseline_registry"]),
        output_addressing=cast(OutputAddressing, resources["output_addressing"]),
        history_store=cast(DeltaHistoryStore, resources["history_store"]),
    )
    assert outcome.tool_execution_count == 1
    assert outcome.skipped == ()
    assert len(outcome.promoted) == 2
    kinds = {result.baseline.kind for result in outcome.promoted}
    assert kinds == {"correctness", "performance"}

    baselines = pl.read_delta(
        str(
            cast(DeltaHistoryStore, resources["history_store"]).table_path(
                BASELINES_TABLE.name
            )
        )
    )
    assert baselines.height == 2


def test_promote_run_classifies_non_promotable_tool_execution(
    testkit_runtime: TestkitRuntime,
) -> None:
    run_id = "convert-only-run"
    testkit_runtime.history.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="convert_asset",
            case_id="convert-only",
            tool="convert",
            config_hash="config",
            commit="abc123",
            tool_version="1.0",
            build_profile="ci",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="cli",
            output_handle=f"/outputs/convert_asset/{run_id}",
        ),
        [],
    )

    @dg.asset(key="convert_asset", metadata={"output_type": "roar"})
    def convert_asset() -> None:
        return None

    outcome = promote_run_tool_executions(
        run_id,
        definitions=dg.Definitions(assets=[convert_asset]),
        baseline_registry=testkit_runtime.baseline_registry,
        output_addressing=testkit_runtime.addressing,
        history_store=testkit_runtime.history,
    )

    assert outcome.tool_execution_count == 1
    assert outcome.promoted == ()
    assert len(outcome.skipped) == 1
    assert outcome.skipped[0].asset_key == "convert_asset"
    assert outcome.skipped[0].output_type == "roar"
    assert outcome.skipped[0].reason == "no default baseline kinds"


def test_promote_run_reports_skipped_executions_in_mixed_run(
    iter1_gwas_fixture: Path,
    testkit_runtime: TestkitRuntime,
) -> None:
    resources = _fixture_resources(
        testkit_runtime, fixture_root=iter1_gwas_fixture, build_profile="ci"
    )
    built = TestkitComponent.from_test_cases(
        [_single_gwas_case()], testkit_runtime
    ).build()
    materialized = dg.materialize(
        materializable_assets(list(built.assets or [])), resources=resources
    )
    assert materialized.success
    run_id = materialized.run_id
    assert run_id is not None
    history = cast(DeltaHistoryStore, resources["history_store"])
    history.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="convert_asset",
            case_id="mixed",
            tool="convert",
            config_hash="config",
            commit="abc123",
            tool_version="1.0",
            build_profile="ci",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="cli",
            output_handle=f"/outputs/convert_asset/{run_id}",
        ),
        [],
    )

    @dg.asset(key="convert_asset", metadata={"output_type": "roar"})
    def convert_asset() -> None:
        return None

    definitions = dg.Definitions(assets=[*(built.assets or []), convert_asset])
    outcome = promote_run_tool_executions(
        run_id,
        definitions=definitions,
        baseline_registry=cast(DeltaBaselineRegistry, resources["baseline_registry"]),
        output_addressing=cast(OutputAddressing, resources["output_addressing"]),
        history_store=history,
    )

    assert outcome.tool_execution_count == 2
    assert {result.baseline.kind for result in outcome.promoted} == {
        "correctness",
        "performance",
    }
    assert {result.baseline.build_profile for result in outcome.promoted} == {"ci"}
    assert [(item.asset_key, item.output_type) for item in outcome.skipped] == [
        ("convert_asset", "roar")
    ]


def test_cli_run_promote_json(
    iter1_gwas_fixture: Path,
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    materialize_result = dg.materialize(
        materializable_assets(list(built.assets or [])),
        resources=resources,
    )
    assert materialize_result.success
    run_id = materialize_result.run_id
    assert run_id is not None

    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT",
        str(cast(OutputAddressing, resources["output_addressing"]).storage_root),
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT",
        str(cast(DeltaHistoryStore, resources["history_store"]).root),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions",
        lambda _module: built,
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=True,
            run_id=run_id,
            command=["materialize"],
        ),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 1,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            "promote_defs",
            "--select",
            "promote_gwas/gwas",
            "--promote",
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == run_id
    assert len(payload["promoted"]) == 2
    promoted_kinds = {entry["kind"] for entry in payload["promoted"]}
    assert promoted_kinds == {"correctness", "performance"}


def test_cli_run_promote_skips_when_overall_fail(
    iter1_gwas_fixture: Path,
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    materialize_result = dg.materialize(
        materializable_assets(list(built.assets or [])),
        resources=resources,
    )
    assert materialize_result.success
    run_id = materialize_result.run_id
    assert run_id is not None

    history_store = cast(DeltaHistoryStore, resources["history_store"])
    history_store.record_check(
        CheckResultRecord(
            run_id=run_id,
            check_key="pvalues_align",
            asset_key="promote_gwas/gwas",
            assessment="fail",
            skip_reason=None,
            metric_names=(),
            artifact_names=(),
            baseline_ref=None,
        )
    )

    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT",
        str(cast(OutputAddressing, resources["output_addressing"]).storage_root),
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT",
        str(history_store.root),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions",
        lambda _module: built,
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=True,
            run_id=run_id,
            command=["materialize"],
        ),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 1,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            "promote_defs",
            "--select",
            "promote_gwas/gwas",
            "--promote",
            "--json",
        ]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["overall"] == "FAIL"
    assert payload["promoted"] == []
    assert payload["promote_warning"] is not None
    assert "FAIL" in payload["promote_warning"]


def test_cli_run_promote_warns_when_no_tool_executions(
    iter1_gwas_fixture: Path,
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    run_id = "run-without-history-rows"

    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT",
        str(cast(OutputAddressing, resources["output_addressing"]).storage_root),
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT",
        str(cast(DeltaHistoryStore, resources["history_store"]).root),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions",
        lambda _module: built,
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=True,
            run_id=run_id,
            command=["materialize"],
        ),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 1,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            "promote_defs",
            "--select",
            "promote_gwas/gwas",
            "--promote",
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["promoted"] == []
    assert payload["promote_warning"] is not None
    assert run_id in payload["promote_warning"]
    assert "no tool executions" in payload["promote_warning"]


def test_cli_run_promote_reports_non_promotable_tool_executions(
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = "convert-only-run"
    testkit_runtime.history.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="convert_asset",
            case_id="convert-only",
            tool="convert",
            config_hash="config",
            commit="abc123",
            tool_version="1.0",
            build_profile="ci",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="cli",
            output_handle=f"/outputs/convert_asset/{run_id}",
        ),
        [],
    )

    @dg.asset(key="convert_asset", metadata={"output_type": "roar"})
    def convert_asset() -> None:
        return None

    definitions = dg.Definitions(assets=[convert_asset])
    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT", str(testkit_runtime.addressing.storage_root)
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT", str(testkit_runtime.history.root)
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions", lambda _module: definitions
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=True,
            run_id=run_id,
            command=["materialize"],
        ),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 1,
    )

    assert cli_main(["run", "--module", "convert_defs", "--promote", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["promoted"] == []
    assert "no default baseline kinds" in payload["promote_warning"]
    assert "no tool executions" not in payload["promote_warning"]


def test_cli_promote_json(
    iter1_gwas_fixture: Path,
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
) -> None:
    resources = _fixture_resources(testkit_runtime, fixture_root=iter1_gwas_fixture)
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    result = dg.materialize(
        materializable_assets(list(built.assets or [])),
        resources=resources,
    )
    assert result.success
    run_id = result.run_id
    assert run_id is not None

    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT",
        str(cast(OutputAddressing, resources["output_addressing"]).storage_root),
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT",
        str(cast(DeltaHistoryStore, resources["history_store"]).root),
    )

    exit_code = cli_main(
        [
            "promote",
            "--asset",
            "promote_gwas/gwas",
            "--kind",
            "correctness",
            "--run",
            run_id,
            "--json",
        ]
    )
    assert exit_code == 0


def test_cli_promote_run_promotes_outputs_from_failing_run(
    iter1_gwas_fixture: Path,
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resources = _fixture_resources(
        testkit_runtime, fixture_root=iter1_gwas_fixture, build_profile="ci"
    )
    component = TestkitComponent.from_test_cases([_single_gwas_case()], testkit_runtime)
    built = component.build()
    result = dg.materialize(
        materializable_assets(list(built.assets or [])), resources=resources
    )
    assert result.success
    run_id = result.run_id
    assert run_id is not None
    history_store = cast(DeltaHistoryStore, resources["history_store"])
    history_store.record_check(
        CheckResultRecord(
            run_id=run_id,
            check_key="pvalues_align",
            asset_key="promote_gwas/gwas",
            assessment="fail",
            skip_reason=None,
            metric_names=(),
            artifact_names=(),
            baseline_ref=None,
        )
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT",
        str(cast(OutputAddressing, resources["output_addressing"]).storage_root),
    )
    monkeypatch.setenv("TESTKIT_PATHS__HISTORY_STORE_ROOT", str(history_store.root))
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions", lambda _module: built
    )

    exit_code = cli_main(
        ["promote-run", "--run", run_id, "--module", "promote_defs", "--json"]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == run_id
    assert payload["promoted_count"] == 2
    assert {entry["kind"] for entry in payload["promoted"]} == {
        "correctness",
        "performance",
    }
    assert payload["tool_execution_count"] == 1
    assert payload["skipped_count"] == 0
    assert payload["skipped"] == []
    assert {entry["build_profile"] for entry in payload["promoted"]} == {"ci"}
    assert {entry["env_class"] for entry in payload["promoted"]} == {
        _env_class_name(iter1_gwas_fixture)
    }


def test_cli_promote_run_reports_missing_tool_executions(
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT", str(testkit_runtime.addressing.storage_root)
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT", str(testkit_runtime.history.root)
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions",
        lambda _module: dg.Definitions(),
    )

    exit_code = cli_main(
        ["promote-run", "--run", "missing-run", "--module", "empty", "--json"]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "run_id": "missing-run",
        "tool_execution_count": 0,
        "promoted_count": 0,
        "promoted": [],
        "skipped_count": 0,
        "skipped": [],
        "warning": "no tool executions were found for run 'missing-run'",
    }


def test_cli_promote_run_reports_valid_non_promotable_run(
    monkeypatch: pytest.MonkeyPatch,
    testkit_runtime: TestkitRuntime,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = "convert-only-run"
    testkit_runtime.history.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="convert_asset",
            case_id="convert-only",
            tool="convert",
            config_hash="config",
            commit="abc123",
            tool_version="1.0",
            build_profile="ci",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="cli",
            output_handle=f"/outputs/convert_asset/{run_id}",
        ),
        [],
    )

    @dg.asset(key="convert_asset", metadata={"output_type": "roar"})
    def convert_asset() -> None:
        return None

    monkeypatch.setenv(
        "TESTKIT_PATHS__STORAGE_ROOT", str(testkit_runtime.addressing.storage_root)
    )
    monkeypatch.setenv(
        "TESTKIT_PATHS__HISTORY_STORE_ROOT", str(testkit_runtime.history.root)
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands._load_definitions",
        lambda _module: dg.Definitions(assets=[convert_asset]),
    )

    assert cli_main(["promote-run", "--run", run_id, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["tool_execution_count"] == 1
    assert payload["promoted_count"] == 0
    assert payload["skipped"] == [
        {
            "asset_key": "convert_asset",
            "output_type": "roar",
            "reason": "no default baseline kinds",
        }
    ]
    assert payload["warning"] is None

    assert cli_main(["promote-run", "--run", run_id]) == 0
    captured = capsys.readouterr()
    assert "promoted 0 baseline(s)" in captured.out
    assert "skipped convert_asset (roar): no default baseline kinds" in captured.err


def _asset_materialization(
    result: dg.ExecuteInProcessResult,
    asset_key: dg.AssetKey,
) -> dg.AssetMaterialization:
    for event in reversed(result.all_events):
        if event.event_type_value != "ASSET_MATERIALIZATION":
            continue
        data = event.event_specific_data
        materialization = getattr(data, "materialization", None)
        if not isinstance(materialization, dg.AssetMaterialization):
            continue
        if materialization.asset_key == asset_key:
            return materialization
    raise AssertionError(f"no materialization for {asset_key}")


def _perturb_p_values(root: Path, *, delta: float) -> None:
    for parquet_path in root.rglob("*.parquet"):
        df = pl.read_parquet(parquet_path)
        if "p_value" not in df.columns:
            continue
        df = df.with_columns((pl.col("p_value") + delta).alias("p_value"))
        df.write_parquet(parquet_path)
