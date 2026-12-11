"""Tests for TestkitComponent config parity and multi-tool wiring."""

from __future__ import annotations

import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import dagster as dg
import pytest
import yaml
from empiroar.results import GwasResults


from sample_strategies import (
    ConvertInvocationStrategy,
    GwasInvocationStrategy,
    WgrInvocationStrategy,
    gwas_inputs,
)
from fixture_run_metadata import FAST_RUN, SLOW_RUN, write_multi_run_sidecars
from empiroar.testkit.core.checks.base import OutputReader
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import BaselineRecord, OutputHandle
from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.primitives import (
    Axis,
    CheckSpec,
    DatasetRef,
    Grid,
    OutputSpec,
    TestCase,
    ToolExecution,
)
from empiroar.testkit.core.strategy_registry import InvocationStrategyNotFoundError
from empiroar.testkit.core.run_metadata import write_tool_runs_marker
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
    baseline_record_from_handle,
)
from empiroar.testkit.dagster.capture import failure_hook_placeholder
from empiroar.testkit.dagster.checks import (
    _execute_assessment,
    _load_baseline_reader,
    assessment_check,
)
from empiroar.testkit.core.case_config import (
    CaseConfig,
    GridConfig,
    ToolExecutionConfigFull,
    ToolExecutionConfigStrategyRef,
    _parse_tool_execution_entry,
    case_config_from_yaml_document,
)
from empiroar.testkit.dagster.component import (
    TestkitComponent,
    _assert_inputs_resolved,
    _consumed_outputs_for_check,
    _emit_specs_for_expanded,
    _env_class_for_tool_runs,
    asset_key_from_string,
    case_to_component_yaml_document,
)
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.io import OutputIOManager
from empiroar.testkit.dagster.resources import (
    DatasetEntryConfig,
    DatasetRegistryResource,
    EmpiroarToolResource,
)
from empiroar.testkit.dagster.runner import materializable_assets
from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from empiroar.testkit.settings import CatalogSettings, TestkitSettings
from empiroar.testkit.plugins import TestkitPlugins, resolve_plugins


def _sample_plugins() -> TestkitPlugins:
    return resolve_plugins(
        TestkitSettings.model_validate(
            {
                "providers": {
                    "strategies": ["sample_strategies"],
                    "gwas_config_builders": {
                        "sample_pipeline": "sample_config:build_pipeline_gwas_config"
                    },
                }
            }
        )
    )


@dataclass
class StubReader:
    output_path: str
    metadata: Any | None = None


class _RecordingEmpiroarTool:
    def __init__(self, base: EmpiroarToolResource) -> None:
        self._base = base
        self.invocations: list[dict[str, Any]] = []

    def code_version(self):
        return self._base.code_version()

    def run(
        self,
        exe: ToolExecution,
        out_dir: str,
        strategy: object,
        context: dg.AssetExecutionContext | None = None,
        config_builders: object = None,
    ) -> RunRef:
        del context, strategy, config_builders
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        code_version = self.code_version()
        self.invocations.append(
            {
                "tool": exe.tool,
                "axis_values": dict(exe.config.get("axis_values", {})),
                "inputs": dict(exe.inputs),
                "out_dir": out_dir,
            }
        )
        return RunRef(
            run_id=f"stub-{exe.tool}-{len(self.invocations)}",
            output_path=out_dir,
            code_version=code_version,
            tool=exe.tool,
        )


class StubOutputIOManager(OutputIOManager):
    def handle_output(self, context: dg.OutputContext, obj: Any) -> None:
        context.add_output_metadata(
            {
                "output_handle": dg.MetadataValue.text(obj.root_dir),
                "output_type": dg.MetadataValue.text(obj.output_type),
                "run_id": dg.MetadataValue.text(obj.run_id),
            }
        )

    def load_input(self, context: dg.InputContext) -> OutputReader:
        upstream = context.upstream_output
        if upstream is None:
            raise ValueError("load_input requires an upstream output")
        asset_key = "/".join(upstream.asset_key.path)
        run_id = upstream.run_id
        path = self.output_addressing.locate(asset_key, run_id)
        return StubReader(output_path=path)


def _mini_multi_tool_case() -> TestCase:
    return TestCase(
        name="mini-gwas-wgr",
        labels={"suite": "mini"},
        datasets={"genetic": DatasetRef.parse("fixture@v1")},
        grid=Grid(
            axes=(
                Axis(
                    "trait_count",
                    values=("single", "multi"),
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
                emits=(OutputSpec("gwas_results", "gwas_results"),),
            ),
        ),
        checks=(
            CheckSpec(
                name="pvalues_align",
                check=PValueConcordance(),
                kind="assessment",
                primary_output="gwas_results",
                compare_to_baseline=False,
            ),
        ),
    )


def _mini_yaml_document() -> str:
    return textwrap.dedent(
        """
        type: empiroar.testkit.dagster.TestkitComponent
        attributes:
          cases:
            - name: mini-gwas-wgr
              labels: {suite: mini}
              datasets:
                genetic: fixture@v1
              grid:
                axes:
                  - name: trait_count
                    values: [single, multi]
                    tools: [wgr, gwas]
                    label: trait
                exclude: []
              tool_executions:
                - tool: wgr
                  inputs: {roar: $genetic}
                  emits: [loco_offsets]
                - tool: gwas
                  inputs: {offsets: "@loco_offsets"}
                  emits: [gwas_results]
              checks:
                - name: pvalues_align
                  kind: assessment
                  primary_output: gwas_results
                  compare_to_baseline: false
                  check: PValueConcordance
                  params: {}
        """
    ).strip()


def test_grid_config_round_trips_grid() -> None:
    grid = Grid(
        axes=(
            Axis(
                name="trait_count",
                values=("single", "multi"),
                tools=("wgr", "gwas"),
            ),
        ),
        exclude=({"trait_count": "single"},),
    )
    assert GridConfig.from_grid(grid).to_grid() == grid


def test_tool_execution_config_round_trips_tool_execution() -> None:
    execution = ToolExecution(
        tool="wgr",
        inputs={"roar": "$genetic"},
        emits=(OutputSpec("loco_offsets", "loco_offsets"),),
        strategy="sample",
        config={"params": {}},
    )
    assert (
        ToolExecutionConfigFull.from_tool_execution(execution).to_tool_execution()
        == execution
    )


def test_programmatic_yaml_case_parity() -> None:
    programmatic = _mini_multi_tool_case()
    document = yaml.safe_load(case_to_component_yaml_document(programmatic))
    yaml_cases = case_config_from_yaml_document(document)
    assert len(yaml_cases) == 1
    from_yaml = (
        yaml_cases[0]
        .resolve_strategy_refs(_sample_plugins().strategies)
        .to_test_case(_sample_plugins().strategies)
    )
    assert from_yaml == programmatic


def _deferred_case_config() -> CaseConfig:
    return CaseConfig(
        name="deferred-component",
        datasets={},
        tool_executions=[
            ToolExecutionConfigFull(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=["loco_offsets"],
            )
        ],
    )


def test_case_config_to_test_case_applies_explicit_defaults() -> None:
    case = _deferred_case_config().to_test_case(
        _sample_plugins().strategies,
        default_input_mapping={"genetic": "fixture@v1"},
    )

    assert case.datasets == {"genetic": DatasetRef.parse("fixture@v1")}


def test_case_config_serialization_preserves_authored_empty_datasets() -> None:
    authored = TestCase(
        name="serialized-deferred",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )
    config = CaseConfig.from_test_case(authored)
    document = yaml.safe_load(case_to_component_yaml_document(authored))

    assert config.datasets == {}
    assert config.model_dump(mode="json")["datasets"] == {}
    assert document["attributes"]["cases"][0]["datasets"] == {}


def test_case_config_partial_explicit_mapping_does_not_receive_defaults() -> None:
    config = CaseConfig(
        name="partial-explicit",
        datasets={"genetic": "genetic@v1"},
        tool_executions=[
            ToolExecutionConfigFull(
                tool="gwas",
                inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
                emits=["gwas_results"],
            )
        ],
    )

    with pytest.raises(ValueError, match="unknown dataset slot 'phenotype'"):
        config.to_test_case(
            _sample_plugins().strategies,
            default_input_mapping={"phenotype": "phenotype@v1"},
        )


def test_direct_component_build_applies_runtime_dataset_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history",
        settings=TestkitSettings(
            catalog=CatalogSettings(default_input_mapping={"genetic": "fixture@v1"})
        ),
    )
    component = TestkitComponent(cases=[_deferred_case_config()], runtime=runtime)
    observed: list[dict[str, DatasetRef]] = []
    original_expand = TestCase.expand_test_case

    def _record_expansion(case: TestCase):
        observed.append(dict(case.datasets))
        return original_expand(case)

    monkeypatch.setattr(TestCase, "expand_test_case", _record_expansion)

    built = component.build(plugins=_sample_plugins())

    assert len(list(built.assets or [])) == 1
    assert observed == [{"genetic": DatasetRef.parse("fixture@v1")}]


def test_direct_component_build_rejects_unresolved_empty_datasets(
    tmp_path: Path,
) -> None:
    runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history",
        settings=TestkitSettings(catalog=None),
    )
    component = TestkitComponent(cases=[_deferred_case_config()], runtime=runtime)

    with pytest.raises(ValueError, match="unknown dataset slot 'genetic'"):
        component.build()


def test_build_defs_emits_assets_checks_and_job(tmp_path: Path) -> None:
    testkit_runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history_store",
    )
    component = TestkitComponent.from_test_cases(
        [_mini_multi_tool_case()], testkit_runtime
    )
    built = component.build()
    asset_keys: set[dg.AssetKey] = set()
    for asset in built.assets or []:
        keys_attr = getattr(asset, "keys", None)
        if keys_attr is not None:
            asset_keys.update(keys_attr)
            continue
        key = getattr(asset, "key", None)
        if isinstance(key, dg.AssetKey):
            asset_keys.add(key)
    check_keys = {
        check_key
        for check in built.asset_checks or []
        for check_key in check.check_keys
    }
    assert asset_key_from_string("mini-gwas-wgr/wgr[single_trait]") in asset_keys
    assert asset_key_from_string("mini-gwas-wgr/wgr[multi_trait]") in asset_keys
    assert asset_key_from_string("mini-gwas-wgr/gwas[single_trait]") in asset_keys
    assert asset_key_from_string("mini-gwas-wgr/gwas[multi_trait]") in asset_keys
    assert (
        dg.AssetCheckKey(
            asset_key_from_string("mini-gwas-wgr/gwas[single_trait]"),
            "pvalues_align",
        )
        in check_keys
    )
    assert (
        dg.AssetCheckKey(
            asset_key_from_string("mini-gwas-wgr/gwas[single_trait]"),
            "perf_within_baseline",
        )
        in check_keys
    )
    assert (
        dg.AssetCheckKey(
            asset_key_from_string("mini-gwas-wgr/gwas[multi_trait]"),
            "pvalues_align",
        )
        in check_keys
    )
    assert (
        dg.AssetCheckKey(
            asset_key_from_string("mini-gwas-wgr/gwas[multi_trait]"),
            "perf_within_baseline",
        )
        in check_keys
    )
    assert dg.AssetKey(["mini_gwas_wgr", "wgr_single_trait"]) in asset_keys
    assert built.jobs is not None
    assert any(job.name == "mini-gwas-wgr_job" for job in built.jobs)
    job = next(job for job in built.jobs if job.name == "mini-gwas-wgr_job")
    hooks = getattr(job, "hooks", None) or set()
    assert failure_hook_placeholder in hooks


def test_multi_tool_shared_upstream_wiring() -> None:
    expanded = _mini_multi_tool_case().expand_test_case()
    gwas_assets = [asset for asset in expanded.assets if asset.tool == "gwas"]
    wgr_assets = [asset for asset in expanded.assets if asset.tool == "wgr"]
    assert len(wgr_assets) == 2
    assert len(gwas_assets) == 2
    for gwas_asset in gwas_assets:
        trait_count = gwas_asset.axis_values["trait_count"]
        expected_wgr = f"mini-gwas-wgr/wgr[{trait_count}_trait]"
        assert gwas_asset.upstream_keys["offsets"] == expected_wgr


def test_multi_tool_materializes_with_shared_upstream(tmp_path: Path) -> None:
    testkit_runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history_store",
    )
    document = yaml.safe_load(_mini_yaml_document())
    cases = case_config_from_yaml_document(document)
    component = TestkitComponent(cases=cases, runtime=testkit_runtime)
    built = component.build()
    storage_root = str(tmp_path / "outputs")
    history_store_root = str(tmp_path / "history_store")
    addressing = OutputAddressing(storage_root=storage_root)
    history_store = DeltaHistoryStore(root=history_store_root)
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    recorder = _RecordingEmpiroarTool(EmpiroarToolResource())
    resources = {
        "empiroar_tool": recorder,
        "dataset_registry": DatasetRegistryResource(
            catalog=[
                DatasetEntryConfig(
                    alias="fixture",
                    version="v1",
                    source="/unused-local-override-source",
                )
            ],
            local_overrides={"fixture@v1": str(tmp_path / "fixture-input")},
        ),
        "output_addressing": addressing,
        "history_store": history_store,
        "baseline_registry": baseline_registry,
        "output_io": StubOutputIOManager(
            output_addressing=addressing,
            history_store=history_store,
        ),
    }
    tool_assets = list(built.assets or [])
    result = dg.materialize(materializable_assets(tool_assets), resources=resources)
    assert result.success

    wgr_calls = [inv for inv in recorder.invocations if inv["tool"] == "wgr"]
    gwas_calls = [inv for inv in recorder.invocations if inv["tool"] == "gwas"]
    assert len(wgr_calls) == 2
    assert len(gwas_calls) == 2

    fixture_path = str(tmp_path / "fixture-input")
    Path(fixture_path).mkdir()
    for call in wgr_calls:
        trait_count = call["axis_values"]["trait_count"]
        assert call["inputs"]["roar"] == fixture_path

    wgr_dirs = {
        call["axis_values"]["trait_count"]: call["out_dir"] for call in wgr_calls
    }
    for call in gwas_calls:
        trait_count = call["axis_values"]["trait_count"]
        assert call["inputs"]["offsets"] == wgr_dirs[trait_count]

    assert result.run_id is not None


def test_unknown_yaml_strategy_raises_at_definition_time() -> None:
    ref = ToolExecutionConfigStrategyRef(tool="gwas", strategy="no_such_strategy")
    with pytest.raises(
        InvocationStrategyNotFoundError,
        match=r"unknown invocation strategy \('gwas', 'no_such_strategy'\)",
    ):
        ref.expand_strategy_ref(_sample_plugins().strategies)


def test_unresolved_upstream_ref_fails_before_invocation() -> None:
    with pytest.raises(
        ValueError,
        match=r"input 'offsets' is unresolved: '@loco_offsets'",
    ):
        _assert_inputs_resolved({"offsets": "@loco_offsets"}, tool="gwas")


def test_unresolved_dataset_ref_fails_before_invocation() -> None:
    with pytest.raises(
        ValueError,
        match=r"input 'roar' is unresolved: '\$genetic'",
    ):
        _assert_inputs_resolved({"roar": "$genetic"}, tool="wgr")


def test_strategy_ref_with_emits_not_parsed_as_full() -> None:
    raw = {
        "tool": "wgr",
        "strategy": "sample",
        "emits": ["loco_offsets_a"],
    }
    parsed = _parse_tool_execution_entry(raw)
    assert isinstance(parsed, ToolExecutionConfigStrategyRef)
    assert parsed.emits == ["loco_offsets_a"]


def test_strategy_ref_emits_override() -> None:
    registry = _sample_plugins().strategies
    ref = ToolExecutionConfigStrategyRef(
        tool="wgr",
        strategy="sample",
        emits=["loco_offsets_a"],
        execution_label="loco_a",
    )
    exe = ref.expand_strategy_ref(registry).to_tool_execution()
    assert exe.emits == (OutputSpec("loco_offsets_a", "loco_offsets"),)
    assert exe.config["execution_label"] == "loco_a"


def test_strategy_ref_inputs_partial_merge() -> None:
    registry = _sample_plugins().strategies
    ref = ToolExecutionConfigStrategyRef(
        tool="gwas",
        strategy="sample",
        inputs={"offsets": "@loco_offsets_a"},
    )
    exe = ref.expand_strategy_ref(registry).to_tool_execution()
    assert exe.inputs["offsets"] == "@loco_offsets_a"
    assert exe.inputs["roar"] == "@roar_dataset"


def test_strategy_ref_config_builder() -> None:
    registry = _sample_plugins().strategies
    ref = ToolExecutionConfigStrategyRef(
        tool="gwas",
        strategy="sample",
        config_builder="sample_pipeline",
    )
    exe = ref.expand_strategy_ref(registry).to_tool_execution()
    assert exe.config["config_builder"] == "sample_pipeline"


def test_yaml_dual_branch_matches_python_dual_branch(
    sample_dataset_refs: dict[str, DatasetRef],
) -> None:
    python_case = TestCase.from_strategies(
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

    yaml_document = textwrap.dedent(
        """
        type: empiroar.testkit.dagster.TestkitComponent
        attributes:
          cases:
            - name: dual_branch
              datasets: {}
              grid:
                axes:
                  - name: trait
                    values: [single]
                    tools: [wgr, gwas]
                    label: trait
                exclude: []
              tool_executions:
                - tool: convert
                  strategy: sample
                - tool: wgr
                  strategy: sample
                  execution_label: loco_a
                  emits: [loco_offsets_a]
                - tool: wgr
                  strategy: sample
                  execution_label: loco_b
                  emits: [loco_offsets_b]
                - tool: gwas
                  strategy: sample
                  execution_label: gwas_a
                  inputs: {offsets: "@loco_offsets_a"}
                  emits: [gwas_results_a]
                - tool: gwas
                  strategy: sample
                  execution_label: gwas_b
                  inputs: {offsets: "@loco_offsets_b"}
                  emits: [gwas_results_b]
              checks: []
        """
    ).strip()
    document = yaml.safe_load(yaml_document)
    document["attributes"]["cases"][0]["datasets"] = {
        name: str(ref) for name, ref in sample_dataset_refs.items()
    }
    yaml_case = case_config_from_yaml_document(document)[0].to_test_case(
        _sample_plugins().strategies
    )
    assert yaml_case.tool_executions == python_case.tool_executions


def test_output_spec_single_arg_materializes_with_output_type(tmp_path: Path) -> None:
    testkit_runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history_store",
    )
    case = TestCase(
        name="single-emit-gwas",
        labels={"suite": "mini"},
        tool_executions=(
            ToolExecution(
                tool="gwas",
                inputs={},
                emits=(OutputSpec("gwas_results"),),
            ),
        ),
    )
    component = TestkitComponent.from_test_cases([case], testkit_runtime)
    built = component.build()
    storage_root = str(tmp_path / "outputs")
    history_store_root = str(tmp_path / "history_store")
    addressing = OutputAddressing(storage_root=storage_root)
    history_store = DeltaHistoryStore(root=history_store_root)
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    recorder = _RecordingEmpiroarTool(EmpiroarToolResource())
    resources = {
        "empiroar_tool": recorder,
        "dataset_registry": DatasetRegistryResource(),
        "output_addressing": addressing,
        "history_store": history_store,
        "baseline_registry": baseline_registry,
        "output_io": StubOutputIOManager(
            output_addressing=addressing,
            history_store=history_store,
        ),
    }
    result = dg.materialize(
        materializable_assets(list(built.assets or [])),
        resources=resources,
    )
    assert result.success
    assert recorder.invocations
    assert case.tool_executions[0].emits[0].effective_output_type() == "gwas_results"


def test_renamed_emit_baseline_check_uses_output_type_reader(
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
            asset_key="case/gwas",
            env_class=env_class,
            build_profile="dev",
            kind="correctness",
            blessed_run_id="blessed",
            output_handle=str(baseline),
        )
    )

    record = BaselineRecord(
        asset_key="case/gwas",
        env_class=env_class,
        build_profile="dev",
        kind="correctness",
        blessed_run_id="blessed",
        output_handle=str(baseline),
        commit="abc",
        invocation_mechanism="pyo3",
        datasets={},
        tolerances={},
        promoted_at="2026-01-01T00:00:00Z",
    )
    reader = _load_baseline_reader(record, "gwas_results")
    assert reader is not None
    assert reader.output_path == str(baseline)

    emit_specs = {"gwas_results_a": OutputSpec("gwas_results_a", "gwas_results")}
    spec = CheckSpec(
        name="pvalues_align",
        check=PValueConcordance(output_key="gwas_results_a"),
        kind="assessment",
        primary_output="gwas_results_a",
        compare_to_baseline=True,
    )
    CheckSpec.validate_check_spec(spec, emit_specs)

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
        spec=spec,
        asset_key=dg.AssetKey(["case", "gwas"]),
        primary_output_type="gwas_results",
    )
    assert result.passed is True


class _FakeCheckContext:
    class _Run:
        run_id = "check-run"

    run = _Run()


def test_also_consumes_wires_peer_asset_inputs() -> None:
    case = _mini_multi_tool_case()
    expanded = case.expand_test_case()
    gwas_asset = next(asset for asset in expanded.assets if asset.tool == "gwas")
    spec = CheckSpec(
        name="peer_perf",
        check=PerfVsBaseline(output_key="loco_offsets"),
        kind="assessment",
        primary_output="gwas_results",
        also_consumes=("loco_offsets",),
    )
    emit_specs = _emit_specs_for_expanded(expanded)
    consumed = _consumed_outputs_for_check(
        expanded,
        spec=spec,
        relative_to=gwas_asset,
        emit_specs=emit_specs,
    )
    assert "loco_offsets" in consumed
    peer_key, peer_type = consumed["loco_offsets"]
    assert peer_type == "loco_offsets"
    assert "wgr" in "/".join(peer_key.path)

    check_def = assessment_check(
        spec,
        asset_key_from_string(gwas_asset.asset_key),
        primary_output_type="gwas_results",
        consumed_outputs=consumed,
    )
    assert (
        dg.AssetCheckKey(
            asset_key_from_string(gwas_asset.asset_key),
            "peer_perf",
        )
        in check_def.check_keys
    )


def _multi_sidecar_gwas_root(
    tmp_path: Path,
    iter1_gwas_fixture: Path,
    *,
    divergent_machines: bool = False,
) -> Path:
    """A GWAS output holding two named run sidecars (one per population)."""
    root = tmp_path / ("divergent" if divergent_machines else "multi")
    shutil.copytree(iter1_gwas_fixture, root)
    write_multi_run_sidecars(root, divergent_machines=divergent_machines)
    return root


def test_env_class_for_tool_runs_agrees_across_multi_call_runs(
    iter1_gwas_fixture: Path,
    tmp_path: Path,
) -> None:
    """A multi-call asset derives one environment class from all its runs.

    The asset performed two runs (FAST_RUN, SLOW_RUN) on the same machine; the
    agreed-records path returns that machine's class rather than picking the
    last run's sidecar, matching how the perf check scopes the same asset's
    metrics. This is the multi-call-aware behavior that replaces naming the
    single ``run_ref.run_id`` (the last call) at materialization time.
    """
    root = _multi_sidecar_gwas_root(tmp_path, iter1_gwas_fixture)
    reader = GwasResults.from_path(str(root))

    env = _env_class_for_tool_runs(
        reader,
        tool_run_ids=(FAST_RUN, SLOW_RUN),
        output_path=str(root),
    )

    assert env is not None
    assert env == EnvironmentClass.from_machine_info(
        reader.metadata.get(FAST_RUN).machine_info
    )


def test_env_class_for_tool_runs_returns_none_when_runs_disagree(
    iter1_gwas_fixture: Path,
    tmp_path: Path,
) -> None:
    """Disagreeing runs skip the annotation rather than fail the materialization.

    Blessed-baseline metadata is an annotation, not a result: when the asset's
    own runs report different machines there is no single environment class to
    attach, so the helper degrades to ``None`` instead of raising. The perf
    check recomputes the class at check time and surfaces the disagreement
    there, so no misattribution is hidden.
    """
    root = _multi_sidecar_gwas_root(
        tmp_path, iter1_gwas_fixture, divergent_machines=True
    )
    reader = GwasResults.from_path(str(root))

    env = _env_class_for_tool_runs(
        reader,
        tool_run_ids=(FAST_RUN, SLOW_RUN),
        output_path=str(root),
    )

    assert env is None


def test_env_class_for_tool_runs_returns_none_when_no_sidecar(
    tmp_path: Path,
) -> None:
    """A named run with no sidecar skips the annotation (MissingRunMetadataError)."""
    root = tmp_path / "empty"
    (root / "metadata").mkdir(parents=True)
    reader = GwasResults.from_path(str(root))

    env = _env_class_for_tool_runs(
        reader,
        tool_run_ids=("no-such-run",),
        output_path=str(root),
    )

    assert env is None


def test_env_class_for_tool_runs_returns_none_for_reader_without_run_metadata(
    tmp_path: Path,
) -> None:
    """An output type without run metadata skips the annotation (TypeError).

    Convert, LD, and roar outputs carry no run-metadata accessor, so selection
    raises ``TypeError``; the annotation is skipped rather than the
    materialization failing over baseline metadata.
    """
    reader = StubReader(output_path=str(tmp_path / "roar"), metadata=object())

    env = _env_class_for_tool_runs(
        reader,
        tool_run_ids=("run-1",),
        output_path=str(tmp_path / "roar"),
    )

    assert env is None


def test_runtime_falls_back_to_the_settings_catalog_when_none_is_passed(
    tmp_path: Path,
) -> None:
    """`catalog=None` must mean "the catalog settings declare", not "no datasets".

    Every CLI entry point calls `build_testkit_runtime` without a catalog, so a
    `None` case that fell through to an empty one would be a total failure, not a
    degraded run: the `dataset_registry` resource would have zero entries, so
    every `DatasetRef` would fail with `unknown dataset catalog entry
    <alias>@<version>` — for aliases the settings define and `build_definitions`
    validates — and no case could run `--in-process` at all.

    Asserted on the resource rather than on the return value, because the resource is
    what a materializing asset actually resolves against.
    """
    settings = TestkitSettings.model_validate(
        {
            "catalog": {
                "datasets": [
                    {
                        "alias": "fixture-a",
                        "version": "v1",
                        "kind": "file",
                        "source": str(tmp_path / "a.txt"),
                    },
                    {
                        "alias": "fixture-b",
                        "version": "v1",
                        "kind": "file",
                        "source": str(tmp_path / "b.txt"),
                    },
                ],
                "default_input_mapping": {"genetic": "fixture-a@v1"},
            }
        }
    )

    runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history",
        settings=settings,
    )

    registry = runtime.resources["dataset_registry"]
    assert isinstance(registry, DatasetRegistryResource)
    aliases = {entry.alias for entry in registry.catalog}
    assert aliases == {"fixture-a", "fixture-b"}


def test_an_explicit_catalog_still_wins_over_the_settings_fallback(
    tmp_path: Path,
) -> None:
    """The fallback must not override a caller who supplied a catalog.

    `build_definitions` passes one it has already assembled; silently replacing it
    with a re-read of settings would make the two paths disagree.
    """
    settings = TestkitSettings.model_validate(
        {
            "catalog": {
                "datasets": [
                    {
                        "alias": "from-settings",
                        "version": "v1",
                        "kind": "file",
                        "source": str(tmp_path / "s.txt"),
                    }
                ]
            }
        }
    )
    explicit = DatasetCatalogRegistry().register_many(
        [
            DatasetCatalogEntry(
                alias="from-caller",
                source=str(tmp_path / "c.txt"),
                version="v1",
                kind="file",
            )
        ]
    )

    runtime = build_testkit_runtime(
        storage_root=tmp_path / "storage",
        history_root=tmp_path / "history",
        settings=settings,
        catalog=explicit,
    )

    registry = runtime.resources["dataset_registry"]
    assert isinstance(registry, DatasetRegistryResource)
    assert {entry.alias for entry in registry.catalog} == {"from-caller"}
