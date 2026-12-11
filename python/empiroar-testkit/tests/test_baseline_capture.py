"""Tests for BaselineRegistry and capture-at-source history store wiring."""

from __future__ import annotations

import pathlib
import shutil
from typing import cast

import dagster as dg
import polars as pl


from empiroar.results import GwasResults
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.primitives import CheckSpec
from empiroar.testkit.core.readers import DEFAULT_READERS
from empiroar.testkit.core.run_metadata import (
    select_run_metadata_records,
    write_tool_runs_marker,
)
from empiroar.testkit.core.history_schemas import (
    CHECK_RESULTS_TABLE,
    METRICS_TABLE,
    TOOL_EXECUTIONS_TABLE,
)
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
    baseline_record_from_handle,
)
from empiroar.testkit.dagster.checks import _execute_assessment
from gwas_raw_asset import (
    GWAS_ASSET_KEY,
    gwas,
    gwas_pvalues_check,
)
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.io import OutputIOManager
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from skeleton_paths import SkeletonPathsResource
from dagster import AssetCheckExecutionContext


def _resources(tmp_path: pathlib.Path) -> dict[str, object]:
    storage_root = tmp_path / "storage"
    history_store_root = tmp_path / "history_store"
    addressing = OutputAddressing(storage_root=str(storage_root))
    history_store = DeltaHistoryStore(root=str(history_store_root))
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    return {
        "empiroar_tool": EmpiroarToolResource(mechanism="pyo3", build_profile="dev"),
        "skeleton_paths": SkeletonPathsResource(scratch_root=str(tmp_path / "scratch")),
        "output_addressing": addressing,
        "history_store": history_store,
        "baseline_registry": baseline_registry,
        "output_io": OutputIOManager(
            output_addressing=addressing,
            history_store=history_store,
        ),
    }


def _table_rows(history_store: DeltaHistoryStore, table_name: str) -> pl.DataFrame:
    return pl.read_delta(str(history_store.table_path(table_name)))


def _env_class_for(root: pathlib.Path, *, run_id: str | None = None) -> str:
    reader = GwasResults.from_path(str(root))
    if run_id is None:
        return EnvironmentClass.from_agreed_output(reader).name
    return EnvironmentClass.from_agreed_records(
        select_run_metadata_records(
            reader.metadata,
            run_ids=(run_id,),
            output_path=reader.output_path,
        ),
        output_path=reader.output_path,
    ).name


def test_materialize_populates_tool_executions_metrics_and_check_results(
    tmp_path: pathlib.Path,
) -> None:
    resources = _resources(tmp_path)
    history_store = cast(DeltaHistoryStore, resources["history_store"])
    baseline_registry = cast(DeltaBaselineRegistry, resources["baseline_registry"])

    result = dg.materialize([gwas, gwas_pvalues_check], resources=resources)
    assert result.success

    tool_executions = _table_rows(history_store, TOOL_EXECUTIONS_TABLE.name)
    metrics = _table_rows(history_store, METRICS_TABLE.name)
    check_results = _table_rows(history_store, CHECK_RESULTS_TABLE.name)

    assert tool_executions.height == 1
    assert metrics.height >= 1
    assert check_results.height == 1
    assert tool_executions.row(0, named=True)["asset_key"] == "gwas"
    assert check_results.row(0, named=True)["check_key"] == "pvalues_align"
    assert check_results.row(0, named=True)["assessment"] == "success"

    output_handle = str(tool_executions.row(0, named=True)["output_handle"])
    env_class = _env_class_for(pathlib.Path(output_handle))
    resolved = baseline_registry.resolve(
        asset_key="gwas",
        env_class=env_class,
        build_profile="dev",
        kind="correctness",
    )
    assert resolved is not None


def test_promoted_baseline_bound_into_subsequent_check(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    shutil.copytree(iter1_gwas_fixture, current)
    shutil.copytree(iter1_gwas_fixture, baseline)
    write_tool_runs_marker(current, ("run001", "run002"))
    write_tool_runs_marker(baseline, ("run001", "run002"))

    history_store_root = tmp_path / "history_store"
    history_store = DeltaHistoryStore(root=str(history_store_root))
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    env_class = _env_class_for(baseline)
    baseline_registry.promote(
        baseline_record_from_handle(
            asset_key="gwas",
            env_class=env_class,
            build_profile="dev",
            kind="correctness",
            blessed_run_id="baseline-run",
            output_handle=str(baseline),
        )
    )

    result = _execute_assessment(
        cast(AssetCheckExecutionContext, _FakeCheckContext()),
        EmpiroarToolResource(mechanism="pyo3", build_profile="dev"),
        baseline_registry=baseline_registry,
        history_store=history_store,
        primary=OutputHandle(
            root_dir=str(current),
            output_type="gwas_results",
            run_id="current-run",
            tool="gwas",
        ),
        spec=CheckSpec(
            name="pvalues_align",
            check=PValueConcordance(),
            kind="assessment",
            primary_output="gwas_results",
            compare_to_baseline=True,
        ),
        asset_key=GWAS_ASSET_KEY,
        primary_output_type="gwas_results",
        readers=DEFAULT_READERS,
    )
    assert result.passed is True

    check_results = _table_rows(history_store, CHECK_RESULTS_TABLE.name)
    assert check_results.height == 1
    baseline_ref = check_results.row(0, named=True)["baseline_ref_json"]
    assert baseline_ref is not None
    assert "baseline-run" in baseline_ref


def test_check_loads_baseline_via_reader_not_path(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline = tmp_path / "baseline"
    shutil.copytree(iter1_gwas_fixture, baseline)

    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    env_class = _env_class_for(baseline)
    baseline_registry.promote(
        baseline_record_from_handle(
            asset_key="gwas",
            env_class=env_class,
            build_profile="dev",
            kind="correctness",
            blessed_run_id="blessed",
            output_handle=str(baseline),
        )
    )

    resolved = baseline_registry.resolve(
        asset_key="gwas",
        env_class=env_class,
        build_profile="dev",
        kind="correctness",
    )
    assert resolved is not None
    assert resolved.output_handle == str(baseline)

    from empiroar.testkit.core.readers import get_reader

    reader = get_reader("gwas_results", resolved.output_handle, DEFAULT_READERS)
    assert reader.output_path == str(baseline)


class _FakeCheckContext:
    class _Run:
        run_id = "check-run"

    run = _Run()
