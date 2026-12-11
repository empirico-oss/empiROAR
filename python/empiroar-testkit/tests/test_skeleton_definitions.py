"""Integration tests for walking-skeleton Dagster definitions."""

from __future__ import annotations

import pathlib
import shutil
from typing import cast

import dagster as dg
from dagster import AssetCheckExecutionContext
import polars as pl


from empiroar.results import GwasResults
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.primitives import CheckSpec
from empiroar.testkit.core.run_metadata import write_tool_runs_marker
from empiroar.testkit.core.value_objects import CheckResult, Metric
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
    baseline_record_from_handle,
)
from empiroar.testkit.dagster.checks import (
    _execute_assessment,
    assessment_check,
    check_result_to_asset_check,
)
from gwas_raw_asset import (
    GWAS_ASSET_KEY,
    gwas,
    gwas_pvalues_check,
)
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.io import DURATION_SECONDS_METADATA_KEY, OutputIOManager
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from skeleton_definitions import SKELETON_MODULE, defs
from skeleton_paths import SkeletonPathsResource

_TESTKIT_PACKAGE_ROOT = (
    pathlib.Path(__file__).resolve().parents[3] / "python" / "empiroar-testkit"
)
_SKELETON_TEST_ROOT = pathlib.Path(__file__).resolve().parent


def test_defs_expose_gwas_asset_and_check() -> None:
    asset_keys: set[dg.AssetKey] = set()
    for asset in defs.assets or []:
        key = getattr(asset, "key", None)
        if isinstance(key, dg.AssetKey):
            asset_keys.add(key)
    check_keys = {
        check_key for check in defs.asset_checks or [] for check_key in check.check_keys
    }
    assert GWAS_ASSET_KEY in asset_keys
    assert dg.AssetCheckKey(GWAS_ASSET_KEY, "pvalues_align") in check_keys


def test_dagster_cli_lists_gwas_asset() -> None:
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dagster",
            "asset",
            "list",
            "-m",
            SKELETON_MODULE,
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=_TESTKIT_PACKAGE_ROOT,
        env={**os.environ, "PYTHONPATH": str(_SKELETON_TEST_ROOT)},
    )
    assert result.returncode == 0, result.stderr
    assert "gwas" in result.stdout


def test_check_result_mapping_pass_fail_skip() -> None:
    asset_key = GWAS_ASSET_KEY
    passed = check_result_to_asset_check(
        CheckResult.success(metrics=(Metric(name="m", value=1.0),)),
        check_name="pvalues_align",
        asset_key=asset_key,
    )
    assert passed.passed is True
    assert passed.metadata["m"].value == 1.0

    failed = check_result_to_asset_check(
        CheckResult.fail(details={"error": "diff"}),
        check_name="pvalues_align",
        asset_key=asset_key,
    )
    assert failed.passed is False
    assert failed.severity == dg.AssetCheckSeverity.ERROR

    skipped = check_result_to_asset_check(
        CheckResult.skip(skip_reason="no baseline"),
        check_name="pvalues_align",
        asset_key=asset_key,
    )
    assert skipped.passed is True
    assert skipped.severity == dg.AssetCheckSeverity.WARN
    assert skipped.description == "no baseline"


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


def _check_evaluation(
    result: dg.ExecuteInProcessResult,
    check_name: str = "pvalues_align",
) -> dg.AssetCheckEvaluation:
    for event in result.all_events:
        if event.event_type_value != "ASSET_CHECK_EVALUATION":
            continue
        data = event.event_specific_data
        if isinstance(data, dg.AssetCheckEvaluation) and data.check_name == check_name:
            return data
    raise AssertionError(f"no asset check evaluation for {check_name!r}")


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


def test_materialize_gwas_check_passes_on_self_consistent_baseline(
    tmp_path: pathlib.Path,
) -> None:
    resources = _resources(tmp_path)

    result = dg.materialize([gwas, gwas_pvalues_check], resources=resources)
    assert result.success
    evaluation = _check_evaluation(result)
    assert evaluation.passed is True

    gwas_materialization = _asset_materialization(result, GWAS_ASSET_KEY)
    assert DURATION_SECONDS_METADATA_KEY in gwas_materialization.metadata


def test_assessment_check_fails_on_perturbed_output(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    shutil.copytree(iter1_gwas_fixture, current)
    shutil.copytree(iter1_gwas_fixture, baseline)
    write_tool_runs_marker(current, ("run001", "run002"))
    _perturb_p_values(current, delta=0.01)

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
        cast(AssetCheckExecutionContext, _FakeCheckContext()),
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
            check=PValueConcordance(),
            kind="assessment",
            primary_output="gwas_results",
            compare_to_baseline=True,
        ),
        asset_key=GWAS_ASSET_KEY,
        primary_output_type="gwas_results",
    )
    assert result.passed is False


def test_assessment_check_factory_builds_named_check() -> None:
    custom_check = assessment_check(
        CheckSpec(
            name="custom_align",
            check=PValueConcordance(),
            kind="assessment",
            primary_output="gwas_results",
        ),
        GWAS_ASSET_KEY,
        primary_output_type="gwas_results",
    )
    assert dg.AssetCheckKey(GWAS_ASSET_KEY, "custom_align") in custom_check.check_keys


class _FakeCheckContext:
    class _Run:
        run_id = "check-run"

    run = _Run()


def _perturb_p_values(root: pathlib.Path, *, delta: float) -> None:
    for parquet_path in root.rglob("*.parquet"):
        df = pl.read_parquet(parquet_path)
        if "p_value" not in df.columns:
            continue
        df = df.with_columns((pl.col("p_value") + delta).alias("p_value"))
        df.write_parquet(parquet_path)
