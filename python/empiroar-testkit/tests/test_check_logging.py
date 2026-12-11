"""Tests for Dagster check execution debug logging."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import dagster as dg

from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.logs import clear_override_logger, get_logger
from empiroar.testkit.core.primitives import CheckSpec
from empiroar.testkit.core.run_metadata import write_tool_runs_marker
from empiroar.testkit.core.value_objects import CheckResult
from empiroar.testkit.dagster.baseline import (
    DeltaBaselineRegistry,
    baseline_record_from_handle,
)
from empiroar.testkit.dagster.checks import _execute_assessment
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.resources import EmpiroarToolResource
from gwas_raw_asset import GWAS_ASSET_KEY


@dataclass
class _CapturingLog:
    messages: list[tuple[str, str]] = field(default_factory=list)

    def debug(self, msg: str, *args: object) -> None:
        self.messages.append(("debug", msg % args if args else msg))

    def info(self, msg: str, *args: object) -> None:
        self.messages.append(("info", msg % args if args else msg))


class _LoggingCheck(CheckModel):
    output_key: str = "gwas_results"
    name: str = "logging_check"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "gwas_results"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        get_logger(__name__).info("custom check log from %r", self.name)
        return CheckResult.success()


class _FakeCheckContext:
    def __init__(self, log: _CapturingLog) -> None:
        self.log = log

    class _Run:
        run_id = "check-run"

    run = _Run()


def _env_class_for(root: Path) -> str:
    from empiroar.results import GwasResults

    return EnvironmentClass.from_agreed_output(GwasResults.from_path(str(root))).name


def test_execute_assessment_logs_context_and_routes_get_logger_to_dagster(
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

    capturing_log = _CapturingLog()
    result = _execute_assessment(
        cast(dg.AssetCheckExecutionContext, _FakeCheckContext(capturing_log)),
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
            name="logging_check",
            check=_LoggingCheck(),
            kind="assessment",
            primary_output="gwas_results",
            compare_to_baseline=True,
        ),
        asset_key=GWAS_ASSET_KEY,
        primary_output_type="gwas_results",
    )
    assert result.passed is True

    debug_messages = [msg for level, msg in capturing_log.messages if level == "debug"]
    assert len(debug_messages) == 1
    debug_message = debug_messages[0]
    assert "logging_check" in debug_message
    assert "gwas_results" in debug_message
    assert "build_profile='dev'" in debug_message
    assert env_class in debug_message
    assert "baseline_exists=True" in debug_message

    custom_messages = [msg for level, msg in capturing_log.messages if level == "info"]
    assert any(
        "custom check log from 'logging_check'" in msg for msg in custom_messages
    )

    clear_override_logger()


def test_execute_assessment_logs_missing_baseline(
    iter1_gwas_fixture: Path,
    tmp_path: Path,
) -> None:
    current = tmp_path / "current"
    shutil.copytree(iter1_gwas_fixture, current)
    write_tool_runs_marker(current, ("run001", "run002"))

    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))
    baseline_registry = DeltaBaselineRegistry(history_store=history_store)
    capturing_log = _CapturingLog()

    _execute_assessment(
        cast(dg.AssetCheckExecutionContext, _FakeCheckContext(capturing_log)),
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
    )

    debug_message = next(
        msg for level, msg in capturing_log.messages if level == "debug"
    )
    assert "baseline_exists=False" in debug_message

    clear_override_logger()
