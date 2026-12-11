"""Tests for capture hooks, sensor/backfill, and CLI surface (tasks 6.3/6.4)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import dagster as dg
import polars as pl
import pytest


from empiroar.testkit.core.interfaces import (
    CheckResultRecord,
    MetricRecord,
    OutputHandleRecord,
    RunStatusRecord,
)
from empiroar.testkit.core.history_schemas import RUNS_TABLE
from empiroar.testkit.dagster.capture import (
    backfill_history_store,
    enrich_run_status,
    record_failure,
    run_record_to_status,
)
from empiroar.testkit.cli.main import main as cli_main
from empiroar.testkit.dagster.cohort_viz import (
    cohort_metric_frame,
    write_cohort_metric_svg,
)
from skeleton_definitions import SKELETON_MODULE, defs as skeleton_defs
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.reporting import (
    build_run_report,
    list_cases_from_defs,
    list_selected_cases_from_defs,
)
from empiroar.testkit.dagster.runner import RunOutcome
from empiroar.testkit.dagster.runner import (
    extract_failure_from_dagster_output,
    format_step_error,
)
from dagster_shared.error import SerializableErrorInfo
from empiroar.testkit.dagster.runtime_config import (
    HISTORY_STORE_ROOT_ENV,
    STORAGE_ROOT_ENV,
)


def _history_store(tmp_path: Path) -> DeltaHistoryStore:
    return DeltaHistoryStore(root=str(tmp_path / "history_store"))


def _runs_table(history_store: DeltaHistoryStore) -> pl.DataFrame:
    return pl.read_delta(str(history_store.table_path(RUNS_TABLE.name)))


@dg.asset
def _failing_asset() -> None:
    raise RuntimeError("forced tool failure")


def test_forced_failure_records_failure_row(tmp_path: Path) -> None:
    history_store = _history_store(tmp_path)
    job = dg.define_asset_job(
        "failure_job",
        selection=[_failing_asset],
        hooks={record_failure},
        tags={"suite": "capture-test"},
    )
    job_defs = dg.Definitions(
        assets=[_failing_asset],
        jobs=[job],
        resources={"history_store": history_store},
    )
    resolved = job_defs.get_job_def("failure_job")
    result = resolved.execute_in_process(raise_on_error=False)
    assert result.success is False

    runs = history_store.read_table(RUNS_TABLE.name)
    assert runs.height == 1
    row = runs.row(0, named=True)
    assert row["run_id"] == result.run_id
    assert row["status"] == "FAILURE"
    assert "forced tool failure" in str(row["failure_reason"])


def test_sensor_upsert_is_idempotent(tmp_path: Path) -> None:
    history_store = _history_store(tmp_path)
    instance = DagsterInstance_ephemeral(tmp_path)

    @dg.op
    def _noop() -> int:
        return 1

    @dg.job(tags={"suite": "sensor-case", "commit": "abc"})
    def _sensor_job() -> None:
        _noop()

    outcome = _sensor_job.execute_in_process(instance=instance)
    record = instance.get_run_record_by_id(outcome.run_id)
    assert record is not None

    context = dg.build_sensor_context(
        instance=instance,
        cursor="",
        resources={"history_store": history_store},
    )
    first = enrich_run_status(context)
    assert isinstance(first, dg.SensorResult)
    runs_after_first = _runs_table(history_store)
    assert runs_after_first.height == 1

    context_again = dg.build_sensor_context(
        instance=instance,
        cursor=first.cursor,
        resources={"history_store": history_store},
    )
    second = enrich_run_status(context_again)
    assert isinstance(second, dg.SkipReason)

    runs_after_second = _runs_table(history_store)
    assert runs_after_second.height == 1
    assert runs_after_second.row(0, named=True)["status"] == "SUCCESS"


def test_backfill_reconstructs_runs(tmp_path: Path) -> None:
    history_store = _history_store(tmp_path)
    instance = DagsterInstance_ephemeral(tmp_path)

    @dg.op
    def _noop() -> int:
        return 2

    @dg.job(tags={"suite": "backfill-case"})
    def _backfill_job() -> None:
        _noop()

    outcome = _backfill_job.execute_in_process(instance=instance)
    count = backfill_history_store(instance, history_store)
    assert count == 1

    runs = _runs_table(history_store)
    assert runs.height == 1
    row = runs.row(0, named=True)
    assert row["run_id"] == outcome.run_id
    assert row["case_id"] == "backfill-case"
    assert row["status"] == "SUCCESS"


def test_run_record_to_status_maps_tags_and_timing(tmp_path: Path) -> None:
    instance = DagsterInstance_ephemeral(tmp_path)

    @dg.op
    def op_fn() -> int:
        return 3

    @dg.job(tags={"suite": "case-a", "commit": "deadbeef", "env_class": "local"})
    def mapped_job() -> None:
        op_fn()

    outcome = mapped_job.execute_in_process(instance=instance)
    record = instance.get_run_record_by_id(outcome.run_id)
    assert record is not None
    status = run_record_to_status(record)
    assert status.run_id == outcome.run_id
    assert status.case_id == "case-a"
    assert status.commit == "deadbeef"
    assert status.env_class == "local"
    assert status.status == "SUCCESS"


def test_cli_list_json(capsys) -> None:
    exit_code = cli_main(["list", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "cases" in payload


def test_cli_history_and_run_json(tmp_path: Path) -> None:
    history_store = _history_store(tmp_path)
    history_store.upsert_run_status(
        [
            RunStatusRecord(
                run_id="run-1",
                status="SUCCESS",
                started_at="2026-02-01T00:00:00+00:00",
                ended_at="2026-02-01T00:05:00+00:00",
                duration_seconds=300.0,
                retry_number=0,
                case_id="skeleton",
                commit="abc",
                pr_number=None,
                env_class="local",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={"suite": "skeleton"},
                failure_reason=None,
            )
        ]
    )
    history_store.record_check(
        CheckResultRecord(
            run_id="run-1",
            check_key="pvalues_align",
            asset_key="gwas",
            assessment="success",
            skip_reason=None,
            metric_names=("max_pvalue_abs_delta",),
            artifact_names=(),
            baseline_ref=None,
        )
    )
    history_store.record_output(
        OutputHandleRecord(
            run_id="run-1",
            asset_key="gwas",
            case_id="skeleton",
            tool="gwas",
            config_hash="cfg",
            commit="abc",
            tool_version="0.1.0",
            build_profile="dev",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="pyo3",
            output_handle=str(tmp_path / "out"),
        ),
        [
            MetricRecord(
                run_id="run-1",
                asset_key="gwas",
                name="duration_seconds",
                value=12.0,
                unit="s",
                source="metadata",
                direction="lower_is_better",
            )
        ],
    )

    exit_code = cli_main(
        [
            "history",
            "--case",
            "skeleton",
            "--latest",
            "--json",
            "--history-store-root",
            str(tmp_path / "history_store"),
        ]
    )
    assert exit_code == 0

    report = build_run_report(history_store, run_id="run-1")
    assert report.overall == "PASS"
    assert report.cases[0].status == "PASS"


def test_build_run_report_resolves_legacy_tool_execution_run_id(
    tmp_path: Path,
) -> None:
    dagster_run_id = "dagster-run-1"
    empiroar_run_id = "empiroar-run-1"
    output_handle = str(tmp_path / "storage" / "gwas" / dagster_run_id)
    history_store = _history_store(tmp_path)
    history_store.record_output(
        OutputHandleRecord(
            run_id=empiroar_run_id,
            asset_key="gwas",
            case_id="skeleton",
            tool="gwas",
            config_hash="cfg",
            commit="abc",
            tool_version="0.1.0",
            build_profile="dev",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="pyo3",
            output_handle=output_handle,
        ),
        [
            MetricRecord(
                run_id=empiroar_run_id,
                asset_key="gwas",
                name="duration_seconds",
                value=9.0,
                unit="s",
                source="metadata",
                direction="lower_is_better",
            )
        ],
    )

    report = build_run_report(history_store, run_id=dagster_run_id)
    assert len(report.cases) == 1
    assert report.cases[0].asset_key == "gwas"
    assert report.cases[0].metrics[0].metric == "duration_seconds"
    assert report.cases[0].metrics[0].value == 9.0


def test_cli_sync_requires_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _history_store(tmp_path / "source")
    dest = tmp_path / "dest"

    exit_code = cli_main(
        [
            "sync",
            "--from",
            str(source.root_path),
            "--to",
            str(dest),
        ]
    )

    assert exit_code == 2
    assert "--force" in capsys.readouterr().err
    assert not dest.exists()


def test_cli_sync_rejects_no_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _history_store(tmp_path / "source")
    dest = tmp_path / "dest"

    exit_code = cli_main(
        [
            "sync",
            "--from",
            str(source.root_path),
            "--to",
            str(dest),
            "--no-force",
        ]
    )

    assert exit_code == 2
    assert "--force is required" in capsys.readouterr().err
    assert not dest.exists()


def test_cli_sync_json_with_force(tmp_path: Path) -> None:
    source = _history_store(tmp_path / "source")
    destination = _history_store(tmp_path / "destination")
    source.upsert_run_status(
        [
            RunStatusRecord(
                run_id="run-sync",
                status="SUCCESS",
                started_at="2026-02-01T00:00:00+00:00",
                ended_at=None,
                duration_seconds=None,
                retry_number=0,
                case_id="skeleton",
                commit=None,
                pr_number=None,
                env_class=None,
                build_profile=None,
                invocation_mechanism=None,
                labels={},
                failure_reason=None,
            )
        ]
    )
    destination.upsert_run_status(
        [
            RunStatusRecord(
                run_id="divergent-destination-run",
                status="FAILURE",
                started_at="2026-01-01T00:00:00+00:00",
                ended_at=None,
                duration_seconds=None,
                retry_number=0,
                case_id="other-case",
                commit=None,
                pr_number=None,
                env_class=None,
                build_profile=None,
                invocation_mechanism=None,
                labels={},
                failure_reason="destination-only row",
            )
        ]
    )

    exit_code = cli_main(
        [
            "sync",
            "--from",
            str(source.root_path),
            "--to",
            str(destination.root_path),
            "--force",
            "--json",
        ]
    )
    assert exit_code == 0
    assert _runs_table(destination).get_column("run_id").to_list() == ["run-sync"]


def test_cohort_plot_helper_writes_svg(tmp_path: Path) -> None:
    history_store = _history_store(tmp_path)
    history_store.upsert_run_status(
        [
            RunStatusRecord(
                run_id="run-a",
                status="SUCCESS",
                started_at="2026-01-01T00:00:00+00:00",
                ended_at=None,
                duration_seconds=None,
                retry_number=0,
                case_id="case-a",
                commit=None,
                pr_number=None,
                env_class="local",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={},
                failure_reason=None,
            ),
            RunStatusRecord(
                run_id="run-b",
                status="SUCCESS",
                started_at="2026-02-01T00:00:00+00:00",
                ended_at=None,
                duration_seconds=None,
                retry_number=0,
                case_id="case-b",
                commit=None,
                pr_number=None,
                env_class="local",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={},
                failure_reason=None,
            ),
        ]
    )
    for run_id, value in (("run-a", 10.0), ("run-b", 20.0)):
        history_store.record_output(
            OutputHandleRecord(
                run_id=run_id,
                asset_key="gwas",
                case_id=run_id,
                tool="gwas",
                config_hash="cfg",
                commit="abc",
                tool_version="0.1.0",
                build_profile="dev",
                feature_flags="",
                target_arch="x86_64",
                invocation_mechanism="pyo3",
                output_handle=f"/tmp/{run_id}",
            ),
            [
                MetricRecord(
                    run_id=run_id,
                    asset_key="gwas",
                    name="duration_seconds",
                    value=value,
                    unit="s",
                    source="metadata",
                    direction="lower_is_better",
                )
            ],
        )

    frame = cohort_metric_frame(history_store, metric="duration_seconds")
    assert frame.height == 2
    output = write_cohort_metric_svg(
        frame,
        tmp_path / "cohort.svg",
        title="duration_seconds",
    )
    assert output.is_file()
    assert "<svg" in output.read_text(encoding="utf-8")


def test_list_cases_from_skeleton_defs() -> None:
    cases = list_cases_from_defs(skeleton_defs)
    assert any(case.asset_key == "gwas" for case in cases)


def test_list_selected_cases_filters_by_asset_key() -> None:
    cases = list_selected_cases_from_defs(skeleton_defs, "gwas")
    assert len(cases) == 1
    assert cases[0].asset_key == "gwas"


def test_extract_failure_from_dagster_output_skips_dependency_cascade() -> None:
    output = """
2026-06-17 12:56:54 -0700 - dagster - ERROR - __ASSET_JOB - abc - check - Dependencies for step check failed: ['tool']. Not executing.
2026-06-17 12:56:54 -0700 - dagster - ERROR - __ASSET_JOB - abc - 1 - RUN_FAILURE - Execution of run for "__ASSET_JOB" failed. Steps failed: ['tool'].
Error: Materialization failed.
"""
    message = extract_failure_from_dagster_output(output)
    assert message is not None
    assert "Steps failed" in message
    assert "Dependencies for step" not in message


def test_extract_failure_from_dagster_output_includes_python_traceback() -> None:
    output = """
Traceback (most recent call last):
  File "/venv/lib/python3.12/site-packages/dagster/_cli/asset.py", line 118, in execute_materialize_command
    asset_selection = AssetSelection.from_coercible(select.split(","))
  File "/venv/lib/python3.12/site-packages/dagster/_core/definitions/asset_selection.py", line 556, in from_string
    raise DagsterInvalidAssetSelectionError(f"Invalid selection string: {string}")
dagster._core.definitions.asset_selection.DagsterInvalidAssetSelectionError: Invalid selection string: case:sample_case
"""
    message = extract_failure_from_dagster_output(output)
    assert message is not None
    assert "Traceback (most recent call last):" in message
    assert "Invalid selection string: case:sample_case" in message


def test_extract_failure_from_dagster_output_traceback_mode_keeps_full_output() -> None:
    output = "\n".join(
        [
            *[f"noise line {index}" for index in range(80)],
            "Traceback (most recent call last):",
            '  File "/src/empiroar_testkit/dagster/invoker.py", line 42, in run',
            "    raise RuntimeError('origin of failure')",
            "RuntimeError: origin of failure",
            "Error: Materialization failed.",
        ]
    )

    message = extract_failure_from_dagster_output(output, include_traceback=True)

    assert message is not None
    assert "... (" not in message
    assert "noise line 0" in message
    assert "Traceback (most recent call last):" in message
    assert "invoker.py" in message
    assert "RuntimeError: origin of failure" in message


def test_extract_failure_from_dagster_output_default_hides_traceback() -> None:
    output = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "/src/empiroar_testkit/dagster/invoker.py", line 42, in run',
            "    raise RuntimeError('origin of failure')",
            "RuntimeError: origin of failure",
            "Error: Materialization failed.",
        ]
    )

    message = extract_failure_from_dagster_output(output)

    assert message == "Materialization failed."


def test_format_step_error_default_returns_deepest_message_only() -> None:
    cause = SerializableErrorInfo(
        message="EmpiroarError: variant file missing\n",
        stack=['  File "/src/invoker.py", line 42, in run\n'],
        cls_name="EmpiroarError",
    )
    error = SerializableErrorInfo(
        message="DagsterExecutionStepExecutionError: step failed\n",
        stack=['  File "/dagster/execute_plan.py", line 10, in execute\n'],
        cls_name="DagsterExecutionStepExecutionError",
        cause=cause,
    )

    assert format_step_error(error) == "EmpiroarError: variant file missing"


def test_format_step_error_includes_stacks_when_traceback_enabled() -> None:
    cause = SerializableErrorInfo(
        message="EmpiroarError: variant file missing\n",
        stack=['  File "/src/invoker.py", line 42, in run\n'],
        cls_name="EmpiroarError",
    )
    error = SerializableErrorInfo(
        message="DagsterExecutionStepExecutionError: step failed\n",
        stack=['  File "/dagster/execute_plan.py", line 10, in execute\n'],
        cls_name="DagsterExecutionStepExecutionError",
        cause=cause,
    )

    message = format_step_error(error, include_traceback=True)

    assert message is not None
    assert "DagsterExecutionStepExecutionError: step failed" in message
    assert "execute_plan.py" in message
    assert "EmpiroarError: variant file missing" in message
    assert "invoker.py" in message


def test_cli_run_traceback_flag_requests_full_tracebacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []

    def _capture(request: object) -> RunOutcome:
        captured.append(request)
        return RunOutcome(success=True, run_id=None, command=["materialize"])

    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        _capture,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--traceback",
            "--storage-root",
            str(tmp_path / "storage"),
            "--history-store-root",
            str(tmp_path / "history_store"),
        ]
    )

    assert exit_code == 0
    assert len(captured) == 1
    assert getattr(captured[0], "include_traceback") is True


_LONG_TRACEBACK_LINE = (
    '  File "/very/long/path/' + "segment/" * 20 + 'invoker.py", line 42, in run'
)


def _traceback_failure_outcome(request: object) -> RunOutcome:
    return RunOutcome(
        success=False,
        run_id=None,
        command=["dagster", "asset", "materialize"],
        failure_message=(
            "RuntimeError: origin of failure\nStack Trace:\n" + _LONG_TRACEBACK_LINE
        ),
    )


def test_cli_run_traceback_flag_prints_failure_lines_verbatim(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        _traceback_failure_outcome,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--traceback",
            "--storage-root",
            str(tmp_path / "storage"),
            "--history-store-root",
            str(tmp_path / "history_store"),
        ]
    )

    assert exit_code == 1
    output = capsys.readouterr().out
    assert "RuntimeError: origin of failure" in output
    assert _LONG_TRACEBACK_LINE in output


def test_cli_run_without_traceback_flag_boxes_failure_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        _traceback_failure_outcome,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--storage-root",
            str(tmp_path / "storage"),
            "--history-store-root",
            str(tmp_path / "history_store"),
        ]
    )

    assert exit_code == 1
    output = capsys.readouterr().out
    assert "RuntimeError: origin of failure" in output
    assert _LONG_TRACEBACK_LINE not in output


def test_cli_run_without_traceback_flag_defaults_to_compact_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []

    def _capture(request: object) -> RunOutcome:
        captured.append(request)
        return RunOutcome(success=True, run_id=None, command=["materialize"])

    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        _capture,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--storage-root",
            str(tmp_path / "storage"),
            "--history-store-root",
            str(tmp_path / "history_store"),
        ]
    )

    assert exit_code == 0
    assert len(captured) == 1
    assert getattr(captured[0], "include_traceback") is False


def test_extract_failure_from_dagster_output_falls_back_to_captured_tail() -> None:
    output = "some unexplained subprocess noise\nanother line\nfinal clue"
    message = extract_failure_from_dagster_output(output)
    assert message is not None
    assert "final clue" in message


def test_cli_run_prints_failure_message_on_dagster_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=False,
            run_id="run-failed",
            command=["dagster", "asset", "materialize"],
            failure_message="_empiroar.EmpiroarError: boom",
        ),
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 0,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--storage-root",
            str(tmp_path / "storage"),
            "--history-store-root",
            str(tmp_path / "history_store"),
        ]
    )
    assert exit_code == 1
    output = capsys.readouterr().out
    assert "error" in output.lower()
    assert "boom" in output


def test_cli_run_json_includes_failure_message_when_run_id_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=False,
            run_id=None,
            command=["dagster", "asset", "materialize"],
            failure_message="Invalid selection string: case:sample_case",
        ),
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "case:sample_case",
            "--storage-root",
            str(tmp_path / "storage"),
            "--history-store-root",
            str(tmp_path / "history_store"),
            "--in-process",
            "--json",
        ]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is False
    assert payload["overall"] == "SKIP"
    assert payload["cases"] == []
    assert "Invalid selection string" in str(payload["failure_message"])


def test_cli_run_prints_human_readable_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "storage"
    history_store_path = tmp_path / "history_store"
    history_store = _history_store(tmp_path)
    run_id = "run-readable"

    history_store.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="gwas",
            case_id="skeleton",
            tool="gwas",
            config_hash="cfg",
            commit="abc",
            tool_version="0.1.0",
            build_profile="dev",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="pyo3",
            output_handle=str(storage / "gwas" / run_id),
        ),
        [],
    )
    history_store.record_check(
        CheckResultRecord(
            run_id=run_id,
            check_key="pvalues_align",
            asset_key="gwas",
            assessment="success",
            skip_reason=None,
            metric_names=(),
            artifact_names=(),
            baseline_ref=None,
        )
    )

    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=True, run_id=run_id, command=["materialize"]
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
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--storage-root",
            str(storage),
            "--history-store-root",
            str(history_store_path),
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "testkit run" in output
    assert "gwas" in output
    assert "testkit run result" in output
    assert "PASS" in output


def test_cli_run_exits_nonzero_on_failed_non_blocking_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "storage"
    history_store_path = tmp_path / "history_store"
    history_store = _history_store(tmp_path)
    run_id = "run-failed-check"

    history_store.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="gwas",
            case_id="skeleton",
            tool="gwas",
            config_hash="cfg",
            commit="abc",
            tool_version="0.1.0",
            build_profile="dev",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="pyo3",
            output_handle=str(storage / "gwas" / run_id),
        ),
        [],
    )
    history_store.record_check(
        CheckResultRecord(
            run_id=run_id,
            check_key="pvalues_align",
            asset_key="gwas",
            assessment="fail",
            skip_reason=None,
            metric_names=(),
            artifact_names=(),
            baseline_ref=None,
        )
    )

    def fake_run_selected_assets(request) -> RunOutcome:
        del request
        return RunOutcome(success=True, run_id=run_id, command=["materialize"])

    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        fake_run_selected_assets,
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 1,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--in-process",
            "--select",
            "gwas",
            "--json",
            "--storage-root",
            str(storage),
            "--history-store-root",
            str(history_store_path),
        ]
    )
    assert exit_code == 1


def test_cli_run_dagster_success_only_ignores_failed_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "storage"
    history_store_path = tmp_path / "history_store"
    history_store = _history_store(tmp_path)
    run_id = "run-failed-check"

    history_store.record_output(
        OutputHandleRecord(
            run_id=run_id,
            asset_key="gwas",
            case_id="skeleton",
            tool="gwas",
            config_hash="cfg",
            commit="abc",
            tool_version="0.1.0",
            build_profile="dev",
            feature_flags="",
            target_arch="x86_64",
            invocation_mechanism="pyo3",
            output_handle=str(storage / "gwas" / run_id),
        ),
        [],
    )
    history_store.record_check(
        CheckResultRecord(
            run_id=run_id,
            check_key="pvalues_align",
            asset_key="gwas",
            assessment="fail",
            skip_reason=None,
            metric_names=(),
            artifact_names=(),
            baseline_ref=None,
        )
    )

    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.run_selected_assets",
        lambda request: RunOutcome(
            success=True, run_id=run_id, command=["materialize"]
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
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--dagster-success-only",
            "--json",
            "--storage-root",
            str(storage),
            "--history-store-root",
            str(history_store_path),
        ]
    )
    assert exit_code == 0


class _FakeDagsterProcess:
    """Stand-in for the streamed ``dagster asset materialize`` subprocess."""

    def __init__(self, output: str, returncode: int = 0) -> None:
        self.stdout = _FakeStdout(output)
        self._returncode = returncode

    def wait(self) -> int:
        return self._returncode


class _FakeStdout:
    """Line-iterable, closeable stand-in for a piped ``stdout``."""

    def __init__(self, output: str) -> None:
        self._lines = output.splitlines(keepends=True)

    def __enter__(self) -> _FakeStdout:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __iter__(self) -> Iterator[str]:
        return iter(self._lines)


def test_cli_run_subprocess_propagates_runtime_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = tmp_path / "storage"
    history_store_root = tmp_path / "history_store"
    captured_env: dict[str, str] = {}

    def fake_popen(
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        **kwargs: object,
    ) -> object:
        del command, kwargs
        if env is not None:
            captured_env.update(env)
        return _FakeDagsterProcess(
            "2026-06-12 00:00:00 +0000 - dagster - DEBUG - __ASSET_JOB - "
            "subprocess-run-id - 1 - RUN_SUCCESS - Finished execution of run.\n"
        )

    monkeypatch.setattr(
        "empiroar.testkit.dagster.runner.subprocess.Popen",
        fake_popen,
    )
    monkeypatch.setattr(
        "empiroar.testkit.cli.commands.reconcile_run",
        lambda **kwargs: 0,
    )

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--json",
            "--storage-root",
            str(storage),
            "--history-store-root",
            str(history_store_root),
        ]
    )
    assert exit_code == 0
    assert captured_env[STORAGE_ROOT_ENV] == str(storage)
    assert captured_env[HISTORY_STORE_ROOT_ENV] == str(history_store_root)


def test_cli_run_subprocess_writes_and_reports_from_same_roots(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    storage = tmp_path / "storage"
    history_store_root = tmp_path / "history_store"

    exit_code = cli_main(
        [
            "run",
            "--module",
            SKELETON_MODULE,
            "--select",
            "gwas",
            "--json",
            "--storage-root",
            str(storage),
            "--history-store-root",
            str(history_store_root),
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["success"] is True
    assert payload["run_id"]
    # Dagster's own output is echoed for diagnosability, but only ever onto
    # stderr: stdout is the machine-readable report this assertion just parsed.
    assert "RUN_SUCCESS" in captured.err

    assert list(storage.glob("gwas/*/*"))

    history_store = DeltaHistoryStore(root=str(history_store_root))
    tool_executions = pl.read_delta(str(history_store_root / "tool_executions"))
    assert tool_executions.height >= 1
    row = tool_executions.row(0, named=True)
    assert str(storage) in str(row["output_handle"])

    dagster_run_id = str(payload["run_id"])
    assert str(row["run_id"]) == dagster_run_id

    report = build_run_report(history_store, run_id=dagster_run_id)
    assert report.cases
    assert report.cases[0].asset_key == "gwas"


def DagsterInstance_ephemeral(tmp_path: Path) -> dg.DagsterInstance:
    return dg.DagsterInstance.ephemeral(tempdir=str(tmp_path / "dagster_home"))
