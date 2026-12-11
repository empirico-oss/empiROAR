"""Tests for Rich CLI presentation helpers."""

from __future__ import annotations

import pytest
from rich.console import Console

from empiroar.testkit.cli import present
from empiroar.testkit.cli.present_styles import status_markup
from empiroar.testkit.dagster.reporting_models import (
    CatalogCase,
    CatalogCaseJson,
    CheckReportJson,
    HistoryEntryJson,
    RunCaseReportJson,
    RunReport,
)


def _render_text(renderable: object) -> str:
    console = Console(force_terminal=True, no_color=True, width=120)
    with console.capture() as capture:
        console.print(renderable)
    return capture.get()


def test_status_markup_colors_known_statuses() -> None:
    assert "PASS" in status_markup("PASS")
    assert "FAIL" in status_markup("FAIL")
    assert "SKIP" in status_markup("SKIP")
    assert status_markup(None) == ""


def test_catalog_case_json_uses_test_field_without_suite() -> None:
    case = CatalogCase(
        asset_key="gwas",
        group="gwas",
        labels={"case": "skeleton", "suite": "skeleton"},
        case_id="skeleton",
    )
    payload = CatalogCaseJson.from_catalog_case(case)
    dumped = payload.model_dump()
    assert dumped == {
        "test": "gwas",
        "group": "gwas",
        "labels": {"case": "skeleton", "suite": "skeleton"},
        "case_id": "skeleton",
    }


def test_render_case_catalog_uses_test_column_without_suite() -> None:
    cases = [
        CatalogCase(
            asset_key="gwas",
            group="gwas",
            labels={"case": "skeleton"},
            case_id="skeleton",
        )
    ]
    text = _render_text(present.render_case_catalog(cases))
    assert "test" in text
    assert "gwas" in text
    for line in text.splitlines():
        if "case_id" in line and "test" in line:
            assert "suite" not in line
            break
    else:
        raise AssertionError("expected catalog table header row")


def test_render_run_plan_includes_matched_case_metadata() -> None:
    cases = [
        CatalogCase(
            asset_key="gwas",
            group="gwas",
            labels={"case": "skeleton", "suite": "skeleton"},
            case_id="skeleton",
        )
    ]
    text = _render_text(
        present.render_run_plan(
            module="empiroar.testkit.examples.skeleton.definitions",
            select="gwas",
            cases=cases,
            in_process=False,
        )
    )
    assert "testkit run" in text
    assert "dagster-cli" in text
    assert "gwas" in text
    assert "1" in text


def test_render_run_report_summarizes_case_status() -> None:
    report = RunReport(
        run_id="run-1",
        overall="PASS",
        cases=[
            RunCaseReportJson(
                asset_key="gwas",
                case_id="skeleton",
                status="PASS",
                checks=[
                    CheckReportJson(check_key="pvalues_align", status="PASS"),
                ],
            )
        ],
    )
    text = _render_text(
        present.render_run_report(report, dagster_success=True),
    )
    assert "run-1" in text
    assert "PASS" in text
    assert "gwas" in text
    assert "pvalues_align" in text


def test_render_run_report_includes_failure_block() -> None:
    report = RunReport(
        run_id="run-1",
        overall="FAIL",
        cases=[],
    )
    text = _render_text(
        present.render_run_report(
            report,
            dagster_success=False,
            failure_message="_empiroar.EmpiroarError: boom",
        )
    )
    assert "error" in text
    assert "boom" in text


def test_render_run_outcome_without_report_when_run_id_missing() -> None:
    text = _render_text(
        present.render_run_outcome_without_report(
            dagster_success=True,
            run_id=None,
            command=["dagster", "asset", "materialize"],
        )
    )
    assert "None" in text
    assert "run_id was not captured" in text


def test_render_run_outcome_includes_failure_message() -> None:
    text = _render_text(
        present.render_run_outcome_without_report(
            dagster_success=False,
            run_id="run-1",
            command=["materialize"],
            failure_message="_empiroar.EmpiroarError: Failed to read metadata file",
        )
    )
    assert "error" in text
    assert "Failed to read metadata file" in text


def test_render_history_shows_check_summary() -> None:
    entries = [
        HistoryEntryJson(
            run_id="run-1",
            overall="PASS",
            started_at="2026-02-01T00:00:00+00:00",
            case_id="skeleton",
            checks=[
                CheckReportJson(check_key="pvalues_align", status="PASS"),
            ],
        )
    ]
    text = _render_text(present.render_history(entries))
    assert "run-1" in text
    assert "PASS" in text
    assert "skeleton" in text
    assert "1 pass" in text


def test_show_validation_result_success(capsys) -> None:
    present.show_validation_result(errors=[])
    captured = capsys.readouterr()
    assert "settings valid" in captured.out
    assert captured.err == ""


def test_show_validation_result_errors(capsys) -> None:
    present.show_validation_result(errors=["paths.root is not set"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "paths.root is not set" in captured.err


def test_task_spinner_disabled_runs_operation() -> None:
    observed: list[str] = []

    def operation() -> str:
        observed.append("done")
        return "ok"

    result = present.run_with_spinner("ignored", operation, enabled=False)
    assert result == "ok"
    assert observed == ["done"]


def test_task_spinner_non_tty_skips_spinner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(present, "spinners_enabled", lambda: False)
    assert present.run_with_spinner("ignored", lambda: 7, enabled=True) == 7
