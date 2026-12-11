"""Typed catalog and run-report shapes for CLI reporting."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from empiroar.testkit.core.primitives import FrozenModel

CaseStatus = Literal["PASS", "FAIL", "SKIP", "NO_CHECKS"]


@dataclass(frozen=True, slots=True)
class CatalogCase:
    asset_key: str
    group: str | None
    labels: dict[str, str]
    case_id: str | None


class CatalogCaseJson(FrozenModel):
    test: str
    group: str | None = None
    labels: dict[str, str]
    case_id: str | None = None

    @classmethod
    def from_catalog_case(cls, case: CatalogCase) -> CatalogCaseJson:
        return cls(
            test=case.asset_key,
            group=case.group,
            labels=dict(case.labels),
            case_id=case.case_id,
        )


class CatalogListJson(FrozenModel):
    cases: list[CatalogCaseJson]


@dataclass(frozen=True, slots=True)
class CheckReport:
    check_key: str | None
    asset_key: str | None
    assessment: str | None
    status: CaseStatus
    skip_reason: str | None
    metric_names: tuple[str, ...]
    artifact_names: tuple[str, ...]
    baseline_ref: dict[str, Any] | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> CheckReport:
        metrics_raw = row.get("metrics_json")
        artifacts_raw = row.get("artifacts_json")
        baseline_raw = row.get("baseline_ref_json")
        assessment = _optional_str(row.get("assessment"))
        return cls(
            check_key=_optional_str(row.get("check_key")),
            asset_key=_optional_str(row.get("asset_key")),
            assessment=assessment,
            status=_assessment_to_status(assessment),
            skip_reason=_optional_str(row.get("skip_reason")),
            metric_names=_json_string_list(metrics_raw),
            artifact_names=_json_string_list(artifacts_raw),
            baseline_ref=_json_object(baseline_raw),
        )

    @classmethod
    def aggregate_status(cls, checks: Sequence[CheckReport]) -> CaseStatus:
        if not checks:
            return "NO_CHECKS"
        statuses: list[str] = [check.status for check in checks]
        if any(status == "FAIL" for status in statuses):
            return "FAIL"
        if all(status == "SKIP" for status in statuses):
            return "SKIP"
        if all(status in {"PASS", "SKIP"} for status in statuses):
            return "PASS"
        return "FAIL"


@dataclass(frozen=True, slots=True)
class MetricReport:
    asset_key: str | None
    metric: str | None
    value: float | None
    unit: str | None
    source: str | None
    direction: str | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> MetricReport:
        value_raw = row.get("value")
        value = float(value_raw) if value_raw is not None else None
        return cls(
            asset_key=_optional_str(row.get("asset_key")),
            metric=_optional_str(row.get("metric")),
            value=value,
            unit=_optional_str(row.get("unit")),
            source=_optional_str(row.get("source")),
            direction=_optional_str(row.get("direction")),
        )


@dataclass(frozen=True, slots=True)
class RunCaseReport:
    asset_key: str
    case_id: str | None
    status: CaseStatus
    checks: tuple[CheckReport, ...]
    metrics: tuple[MetricReport, ...]
    log_paths: tuple[str, ...]
    artifact_paths: tuple[str, ...]
    output_paths: tuple[str, ...] = ()


class CheckReportJson(FrozenModel):
    check_key: str | None = None
    asset_key: str | None = None
    assessment: str | None = None
    status: CaseStatus
    skip_reason: str | None = None
    metric_names: list[str] = []
    artifact_names: list[str] = []
    baseline_ref: dict[str, Any] | None = None

    @classmethod
    def from_row(cls, row: CheckReport) -> CheckReportJson:
        return cls(
            check_key=row.check_key,
            asset_key=row.asset_key,
            assessment=row.assessment,
            status=row.status,
            skip_reason=row.skip_reason,
            metric_names=list(row.metric_names),
            artifact_names=list(row.artifact_names),
            baseline_ref=row.baseline_ref,
        )


class MetricReportJson(FrozenModel):
    asset_key: str | None = None
    metric: str | None = None
    value: float | None = None
    unit: str | None = None
    source: str | None = None
    direction: str | None = None

    @classmethod
    def from_row(cls, row: MetricReport) -> MetricReportJson:
        return cls(
            asset_key=row.asset_key,
            metric=row.metric,
            value=row.value,
            unit=row.unit,
            source=row.source,
            direction=row.direction,
        )


class RunCaseReportJson(FrozenModel):
    asset_key: str
    case_id: str | None = None
    status: CaseStatus
    checks: list[CheckReportJson] = []
    metrics: list[MetricReportJson] = []
    log_paths: list[str] = []
    artifact_paths: list[str] = []
    output_paths: list[str] = []

    @classmethod
    def from_row(cls, row: RunCaseReport) -> RunCaseReportJson:
        return cls(
            asset_key=row.asset_key,
            case_id=row.case_id,
            status=row.status,
            checks=[CheckReportJson.from_row(check) for check in row.checks],
            metrics=[MetricReportJson.from_row(metric) for metric in row.metrics],
            log_paths=list(row.log_paths),
            artifact_paths=list(row.artifact_paths),
            output_paths=list(row.output_paths),
        )


class RunReport(FrozenModel):
    run_id: str
    overall: CaseStatus
    cases: list[RunCaseReportJson] = []

    @classmethod
    def aggregate_overall(cls, statuses: Sequence[CaseStatus]) -> CaseStatus:
        if not statuses:
            return "SKIP"
        if any(status == "FAIL" for status in statuses):
            return "FAIL"
        if all(status == "SKIP" for status in statuses):
            return "SKIP"
        return "PASS"

    @classmethod
    def from_cases(cls, run_id: str, cases: Sequence[RunCaseReport]) -> RunReport:
        return cls(
            run_id=run_id,
            overall=cls.aggregate_overall([case.status for case in cases]),
            cases=[RunCaseReportJson.from_row(case) for case in cases],
        )


@dataclass(frozen=True, slots=True)
class HistoryRecord:
    run_id: str
    status: str | None
    started_at: str | None
    ended_at: str | None
    case_id: str | None
    asset_key: str | None
    checks: tuple[CheckReport, ...]
    metrics: tuple[MetricReport, ...]
    overall: CaseStatus

    @classmethod
    def from_run_row(
        cls,
        row: Mapping[str, Any],
        *,
        asset_key: str | None,
        checks: tuple[CheckReport, ...],
        metrics: tuple[MetricReport, ...],
    ) -> HistoryRecord:
        case_id_raw = row.get("case_id")
        return cls(
            run_id=str(row["run_id"]),
            status=_optional_str(row.get("status")),
            started_at=_optional_str(row.get("started_at")),
            ended_at=_optional_str(row.get("ended_at")),
            case_id=str(case_id_raw) if case_id_raw is not None else None,
            asset_key=asset_key,
            checks=checks,
            metrics=metrics,
            overall=CheckReport.aggregate_status(checks),
        )


class HistoryEntryJson(FrozenModel):
    run_id: str
    status: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    case_id: str | None = None
    asset_key: str | None = None
    checks: list[CheckReportJson] = []
    metrics: list[MetricReportJson] = []
    overall: CaseStatus

    @classmethod
    def from_record(cls, record: HistoryRecord) -> HistoryEntryJson:
        return cls(
            run_id=record.run_id,
            status=record.status,
            started_at=record.started_at,
            ended_at=record.ended_at,
            case_id=record.case_id,
            asset_key=record.asset_key,
            checks=[CheckReportJson.from_row(check) for check in record.checks],
            metrics=[MetricReportJson.from_row(metric) for metric in record.metrics],
            overall=record.overall,
        )


class HistoryListJson(FrozenModel):
    history: list[HistoryEntryJson]


class PromotedBaselineJson(FrozenModel):
    asset_key: str
    kind: str
    blessed_run_id: str
    output_handle: str
    env_class: str
    build_profile: str
    retained_marker: str | None = None


class RunCommandResultJson(FrozenModel):
    success: bool
    command: list[str]
    overall: CaseStatus
    failure_message: str | None = None
    run_id: str | None = None
    cases: list[RunCaseReportJson] = []
    promoted: list[PromotedBaselineJson] = []
    promote_warning: str | None = None


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _json_string_list(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, str):
        return ()
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed)


def _json_object(raw: object) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        return None
    return dict(parsed)


def _assessment_to_status(assessment: str | None) -> CaseStatus:
    # Historical Delta rows retain the pre-rename assessment value.
    if assessment in {"success", "pass"}:
        return "PASS"
    if assessment in {"fail", "error"}:
        return "FAIL"
    return "SKIP"
