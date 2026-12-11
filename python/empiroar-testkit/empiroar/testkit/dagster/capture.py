"""Capture hooks, enrichment sensor, and backfill."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Sequence

from dagster import (
    DagsterInstance,
    HookContext,
    RunsFilter,
    SensorEvaluationContext,
    SensorResult,
    SkipReason,
    failure_hook,
    sensor,
)

from empiroar.testkit.core.interfaces import FailureRecord, RunStatusRecord
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.utils import case_id_from_tags, now_iso_utc

if TYPE_CHECKING:
    from dagster._core.storage.dagster_run import RunRecord

SENSOR_MIN_INTERVAL_SECONDS = 30
CURSOR_PREFIX = "updated_after:"


@failure_hook(required_resource_keys={"history_store"})
def record_failure(context: HookContext) -> None:
    history_store: DeltaHistoryStore = context.resources.history_store
    exception = context.op_exception
    step_key = context.step_key or ""
    reason = str(exception) if exception else "unknown failure"
    labels: dict[str, str] = {}
    if step_key:
        labels["failed_step"] = step_key
    run_tags = _run_tags(context)
    case_id = case_id_from_tags(run_tags)
    history_store.record_failure(
        FailureRecord(
            run_id=context.run_id,
            asset_key=step_key or None,
            case_id=case_id,
            failure_reason=reason,
            recorded_at=now_iso_utc(),
        )
    )
    history_store.upsert_run_status(
        [
            RunStatusRecord(
                run_id=context.run_id,
                status="FAILURE",
                started_at=now_iso_utc(),
                ended_at=now_iso_utc(),
                duration_seconds=None,
                retry_number=0,
                case_id=case_id,
                commit=_tag_value(context, "commit"),
                pr_number=_tag_value(context, "pr_number"),
                env_class=_tag_value(context, "env_class"),
                build_profile=_tag_value(context, "build_profile"),
                invocation_mechanism=_tag_value(context, "invocation_mechanism"),
                labels=labels,
                failure_reason=reason,
            )
        ]
    )


failure_hook_placeholder = record_failure


@sensor(minimum_interval_seconds=SENSOR_MIN_INTERVAL_SECONDS)
def enrich_run_status(
    context: SensorEvaluationContext,
    history_store: DeltaHistoryStore,
) -> SensorResult | SkipReason:
    updated_after = _cursor_to_updated_after(context.cursor)
    records = _fetch_run_records(context.instance, updated_after=updated_after)
    if not records:
        return SkipReason("no new runs since cursor")

    statuses = [
        _status_with_inferred_case_id(record, history_store) for record in records
    ]
    history_store.upsert_run_status(statuses)
    next_cursor = _advance_cursor(records)
    return SensorResult(cursor=next_cursor)


def backfill_history_store(
    instance: DagsterInstance,
    history_store: DeltaHistoryStore,
    *,
    since: str | None = None,
) -> int:
    updated_after = _parse_since(since)
    records = _fetch_run_records(instance, updated_after=updated_after)
    if not records:
        return 0
    history_store.upsert_run_status(
        [_status_with_inferred_case_id(record, history_store) for record in records]
    )
    return len(records)


def _status_with_inferred_case_id(
    record: RunRecord,
    history_store: DeltaHistoryStore,
) -> RunStatusRecord:
    status = run_record_to_status(record)
    if not status.case_id:
        inferred = history_store.case_id_for_run(status.run_id)
        if inferred:
            status = replace(status, case_id=inferred)
    return status


def run_record_to_status(record: RunRecord) -> RunStatusRecord:
    run = record.dagster_run
    tags = dict(run.tags)
    labels = {
        key: value
        for key, value in tags.items()
        if key
        not in {
            "commit",
            "pr_number",
            "env_class",
            "build_profile",
            "invocation_mechanism",
            "suite",
            "case_id",
            "case",
        }
    }
    started_at = _epoch_to_iso(record.start_time) or _dt_to_iso(record.create_timestamp)
    ended_at = _epoch_to_iso(record.end_time)
    duration = None
    if record.start_time is not None and record.end_time is not None:
        duration = record.end_time - record.start_time
    return RunStatusRecord(
        run_id=run.run_id,
        status=str(run.status.value),
        started_at=started_at,
        ended_at=ended_at,
        duration_seconds=duration,
        retry_number=int(tags.get("retry_number", 0) or 0),
        case_id=case_id_from_tags(tags),
        commit=tags.get("commit"),
        pr_number=tags.get("pr_number"),
        env_class=tags.get("env_class"),
        build_profile=tags.get("build_profile"),
        invocation_mechanism=tags.get("invocation_mechanism"),
        labels=labels,
        failure_reason=tags.get("failure_reason"),
    )


def _fetch_run_records(
    instance: DagsterInstance,
    *,
    updated_after: datetime | None,
) -> Sequence[RunRecord]:
    filters = RunsFilter(updated_after=updated_after) if updated_after else None
    return instance.get_run_records(filters=filters, ascending=True)


def _cursor_to_updated_after(cursor: str | None) -> datetime | None:
    if not cursor:
        return None
    if cursor.startswith(CURSOR_PREFIX):
        raw = cursor.removeprefix(CURSOR_PREFIX)
        return datetime.fromisoformat(raw)
    try:
        payload = json.loads(cursor)
        raw = payload.get("updated_after")
        if isinstance(raw, str):
            return datetime.fromisoformat(raw)
    except json.JSONDecodeError:
        return None
    return None


def _advance_cursor(records: Sequence[RunRecord]) -> str:
    latest = max(record.update_timestamp for record in records)
    return f"{CURSOR_PREFIX}{latest.isoformat()}"


def _parse_since(since: str | None) -> datetime | None:
    if since is None:
        return None
    return datetime.fromisoformat(since)


def _epoch_to_iso(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def _dt_to_iso(value: datetime) -> str:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc).isoformat()
    return value.isoformat()


def _run_tags(context: HookContext) -> dict[str, str]:
    run = context.instance.get_run_by_id(context.run_id)
    if run is None:
        return {}
    return dict(run.tags)


def _tag_value(context: HookContext, key: str) -> str | None:
    value = _run_tags(context).get(key)
    return str(value) if value is not None else None
