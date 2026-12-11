"""Query helpers for latest runs, baselines, metric time-series, and cohorts."""

from __future__ import annotations

from pathlib import Path

import pytest

from empiroar.testkit.core.interfaces import (
    BaselineRecord,
    CohortFilter,
    MetricRecord,
    OutputHandleRecord,
    RunStatusRecord,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.reporting import query_history


@pytest.fixture
def history_store(tmp_path: Path) -> DeltaHistoryStore:
    return DeltaHistoryStore(root=str(tmp_path / "history_store"))


def _seed_history_store(history_store: DeltaHistoryStore) -> None:
    history_store.upsert_run_status(
        [
            RunStatusRecord(
                run_id="run-old",
                status="SUCCESS",
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:05:00+00:00",
                duration_seconds=300.0,
                retry_number=0,
                case_id="bt-default",
                commit="aaa",
                pr_number=None,
                env_class="m1-local",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={"suite": "bt"},
                failure_reason=None,
            ),
            RunStatusRecord(
                run_id="run-new",
                status="SUCCESS",
                started_at="2026-02-01T00:00:00+00:00",
                ended_at="2026-02-01T00:05:00+00:00",
                duration_seconds=250.0,
                retry_number=0,
                case_id="bt-default",
                commit="bbb",
                pr_number=None,
                env_class="m1-local",
                build_profile="dev",
                invocation_mechanism="pyo3",
                labels={"suite": "bt"},
                failure_reason=None,
            ),
            RunStatusRecord(
                run_id="run-other-case",
                status="SUCCESS",
                started_at="2026-02-02T00:00:00+00:00",
                ended_at="2026-02-02T00:05:00+00:00",
                duration_seconds=200.0,
                retry_number=0,
                case_id="other-case",
                commit="ccc",
                pr_number=None,
                env_class="cloud-xl",
                build_profile="release",
                invocation_mechanism="cli",
                labels={"suite": "smoke"},
                failure_reason=None,
            ),
        ]
    )

    for run_id, duration in (("run-old", 300.0), ("run-new", 250.0)):
        history_store.record_output(
            OutputHandleRecord(
                run_id=run_id,
                asset_key="gwas[regime=all-firth]",
                case_id="bt-default",
                tool="gwas",
                config_hash="cfg",
                commit="aaa" if run_id == "run-old" else "bbb",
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
                    asset_key="gwas[regime=all-firth]",
                    name="duration_seconds",
                    value=duration,
                    unit="s",
                    source="run_metadata",
                    direction="lower_is_better",
                )
            ],
        )

    history_store.upsert_baseline(
        BaselineRecord(
            asset_key="gwas[regime=all-firth]",
            env_class="m1-local",
            build_profile="dev",
            kind="correctness",
            blessed_run_id="run-old",
            output_handle="/tmp/run-old",
            commit="aaa",
            invocation_mechanism="pyo3",
            datasets={"genetic": "fixture@1"},
            tolerances={"rtol": 0.001},
            promoted_at="2026-01-01T00:00:00+00:00",
        )
    )


def test_latest_runs_orders_and_filters(history_store: DeltaHistoryStore) -> None:
    _seed_history_store(history_store)

    latest = history_store.latest_runs(case_id="bt-default", limit=1)
    assert latest.height == 1
    assert latest.row(0, named=True)["run_id"] == "run-new"

    by_asset = history_store.latest_runs(asset_key="gwas[regime=all-firth]", limit=2)
    assert by_asset.height == 2
    assert by_asset.row(0, named=True)["run_id"] == "run-new"


def test_blessed_baseline_pointer(history_store: DeltaHistoryStore) -> None:
    _seed_history_store(history_store)

    baseline = history_store.blessed_baseline(
        asset_key="gwas[regime=all-firth]",
        env_class="m1-local",
        build_profile="dev",
        kind="correctness",
    )
    assert baseline is not None
    assert baseline.blessed_run_id == "run-old"
    assert baseline.output_handle == "/tmp/run-old"
    assert baseline.datasets == {"genetic": "fixture@1"}


def test_metric_timeseries_filters_by_case_and_metric(
    history_store: DeltaHistoryStore,
) -> None:
    _seed_history_store(history_store)

    series = history_store.metric_timeseries(
        metric="duration_seconds",
        case_id="bt-default",
        asset_key="gwas[regime=all-firth]",
    )
    assert series.height == 2
    assert series.sort("started_at").row(0, named=True)["value"] == 300.0
    assert series.sort("started_at").row(1, named=True)["value"] == 250.0


def test_select_cohort_filters_runs(history_store: DeltaHistoryStore) -> None:
    _seed_history_store(history_store)

    cohort = history_store.select_cohort(
        CohortFilter(
            case_ids=("bt-default",),
            env_classes=("m1-local",),
            build_profiles=("dev",),
            invocation_mechanisms=("pyo3",),
            labels={"suite": "bt"},
            since="2026-01-15T00:00:00+00:00",
        )
    )
    assert cohort.height == 1
    assert cohort.row(0, named=True)["run_id"] == "run-new"


def test_query_history_includes_asset_key_from_tool_executions(
    history_store: DeltaHistoryStore,
) -> None:
    _seed_history_store(history_store)

    history = query_history(history_store, case_id="bt-default", latest=True)

    assert len(history) == 1
    assert history[0].asset_key == "gwas[regime=all-firth]"
