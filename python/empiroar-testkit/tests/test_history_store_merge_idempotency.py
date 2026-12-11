"""History-store idempotency and latest-record semantics for Delta tables."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pytest
from deltalake import write_deltalake

from empiroar.testkit.core.interfaces import (
    ArtifactRecord,
    BaselineRecord,
    CheckResultRecord,
    FailureRecord,
    MetricRecord,
    OutputHandleRecord,
    RunStatusRecord,
)
from empiroar.testkit.core.history_schemas import (
    BASELINES_TABLE,
    HISTORY_STORE_TABLES,
    METRICS_TABLE,
    TableSchema,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.sync import verify_history_store_readable


@pytest.fixture
def history_store(tmp_path: Path) -> DeltaHistoryStore:
    return DeltaHistoryStore(root=str(tmp_path / "history_store"))


def _output_handle(run_id: str = "run-1") -> OutputHandleRecord:
    return OutputHandleRecord(
        run_id=run_id,
        asset_key="gwas[regime=all-firth]",
        case_id="bt-default",
        tool="gwas",
        config_hash="abc123",
        commit="deadbeef",
        tool_version="0.1.0",
        build_profile="dev",
        feature_flags="",
        target_arch="x86_64",
        invocation_mechanism="pyo3",
        output_handle="/tmp/out/gwas",
    )


def test_history_store_documents_six_tables_with_keys() -> None:
    table_names = {table.name for table in HISTORY_STORE_TABLES}
    assert table_names == {
        "runs",
        "tool_executions",
        "metrics",
        "check_results",
        "artifacts",
        "baselines",
    }
    for table in HISTORY_STORE_TABLES:
        assert table.key_columns
        assert set(table.key_columns).issubset(set(table.columns))


def test_record_output_append_is_idempotent_on_read(
    history_store: DeltaHistoryStore,
) -> None:
    handle = _output_handle()
    metrics = [
        MetricRecord(
            run_id=handle.run_id,
            asset_key=handle.asset_key,
            name="duration_seconds",
            value=12.5,
            unit="s",
            source="run_metadata",
            direction="lower_is_better",
        )
    ]

    history_store.record_output(handle, metrics)
    history_store.record_output(
        OutputHandleRecord(
            **{
                **handle.__dict__,
                "output_handle": "/tmp/out/gwas-v2",
                "config_hash": "updated",
            }
        ),
        [
            MetricRecord(
                run_id=handle.run_id,
                asset_key=handle.asset_key,
                name="duration_seconds",
                value=13.0,
                unit="s",
                source="run_metadata",
                direction="lower_is_better",
            )
        ],
    )

    tool_executions = history_store.read_table("tool_executions")
    metric_rows = history_store.read_table("metrics")
    raw_tool_executions = pl.read_delta(
        str(history_store.table_path("tool_executions"))
    )
    raw_metric_rows = pl.read_delta(str(history_store.table_path("metrics")))

    assert tool_executions.height == 1
    assert tool_executions.row(0, named=True)["output_handle"] == "/tmp/out/gwas-v2"
    assert metric_rows.height == 1
    assert metric_rows.row(0, named=True)["value"] == 13.0
    assert raw_tool_executions.height == 2
    assert raw_metric_rows.height == 2


def test_upsert_run_status_reads_latest_status(
    history_store: DeltaHistoryStore,
) -> None:
    first = RunStatusRecord(
        run_id="run-1",
        status="STARTED",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at=None,
        duration_seconds=None,
        retry_number=0,
        case_id="bt-default",
        commit="aaa",
        pr_number=None,
        env_class="m1-local",
        build_profile="dev",
        invocation_mechanism="pyo3",
        labels={"suite": "bt"},
        failure_reason=None,
    )
    second = RunStatusRecord(
        run_id="run-1",
        status="SUCCESS",
        started_at="2026-01-01T00:00:00+00:00",
        ended_at="2026-01-01T00:10:00+00:00",
        duration_seconds=600.0,
        retry_number=0,
        case_id="bt-default",
        commit="aaa",
        pr_number="42",
        env_class="m1-local",
        build_profile="dev",
        invocation_mechanism="pyo3",
        labels={"suite": "bt"},
        failure_reason=None,
    )

    history_store.upsert_run_status([first])
    history_store.upsert_run_status([second])

    runs = history_store.read_table("runs")
    raw_runs = pl.read_delta(str(history_store.table_path("runs")))
    assert runs.height == 1
    row = runs.row(0, named=True)
    assert row["status"] == "SUCCESS"
    assert row["duration_seconds"] == 600.0
    assert row["pr_number"] == "42"
    assert raw_runs.height == 2


def test_record_check_append_is_idempotent_on_read(
    history_store: DeltaHistoryStore,
) -> None:
    first = CheckResultRecord(
        run_id="run-1",
        check_key="pvalue_concordance",
        asset_key="gwas[regime=all-firth]",
        assessment="success",
        skip_reason=None,
        metric_names=("max_pvalue_abs_delta",),
        artifact_names=(),
        baseline_ref={"run_id": "baseline-run"},
    )
    second = CheckResultRecord(
        run_id="run-1",
        check_key="pvalue_concordance",
        asset_key="gwas[regime=all-firth]",
        assessment="fail",
        skip_reason=None,
        metric_names=("max_pvalue_abs_delta", "num_mismatches"),
        artifact_names=("diff_table",),
        baseline_ref={"run_id": "baseline-run"},
    )

    history_store.record_check(first)
    history_store.record_check(second)

    checks = history_store.read_table("check_results")
    assert checks.height == 1
    row = checks.row(0, named=True)
    assert row["assessment"] == "fail"
    assert "num_mismatches" in row["metrics_json"]


def test_record_check_persists_metric_values(
    history_store: DeltaHistoryStore,
) -> None:
    record = CheckResultRecord(
        run_id="run-1",
        check_key="pvalue_concordance",
        asset_key="gwas[regime=all-firth]",
        assessment="fail",
        skip_reason=None,
        metric_names=("max_pvalue_abs_delta",),
        artifact_names=(),
        baseline_ref={"run_id": "baseline-run"},
        metrics=(
            MetricRecord(
                run_id="run-1",
                asset_key="gwas[regime=all-firth]",
                name="max_pvalue_abs_delta",
                value=0.889,
                unit="",
                source="pvalue_concordance",
                direction="lower_is_better",
            ),
        ),
    )

    history_store.record_check(record)

    metrics = pl.read_delta(str(history_store.table_path("metrics")))
    delta = metrics.filter(pl.col("metric") == "max_pvalue_abs_delta")
    assert delta.height == 1
    row = delta.row(0, named=True)
    assert row["run_id"] == "run-1"
    assert row["asset_key"] == "gwas[regime=all-firth]"
    assert row["value"] == pytest.approx(0.889)
    assert row["source"] == "pvalue_concordance"


def test_record_artifacts_append_is_idempotent_on_read(
    history_store: DeltaHistoryStore,
) -> None:
    first = ArtifactRecord(
        run_id="run-1",
        producer_key="cohort_plot",
        name="delta_plot",
        path="/tmp/plot-v1.png",
        kind="plot",
        mime_type="image/png",
    )
    second = ArtifactRecord(
        run_id="run-1",
        producer_key="cohort_plot",
        name="delta_plot",
        path="/tmp/plot-v2.png",
        kind="plot",
        mime_type="image/png",
    )

    history_store.record_artifacts([first])
    history_store.record_artifacts([second])

    artifacts = history_store.read_table("artifacts")
    assert artifacts.height == 1
    assert artifacts.row(0, named=True)["path"] == "/tmp/plot-v2.png"


def test_upsert_baseline_merge_is_idempotent(
    history_store: DeltaHistoryStore,
) -> None:
    first = BaselineRecord(
        asset_key="gwas[regime=all-firth]",
        env_class="m1-local",
        build_profile="dev",
        kind="correctness",
        blessed_run_id="baseline-run-1",
        output_handle="/tmp/baseline-v1",
        commit="aaa",
        invocation_mechanism="pyo3",
        datasets={"genetic": "fixture@1"},
        tolerances={"rtol": 0.001},
        promoted_at="2026-01-01T00:00:00+00:00",
    )
    second = BaselineRecord(
        asset_key="gwas[regime=all-firth]",
        env_class="m1-local",
        build_profile="dev",
        kind="correctness",
        blessed_run_id="baseline-run-2",
        output_handle="/tmp/baseline-v2",
        commit="bbb",
        invocation_mechanism="pyo3",
        datasets={"genetic": "fixture@2"},
        tolerances={"rtol": 0.002},
        promoted_at="2026-01-02T00:00:00+00:00",
    )

    history_store.upsert_baseline(first)
    history_store.upsert_baseline(second)

    baselines = pl.read_delta(str(history_store.table_path("baselines")))
    assert baselines.height == 1
    row = baselines.row(0, named=True)
    assert row["blessed_run_id"] == "baseline-run-2"
    assert row["output_handle"] == "/tmp/baseline-v2"


def test_concurrent_first_writers_all_land_in_one_table(tmp_path: Path) -> None:
    """Processes racing to create the same table keep every row.

    The three check steps of one case run as separate processes against a shared
    history store, so first-write concurrency is the normal case, not an edge one.
    Two things go wrong once the table directory exists but its first commit
    has not landed: the loser of the create race reads an uncommitted table and
    dies with ``TableNotFoundError``, and ``mode="overwrite"`` lets a second
    creator drop the winner's rows.
    """
    root = tmp_path / "history_store"
    writers = 6

    def record(index: int) -> None:
        DeltaHistoryStore(root=str(root)).record_output(
            _output_handle(f"run-{index}"), []
        )

    with ThreadPoolExecutor(max_workers=writers) as pool:
        for future in [pool.submit(record, index) for index in range(writers)]:
            future.result()

    executions = pl.read_delta(str(root / "tool_executions"))
    assert sorted(executions["run_id"].to_list()) == [
        f"run-{index}" for index in range(writers)
    ]


def test_concurrent_overlapping_appenders_read_latest_row_per_key(
    tmp_path: Path,
) -> None:
    root = tmp_path / "history_store"
    writers = 12

    def append(index: int) -> None:
        metric = f"metric-{index % 3}"
        DeltaHistoryStore(root=str(root))._merge_rows(
            METRICS_TABLE,
            [
                {
                    "run_id": "run-1",
                    "asset_key": "asset-1",
                    "metric": metric,
                    "value": float(index),
                    "unit": "count",
                    "source": "concurrent-test",
                    "direction": "higher_is_better",
                    "recorded_at": f"2026-01-01T00:00:00.{index:06d}+00:00",
                }
            ],
        )

    with ThreadPoolExecutor(max_workers=writers) as pool:
        for future in [pool.submit(append, index) for index in range(writers)]:
            future.result()

    metrics = DeltaHistoryStore(root=str(root)).read_table("metrics").sort("metric")
    assert metrics.select("metric", "value").rows() == [
        ("metric-0", 9.0),
        ("metric-1", 10.0),
        ("metric-2", 11.0),
    ]


def test_reads_and_readability_verification_bypass_stale_fsspec_gate(
    history_store: DeltaHistoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Committed tables remain readable when fsspec reports a stale negative."""
    history_store.record_output(_output_handle(), [])
    table_path = history_store.table_path("tool_executions")

    # Simulate s3fs's stale negative directory listing. The old existence gate
    # called is_dir() on this exact path before attempting a Delta read.
    monkeypatch.setattr(type(table_path / "_delta_log"), "is_dir", lambda _: False)

    assert history_store.read_table("tool_executions").height == 1
    assert verify_history_store_readable(history_store.root) == ["tool_executions"]


def test_uninitialized_table_directory_reads_as_empty(tmp_path: Path) -> None:
    """A table directory without a committed log reads as empty, not as an error."""
    root = tmp_path / "history_store"
    history_store = DeltaHistoryStore(root=str(root))
    # Exactly the state a writer leaves behind between mkdir and its first commit.
    (root / "tool_executions" / "_delta_log").mkdir(parents=True)

    assert history_store.read_table("tool_executions").is_empty()
    assert verify_history_store_readable(root) == []


def test_record_failure_append_is_idempotent_on_read(
    history_store: DeltaHistoryStore,
) -> None:
    first = FailureRecord(
        run_id="run-1",
        asset_key="gwas[regime=all-firth]",
        case_id="bt-default",
        failure_reason="OOM",
        recorded_at="2026-01-01T00:00:00+00:00",
    )
    second = FailureRecord(
        run_id="run-1",
        asset_key="gwas[regime=all-firth]",
        case_id="bt-default",
        failure_reason="segfault",
        recorded_at="2026-01-01T00:05:00+00:00",
    )

    history_store.record_failure(first)
    history_store.record_failure(second)

    runs = history_store.read_table("runs")
    assert runs.height == 1
    row = runs.row(0, named=True)
    assert row["status"] == "FAILURE"
    assert row["failure_reason"] == "segfault"


@pytest.mark.parametrize(
    ("full_schema", "new_column"),
    [(METRICS_TABLE, "direction"), (BASELINES_TABLE, "tolerances_json")],
)
def test_schema_evolution_reads_legacy_rows_and_writes_current_rows(
    tmp_path: Path,
    full_schema: TableSchema,
    new_column: str,
) -> None:
    """Current schemas can read and write tables created by an older schema."""
    reduced_schema = TableSchema(
        name=full_schema.name,
        key_columns=full_schema.key_columns,
        columns=tuple(column for column in full_schema.columns if column != new_column),
        description=full_schema.description,
        write_mode=full_schema.write_mode,
    )
    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))
    table_path = history_store.table_path(full_schema.name)
    old_row: dict[str, object] = {
        column: f"old-{column}" for column in reduced_schema.columns
    }
    old_row.update(
        {
            "recorded_at": "2026-01-01T00:00:00.000000+00:00",
            "value": 1.0,
        }
    )
    write_deltalake(
        str(table_path),
        pl.DataFrame([old_row], schema=reduced_schema.polars_schema()),
    )

    new_row: dict[str, object] = {
        column: f"new-{column}" for column in full_schema.columns
    }
    new_row.update(
        {
            "recorded_at": "2026-01-02T00:00:00.000000+00:00",
            "value": 2.0,
        }
    )
    history_store._merge_rows(full_schema, [new_row])

    rows = history_store.read_table(full_schema).sort("recorded_at")
    assert rows.columns == list(full_schema.columns)
    assert rows.row(0, named=True)[new_column] is None
    assert rows.row(1, named=True)[new_column] == f"new-{new_column}"
    assert rows.schema[new_column] == full_schema.polars_schema()[new_column]
    assert set(pl.read_delta(str(table_path)).columns).issubset(full_schema.columns)


def test_schema_evolution_drops_extra_physical_columns_on_read(tmp_path: Path) -> None:
    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))
    table_path = history_store.table_path(METRICS_TABLE.name)
    physical_schema = {**METRICS_TABLE.polars_schema(), "rolled_back_column": pl.Utf8}
    row = {
        "run_id": "run-1",
        "asset_key": "asset-1",
        "metric": "duration_seconds",
        "value": 1.0,
        "unit": "s",
        "source": "test",
        "direction": "lower_is_better",
        "recorded_at": "2026-01-01T00:00:00.000000+00:00",
        "rolled_back_column": "discard me",
    }
    write_deltalake(str(table_path), pl.DataFrame([row], schema=physical_schema))

    rows = history_store.read_table(METRICS_TABLE)
    assert rows.columns == list(METRICS_TABLE.columns)
    assert "rolled_back_column" not in rows.columns
