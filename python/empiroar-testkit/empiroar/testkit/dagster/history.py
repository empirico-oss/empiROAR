"""Polars/Delta implementation of HistoryStore."""

from __future__ import annotations

import json
from typing import Sequence

import dagster as dg
from empiroar.testkit.dagster.utils import now_iso_utc
import polars as pl
from upath import UPath
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import CommitFailedError, DeltaError, TableNotFoundError

from empiroar.testkit.core.interfaces import (
    ArtifactRecord,
    BaselineKind,
    BaselineRecord,
    CheckResultRecord,
    CohortFilter,
    FailureRecord,
    MetricRecord,
    OutputHandleRecord,
    RunStatusRecord,
    dumps_json,
)
from empiroar.testkit.core.history_schemas import (
    ARTIFACTS_TABLE,
    BASELINES_TABLE,
    CHECK_RESULTS_TABLE,
    METRICS_TABLE,
    HISTORY_STORE_TABLES,
    RUNS_TABLE,
    TOOL_EXECUTIONS_TABLE,
    TableSchema,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from empiroar.testkit.core.logs import get_logger
from empiroar.testkit.core.paths import PathLike, to_upath


def delta_table_initialized(table_path: PathLike) -> bool:
    """Report whether ``table_path`` holds a Delta table with a committed version.

    The directory existing is not the same thing: ``write_deltalake`` creates it
    before writing ``_delta_log/00000000000000000000.json``, so a reader that gates
    on the directory can open a table that has no log segment yet and fail with
    ``TableNotFoundError``. Only a committed entry in ``_delta_log`` makes the table
    readable, and that is what this checks.

    Takes any path-like: the store addresses its tables with ``UPath`` (a remote
    root must keep its authority), while callers that already hold a local
    ``pathlib.Path`` should not have to convert first.

    Args:
        table_path: Directory a Delta table is expected at.

    Returns:
        True when at least one commit is present in the table's log.
    """
    log_dir = to_upath(table_path) / "_delta_log"
    if not log_dir.is_dir():
        return False
    return any(entry.suffix == ".json" for entry in log_dir.iterdir())


def _create_delta_table(table_path: UPath, frame: pl.DataFrame) -> bool:
    """Try to create ``table_path`` from ``frame``, reporting whether this call won.

    ``mode="error"`` rather than ``mode="overwrite"`` so that exactly one of several
    concurrent creators wins: overwrite would let a second writer replace the first
    one's committed rows instead of merging into them.

    Args:
        table_path: Directory to create the Delta table at.
        frame: Initial rows.

    Returns:
        True when this call created the table; False when another writer already did,
        leaving the caller to merge into the existing table instead.
    """
    try:
        write_deltalake(str(table_path), frame, mode="error")
    except DeltaError:
        return False
    return True


class DeltaHistoryStore(dg.ConfigurableResource):
    """Delta history store with idempotent MERGE on documented keys.

    ``root`` is a local directory or an object-storage URI (``s3://``, ``gs://``).
    It is held as a string because Dagster resource config admits only JSON
    primitives, and re-wrapped in :class:`upath.UPath` for path arithmetic --
    ``pathlib.Path`` would collapse ``s3://bucket/x`` to ``s3:/bucket/x``, and the
    resulting single-slash string addresses a local ``s3:`` directory instead of
    the bucket.
    """

    root: str

    @property
    def root_path(self) -> UPath:
        return to_upath(self.root)

    def table_path(self, table_name: str) -> UPath:
        return self.root_path / table_name

    def record_output(
        self,
        handle: OutputHandleRecord,
        metrics: Sequence[MetricRecord],
    ) -> None:
        recorded_at = now_iso_utc()
        self._merge_rows(
            TOOL_EXECUTIONS_TABLE,
            [
                {
                    "run_id": handle.run_id,
                    "asset_key": handle.asset_key,
                    "case_id": handle.case_id,
                    "tool": handle.tool,
                    "config_hash": handle.config_hash,
                    "commit": handle.commit,
                    "tool_version": handle.tool_version,
                    "build_profile": handle.build_profile,
                    "feature_flags": handle.feature_flags,
                    "target_arch": handle.target_arch,
                    "invocation_mechanism": handle.invocation_mechanism,
                    "output_handle": handle.output_handle,
                    "recorded_at": recorded_at,
                }
            ],
        )
        if metrics:
            self._merge_rows(
                METRICS_TABLE,
                [
                    {
                        "run_id": metric.run_id,
                        "asset_key": metric.asset_key,
                        "metric": metric.name,
                        "value": metric.value,
                        "unit": metric.unit,
                        "source": metric.source,
                        "direction": metric.direction,
                        "recorded_at": recorded_at,
                    }
                    for metric in metrics
                ],
            )

    def record_check(self, result: CheckResultRecord) -> None:
        recorded_at = now_iso_utc()
        self._merge_rows(
            CHECK_RESULTS_TABLE,
            [
                {
                    "run_id": result.run_id,
                    "check_key": result.check_key,
                    "asset_key": result.asset_key,
                    "assessment": result.assessment,
                    "skip_reason": result.skip_reason,
                    "metrics_json": json.dumps(list(result.metric_names)),
                    "artifacts_json": json.dumps(list(result.artifact_names)),
                    "baseline_ref_json": dumps_json(result.baseline_ref),
                    "recorded_at": recorded_at,
                }
            ],
        )
        # Persist the numeric check metrics alongside tool metrics so history
        # and run reports surface the values (e.g. max_pvalue_abs_delta), not
        # just the metric names on the check row. The metrics table key is
        # (run_id, asset_key, metric); check metric names do not collide with
        # tool-execution metric names on the same asset.
        if result.metrics:
            self._merge_rows(
                METRICS_TABLE,
                [
                    {
                        "run_id": metric.run_id,
                        "asset_key": metric.asset_key,
                        "metric": metric.name,
                        "value": metric.value,
                        "unit": metric.unit,
                        "source": metric.source,
                        "direction": metric.direction,
                        "recorded_at": recorded_at,
                    }
                    for metric in result.metrics
                ],
            )

    def record_artifacts(self, artifacts: Sequence[ArtifactRecord]) -> None:
        if not artifacts:
            return
        recorded_at = now_iso_utc()
        self._merge_rows(
            ARTIFACTS_TABLE,
            [
                {
                    "run_id": artifact.run_id,
                    "producer_key": artifact.producer_key,
                    "name": artifact.name,
                    "path": artifact.path,
                    "kind": artifact.kind,
                    "mime_type": artifact.mime_type,
                    "recorded_at": recorded_at,
                }
                for artifact in artifacts
            ],
        )

    def record_failure(self, failure: FailureRecord) -> None:
        self._merge_rows(
            RUNS_TABLE,
            [
                {
                    "run_id": failure.run_id,
                    "status": "FAILURE",
                    "started_at": failure.recorded_at,
                    "ended_at": failure.recorded_at,
                    "duration_seconds": None,
                    "retry_number": 0,
                    "case_id": failure.case_id,
                    "commit": None,
                    "pr_number": None,
                    "env_class": None,
                    "build_profile": None,
                    "invocation_mechanism": None,
                    "labels_json": dumps_json(
                        {"asset_key": failure.asset_key} if failure.asset_key else {}
                    ),
                    "failure_reason": failure.failure_reason,
                    "recorded_at": failure.recorded_at,
                }
            ],
        )

    def upsert_run_status(self, runs: Sequence[RunStatusRecord]) -> None:
        if not runs:
            return
        recorded_at = now_iso_utc()
        self._merge_rows(
            RUNS_TABLE,
            [
                {
                    "run_id": run.run_id,
                    "status": run.status,
                    "started_at": run.started_at,
                    "ended_at": run.ended_at,
                    "duration_seconds": run.duration_seconds,
                    "retry_number": run.retry_number,
                    "case_id": run.case_id,
                    "commit": run.commit,
                    "pr_number": run.pr_number,
                    "env_class": run.env_class,
                    "build_profile": run.build_profile,
                    "invocation_mechanism": run.invocation_mechanism,
                    "labels_json": dumps_json(run.labels),
                    "failure_reason": run.failure_reason,
                    "recorded_at": recorded_at,
                }
                for run in runs
            ],
        )

    def upsert_baseline(self, baseline: BaselineRecord) -> None:
        self._merge_rows(
            BASELINES_TABLE,
            [
                {
                    "asset_key": baseline.asset_key,
                    "env_class": baseline.env_class,
                    "build_profile": baseline.build_profile,
                    "kind": baseline.kind,
                    "blessed_run_id": baseline.blessed_run_id,
                    "output_handle": baseline.output_handle,
                    "commit": baseline.commit,
                    "invocation_mechanism": baseline.invocation_mechanism,
                    "datasets_json": dumps_json(baseline.datasets),
                    "tolerances_json": dumps_json(baseline.tolerances),
                    "promoted_at": baseline.promoted_at,
                    "recorded_at": now_iso_utc(),
                }
            ],
        )

    def latest_runs(
        self,
        *,
        case_id: str | None = None,
        asset_key: str | None = None,
        limit: int = 10,
    ) -> pl.DataFrame:
        runs = self._read_table(RUNS_TABLE)
        if runs.is_empty():
            return runs

        if asset_key is not None:
            tool_executions = self._read_table(TOOL_EXECUTIONS_TABLE)
            if tool_executions.is_empty():
                return runs.head(0)
            matching_run_ids = (
                tool_executions.filter(pl.col("asset_key") == asset_key)
                .select("run_id")
                .unique()
            )
            runs = runs.join(matching_run_ids, on="run_id", how="inner")

        if case_id is not None:
            runs = runs.filter(pl.col("case_id") == case_id)

        return runs.sort("started_at", descending=True).head(limit)

    def blessed_baseline(
        self,
        *,
        asset_key: str,
        env_class: str,
        build_profile: str,
        kind: BaselineKind,
    ) -> BaselineRecord | None:
        baselines = self._read_table(BASELINES_TABLE)
        if baselines.is_empty():
            return None

        rows = baselines.filter(
            (pl.col("asset_key") == asset_key)
            & (pl.col("env_class") == env_class)
            & (pl.col("build_profile") == build_profile)
            & (pl.col("kind") == kind)
        )
        if rows.is_empty():
            return None

        row = rows.sort("promoted_at", descending=True).row(0, named=True)
        return _baseline_from_row(row)

    def lookup_tool_execution(
        self,
        *,
        asset_key: str,
        run_id: str,
    ) -> dict[str, object] | None:
        tool_executions = self._read_table(TOOL_EXECUTIONS_TABLE)
        if tool_executions.is_empty():
            return None
        rows = tool_executions.filter(
            (pl.col("asset_key") == asset_key) & (pl.col("run_id") == run_id)
        )
        if rows.is_empty():
            return None
        return rows.row(0, named=True)

    def case_id_for_run(self, run_id: str) -> str | None:
        """Return the canonical case id recorded for a run, if unambiguous."""
        tool_executions = self._read_table(TOOL_EXECUTIONS_TABLE)
        if tool_executions.is_empty():
            return None
        case_ids = _unique_case_ids(tool_executions.filter(pl.col("run_id") == run_id))
        if len(case_ids) == 1:
            return case_ids[0]
        case_ids = _unique_case_ids(
            tool_executions.filter(pl.col("output_handle").str.ends_with(run_id))
        )
        if len(case_ids) == 1:
            return case_ids[0]
        return None

    def metric_timeseries(
        self,
        *,
        metric: str,
        asset_key: str | None = None,
        case_id: str | None = None,
        env_class: str | None = None,
        build_profile: str | None = None,
        invocation_mechanism: str | None = None,
        commit: str | None = None,
        since: str | None = None,
    ) -> pl.DataFrame:
        metrics = self._read_table(METRICS_TABLE)
        if metrics.is_empty():
            return metrics

        metrics = metrics.filter(pl.col("metric") == metric)
        if asset_key is not None:
            metrics = metrics.filter(pl.col("asset_key") == asset_key)

        runs = self._read_table(RUNS_TABLE)
        if runs.is_empty():
            return metrics

        joined = metrics.join(runs, on="run_id", how="left", suffix="_run")
        joined = _apply_run_filters(
            joined,
            case_id=case_id,
            env_class=env_class,
            build_profile=build_profile,
            invocation_mechanism=invocation_mechanism,
            commit=commit,
            since=since,
            until=None,
        )
        return joined.sort("started_at")

    def select_cohort(self, cohort_filter: CohortFilter) -> pl.DataFrame:
        runs = self._read_table(RUNS_TABLE)
        if runs.is_empty():
            return runs

        filtered = _apply_run_filters(
            runs,
            case_id=None,
            case_ids=cohort_filter.case_ids,
            env_class=None,
            env_classes=cohort_filter.env_classes,
            build_profile=None,
            build_profiles=cohort_filter.build_profiles,
            invocation_mechanism=None,
            invocation_mechanisms=cohort_filter.invocation_mechanisms,
            commit=None,
            commits=cohort_filter.commits,
            since=cohort_filter.since,
            until=cohort_filter.until,
            status=cohort_filter.status,
            labels=cohort_filter.labels,
        )

        if cohort_filter.asset_keys:
            tool_executions = self._read_table(TOOL_EXECUTIONS_TABLE)
            if tool_executions.is_empty():
                return filtered.head(0)
            matching_run_ids = (
                tool_executions.filter(
                    pl.col("asset_key").is_in(cohort_filter.asset_keys)
                )
                .select("run_id")
                .unique()
            )
            filtered = filtered.join(matching_run_ids, on="run_id", how="inner")

        return filtered.sort("started_at", descending=True)

    def table_schemas(self) -> tuple[TableSchema, ...]:
        return HISTORY_STORE_TABLES

    def read_table(self, table: str | TableSchema) -> pl.DataFrame:
        """Load a history table by schema object or registered table name."""
        if isinstance(table, str):
            table = next(
                registered
                for registered in self.table_schemas()
                if registered.name == table
            )
        return self._read_table(table)

    def _merge_rows(self, table: TableSchema, rows: list[dict[str, object]]) -> None:
        if not rows:
            return

        frame = pl.DataFrame(rows, schema=table.polars_schema())
        table_path = self.table_path(table.name)

        # Append tables avoid Delta MERGE conflicts between concurrent check processes.
        # Their complete rows are reduced to the latest row per documented key on read.
        if table.write_mode == "append":
            self._append_rows(table, table_path, frame)
            return

        if not delta_table_initialized(table_path) and _create_delta_table(
            table_path, frame
        ):
            return

        # TableNotFoundError is retried alongside CommitFailedError because the check
        # steps of one case run as concurrent processes against a shared history store:
        # a writer that lost the create race above can reach this merge while the
        # winner has made the directory but not yet committed
        # `_delta_log/00000000000000000000.json`, and the read of an uncommitted table
        # fails with "No files in log segment" rather than a commit conflict.
        @retry(
            reraise=True,
            stop=stop_after_attempt(10),
            wait=wait_random_exponential(min=0.5, max=10, multiplier=1),
            retry=retry_if_exception_type((CommitFailedError, TableNotFoundError)),
        )
        def _merge() -> dict:
            delta_table = DeltaTable(str(table_path))
            return (
                delta_table.merge(
                    frame.to_arrow(),
                    predicate=table.merge_predicate(),
                    source_alias="source",
                    target_alias="target",
                    merge_schema=True,
                )
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute()
            )

        operation_metdata = _merge()
        log = get_logger()
        log.debug(
            f"Merged {len(rows)} rows into {table.name}\nOperation metadata:\n {json.dumps(operation_metdata, indent=2)}"
        )

    def _append_rows(
        self, table: TableSchema, table_path: UPath, frame: pl.DataFrame
    ) -> None:
        """Append complete rows, retrying Delta commit conflicts defensively."""

        @retry(
            reraise=True,
            stop=stop_after_attempt(10),
            wait=wait_random_exponential(min=0.5, max=10, multiplier=1),
            retry=retry_if_exception_type((CommitFailedError, TableNotFoundError)),
        )
        def _append() -> None:
            write_deltalake(str(table_path), frame, mode="append", schema_mode="merge")

        _append()
        get_logger().debug(f"Appended {frame.height} rows into {table.name}")

    def _read_table(self, table: TableSchema) -> pl.DataFrame:
        table_path = self.table_path(table.name)
        try:
            delta_table = DeltaTable(str(table_path))
            frame = pl.read_delta(delta_table)
        except TableNotFoundError:
            # A concurrent writer can create a table directory before its first
            # commit lands. Treat that state, and truly absent tables, as empty.
            return pl.DataFrame(schema=table.polars_schema())
        for column, dtype in table.polars_schema().items():
            if column not in frame.columns:
                frame = frame.with_columns(pl.lit(None, dtype=dtype).alias(column))
        frame = frame.select(table.columns)
        if table.write_mode == "append":
            return frame.sort("recorded_at", descending=True).unique(
                subset=table.key_columns,
                keep="first",
                maintain_order=True,
            )
        return frame


def _unique_case_ids(frame: pl.DataFrame) -> list[str]:
    if frame.is_empty():
        return []
    case_ids = frame.select("case_id").unique().to_series().to_list()
    return [str(case_id) for case_id in case_ids if case_id]


def _baseline_from_row(row: dict[str, object]) -> BaselineRecord:
    datasets_raw = row.get("datasets_json")
    tolerances_raw = row.get("tolerances_json")
    datasets = json.loads(datasets_raw) if isinstance(datasets_raw, str) else {}
    tolerances = json.loads(tolerances_raw) if isinstance(tolerances_raw, str) else {}
    return BaselineRecord(
        asset_key=str(row["asset_key"]),
        env_class=str(row["env_class"]),
        build_profile=str(row["build_profile"]),
        kind=str(row["kind"]),  # type: ignore[arg-type]
        blessed_run_id=str(row["blessed_run_id"]),
        output_handle=str(row["output_handle"]),
        commit=str(row["commit"]),
        invocation_mechanism=str(row["invocation_mechanism"]),
        datasets={str(key): str(value) for key, value in datasets.items()},
        tolerances={str(key): float(value) for key, value in tolerances.items()},
        promoted_at=str(row["promoted_at"]),
    )


def _apply_run_filters(
    frame: pl.DataFrame,
    *,
    case_id: str | None,
    case_ids: tuple[str, ...] | None = None,
    env_class: str | None,
    env_classes: tuple[str, ...] | None = None,
    build_profile: str | None,
    build_profiles: tuple[str, ...] | None = None,
    invocation_mechanism: str | None,
    invocation_mechanisms: tuple[str, ...] | None = None,
    commit: str | None,
    commits: tuple[str, ...] | None = None,
    since: str | None,
    until: str | None,
    status: str | None = None,
    labels: dict[str, str] | None = None,
) -> pl.DataFrame:
    filtered = frame
    if case_id is not None:
        filtered = filtered.filter(pl.col("case_id") == case_id)
    if case_ids:
        filtered = filtered.filter(pl.col("case_id").is_in(case_ids))
    if env_class is not None:
        filtered = filtered.filter(pl.col("env_class") == env_class)
    if env_classes:
        filtered = filtered.filter(pl.col("env_class").is_in(env_classes))
    if build_profile is not None:
        filtered = filtered.filter(pl.col("build_profile") == build_profile)
    if build_profiles:
        filtered = filtered.filter(pl.col("build_profile").is_in(build_profiles))
    if invocation_mechanism is not None:
        filtered = filtered.filter(
            pl.col("invocation_mechanism") == invocation_mechanism
        )
    if invocation_mechanisms:
        filtered = filtered.filter(
            pl.col("invocation_mechanism").is_in(invocation_mechanisms)
        )
    if commit is not None:
        filtered = filtered.filter(pl.col("commit") == commit)
    if commits:
        filtered = filtered.filter(pl.col("commit").is_in(commits))
    if since is not None:
        filtered = filtered.filter(pl.col("started_at") >= since)
    if until is not None:
        filtered = filtered.filter(pl.col("started_at") <= until)
    if status is not None:
        filtered = filtered.filter(pl.col("status") == status)
    if labels:
        for key, value in labels.items():
            filtered = filtered.filter(
                pl.col("labels_json").str.contains(f'"{key}": "{value}"')
            )
    return filtered


def satisfies_history_store(candidate: object) -> bool:
    """Runtime check that an object implements HistoryStore."""
    required = (
        "record_output",
        "record_check",
        "record_artifacts",
        "record_failure",
        "upsert_run_status",
        "upsert_baseline",
        "latest_runs",
        "blessed_baseline",
        "metric_timeseries",
        "select_cohort",
    )
    return all(callable(getattr(candidate, name, None)) for name in required)
