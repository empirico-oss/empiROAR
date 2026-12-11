"""Delta history store table keys and columns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import polars as pl


@dataclass(frozen=True)
class TableSchema:
    """Documented Delta table layout, write mode, and deduplication keys."""

    name: str
    key_columns: tuple[str, ...]
    columns: tuple[str, ...]
    description: str
    write_mode: Literal["append", "merge"]

    def polars_schema(self) -> dict[str, pl.DataType]:
        return {name: _COLUMN_TYPES[name] for name in self.columns}

    def merge_predicate(
        self, *, source_alias: str = "source", target_alias: str = "target"
    ) -> str:
        clauses = [
            f"{target_alias}.{column} = {source_alias}.{column}"
            for column in self.key_columns
        ]
        return " AND ".join(clauses)


_COLUMN_TYPES: dict[str, pl.DataType] = cast(
    dict[str, pl.DataType],
    {
        "run_id": pl.Utf8,
        "asset_key": pl.Utf8,
        "metric": pl.Utf8,
        "check_key": pl.Utf8,
        "producer_key": pl.Utf8,
        "name": pl.Utf8,
        "env_class": pl.Utf8,
        "build_profile": pl.Utf8,
        "kind": pl.Utf8,
        "status": pl.Utf8,
        "started_at": pl.Utf8,
        "ended_at": pl.Utf8,
        "duration_seconds": pl.Float64,
        "retry_number": pl.Int64,
        "case_id": pl.Utf8,
        "commit": pl.Utf8,
        "pr_number": pl.Utf8,
        "invocation_mechanism": pl.Utf8,
        "labels_json": pl.Utf8,
        "failure_reason": pl.Utf8,
        "tool": pl.Utf8,
        "config_hash": pl.Utf8,
        "tool_version": pl.Utf8,
        "feature_flags": pl.Utf8,
        "target_arch": pl.Utf8,
        "output_handle": pl.Utf8,
        "value": pl.Float64,
        "unit": pl.Utf8,
        "source": pl.Utf8,
        "direction": pl.Utf8,
        "assessment": pl.Utf8,
        "skip_reason": pl.Utf8,
        "metrics_json": pl.Utf8,
        "artifacts_json": pl.Utf8,
        "baseline_ref_json": pl.Utf8,
        "path": pl.Utf8,
        "mime_type": pl.Utf8,
        "blessed_run_id": pl.Utf8,
        "datasets_json": pl.Utf8,
        "tolerances_json": pl.Utf8,
        "promoted_at": pl.Utf8,
        "recorded_at": pl.Utf8,
    },
)

RUNS_TABLE = TableSchema(
    name="runs",
    key_columns=("run_id",),
    columns=(
        "run_id",
        "status",
        "started_at",
        "ended_at",
        "duration_seconds",
        "retry_number",
        "case_id",
        "commit",
        "pr_number",
        "env_class",
        "build_profile",
        "invocation_mechanism",
        "labels_json",
        "failure_reason",
        "recorded_at",
    ),
    description="TestRun status, timing, retries, and labels (commit, PR, env class).",
    write_mode="append",
)

TOOL_EXECUTIONS_TABLE = TableSchema(
    name="tool_executions",
    key_columns=("run_id", "asset_key"),
    columns=(
        "run_id",
        "asset_key",
        "case_id",
        "tool",
        "config_hash",
        "commit",
        "tool_version",
        "build_profile",
        "feature_flags",
        "target_arch",
        "invocation_mechanism",
        "output_handle",
        "recorded_at",
    ),
    description="Per-asset tool invocation identity, CodeVersion fields, and output handle.",
    write_mode="append",
)

METRICS_TABLE = TableSchema(
    name="metrics",
    key_columns=("run_id", "asset_key", "metric"),
    columns=(
        "run_id",
        "asset_key",
        "metric",
        "value",
        "unit",
        "source",
        "direction",
        "recorded_at",
    ),
    description="Named metric observations captured at materialization or check evaluation.",
    write_mode="append",
)

CHECK_RESULTS_TABLE = TableSchema(
    name="check_results",
    key_columns=("run_id", "check_key"),
    columns=(
        "run_id",
        "check_key",
        "asset_key",
        "assessment",
        "skip_reason",
        "metrics_json",
        "artifacts_json",
        "baseline_ref_json",
        "recorded_at",
    ),
    description="Asset-check outcomes with links to emitted metrics, artifacts, and baseline.",
    write_mode="append",
)

ARTIFACTS_TABLE = TableSchema(
    name="artifacts",
    key_columns=("run_id", "producer_key", "name"),
    columns=(
        "run_id",
        "producer_key",
        "name",
        "path",
        "kind",
        "mime_type",
        "recorded_at",
    ),
    description="Produced artifact files (plots, tables) tied to a run and producer asset.",
    write_mode="append",
)

BASELINES_TABLE = TableSchema(
    name="baselines",
    key_columns=("asset_key", "env_class", "build_profile", "kind"),
    columns=(
        "asset_key",
        "env_class",
        "build_profile",
        "kind",
        "blessed_run_id",
        "output_handle",
        "commit",
        "invocation_mechanism",
        "datasets_json",
        "tolerances_json",
        "promoted_at",
        "recorded_at",
    ),
    description="Blessed tool-output pointers with provenance.",
    write_mode="merge",
)

HISTORY_STORE_TABLES: tuple[TableSchema, ...] = (
    RUNS_TABLE,
    TOOL_EXECUTIONS_TABLE,
    METRICS_TABLE,
    CHECK_RESULTS_TABLE,
    ARTIFACTS_TABLE,
    BASELINES_TABLE,
)
