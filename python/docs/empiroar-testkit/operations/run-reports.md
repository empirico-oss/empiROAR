# Run reports

`testkit run --json` emits a machine-readable report for CI jobs, agents, and scripts. The report combines Dagster execution status with testkit check results recorded in history.

Use the report when you need to decide whether a run passed, find failed checks, collect metric values, or locate output logs and artifacts.

## What the report contains

The report is built from the history store after a Dagster materialization. It has run-level fields and one entry per recorded tool asset.

Top-level fields:

| Field | Meaning |
|-------|---------|
| `run_id` | Dagster run id, when testkit captured one. |
| `overall` | Aggregate testkit status: `PASS`, `FAIL`, or `SKIP`. |
| `cases` | Recorded tool assets for the run. Each entry includes checks, metrics, logs, and artifacts. |
| `success` | Dagster materialization success. This is not the same as `overall`. |
| `command` | Command testkit used to invoke Dagster, or `["materialize"]` for in-process runs. |
| `failure_message` | Short failure message when Dagster failed or testkit could extract one. `--traceback` replaces it with the full stack and `cause` chain. |
| `promoted` | Present when `--promote` was set. Lists each baseline written during the run: asset key, kind, blessed run id, output handle, and scope fields. Empty when `--promote` was not used or promotion was skipped. |
| `promote_warning` | Set when `--promote` was requested but no baselines were written. Common causes: run `overall` is `FAIL`, or no `tool_executions` rows matched the run id. |

`testkit run --json-output PATH` writes the same payload to a file. If you pass `--json-output` without `--json`, stdout stays human-readable or quiet, and the JSON goes only to the file.

## How to create a report

Print JSON to stdout:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --json
```

Write JSON for CI:

```bash
RUN_ROOT="$(pwd)/testkit-artifacts"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"
```

Print and write JSON:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --json \
  --json-output report.json
```

## Example report

This example shows the important fields. Paths and run ids are shortened.

```json
{
  "cases": [
    {
      "artifact_paths": [],
      "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
      "case_id": "pheno_assoc_grid_perf",
      "checks": [
        {
          "artifact_names": [],
          "assessment": "success",
          "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
          "baseline_ref": {
            "blessed_run_id": "baseline-run-1",
            "kind": "correctness"
          },
          "check_key": "parquet_tables_match",
          "metric_names": [],
          "skip_reason": null,
          "status": "PASS"
        },
        {
          "artifact_names": [],
          "assessment": "success",
          "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
          "baseline_ref": {
            "blessed_run_id": "baseline-run-1",
            "kind": "performance"
          },
          "check_key": "perf_within_baseline",
          "metric_names": ["duration_seconds"],
          "skip_reason": null,
          "status": "PASS"
        }
      ],
      "log_paths": [
        "/tmp/testkit/storage/pheno_assoc_grid_perf__pheno_assoc_b8_block_25x25_grid/run-2/logs/tool.log"
      ],
      "metrics": [
        {
          "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
          "direction": "lower_is_better",
          "metric": "duration_seconds",
          "source": "metadata",
          "unit": "s",
          "value": 12.4
        }
      ],
      "output_paths": [
        "/tmp/testkit/storage/pheno_assoc_grid_perf__pheno_assoc_b8_block_25x25_grid/run-2"
      ],
      "status": "PASS"
    }
  ],
  "command": ["materialize"],
  "failure_message": null,
  "overall": "PASS",
  "run_id": "run-2",
  "success": true
}
```

## How to read status

`success` answers "Did Dagster materialize successfully?"

`overall` answers "Did the recorded testkit checks pass?"

Use both:

| `success` | `overall` | Meaning | CI action |
|-----------|-----------|---------|-----------|
| `true` | `PASS` | Dagster ran and checks passed. | Pass. |
| `true` | `FAIL` | Dagster ran, but at least one recorded check failed. | Fail unless the job is collecting data only. |
| `true` | `SKIP` | Dagster ran, but no checks ran or all recorded checks skipped. | Usually pass for first-run setup, but review why checks skipped. |
| `false` | Any value | Dagster failed or no run id was captured. | Fail. Read `failure_message`. |

By default, `testkit run` returns exit code 1 for `success: false` and for `overall: FAIL`. `--dagster-success-only` ignores `overall: FAIL` for the exit code, but the JSON still reports the failed checks.

## How case status is aggregated

Each `cases[]` entry represents one recorded tool asset, not necessarily a whole logical test case. The entry status is computed from its check list:

| Check set | Case status |
|-----------|-------------|
| Any check has `status: "FAIL"` | `FAIL` |
| No checks, or all checks are `SKIP` | `SKIP` |
| Checks are only `PASS` and `SKIP`, with at least one `PASS` | `PASS` |

Top-level `overall` applies the same idea across case entries:

- Any failed case makes `overall: FAIL`.
- All skipped cases make `overall: SKIP`.
- Otherwise the report is `PASS`.

## How to read checks

Each check entry contains:

| Field | Meaning |
|-------|---------|
| `check_key` | Check name recorded by the asset check. |
| `asset_key` | Asset key the check is attached to. |
| `assessment` | Raw assessment recorded in history, usually `success`, `fail`, or null. Runs recorded before the `pass` → `success` rename still show `pass`. |
| `status` | Normalized status for automation: `PASS`, `FAIL`, or `SKIP`. |
| `skip_reason` | Reason a check skipped, when available. First baseline-backed checks often skip because no baseline exists. |
| `metric_names` | Metrics emitted by the check. Look for the values in the case `metrics` list or history tables. |
| `artifact_names` | Artifacts emitted by the check. Paths appear in `artifact_paths` when recorded. |
| `baseline_ref` | Baseline pointer used by the check, or null when no baseline was used. |

Common first-run behavior:

```json
{
  "assessment": null,
  "check_key": "pvalues_align",
  "skip_reason": "no baseline",
  "status": "SKIP"
}
```

That is expected before you promote a correctness or performance baseline. See [Baseline promotion](baseline-promotion.md).

## How to read metrics

Metrics come from tool output metadata and check results. Each metric entry contains:

| Field | Meaning |
|-------|---------|
| `metric` | Metric name, such as `duration_seconds`. |
| `value` | Numeric value. |
| `unit` | Unit string, such as `s`. |
| `source` | Where the metric came from, such as output metadata or a check. |
| `direction` | Optimization direction, for example `lower_is_better`. |
| `asset_key` | Asset that produced the metric. |

Metrics are also stored in history, which lets you build trends with `testkit cohort-plot`. See [History](history.md).

## How to find logs and artifacts

`output_paths` contains the output directory testkit expects for each asset and run id. It is separate from logs so consumers can distinguish output roots from files.

`log_paths` contains only log file paths discovered beneath each output root's `logs` directory. Consumers that need diagnostics from an output root must scan only its `logs/**` and `metadata/**` children; do not copy the entire root because it can contain large result trees.

`artifact_paths` contains durable artifacts recorded by tool assets or artifact-producing checks. Empty lists are normal for checks that only produce pass/fail results.

Upload these paths as CI artifacts when a run fails or when you need long-term debugging evidence.

## How failure reports look

If Dagster fails before a run id is captured, the JSON has no case entries:

```json
{
  "cases": [],
  "command": ["python", "-m", "dagster", "asset", "materialize"],
  "failure_message": "Invalid selection string: case:pheno_assoc_grid_perf",
  "overall": "SKIP",
  "success": false
}
```

When a run id exists, testkit still tries to build the report from history and adds `failure_message` to the payload.

`failure_message` is condensed by default: for a Dagster step failure it holds only the deepest exception message, and unparsed subprocess output is truncated. Pass `testkit run --traceback` to get the full stack and `cause` chain (and untruncated captured output) in `failure_message` and in human-readable output.

## Gotchas

- `cases[]` is assembled from recorded `tool_executions`. If a tool failed before recording an output handle, that asset may not appear in `cases[]`; use `failure_message` and Dagster logs.
- `overall: SKIP` is not a failure by itself. It often means baseline-backed checks have not been promoted yet, or a selected asset has no checks.
- `success: true` does not mean checks passed. Always inspect `overall` for gating.
- `--dagster-success-only` changes only the process exit code. It does not change report contents.
- Selection errors can happen before a run id exists. In that case, expect `success: false`, `cases: []`, and a `failure_message`.

## Related docs

- [CLI reference](cli-reference.md)
- [Run modes](run-modes.md)
- [History](history.md)
- [Baseline promotion](baseline-promotion.md)
