# History

History is the queryable record of testkit runs. It records run status, tool executions, metrics, checks, artifacts, and promoted baselines in Delta tables under the configured history root.

Use history to answer day-to-day questions:

- What ran most recently for this case?
- Which checks failed or skipped?
- Which metrics changed over time?
- Which output did we promote as a baseline?
- What should CI upload, sync, or backfill after a run?

History is not the raw output store. Raw tool outputs live under the storage root. History stores metadata and pointers to those outputs.

## What history records

The history store contains these tables:

| Table | What it records |
|-------|-----------------|
| `runs` | Dagster run status, timestamps, duration, retry number, case id, commit, PR number, environment class, build profile, invocation mechanism, labels, and failure reason. |
| `tool_executions` | One row per recorded tool asset output, including asset key, case id, tool, config hash, code-version fields, invocation mechanism, and output handle. |
| `metrics` | Numeric metric observations from tool outputs and checks. |
| `check_results` | Check outcome, skip reason, emitted metric names, artifact names, and baseline reference. |
| `artifacts` | Durable artifact files produced by tools or artifact-producing checks. |
| `baselines` | Blessed output pointers used by correctness and performance baseline checks. |

Rows are upserted by stable keys, so rerunning capture or backfill should not duplicate the same logical records.

## How storage and history roots differ

Storage root:

```text
~/.empiroar_testkit/storage/
```

The storage root contains output directories. A tool output is addressed by asset key and run id:

```text
{storage_root}/{asset_key_as_storage_path}/{run_id}/
```

History root:

```text
~/.empiroar_testkit/history_store/
```

The history root contains Delta tables. Reports, `testkit history`, baseline lookup, and cohort plots read from this root.

Override both roots for isolated runs:

```bash
RUN_ROOT="$(pwd)/.testkit-runs/local"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"
```

Use the same `--history-store-root` for later `history`, `promote`, `backfill`, and `cohort-plot` commands that should read that run.

## How to inspect recent history

Show the latest recorded runs:

```bash
testkit history
```

Show the latest run for the reference case:

```bash
testkit history --case pheno_assoc_grid_perf --latest
```

Show up to 20 matching runs as JSON:

```bash
testkit history \
  --case pheno_assoc_grid_perf \
  --limit 20 \
  --json
```

Read from a non-default history root:

```bash
testkit history \
  --history-store-root .testkit-runs/local/history_store \
  --latest \
  --json
```

Filter to runs that recorded a specific asset:

```bash
testkit history \
  --asset pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid \
  --limit 5
```

`testkit history --json` returns run entries with check and metric summaries. A typical entry looks like:

```json
{
  "run_id": "run-2",
  "status": "SUCCESS",
  "started_at": "2026-06-22T20:10:00+00:00",
  "ended_at": "2026-06-22T20:12:00+00:00",
  "case_id": "pheno_assoc_grid_perf",
  "checks": [
    {
      "check_key": "parquet_tables_match",
      "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
      "assessment": "success",
      "status": "PASS",
      "skip_reason": null,
      "metric_names": [],
      "artifact_names": [],
      "baseline_ref": {
        "blessed_run_id": "baseline-run-1",
        "kind": "correctness"
      }
    }
  ],
  "metrics": [
    {
      "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
      "metric": "duration_seconds",
      "value": 12.4,
      "unit": "s",
      "source": "metadata",
      "direction": "lower_is_better"
    }
  ],
  "overall": "PASS"
}
```

For the full report shape emitted immediately after a run, see [Run reports](run-reports.md).

## How history supports baselines

Baseline promotion writes a row to the `baselines` table and marks the promoted output as retained in the storage root. Later baseline-backed checks resolve that row by asset key, environment class, build profile, and baseline kind.

The normal first-run loop is:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" --json-output report.json
testkit history --case pheno_assoc_grid_perf --latest --json
testkit promote --asset pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid --kind correctness --run RUN_ID --output-type pheno_assoc_results
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" --json-output rerun.json
```

When bootstrapping a project, you can combine the run and promotion steps with `testkit run --promote`. See [Baseline promotion](baseline-promotion.md).

## How to sync history

Use `testkit sync` to copy history tables between roots. Either side may be local or an object-storage URI, including a mix of the two:

```bash
testkit sync \
  --from /mnt/ci/testkit/history_store \
  --to ~/.empiroar_testkit/history_store \
  --force

# Pull a shared S3 history store down for local inspection
testkit sync \
  --from s3://my-bucket/testkit/history_store \
  --to ~/.empiroar_testkit/history_store \
  --force
```

Print copied and readable tables as JSON:

```bash
testkit sync \
  --from /mnt/ci/testkit/history_store \
  --to ~/.empiroar_testkit/history_store \
  --force \
  --json
```

The JSON payload contains:

```json
{
  "copied_tables": ["runs", "tool_executions", "metrics"],
  "destination": "/home/user/.empiroar_testkit/history_store",
  "readable_tables": ["runs", "tool_executions", "metrics"],
  "source": "/mnt/ci/testkit/history_store"
}
```

Use sync when:

- CI uploaded a history store and you want to inspect it locally.
- You want to seed a local history root from a reviewed shared run.
- You need the `baselines` table from another root before rerunning checks locally.

Warning: `sync` replaces destination table directories for tables that exist in the source. It is a copy operation, not a row-level merge, so `--force` is required. Do not use a shared destination unless replacing its tables is intentional.

## How to backfill run status

Backfill reads Dagster run records and upserts rows into the `runs` table. It is useful when the Dagster sensor is not running, or when a run recorded tool outputs but the run-status row is missing or stale.

Backfill from a persisted Dagster instance:

```bash
export DAGSTER_HOME="$HOME/.empiroar_testkit/dagster"

testkit backfill \
  --instance \
  --since 2026-06-01T00:00:00+00:00
```

Backfill into a specific history root:

```bash
testkit backfill \
  --instance \
  --history-store-root .testkit-runs/local/history_store \
  --since 2026-06-01T00:00:00+00:00 \
  --json
```

The JSON payload is:

```json
{
  "since": "2026-06-01T00:00:00+00:00",
  "upserted_runs": 3
}
```

Use `--instance` for normal backfill. Without it, the command uses an ephemeral Dagster instance, which usually has no prior runs to read.

## How to plot metrics

Use `testkit cohort-plot` for a quick SVG trend from history metrics:

```bash
testkit cohort-plot \
  --metric duration_seconds \
  --output reports/duration_seconds.svg \
  --case-id pheno_assoc_grid_perf
```

Filter by environment class and build profile when comparing performance:

```bash
testkit cohort-plot \
  --metric duration_seconds \
  --output reports/duration_seconds-dev.svg \
  --case-id pheno_assoc_grid_perf \
  --env-class 32gb-x86_64-linux-local \
  --build-profile dev
```

Print plot metadata as JSON:

```bash
testkit cohort-plot \
  --metric duration_seconds \
  --output reports/duration_seconds.svg \
  --json
```

The JSON payload contains the metric name, number of plotted points, and output path.

## How to use history in CI

A common CI pattern:

```bash
RUN_ROOT="$PWD/testkit-artifacts/$CI_COMMIT_SHA"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"

testkit history \
  --history-store-root "$RUN_ROOT/history_store" \
  --latest \
  --json > "$RUN_ROOT/history-latest.json"
```

Upload:

- `report.json`
- `history-latest.json`
- The history root when you need later analysis or promotion
- Relevant output directories or log files from the storage root

Promote baselines only from reviewed runs. Promotion writes to the history root you provide, so point `--history-store-root` at the root that should hold the blessed baseline.

## Gotchas

- `testkit history --asset ASSET_KEY` filters matching runs by asset, but current history entries are run-level summaries. Use run reports or the `tool_executions` table when you need output handles for each asset.
- History tables are Delta directories. Copy the whole table directory, not only individual files.
- Baseline rows point to output directories. If you sync only history and not storage, promoted baselines may refer to output paths that do not exist on the local machine.
- The `runs` table is enriched from Dagster run records. If run-status data is missing, use `testkit backfill --instance`.
- Cohort plots are intentionally simple SVGs. For deeper analysis, read the Delta tables directly with Polars or another Delta reader.

## Related docs

- [CLI reference](cli-reference.md)
- [Run reports](run-reports.md)
- [Baseline promotion](baseline-promotion.md)
- [Run modes](run-modes.md)
- [Settings](../configuration/settings.md)
