# Metrics

Metrics are numeric observations attached to a run. They give you history you can compare across runs, show in reports, and plot for trend review.

Use metrics when a value should be tracked over time. Use checks when a value should pass, fail, or skip a run. Many useful checks also emit metrics so the report explains how close the run was to the threshold.

## What a metric contains

A `Metric` has:

| Field | Meaning | Example |
|-------|---------|---------|
| `name` | Stable identifier for the observation. | `duration_seconds` |
| `value` | Numeric value. | `184.3` |
| `unit` | Unit string, or `None` when unitless. | `s`, `GiB`, `rows`, `ratio` |
| `source` | Where the value came from. | `run_metadata`, `perf_vs_baseline` |
| `direction` | How to interpret changes. | `lower_is_better`, `higher_is_better`, `neutral` |

Stable names matter. History and cohort plots group by `name`, so changing `duration_seconds` to `runtime_seconds` starts a new series.

## Where metrics come from

### Tool output metadata

Tool outputs can carry run metadata. When testkit stores an output handle, it extracts durable metric observations from that metadata and writes them to the history store.

Current built-in output metrics include:

| Metric | Unit | Source | Direction |
|--------|------|--------|-----------|
| `duration_seconds` | `s` | `run_metadata` | `lower_is_better` |
| `mem_resident_max_gib` | `GiB` | `run_metadata` | `lower_is_better` |

These metrics are the primary source for history queries and cohort plots.

### Check results

Checks can return metrics through `CheckResult.metrics`. Built-in examples include:

| Check | Metric names |
|-------|--------------|
| `PValueConcordance` | `max_pvalue_abs_delta` |
| `PerfVsBaseline` | `duration_seconds_ratio`, `duration_seconds`, `mem_resident_max_gib_ratio`, `mem_resident_max_gib` when the source metadata is available |

Check metrics appear in Dagster check metadata. Testkit also records the metric names on the check result so run reports can show which measurements the check produced.

Current gotcha: the durable metric time-series table is populated from tool output metadata. Check result history records metric names, not a separate value row for each check metric. If you need a metric for cohort plots today, prefer a value that comes from output metadata, or confirm that your reporting path reads check metadata directly.

## How metrics appear in reports

`testkit run --json` and `--json-output` build reports from the history store.

Case-level `metrics` entries come from the durable metrics table (values here are example values):

```json
{
  "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
  "metric": "duration_seconds",
  "value": 184.3,
  "unit": "s",
  "source": "run_metadata",
  "direction": "lower_is_better"
}
```

Check entries include the names of metrics emitted by that check:

```json
{
  "check_key": "perf_within_baseline",
  "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
  "assessment": "success",
  "status": "PASS",
  "skip_reason": null,
  "metric_names": ["duration_seconds_ratio", "duration_seconds"],
  "artifact_names": [],
  "baseline_ref": {
    "kind": "performance",
    "blessed_run_id": "..."
  }
}
```

Use [Run reports](../operations/run-reports.md) for the full report shape.

## How to inspect metric history

Show recent history:

```bash
testkit history --case pheno_assoc_grid_perf --latest --json
```

Plot a metric across a cohort:

```bash
testkit cohort-plot \
  --metric duration_seconds \
  --case-id pheno_assoc_grid_perf \
  --build-profile dev \
  --output duration.svg
```

Cohort plots read named metric observations from history, then filter runs by fields such as case id, environment class, and build profile.

For history storage, sync, and backfill behavior, see [History](../operations/history.md).

## How performance checks use metrics

`PerfVsBaseline` reads performance values from current and baseline output metadata. It compares ratios against thresholds and emits ratio metrics with `direction="lower_is_better"`.

The default behavior depends on build profile:

- `dev` and `debug` compare duration and warn on regressions.
- `release` and `production` compare duration and memory when available and fail on regressions.

Small baseline values get wider tolerance floors. This avoids noisy failures when a five-second run becomes seven seconds or a small memory value changes by a small absolute amount.

See [Checks and baselines](./checks-and-baselines.md) for baseline promotion and scope rules.

## How to emit metrics from a custom check

Return metrics in `CheckResult.metrics`:

```python
from empiroar.testkit.core.value_objects import CheckResult, Metric

metric = Metric(
    name="parquet_row_count",
    value=125000.0,
    unit="rows",
    source="min_parquet_rows",
    direction="higher_is_better",
)

result = CheckResult.success(metrics=(metric,))
```

Use this for values that explain a check result. For example, a minimum-row check should emit the actual row count, not only fail with `"too few rows"`.

See [Custom checks](./custom-checks.md) for a complete check module.

## Naming recommendations

Use metric names as long-lived data contracts.

- Use snake case, for example `duration_seconds` or `max_pvalue_abs_delta`.
- Include the unit in the name when it prevents ambiguity, such as `_seconds` or `_gib`.
- Do not include run ids, asset keys, dates, commits, or thresholds in the metric name. Those belong in history fields or check details.
- Keep one meaning per name. If the calculation changes in a non-compatible way, use a new metric name.
- Keep units stable. If seconds become milliseconds, rename the metric.
- Use a consistent `source` for a family of metrics.
- Set `direction` so reports and humans know whether a larger value is good.

## When to use alternatives

- Use a check without metrics when the result is binary and the numeric value is not useful later.
- Use an artifact check when the useful output is a plot, table, or file rather than one number.
- Use baseline promotion when the important question is "does this match a blessed output?"
- Use a custom output reader when the value lives in a new output format.

## Gotchas

- Metric names are case-sensitive.
- Cohort plots need durable metric rows in history, not only check metric names.
- Missing output metadata means runtime and memory metrics may be absent.
- A skipped check can still name metrics only if the check returns them. Most first-run baseline skips return no metrics.
- `direction` is interpretive. It does not make a value pass or fail by itself.

## Related docs

- [Checks and baselines](./checks-and-baselines.md)
- [Custom checks](./custom-checks.md)
- [History](../operations/history.md)
- [Run reports](../operations/run-reports.md)
- [Baseline promotion](../operations/baseline-promotion.md)
