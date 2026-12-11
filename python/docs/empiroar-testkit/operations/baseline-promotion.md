# Baseline promotion

Baseline promotion blesses one recorded tool output as the comparison point for later correctness or performance checks.

Promotion is explicit. Testkit will not choose a baseline just because a run passed. A user or CI workflow must select the run, asset key, baseline kind, and history root that should store the blessed pointer.

## What promotion writes

`testkit promote` does two things:

1. Writes or replaces a row in the `baselines` history table.
2. Writes a `.testkit-retained` marker in the promoted output directory so cleanup jobs can keep it.

The baseline row records:

- Asset key
- Baseline kind: `correctness` or `performance`
- Blessed run id
- Output handle
- Environment class
- Build profile
- Commit
- Invocation mechanism
- Promotion timestamp

Later baseline-backed checks use the baseline row to load the blessed output and compare it with the current run.

## How to promote all outputs from a run

When you are setting up testkit for a project and want the current run to become the baseline for every tool execution that ran, use `testkit run --promote`:

```bash
testkit run \
  --select "suite:my-suite" \
  --promote \
  --json-output run-report.json
```

`--promote` is off by default. When enabled, testkit promotes every recorded tool execution in the successful run to the default baseline kinds for its output type:

| Output type | Baselines promoted |
|-------------|-------------------|
| `gwas_results` | `correctness` and `performance` |
| `meta_results` | `correctness` and `performance` |
| `pheno_assoc_results` | `correctness` and `performance` |
| `loco_offsets` | `performance` |

Promotion runs after materialization and history reconciliation, using the same `promote_baseline` path as `testkit promote`. The run report JSON includes a `promoted` array with one entry per baseline row written.

Use `--promote` when:

- You are bootstrapping baselines for a new project or suite.
- You accept the current outputs as the blessed reference without promoting asset by asset.

Prefer explicit `testkit promote` when:

- You need to bless only one asset or one baseline kind.
- You are promoting from reviewed CI artifacts after a separate candidate run.
- Different assets in the same run need different promotion decisions.
- The run `overall` status is `FAIL` and you still want to bless outputs from that run.

`testkit run --promote` skips promotion when `overall` is `FAIL` and sets `promote_warning` in JSON output. Use `testkit promote` for those runs instead.

### Promote a recorded run after checks fail

`testkit promote-run --run RUN_ID` bulk-promotes recorded tool executions without applying the run report's check-`FAIL` gate. This supports an intentional baseline reseed: comparisons against the old baseline may fail even though tool execution completed correctly.

The command does not establish that execution was complete. Before promotion, automation must independently require the run report's execution `success` field to be `true`; `overall` may still be `FAIL`:

```bash
execution_success="$(jq -r '.success' run-report.json)"
test "$execution_success" = true

run_id="$(jq -r '.run_id' run-report.json)"
testkit promote-run --run "$run_id" --json
```

For each recorded tool execution, testkit infers the output type from asset metadata in the definitions module and applies that type's default baseline kinds. It reports executions with no default kinds in `skipped`, including their asset key, output type, and reason. A mixed run promotes eligible outputs and reports the rest. A convert-only run is a successful classified no-op: it exits `0`, reports its execution in `skipped`, and has `promoted_count: 0`. A run with no matching tool-execution rows exits `1`.

The baseline seed workflow uses this sequence: run the suite, require execution `success == true`, allow check `overall == FAIL`, then call `promote-run`. This permits deliberate reseeding without blessing partial outputs from a failed Dagster execution.

## How correctness and performance baselines differ

Use `correctness` for output-value comparisons such as `pvalues_align` (gwas) or `parquet_tables_match` (pheno-assoc).

Use `performance` for runtime or metric comparisons such as `perf_within_baseline`.

Most baseline-backed cases need both:

```bash
testkit promote --asset ASSET_KEY --kind correctness --run RUN_ID --output-type pheno_assoc_results
testkit promote --asset ASSET_KEY --kind performance --run RUN_ID --output-type pheno_assoc_results
```

Promote the two kinds separately. That lets you update performance expectations without changing the correctness reference, or update correctness after a deliberate output change without changing performance history.

## How to choose a run

Promote only a run that you have reviewed.

A normal first-run flow:

```bash
RUN_ROOT="$(pwd)/.testkit-runs/baseline-candidate"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"
```

To promote every tool output from that run in one step, add `--promote`:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --promote \
  --json-output "$RUN_ROOT/report.json"
```

The report JSON then includes a `promoted` array alongside `cases`. Human-readable output prints a promotion summary after the run report.

Read the run id:

```bash
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path(".testkit-runs/baseline-candidate/report.json").read_text())
print(report["run_id"])
PY
```

Review the report before promotion:

```bash
testkit history \
  --history-store-root "$RUN_ROOT/history_store" \
  --latest \
  --json
```

First baseline-backed runs often show skipped checks with `skip_reason: "no baseline"`. That does not mean the output is bad. It means there was no blessed output to compare against yet.

## How to choose an asset key

Copy asset keys from command output. Do not retype grid-expanded keys by hand.

List configured assets:

```bash
testkit list --json
```

Or inspect a run report:

```bash
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path(".testkit-runs/baseline-candidate/report.json").read_text())
for case in report["cases"]:
    print(case["asset_key"], case["status"])
PY
```

Use the asset key exactly as printed. For example:

```bash
ASSET_KEY="pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid"
```

For the smallest asset in the shipped case:

```bash
ASSET_KEY="pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
```

Whether a case is authored in YAML or Python (the shipped `pheno_assoc_grid_perf` case is Python), promotion uses the runtime asset key from `testkit list --json` or a run report.

## How to promote

Promote a correctness baseline:

```bash
testkit promote \
  --asset "$ASSET_KEY" \
  --kind correctness \
  --run "$RUN_ID" \
  --output-type pheno_assoc_results \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store"
```

Promote a performance baseline:

```bash
testkit promote \
  --asset "$ASSET_KEY" \
  --kind performance \
  --run "$RUN_ID" \
  --output-type pheno_assoc_results \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store"
```

Print the promoted record as JSON:

```bash
testkit promote \
  --asset "$ASSET_KEY" \
  --kind correctness \
  --run "$RUN_ID" \
  --output-type pheno_assoc_results \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json
```

Example JSON:

```json
{
  "asset_key": "pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid",
  "blessed_run_id": "run-1",
  "build_profile": "dev",
  "commit": "abc123",
  "env_class": "32gb-x86_64-linux-local",
  "invocation_mechanism": "pyo3",
  "kind": "correctness",
  "output_handle": "/tmp/testkit/storage/pheno_assoc_grid_perf__pheno_assoc_b8_block_25x25_grid/run-1",
  "promoted_at": "2026-06-22T20:30:00+00:00",
  "retained_marker": "/tmp/testkit/storage/pheno_assoc_grid_perf__pheno_assoc_b8_block_25x25_grid/run-1/.testkit-retained"
}
```

## How to set output type and scope fields

`--output-type` tells testkit which reader to use when it inspects the promoted output. It defaults to `gwas_results`; for the shipped `pheno_assoc_grid_perf` assets pass `pheno_assoc_results`.

```bash
testkit promote \
  --asset "$ASSET_KEY" \
  --kind correctness \
  --run "$RUN_ID" \
  --output-type pheno_assoc_results
```

Promotion can infer some fields:

| Field | Default behavior |
|-------|------------------|
| `env_class` | Derived from output metadata when the reader supports it. |
| `build_profile` | Read from `tool_executions` history for the asset and run, or `dev` if missing. |
| `commit` | Read from `tool_executions` history, or empty string if missing. |
| `invocation_mechanism` | Read from `tool_executions` history, or `pyo3` if missing. |

Override them only when the recorded provenance is missing or wrong:

```bash
testkit promote \
  --asset "$ASSET_KEY" \
  --kind performance \
  --run "$RUN_ID" \
  --output-type pheno_assoc_results \
  --env-class 32gb-x86_64-linux-local \
  --build-profile dev \
  --commit "$GIT_SHA" \
  --invocation-mechanism pyo3
```

Performance baselines are especially sensitive to scope. Do not compare performance across different environment classes, build profiles, or invocation mechanisms unless you are deliberately testing that difference.

## How to rerun after promotion

After promoting, rerun with the same roots or with a history root that contains the baseline row:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/rerun-report.json"
```

In the rerun report:

- `baseline_ref` should be present on baseline-backed checks.
- Checks that previously skipped with `no baseline` should now pass or fail.
- The promoted baseline output should remain marked with `.testkit-retained`.

Read the check details:

```bash
python3 - <<'PY'
import json
from pathlib import Path

report = json.loads(Path(".testkit-runs/baseline-candidate/rerun-report.json").read_text())
for case in report["cases"]:
    for check in case["checks"]:
        print(case["asset_key"], check["check_key"], check["status"], check["baseline_ref"])
PY
```

## How to promote from CI

A safe CI promotion process has two phases.

First, CI creates artifacts:

```bash
RUN_ROOT="$PWD/testkit-artifacts/$CI_COMMIT_SHA"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"
```

Upload the report, history root, and relevant storage output.

Second, a reviewed promotion job or local operator promotes from those artifacts:

```bash
testkit promote \
  --asset "$ASSET_KEY" \
  --kind correctness \
  --run "$RUN_ID" \
  --output-type pheno_assoc_results \
  --storage-root /path/to/reviewed/storage \
  --history-store-root /path/to/shared/history_store
```

Use a shared history root only after the candidate output has been accepted. Promotion replaces the baseline row for the same asset key, environment class, build profile, and kind.

## Gotchas

- Promotion fails if the output directory for the asset and run does not exist under `--storage-root`.
- `testkit run --promote` skips promotion when run `overall` is `FAIL` and writes `promote_warning` to the JSON report.
- `testkit run --promote` warns when no `tool_executions` rows match the run id (`promote_warning` in JSON).
- Promotion writes to the history root you provide. If you promote into an isolated local history root, other runs will not see that baseline unless they use or sync that root.
- The baseline row points to an output path. If you move history without moving storage, later checks may not be able to load the baseline output.
- Copy asset keys from `testkit list --json` or the run report. Grid-expanded asset keys are easy to mistype.
- Use `--output-type` that matches the promoted output. A reader mismatch can make environment-class inference or baseline loading fail.
- First-run `SKIP` for `no baseline` is expected. A later `SKIP` after promotion usually means the run did not see the same history root, scope, or asset key.

## Related docs

- [History](history.md)
- [Run reports](run-reports.md)
- [CLI reference](cli-reference.md)
- [Run modes](run-modes.md)
