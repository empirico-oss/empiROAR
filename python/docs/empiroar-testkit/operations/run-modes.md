# Run modes

`testkit run` has a few execution modes because local debugging, CI, and Dagster UI work need different tradeoffs. Most users should start with the default run mode, then add flags only when they need a specific behavior.

## What changes between modes

Every run has three parts:

1. Load configured cases from the default framework definitions module, unless `--module` overrides it.
2. Ask Dagster to materialize the selected assets and asset checks.
3. Reconcile the Dagster run into the testkit history store, then build a run report.

The mode flags change where Dagster runs, which Dagster instance keeps run records, and which filesystem roots receive outputs and history.

## How to run with the default mode

Default mode is the normal local and CI path:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
```

By default, testkit invokes Dagster through a subprocess equivalent to:

```bash
python -m dagster asset materialize -m empiroar.testkit.dagster.definitions --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
```

Testkit passes the resolved storage and history roots to that child process through environment variables. It uses a temporary Dagster home under the configured Dagster root, captures the Dagster run id from subprocess output, reconciles the run into history, and then prints a report.

Use default mode when:

- You want behavior close to a command-line Dagster run.
- You are running from CI.
- You want process isolation from the calling Python process.
- You do not need to inspect the run later in a persisted Dagster instance.

## How to use isolated roots

For local experiments and CI jobs, set per-run roots so outputs and history do not mix with your normal store:

```bash
RUN_ROOT="$(pwd)/.testkit-runs/pr-123"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"
```

`--storage-root` controls output blobs, stored under:

```text
{storage_root}/{asset_key_as_storage_path}/{run_id}/
```

`--history-store-root` controls Delta history tables such as `runs`, `tool_executions`, `metrics`, `check_results`, `artifacts`, and `baselines`.

Use per-run roots when:

- You are testing changes without touching shared local history.
- CI needs an artifact directory to upload.
- You want to promote a baseline only after reviewing a specific run.

To bless every tool output from a reviewed run without separate `testkit promote` commands, rerun with `--promote`:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --promote
```

`--promote` is intended for bootstrapping baselines when you accept the current outputs as the reference. See [Baseline promotion](baseline-promotion.md).

## How to run in process

`--in-process` runs Dagster materialization in the current Python process:

```bash
testkit run \
  --select "case:pheno_assoc_grid_perf" \
  --in-process \
  --json
```

Use this mode when:

- You are debugging Python resources, checks, or case registration.
- You are debugging a selection such as `case:pheno_assoc_grid_perf`, `speed:slow`, or `pheno_assoc_grid_perf/*` in the current process. Those tokens also work in subprocess mode: testkit rewrites them to Dagster asset keys before launch.
- You want errors to stay closer to the current process.
- Tests need to monkeypatch resources or definitions.

Avoid it for routine CI unless you have a reason. The subprocess mode is closer to how users run the CLI normally.

## How to see where a failure originated

By default a failing run reports a condensed error, for example `EmpiroarError: variant file missing`, with no stack. Add `--traceback` to keep the origin:

```bash
testkit run \
  --select "case:pheno_assoc_grid_perf" \
  --traceback
```

`--traceback` works in both run modes and changes only failure reporting:

- Dagster step failures are rendered with their stack and full `cause`/`context` chain instead of just the deepest exception message.
- Captured Dagster subprocess output is reported verbatim rather than being reduced to a one-line `Error: ...` summary or truncated to the last 40 lines.
- The text prints outside the boxed error panel, so `File "...", line N` frames are not wrapped or prefixed with border characters.

The same expanded text lands in `failure_message` when `--json` or `--json-output` is used.

## How to use a persisted Dagster instance

`--instance` tells `testkit run` to use the Dagster instance selected by `DAGSTER_HOME`:

```bash
export DAGSTER_HOME="$HOME/.empiroar_testkit/dagster"

testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --instance
```

Use a persisted instance when:

- You want Dagster run records to remain available after the command exits.
- You plan to inspect the run in Dagster UI.
- You need `testkit backfill --instance` to rebuild run-status history from that same instance.

Without `--instance`, testkit uses a temporary Dagster home for the run. That keeps local runs isolated, but it means the Dagster instance is not useful as a long-term run database.

## How to reconcile recent runs

`testkit run` reconciles the current run id when it can capture one. The `--since` flag limits the fallback reconciliation window:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --instance \
  --since 2026-06-01T00:00:00+00:00
```

Use `--since` when a persisted Dagster instance has many old runs and you only want testkit to consider recent run records.

For a standalone reconciliation pass, use:

```bash
testkit backfill --instance --since 2026-06-01T00:00:00+00:00
```

See [History](history.md) for backfill behavior.

## How exit codes work in each mode

`testkit run` reports two different outcomes:

- `success` in JSON is Dagster materialization success.
- `overall` in JSON is the aggregate testkit check status from history.

Default exit behavior treats failed checks as a failed command:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
```

The command returns:

| Condition | Exit code |
|-----------|-----------|
| Dagster materialization fails | 1 |
| Dagster succeeds and run report is `FAIL` | 1 |
| Dagster succeeds and run report is `PASS` | 0 |
| Dagster succeeds and run report is `SKIP` | 0 |

Use `--dagster-success-only` when a caller only cares whether Dagster completed:

```bash
testkit run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --dagster-success-only \
  --json
```

This is useful for workflows that collect the report and make their own decision later. Most CI gates should omit it so failed checks fail the job.

## How to launch Dagster UI

Use `testkit dev` for graph inspection and manual debugging:

```bash
testkit dev
```

By default, testkit materializes a framework-owned `workspace.yaml` into the configured testkit root and launches:

```bash
python -m dagster dev -w <cached-workspace.yaml>
```

The workspace points to `empiroar.testkit.dagster.definitions`, so users do not need to keep a project-local `workspace.yaml` for the default path.

Useful options:

```bash
testkit dev --host 0.0.0.0 --port 3000
testkit dev --dagster-home "$HOME/.empiroar_testkit/dagster"
testkit dev --ephemeral
testkit dev --workspace ./workspace.yaml
```

Use `--workspace` only for advanced Dagster setups that provide their own definitions module.

## How to choose a mode for CI

A practical CI command looks like this:

```bash
RUN_ROOT="$PWD/testkit-artifacts/$CI_COMMIT_SHA"

testkit --settings ./testkit.settings.yaml run \
  --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" \
  --storage-root "$RUN_ROOT/storage" \
  --history-store-root "$RUN_ROOT/history_store" \
  --json-output "$RUN_ROOT/report.json"
```

Recommended CI defaults:

- Use the default subprocess mode.
- Set explicit storage and history roots inside the CI artifact directory.
- Omit `--dagster-success-only` for gating jobs.
- Upload the JSON report and relevant history store artifacts.
- Sync or promote from reviewed CI history only after the run is accepted.

Use `--in-process` in CI only for targeted tests that need it. Use `--instance` only if CI provides a persistent `DAGSTER_HOME` and you need Dagster run records after the job.

## Gotchas

- `--json-output` writes a report file. Add `--json` if you also need JSON on stdout.
- `--instance` depends on `DAGSTER_HOME`. If different commands use different Dagster homes, backfill will not see the same runs.
- `testkit dev` is long-running and intended for humans. Do not use it as a CI command.
- In subprocess mode, testkit resolves `--select` to Dagster asset keys before launch. Tag tokens (`case:pheno_assoc_grid_perf`, `speed:slow`), tag prefixes, and path prefixes ending in `*` do not have to be paired with `--in-process`. A selection that matches no catalog case exits before Dagster starts.
- If no assets match a selection in in-process mode, the run raises an error. Use `testkit list --json` first when building new selections.

## Related docs

- [Dagster vs CLI](../getting-started/dagster-vs-cli.md)
- [CLI reference](cli-reference.md)
- [Run reports](run-reports.md)
- [History](history.md)
- [Settings](../configuration/settings.md)
