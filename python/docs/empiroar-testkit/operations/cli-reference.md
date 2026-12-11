# CLI reference

The `testkit` command runs empiroar-testkit cases, records history, promotes baselines, and prints machine-readable reports for CI.

Use this page as a command map. For workflow guidance, see [Run modes](run-modes.md), [Run reports](run-reports.md), [History](history.md), and [Baseline promotion](baseline-promotion.md).

## What the CLI reads

Every command accepts the global settings flag:

```bash
testkit --settings ./testkit.settings.yaml list
```

If `--settings` is omitted, settings resolve through the normal settings discovery path. See [Settings](../configuration/settings.md).

The default definitions module is `empiroar.testkit.dagster.definitions`. It
resolves `providers.definitions` bundles and explicit `providers.*` entries,
including settings-owned `providers.case_files`. The checked-in provider is
`empiroar.e2e.provider:e2e_provider`, and YAML tool rows use `strategy`.

## How to list cases

Use `testkit list` to see the asset keys and labels that selection, history, and promotion commands use.

```bash
testkit list
testkit list --json
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--json` | Print `{"cases": [...]}`. |
| `--module MODULE` | Advanced override for a custom module with a `defs` export. |

JSON case entries include `test` (the asset key), `group`, `labels`, and `case_id`; `suite` is one of the labels.

## How to run cases

Run all configured cases:

```bash
testkit run
```

Run one reference asset:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
```

Tag and prefix tokens work in the default subprocess mode. Testkit resolves them to Dagster asset keys before launching the subprocess:

```bash
testkit run --select "case:pheno_assoc_grid_perf"
testkit run --select "pheno_assoc_grid_perf/*"
```

Bootstrap baselines for every tool execution in the run:

```bash
testkit run --select "suite:pheno_assoc" --promote
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--select TOKEN` | Select assets. Exact asset keys, prefix tokens ending in `*`, tag `key:value`, and tag prefix `key:value*` all work in subprocess mode: testkit resolves them to Dagster asset keys before launch. `--in-process` keeps the same tokens and matches them in the current process. Multiple tokens can be separated by spaces or commas. |
| `--json` | Print the run report as JSON. |
| `--json-output PATH` | Write the run report JSON to a file. If `--json` is not also set, the command writes the file without printing JSON to stdout. |
| `--storage-root PATH` | Override the output blob root for this run. |
| `--history-store-root PATH` | Override the Delta history store root for this run. |
| `--in-process` | Run with Dagster in the current Python process. Useful for local debugging and tests. |
| `--instance` | Use the persisted Dagster instance from `DAGSTER_HOME` instead of a temporary instance. |
| `--since ISO_DATETIME` | Limit run-status reconciliation or backfill to newer Dagster runs. |
| `--dagster-success-only` | Return exit code 0 when Dagster succeeds, even if recorded checks fail. |
| `--traceback` | Report full tracebacks for run failures instead of the condensed one-line error. Dagster step errors keep their stack and `cause` chain, the captured Dagster subprocess output is reported verbatim without truncation, and the text is printed outside the boxed error panel so `File "...", line N` frames stay copy-pasteable. |
| `--promote` | After a successful run, promote every recorded tool execution to the default correctness and performance baselines for its output type. Default is `false`. See [Baseline promotion](baseline-promotion.md). |
| `--module MODULE` | Advanced override for a custom module with a `defs` export. |

For the JSON payload, see [Run reports](run-reports.md). For when to use each run mode, see [Run modes](run-modes.md).

## How to inspect history

Show recent runs:

```bash
testkit history
```

Show the latest run for one case:

```bash
testkit history --case pheno_assoc_grid_perf --latest
```

Write JSON for automation:

```bash
testkit history --case pheno_assoc_grid_perf --limit 5 --json
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--case CASE_ID` | Filter to runs for a case id. |
| `--asset ASSET_KEY` | Filter to runs that recorded a tool execution for an asset. |
| `--latest` | Return only the newest matching run. |
| `--limit N` | Limit the number of run rows before `--latest` is applied. Default is 10. |
| `--history-store-root PATH` | Read history from a non-default root. |
| `--json` | Print `{"history": [...]}`. |

See [History](history.md) for what history records and how to use it.

## How to promote a baseline

Promote an output from a known run:

```bash
testkit promote \
  --asset pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid \
  --kind correctness \
  --run RUN_ID \
  --output-type pheno_assoc_results
```

Promote a pheno-assoc performance baseline and print JSON:

```bash
testkit promote \
  --asset pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid \
  --kind performance \
  --run RUN_ID \
  --output-type pheno_assoc_results \
  --json
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--asset ASSET_KEY` | Asset key to bless. Copy it from the `test` field of `testkit list --json` or from a run report. |
| `--kind correctness\|performance` | Baseline kind to write. |
| `--run RUN_ID` | Run id whose output should become the baseline. |
| `--output-type TYPE` | Reader type for the output. Defaults to `gwas_results`. |
| `--storage-root PATH` | Root where the run output directory exists. |
| `--history-store-root PATH` | History root where the baseline row is written. |
| `--build-profile PROFILE` | Override the build profile recorded on the baseline. |
| `--env-class CLASS` | Override the environment class. Otherwise testkit derives it from output metadata when possible. |
| `--commit SHA` | Override the commit recorded on the baseline. |
| `--invocation-mechanism pyo3\|cli` | Override the invocation mechanism recorded on the baseline. |
| `--json` | Print the promoted baseline record. |

See [Baseline promotion](baseline-promotion.md) before promoting a shared baseline.

## How to promote every recorded execution from a run

Use `promote-run` to bulk-promote an already recorded run independently of its check verdict:

```bash
testkit promote-run --run RUN_ID --json
```

`promote-run` reads the run's tool-execution rows, infers each output type from the configured Dagster definitions, and promotes the default baseline kinds for that type. `gwas_results`, `meta_results` and `pheno_assoc_results` produce correctness and performance baselines; `loco_offsets` produces only a performance baseline. Executions whose output type has no default baseline kinds, such as convert outputs, are reported in `skipped` rather than being described as missing.

Unlike `testkit run --promote`, this command has no check-`FAIL` gate. It also does not determine whether Dagster completed successfully. Automation must independently verify the run report's execution `success` before invoking it:

```bash
test "$(jq -r '.success' run-report.json)" = true
testkit promote-run --run RUN_ID --json
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--run RUN_ID` | Run whose recorded tool executions should be considered. |
| `--module MODULE` | Definitions module used to infer each asset's output type. |
| `--storage-root PATH` | Root containing the run outputs. |
| `--history-store-root PATH` | History root containing tool executions and receiving baseline rows. |
| `--json` | Print counts plus `promoted` and `skipped` arrays. |

Exit code `0` means the run had tool-execution rows and every row was either promoted or explicitly skipped. A convert-only run therefore exits `0` with `promoted_count: 0` and a populated `skipped` array. Exit code `1` means no tool-execution rows matched the run. Promotion errors, such as missing eligible output data, also fail the command.

## How to sync and backfill history

Copy local Delta history tables from one root to another:

```bash
testkit sync \
  --from /mnt/ci-history \
  --to ~/.empiroar_testkit/history_store \
  --force
```

Backfill run status from a persisted Dagster instance:

```bash
testkit backfill --instance --since 2026-06-01T00:00:00+00:00
```

Useful flags:

| Command | Flags |
|---------|-------|
| `sync` | `--from PATH`, `--to PATH`, `--force`, `--json`. `--source` and `--destination` are aliases. |
| `backfill` | `--since ISO_DATETIME`, `--instance`, `--history-store-root PATH`, `--json`. |

`sync` works on filesystem paths and replaces destination table directories that it copies; it does not merge rows. The required `--force` flag makes that destructive behavior explicit. Do not use a shared destination unless replacing its tables is intentional. `backfill --instance` reads from the Dagster instance selected by `DAGSTER_HOME`.

## How to plot a cohort metric

Create a simple SVG trend plot from history metrics:

```bash
testkit cohort-plot \
  --metric duration_seconds \
  --output reports/duration_seconds.svg \
  --case-id pheno_assoc_grid_perf
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--metric NAME` | Metric to plot. |
| `--output PATH` | SVG output path. Parent directories are created. |
| `--case-id CASE_ID` | Filter to one or more case ids. |
| `--env-class CLASS` | Filter to one or more environment classes. |
| `--build-profile PROFILE` | Filter to one or more build profiles. |
| `--history-store-root PATH` | Read history from a non-default root. |
| `--json` | Print metric name, number of points, and output path. |

## How to open Dagster

Launch Dagster UI for the configured cases:

```bash
testkit dev
```

Useful flags:

| Flag | Purpose |
|------|---------|
| `--workspace PATH` | Use an explicit Dagster `workspace.yaml`. Default is the framework-owned cached workspace. |
| `--host HOST` | Host passed to `dagster dev`. |
| `--port PORT` | Port passed to `dagster dev`. |
| `--dagster-home PATH` | Persisted Dagster home for the UI process. |
| `--ephemeral` | Use a temporary Dagster home under the configured Dagster root. |

`testkit dev` is a long-running command. Use it for graph inspection and manual debugging, not for CI.

## How to warm the reference cache

Materialize catalog datasets for the configured cases into the local reference cache:

```bash
testkit cache warm
testkit cache warm --select "case:pheno_assoc_grid_perf"
testkit cache warm --all
```

`--select` uses the same tokens as `testkit run`. `--all` warms every configured case and is also the default; it cannot be combined with `--select`. `--json-output PATH` writes the cache-warm records. `--module MODULE` overrides the definitions module used to resolve the selection.

## How to manage settings

Print the live settings reference, including descriptions, schema-level
defaults, and environment variable overrides:

```bash
testkit settings help
testkit settings help --json-output
```

The human output is sorted by dotted setting name. `--json-output` prints the
same reference as a JSON object keyed by dotted setting name, which is useful
for agents and other automation. Defaults are read from each field's declared
default without running model validators, so `paths.storage_root`,
`paths.history_store_root`, and `paths.reference_cache_dir` show `null` — the
value a settings document may omit — rather than the absolute paths they derive
from `paths.root` at runtime. Use `testkit settings show` for resolved runtime
values.

Create starter settings:

```bash
testkit settings init
```

Show resolved settings:

```bash
testkit settings show
testkit settings show --provenance
testkit settings show --json
```

Validate settings, paths, the configured CLI binary, import modules, and YAML case files:

```bash
testkit settings validate
```

Useful flags:

| Command | Flags |
|---------|-------|
| `settings help` | `--json-output` prints the settings reference as JSON keyed by dotted setting name. |
| `settings init` | `--output PATH`, `--with-workspace`. |
| `settings show` | `--provenance`, `--json`. |
| `settings validate` | Uses the resolved settings file and returns 0 only when settings are valid. |

`--with-workspace` writes a local `workspace.yaml` for users who call `dagster dev` directly. Normal `testkit dev` users do not need it.

## JSON and exit codes

Commands that support `--json` print JSON to stdout. `testkit run --json-output PATH` writes the same report JSON to a file and prints JSON only when `--json` is also set.

Common exit code behavior:

| Command | Exit behavior |
|---------|---------------|
| `list`, `history`, `sync`, `backfill`, `cohort-plot`, `promote`, `settings help`, `settings show`, `settings init` | Return 0 on success. |
| `settings validate` | Returns 0 when settings are valid, 1 when parsing, paths, imports, YAML, or CLI binary checks fail. |
| `run` | Returns 1 when Dagster fails. Returns 1 when Dagster succeeds but recorded checks make the run report `overall: FAIL`, unless `--dagster-success-only` is set. Returns 0 for `overall: PASS` and `overall: SKIP`. |

## Related docs

- [Run modes](run-modes.md)
- [Run reports](run-reports.md)
- [History](history.md)
- [Baseline promotion](baseline-promotion.md)
- [Settings](../configuration/settings.md)
- [Dagster vs CLI](../getting-started/dagster-vs-cli.md)
