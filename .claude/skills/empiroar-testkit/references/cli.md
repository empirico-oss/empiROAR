# CLI reference

`testkit` runs cases, records history, promotes baselines, and prints machine-readable reports. Every command takes the global `--settings PATH` flag; without it, settings resolve through discovery (`--settings` → `TESTKIT_SETTINGS_FILE` → `./testkit.settings.yaml` → `~/.empiroar_testkit/testkit.settings.yaml`).

The default definitions module is `empiroar.testkit.dagster.definitions`, which
resolves `providers.definitions` bundles and `providers.case_files`.

## Settings

```bash
testkit settings init                         # write starter settings (--output PATH, --with-workspace)
testkit settings show [--provenance] [--json] # resolved settings
testkit settings validate                     # 0 only when settings/paths/imports/YAML valid
```

## List

```bash
testkit list [--json] [--module MODULE]
```

JSON entries: `test` (the asset key), `group`, `labels`, `case_id` (`suite` is a label). Copy asset keys for selection/promotion.

## Run

```bash
testkit run                                 # all configured cases
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"   # exact asset key (subprocess mode)
testkit run --in-process --select "case:pheno_assoc_grid_perf"        # tag selection (in-process)
testkit run --in-process --select "pheno_assoc_grid_perf/*"           # prefix
testkit run --select "suite:pheno_assoc" --promote                    # bootstrap baselines
```

Selection tokens (work with or without `--in-process`): exact asset key, prefix `prefix/*`, tag `key:value`, tag prefix `key:value*`. Multiple tokens separated by spaces/commas.

| Flag | Purpose |
|------|---------|
| `--select TOKEN` | Select assets. |
| `--json` / `--json-output PATH` | Print / write the run report JSON. |
| `--storage-root PATH` | Override output blob root for this run. |
| `--history-store-root PATH` | Override Delta history root for this run. |
| `--in-process` | Run Dagster in-process (local debugging/tests). |
| `--instance` | Use persisted Dagster instance from `DAGSTER_HOME`. |
| `--since ISO_DATETIME` | Limit run-status reconciliation/backfill. |
| `--dagster-success-only` | Exit 0 when Dagster succeeds even if checks FAIL. |
| `--promote` | Promote every recorded tool execution to default correctness + performance baselines. |
| `--module MODULE` | Advanced override for a custom `defs` export. |

Exit codes: 1 when Dagster fails; 1 when checks make the report `FAIL` (unless `--dagster-success-only`); 0 for `PASS`/`SKIP`.

## History

```bash
testkit history [--case CASE_ID] [--asset ASSET_KEY] [--latest] [--limit N] [--json] [--history-store-root PATH]
```

## Promote

```bash
testkit promote \
  --asset pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid \
  --kind correctness \
  --run RUN_ID \
  [--output-type TYPE] [--storage-root PATH] [--history-store-root PATH] \
  [--build-profile PROFILE] [--env-class CLASS] [--commit SHA] \
  [--invocation-mechanism pyo3|cli] [--json]
```

`--output-type` defaults to `gwas_results`; pass `pheno_assoc_results` for the shipped `pheno_assoc_grid_perf` assets. Copy `--asset` from the `test` field of `testkit list --json` (entries have `test`, `group`, `labels`, `case_id`) or from a run report.

## Sync / backfill

```bash
testkit sync --from /mnt/ci-history --to ~/.empiroar_testkit/history_store --force [--json]
testkit backfill --instance --since 2026-06-01T00:00:00+00:00 [--history-store-root PATH] [--json]
```

`sync` copies Delta history tables and requires `--force` because it replaces destination table dirs rather than merging them. `backfill --instance` reads from the `DAGSTER_HOME` instance.

## Cohort plot

```bash
testkit cohort-plot --metric duration_seconds --output reports/duration.svg \
  [--case-id ID] [--env-class CLASS] [--build-profile PROFILE] [--history-store-root PATH] [--json]
```

## Dagster UI

```bash
testkit dev [--workspace PATH] [--host HOST] [--port PORT] [--dagster-home PATH] [--ephemeral]
```

Long-running; for graph inspection and manual debugging, not CI. `testkit dev` materializes a cached workspace pointing at the framework-owned definitions module — no `workspace.yaml` needed.

## Common workflow

```bash
testkit settings validate
testkit list --json
testkit run --in-process --select "case:my_case" --json-output run-report.json
# extract run_id from run-report.json
testkit promote --asset "my_case/gwas" --kind correctness  --run "$RUN_ID"
testkit promote --asset "my_case/gwas" --kind performance --run "$RUN_ID"
testkit run --in-process --select "case:my_case" --json     # rerun compares vs baselines
```

Or bootstrap in one step: `testkit run --in-process --select "case:my_case" --promote --json`.

See `python/docs/empiroar-testkit/operations/cli-reference.md`, `operations/run-modes.md`, `operations/run-reports.md`, `operations/history.md`, `operations/baseline-promotion.md`.
