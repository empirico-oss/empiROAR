# Dagster vs CLI

empiroar-testkit builds Dagster assets and checks, but most users do not need to start with the Dagster UI. Use the CLI for fast, repeatable runs. Use Dagster when seeing the graph helps you debug.

## Choose the CLI when you want automation

Use `testkit run` for:

- A quick local run.
- CI-like checks.
- JSON reports for scripts and agents.
- Running one selected case or asset.
- Isolated storage and history roots.

Common commands (`fixture_gwas_smoke` is the case you create in the [quickstart](quickstart.md), not a shipped case):

```bash
testkit list
testkit list --json

testkit run --in-process --select "case:fixture_gwas_smoke" --json
testkit run --in-process --select "case:pheno_assoc_grid_perf" --json-output run-report.json

testkit history --case fixture_gwas_smoke --latest
```

Selection accepts asset paths and tags. For example, `case:pheno_assoc_grid_perf` selects the reference case by tag, and `pheno_assoc_grid_perf/pheno_assoc*` selects the pheno-assoc assets under that case. See [Selection](../concepts/selection.md).

## Choose Dagster when you want to inspect the graph

Use `testkit dev` for:

- Visual graph inspection.
- Manual asset materialization.
- Check debugging.
- Viewing asset metadata in the UI.
- Understanding dependencies in a multi-tool case.

Start the UI:

```bash
testkit dev
```

You can pass host and port:

```bash
testkit dev --host 0.0.0.0 --port 3000
```

`testkit dev` uses the framework-owned definitions module and materializes a cached workspace file under the configured testkit root. A normal project does not need to create `workspace.yaml`.

If you intentionally run raw Dagster, create a workspace file:

```bash
testkit settings init --with-workspace
dagster dev -w workspace.yaml
```

Use that path only when you need raw Dagster commands outside the testkit wrapper.

## How both interfaces load cases

The default definitions module is:

```text
empiroar.testkit.dagster.definitions
```

When imported, it:

1. Reads settings.
2. Resolves provider bundles listed in `providers.definitions` and explicit
   per-entity `providers.*` references.
3. Loads YAML from bundle `case_files` and settings `providers.case_files`.
4. Builds Dagster assets, checks, and per-case jobs.

Per-case jobs are named:

```text
{case_name}_job
```

For example, the quickstart case produces `fixture_gwas_smoke_job`, and the shipped reference case produces `pheno_assoc_grid_perf_job`.

The CLI still has a `--module` flag on list and run commands. Treat it as an advanced override for custom Dagster integration, not as the default onboarding path.

## Run flags worth knowing

### `--in-process`

Runs selected assets in the current Python process. This is useful for small local debugging and tests.

```bash
testkit run --in-process --select "case:fixture_gwas_smoke"
```

For larger or more production-like runs, use the default subprocess Dagster execution.

### `--instance`

Uses a persisted Dagster instance instead of an ephemeral one.

```bash
testkit run --in-process --select "case:fixture_gwas_smoke" --instance
```

Use this when you want Dagster run records to remain available outside the immediate command. Set `DAGSTER_HOME` if you want to choose the instance directory.

### `--dagster-success-only`

Makes the CLI exit code follow Dagster materialization success only.

```bash
testkit run --in-process --select "case:fixture_gwas_smoke" --dagster-success-only
```

Without this flag, `testkit run` can exit nonzero when Dagster succeeds but checks fail. That is the right behavior for regression gating. Use the flag for workflows that only care whether assets materialized.

### `DAGSTER_HOME`

`DAGSTER_HOME` controls where Dagster stores instance state. `testkit run` uses an ephemeral Dagster home by default unless `--instance` is set. `testkit dev` uses a persisted Dagster home by default unless `--ephemeral` is set.

```bash
export DAGSTER_HOME=/tmp/testkit-dagster-home
testkit dev
```

## Practical guidance

- Start with `testkit run` for the quickstart and CI.
- Use `testkit list --json` before scripting selection strings.
- Add `--json-output` when another tool needs the run report.
- Use `--storage-root` and `--history-store-root` for isolated experiments.
- Open `testkit dev` when a case has multiple assets or a check is hard to explain from CLI output.
- Keep custom definitions modules for advanced Dagster integration only.

## Related docs

- [Quickstart](quickstart.md)
- [Run modes](../operations/run-modes.md)
- [CLI reference](../operations/cli-reference.md)
- [Run reports](../operations/run-reports.md)
- [Settings](../configuration/settings.md)
- [Troubleshooting](troubleshooting.md)
