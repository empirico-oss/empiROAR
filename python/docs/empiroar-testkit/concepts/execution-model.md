# Execution model

empiroar-testkit runs cases as Dagster assets and checks. You author testkit cases. The framework turns them into Dagster definitions, resolves inputs, invokes empiroar tools, records outputs, runs checks, and writes history.

Use this page to understand what happens after you run:

```bash
testkit run --in-process --select "case:pheno_assoc_grid_perf"
```

For the vocabulary used here, start with [domain model](domain-model.md). For selection strings, see [selection](selection.md).

## What happens before a run

### Cases are loaded through settings

The default path uses the framework-owned definitions module:

```text
empiroar.testkit.dagster.definitions
```

That module loads cases declared in `testkit.settings.yaml`:

```yaml
providers:
  definitions: [empiroar.e2e.provider:e2e_provider]
```

Python distributions expose a zero-argument provider function returning
`TestkitDefinitions`. It can carry Python cases and package-relative YAML
files; settings can also list local YAML under `providers.case_files`. In both
cases, users own the definitions and settings, while the framework owns Dagster
definitions and workspace handling.

Normal projects do not need to edit `empiroar.testkit.dagster.definitions` or create a project-local `workspace.yaml`. Use a custom definitions module only for advanced Dagster integration.

### YAML and Python become the same case objects

YAML `CaseConfig` entries and Python `TestCase` objects converge before execution. Strategy-ref YAML rows such as:

```yaml
# illustrative, not shipped: project-defined strategy names
tool_executions:
  - tool: convert
    strategy: my_convert
  - tool: wgr
    strategy: my_wgr
  - tool: gwas
    strategy: my_gwas
```

are expanded through the registered strategy registry into full tool executions before the case runs.

### Grids expand before assets are built

If a case has no grid, each tool row becomes one tool asset.

If a case has a grid, each tool expands only across the axes that list that tool. For the shipped `pheno_assoc_grid_perf` case, both axes (`grid_size` and `block_size`) list `pheno-assoc`, so the single tool row becomes 2 x 2 = 4 assets.

In a multi-tool pipeline (illustrative, not shipped), a tool that no axis lists becomes one asset, and an axis that lists only a downstream tool lets one upstream asset feed several downstream assets. Shared upstream assets are a normal part of the model.

## What Dagster sees

### Tool executions become assets

Each expanded tool execution becomes a materializable Dagster asset. Testkit derives logical keys with this shape:

```text
case_name/tool[axis_segments]
```

Examples:

```text
pheno_assoc_grid_perf/pheno_assoc_b1_block_25x25_grid
pheno_assoc_grid_perf/pheno_assoc_b8_block_3x2_grid
```

Dagster stores sanitized asset path segments, and `testkit list` reports those Dagster paths. Axis segments are built from each axis value and label (`b1` + `block` becomes `b1_block`). Prefixes such as `pheno_assoc_grid_perf/pheno_assoc*` are usually easier to use than exact grid asset paths. Copy the exact path from `testkit list` when you need one specific asset.

### Tool outputs create dependencies

`@emit` input references become asset dependencies. If a `gwas` row uses `offsets: "@loco_offsets"`, the `gwas` asset depends on the `wgr` asset that emitted `loco_offsets`.

When a grid is present, testkit matches upstream and downstream assets on shared axis values. For example, a `gwas` asset with `trait_count=multi` and `ancestry_count=multi` uses the `wgr` asset with the same shared values.

### Checks become checks or artifact assets

An assessment check becomes a Dagster asset check attached to the tool asset that emits its `primary_output`.

An artifact check becomes a downstream asset when the check must produce durable files, such as plots or comparison tables.

Default checks are added by output type. For example, `gwas_results` receives p-value concordance and performance comparison checks unless explicit check specs override them.

### A case job is created

Each case gets a job named:

```text
{case_name}_job
```

For the reference case, the job is:

```text
pheno_assoc_grid_perf_job
```

The CLI can also materialize a selected subset instead of launching the whole case job.

## How a tool asset runs

When a selected tool asset materializes, testkit does the following:

1. Allocates an output directory under the configured storage root.
2. Injects the asset's grid axis values into the tool execution config.
3. Resolves upstream `@emit` inputs to output paths.
4. Resolves `$slot` dataset inputs through the dataset registry.
5. Fails before invocation if any `$` or `@` input is still unresolved.
6. Invokes the tool through the configured empiroar mechanism, usually `pyo3` or `cli`.
7. Returns an output handle with the output path, output type, run id, tool name, and code version.
8. Records output metadata and output-derived metrics in the history store.

The tool writes its own bytes. The IO manager records the handle and provenance.

## How outputs are read

Downstream tools and checks do not parse raw paths directly. The output type selects a registered reader:

| Output type | Typical reader purpose |
|-------------|------------------------|
| `gwas_results` | Load GWAS result data, metadata, and logs |
| `loco_offsets` | Load WGR offsets and metadata |
| `roar_dataset` | Load converted roar dataset output |

When a downstream asset or check needs an upstream output, the IO manager locates the producing run's output directory and returns the typed reader for that output type.

Baselines use the same reader model. A baseline-backed check resolves the blessed baseline pointer, loads the baseline output with the same output type reader, and passes it to the check.

## How checks run

An assessment check receives a `CheckContext` with:

- The current output reader for `primary_output`.
- Optional peer output readers from `also_consumes`.
- Optional baseline reader when `compare_to_baseline` is true and a baseline exists.
- Code version and environment class for the current run.

The check returns a `CheckResult` with `success`, `fail`, `skip`, or `error`, plus metrics and details. A first run often produces `skip` for baseline-backed checks because no blessed baseline exists yet.

By default, assessment checks are non-blocking Dagster checks. They can still make `testkit run` exit nonzero when the run report contains failures. Pass `--dagster-success-only` when you want the command exit code to reflect only Dagster materialization success.

## How history is recorded

Testkit records history as assets and checks complete:

- Tool outputs create `tool_executions` and `metrics` rows.
- Check evaluations create `check_results` rows.
- Failure hooks record failed steps.
- Reconciliation and backfill enrich run status and timing.
- Baseline promotion writes `baselines` rows that point at blessed output handles.

`testkit run --json` builds its report from the history store. `testkit history` reads prior run records. See [history](../operations/history.md) and [run reports](../operations/run-reports.md).

## How to run and inspect

List the assets loaded by the default definitions module:

```bash
testkit list
testkit list --json
```

Run a selected subset:

```bash
testkit run --in-process --select "case:pheno_assoc_grid_perf"
testkit run --in-process --select "pheno_assoc_grid_perf/pheno_assoc*" --json
```

Use isolated roots for local experiments:

```bash
testkit run \
  --select "case:pheno_assoc_grid_perf" \
  --storage-root /tmp/testkit/storage \
  --history-store-root /tmp/testkit/history
```

Open the Dagster UI when you want to inspect the asset graph, materialization metadata, or check results visually:

```bash
testkit dev
```

## Alternatives

Use `testkit run` for local runs, CI-style commands, JSON reports, and scripted selection.

Use `testkit dev` for graph inspection, manual materialization, and debugging in the Dagster UI.

Use a custom Dagster definitions module only when you need to merge testkit assets with other Dagster assets or customize Dagster definitions directly. Keep that path separate from normal case authoring.

## Limitations and gotchas

- Selection filters assets before a run. A selection that matches nothing produces an empty run plan.
- Tool rows must be ordered so upstream emits appear before downstream `@emit` consumers.
- Dataset and upstream references must resolve before invocation, or the run fails early.
- Baseline-backed checks skip until you promote a baseline.
- `testkit run` can exit nonzero even when Dagster materialization succeeds, because failed checks fail the testkit report.
- Asset path strings in CLI output use Dagster-safe key segments. Copy exact paths from `testkit list` for single-asset runs.
- The default runtime is local. Remote execution is an extension topic, not part of normal case authoring.

## Related docs

- [Domain model](domain-model.md)
- [Selection](selection.md)
- [Run modes](../operations/run-modes.md)
- [Dagster vs CLI](../getting-started/dagster-vs-cli.md)
- [Datasets and catalogs](../configuration/datasets-and-catalogs.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
- [History](../operations/history.md)
