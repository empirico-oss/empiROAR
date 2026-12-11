# Checks and baselines

Checks turn a testkit run into a regression test. A tool can finish and still produce the wrong rows, worse p-values, or a slower run. Checks attach to tool outputs and record `success`, `fail`, `skip`, or `error` results in the run report and history.

Baselines are blessed output directories from earlier runs. Baseline-backed checks compare the current output with one blessed output for the same asset and comparable runtime scope.

Use this page for built-in checks and the normal first-run promotion loop. Use [Custom checks](./custom-checks.md) when you need project-specific logic.

## What checks do

A check answers one question about one emitted output.

- Correctness checks catch output regressions, such as GWAS p-values drifting from a blessed run.
- Performance checks catch runtime or memory regressions against a blessed run.
- Artifact checks create durable diagnostic output, such as a comparison summary asset, instead of only recording an assessment.

Most checks are `assessment` checks. They appear as Dagster asset checks and as check entries in `testkit run` reports. An `artifact` check creates a separate artifact asset under the checked output.

## How checks attach to outputs

Every configured check becomes a `CheckSpec` in Python or a `checks` row in YAML. The important fields are:

| Field | What to set |
|-------|-------------|
| `name` | Stable check name shown in Dagster, history, and reports. |
| `kind` | `assessment` for success/fail/skip/error, or `artifact` for a produced artifact asset. |
| `primary_output` | Emit name to check, for example `gwas_results`. |
| `check` | Check class name in YAML, or check instance in Python. |
| `params` | YAML constructor parameters for the check class. |
| `compare_to_baseline` | `true` when the check needs a promoted baseline. |
| `baseline_kind` | `correctness` or `performance`. |
| `blocking` | `true` when a failed assessment check should block downstream assets. |
| `also_consumes` | Optional peer emit names for checks that need more than the primary output. |

The check's own `output_key` must be the `primary_output` or one of the `also_consumes` outputs. `applies_to(output_type)` checks output types, not emit names. For exact constructor fields, see **API DOCS PLACEHOLDER LINK**.

Artifact checks currently cannot use `also_consumes`.

## Built-in checks

| Check | Applies to | Baseline kind | What it does |
|-------|------------|---------------|--------------|
| `PValueConcordance` | `gwas_results`, `meta_results` | `correctness` | Compares GWAS p-value columns with a blessed GWAS output using relative and absolute tolerances. Emits `max_pvalue_abs_delta` when comparison data is available. |
| `PerfVsBaseline` | `gwas_results`, `loco_offsets`, `meta_results`, `pheno_assoc_results`, `ld_clump`, `ld_pairs` | `performance` | Compares run metadata such as `duration_seconds` and, for release-like builds, `mem_resident_max_gib`. Dev and debug builds warn by default. Release and production builds fail on regressions. |
| `ParquetTableCompare` | `gwas_results`, `loco_offsets`, `meta_results`, `roar_dataset`, `pheno_assoc_results` | `correctness` | Compares parquet file sets and row counts. It is an automatic default only for `pheno_assoc_results` (as `parquet_tables_match`); for the other types it is available for explicit use. |
| `PhenoAssocGridRows` | `pheno_assoc_results` | none (baseline-free) | Shipped with the `pheno_assoc_grid_perf` case in `empiroar-e2e`. Asserts the emitted row count equals the grid less skipped self-pairs and matches run metadata. |
| `PhenoAssocDuration` | `pheno_assoc_results` | `performance` | Shipped with the `pheno_assoc_grid_perf` case. Records `duration_seconds` and guards against regression (`max_ratio`). |

## Default checks

If a tool emits a known output type, testkit adds default checks for that output type:

| Output type | Defaults |
|-------------|----------|
| `gwas_results` | `pvalues_align`, `perf_within_baseline` |
| `meta_results` | `pvalues_align`, `perf_within_baseline` |
| `loco_offsets` | `perf_within_baseline` |
| `pheno_assoc_results` | `parquet_tables_match`, `perf_within_baseline` |

Configured checks merge with defaults by check name. If you add a check with a different name, the defaults still run. If you configure a check with the same name as a default, your configured check replaces that default for the matching output.

This keeps the common case short. A `gwas_results` output gets correctness and performance protection even when the case does not list checks explicitly.

## How to configure checks in YAML

The shipped `pheno_assoc_grid_perf` case (Python-authored; this is the YAML equivalent of its two `CheckSpec` entries) configures a baseline-free self-check and a baseline-backed performance check:

```yaml
checks:
  - name: pheno_assoc_grid_rows
    kind: assessment
    primary_output: pheno_assoc_results
    compare_to_baseline: false
    blocking: true
    check: PhenoAssocGridRows
    params: {}

  - name: pheno_assoc_duration
    kind: assessment
    primary_output: pheno_assoc_results
    compare_to_baseline: true
    baseline_kind: performance
    check: PhenoAssocDuration
    params: {}
```

For a case that emits `gwas_results`, the default-style checks look like this (illustrative, not part of the shipped case; testkit adds them automatically when you omit checks):

```yaml
checks:
  - name: pvalues_align
    kind: assessment
    primary_output: gwas_results
    compare_to_baseline: true
    baseline_kind: correctness
    check: PValueConcordance
    params:
      rtol: 1.0e-3
      atol: 1.0e-6

  - name: perf_within_baseline
    kind: assessment
    primary_output: gwas_results
    compare_to_baseline: true
    baseline_kind: performance
    check: PerfVsBaseline
    params: {}
```

YAML tool rows use `strategy`. The shipped case's row, as a strategy ref, is:

```yaml
tool_executions:
  - tool: pheno-assoc
    strategy: grid_perf
```

## How to configure checks in Python

```python
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.primitives import CheckSpec

checks = (
    CheckSpec(
        name="pvalues_align",
        kind="assessment",
        primary_output="gwas_results",
        check=PValueConcordance(
            output_key="gwas_results",
            rtol=1.0e-3,
            atol=1.0e-6,
        ),
        compare_to_baseline=True,
        baseline_kind="correctness",
    ),
    CheckSpec(
        name="perf_within_baseline",
        kind="assessment",
        primary_output="gwas_results",
        check=PerfVsBaseline(output_key="gwas_results"),
        compare_to_baseline=True,
        baseline_kind="performance",
    ),
)
```

Pass `checks=checks` when you construct your `TestCase`.

## What happens on the first run

A baseline-backed check skips when no promoted baseline exists yet. In reports and Dagster, this shows as a passed check with a warning severity and `skip_reason` set to `no baseline`.

That skip is expected during setup. The normal loop is:

1. Run the case.
2. Inspect outputs and check results.
3. Promote the run as a correctness or performance baseline.
4. Rerun the same selection.
5. Treat future failures as regressions to inspect.

For initial project setup, you can combine steps 1 and 3 with `testkit run --promote`. That promotes every tool execution in the run to the default baseline kinds for its output type. See [Baseline promotion](../operations/baseline-promotion.md).

## How to promote a baseline

Run the case and keep the run id:

```bash
testkit run --in-process --select "case:pheno_assoc_grid_perf" --json-output run.json
```

Find the `run_id` and the asset key for the output you want to bless. You can get asset keys from the run report or from the `test` field of:

```bash
testkit list --json
```

Promote a correctness baseline:

```bash
testkit promote \
  --asset "<asset-key-from-report>" \
  --kind correctness \
  --run "<run-id>" \
  --output-type pheno_assoc_results
```

Promote a performance baseline for the same output:

```bash
testkit promote \
  --asset "<asset-key-from-report>" \
  --kind performance \
  --run "<run-id>" \
  --output-type pheno_assoc_results
```

Then rerun:

```bash
testkit run --select "<asset-key-from-report>" --json
```

For command-focused promotion details, see [Baseline promotion](../operations/baseline-promotion.md).

## How baseline scope works

Baseline lookup uses:

- asset key
- environment class
- build profile
- baseline kind, either `correctness` or `performance`

Promotion also records commit, invocation mechanism, datasets, tolerances, and the output handle. `PerfVsBaseline` uses the recorded invocation mechanism to skip incompatible comparisons, such as comparing a `pyo3` run with a `cli` baseline.

`EnvironmentClass` comes from the run metadata in the output reader when possible. It includes machine attributes such as OS, architecture, CPU, core count, and memory tier. If the output cannot provide enough machine metadata, testkit falls back to `local`.

This scoping is strict on purpose. A performance result from a debug build on a laptop should not gate a release build on a different machine class.

## When to use blocking checks

Set `blocking: true` only when a failed check should stop downstream assets in the same run. Good candidates are promoted correctness gates that downstream steps should not consume.

Leave checks non-blocking when they are diagnostic, new, flaky, or still being calibrated. Non-blocking checks still appear in reports and history.

## Alternatives

- Use defaults when an output type already has the right built-in checks.
- Configure a built-in check explicitly when you need different tolerances, severity, or output keys.
- Use [Custom checks](./custom-checks.md) when the assertion is specific to your project or a new output type.
- Use [Metrics](./metrics.md) and [History](../operations/history.md) when you want trend review without pass/fail gating.

## Gotchas

- First baseline-backed runs skip until you promote a baseline.
- Adding a custom check with a new name does not disable defaults.
- `ParquetTableCompare` is added automatically only for `pheno_assoc_results` (as `parquet_tables_match`); for other parquet-backed outputs it is explicit-only.
- Performance baselines are sensitive to environment class, build profile, and invocation mechanism.
- Artifact checks produce assets, not just check rows, and they do not support `also_consumes` today.

## Related docs

- [Custom checks](./custom-checks.md)
- [Metrics](./metrics.md)
- [Baseline promotion](../operations/baseline-promotion.md)
- [History](../operations/history.md)
- [Run reports](../operations/run-reports.md)
- [Custom test cases](../authoring/custom-test-cases.md)
