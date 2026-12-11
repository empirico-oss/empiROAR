# Custom checks

Write a custom check when your project needs an assertion that the built-in checks do not cover. A custom check can read one or more outputs, return `success`, `fail`, `skip`, or `error`, and attach metrics or artifact names to the result.

Use [Checks and baselines](./checks-and-baselines.md) first if a built-in check can do the job with different parameters. Most projects should configure `PValueConcordance` or `PerfVsBaseline` before adding a new class.

## What a custom check is

A check is a small Python object with three responsibilities:

1. Declare which output types it supports with `applies_to(output_type)`.
2. Read outputs from `CheckContext.outputs`.
3. Return a `CheckResult`.

`CheckModel` is the usual base class. It is a frozen Pydantic model, so constructor parameters are typed and serializable. YAML uses those parameters from the `params` map. Python can pass a check instance directly.

`CheckContext` gives the check:

| Field | Use |
|-------|-----|
| `outputs` | Readers keyed by emit name. The primary output is always present. `also_consumes` outputs are present when configured. |
| `baseline` | Reader for the promoted baseline, or `None` when the check does not compare to a baseline or no baseline exists. |
| `code_version` | Commit, tool version, build profile, target, feature flags, and invocation mechanism. |
| `env_class` | Machine class derived from output metadata when available. |

For exact class and field definitions, see **API DOCS PLACEHOLDER LINK**.

## When to write one

Write a custom check when you need to:

- assert a domain-specific invariant, such as minimum variants processed or required phenotype coverage
- validate an output type that has no built-in check
- compare a primary output with a peer output using `also_consumes`
- emit a named diagnostic metric with the check result

Do not write a custom check only to adjust p-value tolerances or performance thresholds. Configure the built-in check instead.

## How to implement a custom check

This complete module defines a check that counts rows in parquet files under an output directory and fails when the count is below a threshold.

Save it as `test_checks.py` in your project:

```python
from pathlib import Path

import polars as pl

from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.value_objects import CheckResult, Metric
from empiroar.testkit.provider import TestkitDefinitions

PARQUET_OUTPUT_TYPES = frozenset(
    {
        "gwas_results",
        "loco_offsets",
        "roar_dataset",
    }
)


class MinParquetRows(CheckModel):
    output_key: str = "gwas_results"
    min_rows: int = 1
    name: str = "min_parquet_rows"

    def applies_to(self, output_type: str) -> bool:
        return output_type in PARQUET_OUTPUT_TYPES

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        output = ctx.outputs.get(self.output_key)
        if output is None:
            return CheckResult.fail(details={"error": f"missing output key {self.output_key!r}"})

        root = Path(output.output_path)
        parquet_files = sorted(root.rglob("*.parquet"))
        if not parquet_files:
            return CheckResult.fail(
                consumed=(self.output_key,),
                details={"error": f"no parquet files found under {root}"},
            )

        row_count = sum(
            int(pl.scan_parquet(path).select(pl.len()).collect().item())
            for path in parquet_files
        )
        metric = Metric(
            name="parquet_row_count",
            value=float(row_count),
            unit="rows",
            source=self.name,
            direction="higher_is_better",
        )

        if row_count >= self.min_rows:
            return CheckResult.success(
                metrics=(metric,),
                consumed=(self.output_key,),
            )

        return CheckResult.fail(
            metrics=(metric,),
            consumed=(self.output_key,),
            details={
                "row_count": row_count,
                "min_rows": self.min_rows,
            },
        )
def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(checks=(MinParquetRows,))
```

The provider bundle makes `MinParquetRows` available by name to YAML and carries
the check with the distribution that owns it. Python cases can also pass a
`MinParquetRows(...)` instance directly.

## How to return success, fail, skip, or error

Use `CheckResult` consistently:

```python
CheckResult.success()
CheckResult.fail(details={"error": "expected X, got Y"})
CheckResult.skip(skip_reason="no baseline")
CheckResult.error(error="output reader could not load metadata")
```

Use `skip` when the check cannot make a fair assessment, such as a missing baseline for a baseline-backed comparison. Use `fail` when the output is present but violates the rule. Use `error` when the check itself cannot evaluate the output.

Attach metrics with `Metric` values:

```python
Metric(
    name="parquet_row_count",
    value=125000.0,
    unit="rows",
    source="min_parquet_rows",
    direction="higher_is_better",
)
```

See [Metrics](./metrics.md) for naming and history guidance.

## How to wire a custom check in Python

Python authoring can import the class and pass an instance on `CheckSpec.check`.

```python
from empiroar.testkit.core.primitives import CheckSpec
from test_checks import MinParquetRows

checks = (
    CheckSpec(
        name="gwas_has_rows",
        kind="assessment",
        primary_output="gwas_results",
        check=MinParquetRows(
            output_key="gwas_results",
            min_rows=1,
            name="gwas_has_rows",
        ),
        compare_to_baseline=False,
        blocking=True,
    ),
)
```

Pass `checks=checks` when you construct the `TestCase`.

`output_key` must match `primary_output` unless the check reads a peer output listed in `also_consumes`.

## How to wire a custom check in YAML

YAML resolves check names from the definitions assembled for the current build.
Expose the custom class in a provider bundle:

`testkit.settings.yaml`:

```yaml
providers:
  definitions:
    - test_checks:project_provider
  case_files:
    - cases/my_case.yaml
```

In a YAML case that emits `gwas_results`, add the check row to the case's `checks` block. The shipped `pheno_assoc_grid_perf` case shows the same check wiring for a `pheno_assoc_results` output. The `tool_executions` below are illustrative, not shipped (`my_convert`, `my_wgr`, and `my_gwas` are project-defined strategies):

```yaml
tool_executions:
  - tool: convert
    strategy: my_convert
  - tool: wgr
    strategy: my_wgr
  - tool: gwas
    strategy: my_gwas

checks:
  - name: gwas_has_rows
    kind: assessment
    primary_output: gwas_results
    compare_to_baseline: false
    blocking: true
    check: MinParquetRows
    params:
      output_key: gwas_results
      min_rows: 1
      name: gwas_has_rows
```

This example shows the check wiring. A complete YAML case still needs the surrounding case fields, datasets, grid, tool inputs, and strategy parameters appropriate for the selected strategy. For full case authoring, see [YAML authoring](../authoring/yaml-authoring.md) and [Custom test cases](../authoring/custom-test-cases.md).

## How to use baselines in custom checks

Set `compare_to_baseline=True` on the `CheckSpec` or `compare_to_baseline: true` in YAML when the check needs `ctx.baseline`.

Inside `evaluate`, handle the first-run case:

```python
if ctx.baseline is None:
    return CheckResult.skip(skip_reason="no baseline")
```

Choose `baseline_kind` based on the comparison:

- `correctness` for output content, row counts, p-values, schemas, or domain invariants
- `performance` for runtime, memory, or throughput comparisons

See [Checks and baselines](./checks-and-baselines.md) for the promotion loop.

## How YAML round trips work

`CheckModel.params_for_config()` controls which fields become YAML `params`. The default implementation serializes all non-`None` model fields. Override it when some fields should not appear in YAML:

```python
def params_for_config(self) -> dict[str, object]:
    return {
        "output_key": self.output_key,
        "min_rows": self.min_rows,
        "name": self.name,
    }
```

Keep constructor fields simple. Strings, numbers, booleans, lists, and dictionaries make YAML easier to review.

## Alternatives

- Configure `PValueConcordance` for GWAS p-value tolerance checks.
- Configure `PerfVsBaseline` for runtime and memory gating.
- Configure `ParquetTableCompare` when file sets and row counts are enough.
- Supply a custom [output reader](../extensions/output-readers.md) through a provider when the output is not readable through an existing output type.

## Gotchas

- `applies_to` checks output types, such as `gwas_results`, not emit names.
- `primary_output` is the emit name in the case.
- `output_key` must be available through `primary_output` or `also_consumes`.
- YAML check names must be supplied by a resolved provider, either through
  `TestkitDefinitions(checks=(MyCheck,))` or an explicit `providers.checks`
  reference.
- Artifact checks do not support `also_consumes` today.
- Check metric names are recorded with check results. Durable metric time-series behavior is described in [Metrics](./metrics.md).

## Related docs

- [Checks and baselines](./checks-and-baselines.md)
- [Metrics](./metrics.md)
- [Output readers](../extensions/output-readers.md)
- [Custom test cases](../authoring/custom-test-cases.md)
- [YAML authoring](../authoring/yaml-authoring.md)
- [Python authoring deep dive](../authoring/python-authoring-deep-dive.md)
- [Provider definition bundles](../extensions/provider-definitions.md)
