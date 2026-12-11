# Extension points

Read this when the built-in strategies/checks cannot do the job. The default is reuse; the rule is implement the fewest interfaces necessary and promote shared implementations to a shared module.

## Reuse checklist (do this first)

1. **Strategies** — the core `default` strategies (`convert`/`wgr`/`gwas`/`meta`/`pheno-assoc`, Python-first with typed config objects) and the shipped `grid_perf` strategy (`PhenoAssocGridStrategy`, `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/invocation.py`). Override via YAML strategy-ref row (`inputs`, `emits`, `params`, `execution_label`, `config_builder`) before writing a class.
2. **Checks** — built-in checks are `PValueConcordance`, `PerfVsBaseline`, `ParquetTableCompare`, and `ParquetBytesIdentical`. Adjust params before adding a class. Default checks auto-attach by output type (`gwas_results` and `meta_results` → pvalues + perf; `loco_offsets` → perf; `pheno_assoc_results` → parquet compare + perf).
3. **Config builder** (GWAS only) — prefer over a new strategy when only GWAS config assembly changes and the strategy shape still fits.
4. **Output reader** — only when the tool emits a new output type that checks/downstream/baselines must open.

## Provider bundles

Everything below reaches a build through a provider. There is no import-time
registration: a distribution exposes a zero-argument function returning
`TestkitDefinitions` (`empiroar.testkit.provider`), and settings name it under
`providers.definitions`. Nothing is process-global, so import order cannot change
the result.

Accepted authoring shapes per bundle field (normalized in `__init__`):

| Field | Accepts |
|---|---|
| `cases` | iterable of `TestCase` |
| `case_files` | iterable of path-likes; **relative paths resolve against the directory of the module that defined the bundle**, so a distribution ships its own YAML without the consuming settings file knowing its layout |
| `strategies` | strategy classes *or* instances (a class is constructed with `()`) |
| `checks` | iterable of `CheckModel` subclasses (registered under `__name__`) *or* an explicit `name -> class` mapping |
| `gwas_config_builders` | `name -> callable` (must accept `builder(build_context, params)`) or `name -> RegisteredConfigBuilder` |
| `readers` | `output_type -> factory` (must accept `factory(path)`; the product is checked too) |

Validation happens in the constructor, at the site the author controls, so a
non-`CheckModel` in `checks`, or a config builder that cannot take those two
positional arguments, names the offending entry instead of failing later inside a
build. `providers.*` refs run the *same* predicates with a context string naming
the settings key and the ref, so the two paths cannot drift.

`TestkitDefinitions.merge(*others)` composes per-case sub-bundles into one
distribution bundle.

One-off additions can skip the bundle and use the matching `providers.*` settings
field. Every ref is `module:attribute`:

```yaml
providers:
  definitions: ["test_cases.provider:project_provider"]   # bundle
  cases: ["test_cases.smoke:smoke_case"]                  # callable -> TestCase
  case_files: ["cases/my_pheno_smoke.yaml"]                # resolved from the project root
  strategies: ["test_cases.strategies:SmokeGwasStrategy"] # or a bare module name to scan it
  checks: ["test_cases.checks:MinParquetRows"]            # registered as "MinParquetRows"
  gwas_config_builders: {my_pipeline: "test_cases.config:build_my_pipeline_gwas_config"}  # illustrative
  readers: {my_output: "test_cases.readers:read_my_output"}
```

Note the two path conventions: bundle `case_files` are relative to the providing
module, while `providers.case_files` in settings resolve from the project root
(**not** the current working directory).

### Collision rules

Two providers claiming one check name, reader output type, config-builder name,
strategy `(tool, variant)`, or case name is a **build-time error naming both
owners** — for bundle `merge` and for `providers.*` refs alike. Silent last-wins
on a name key is the bug class the provider model exists to remove.

Built-in names deliberately carry no provenance, which is what keeps overriding a
built-in *default* legal: the first provider to claim a built-in check or reader
name finds no owner recorded and wins; a second provider then finds the first and
fails. Built-in **strategies** stay protected, because the strategy registry
itself rejects a duplicate `(tool, variant)` key.

Authoritative source: `python/empiroar-testkit/empiroar/testkit/provider.py`
(bundle shapes and validation) and `plugins.py` (ref resolution, provenance, and
the collision error text).

## Custom strategy — minimal interface

Subclass the tool-specific base and override **only** `build_configs` (and `compose_ref` for multi-call). The base already implements `exec_tool` (delegating to shared pyo3 invokers), `invoke`, `params_from`, and `as_tool_execution`.

Bases: `BaseConvertInvocationStrategy`, `BaseWgrInvocationStrategy`, `BaseGwasInvocationStrategy` (`core/invokers.py`).

```python
from __future__ import annotations
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from empiroar.core import GwasConfig
from empiroar.testkit.core.invokers import BaseGwasInvocationStrategy, BuildContext, ToolSpec
from empiroar.testkit.core.primitives import FrozenModel, OutputSpec


class SmokeGwasParams(FrozenModel):
    phenotype: str | None = None
    threads: int | None = None


@dataclass(frozen=True, slots=True)
class SmokeGwasStrategy(BaseGwasInvocationStrategy):
    tool_defaults: SmokeGwasParams = field(default_factory=SmokeGwasParams)
    tool_inputs: Mapping[str, str] | None = None
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="smoke",
        inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset(),
        params_type=SmokeGwasParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        params = self.params_from(ctx.exe)
        yield GwasConfig(
            ctx.upstream_path("genetic"),
            ctx.upstream_path("phenotype"),
            ctx.out_dir,
            phenotypes=[params.phenotype] if params.phenotype else None,
            threads=params.threads,
        )
```

Instance override fields the framework reads: `tool_defaults`, `tool_inputs`, `tool_emits`, `execution_label`, and (GWAS) `config_builder`.

`BuildContext` gives: `ctx.inputs` (resolved paths at runtime), `ctx.upstream_path(slot)` (raises if unresolved), `ctx.out_dir`, `ctx.axis_values`, `ctx.resource_profile_timeseries`, `ctx.code_version`, and `ctx.config_builders` (the build-scoped runtime GWAS config-builder registry, when available).

### Multi-call strategies

`build_configs` may yield more than one config; testkit runs each in order inside the same Dagster asset. Override `compose_ref` when the asset's output path should represent the combined result instead of the last sub-run:

```python
from empiroar.testkit.core.invokers import _composite_run_ref

def compose_ref(self, refs, *, ctx):
    return _composite_run_ref(refs=refs, out_dir=ctx.out_dir,
                              code_version=ctx.code_version, tool=ctx.exe.tool)
```

No strategy shipped in this repository yields more than one config; a multi-call strategy (for example one that runs convert once per input population, variant name `multi_call`) is an illustrative, project-defined pattern. The default `compose_ref` already keeps the last call's output path and carries every sub-call forward for metrics.

### Grids and axes

If `build_configs` reads `ctx.axis_values["block_size"]`, declare it in `ToolSpec.reads_axes`. `ToolSpec.reads_axes` is the sole source `TestCase.from_strategies` uses to validate grid axes targeting a tool; GWAS config builders do not declare grid axes.

### Python authoring with strategy instances

```python
from empiroar.testkit.core.primitives import DatasetRef, OutputSpec, TestCase
from test_cases.strategies import SmokeGwasStrategy

case = TestCase.from_strategies(
    name="gwas_smoke_python",
    datasets={"genetic": DatasetRef.parse("local-genetic@v1"),
              "phenotype": DatasetRef.parse("local-phenotype@v1")},
    strategies=(
        SmokeGwasStrategy(
            execution_label="ldl",
            tool_emits=(OutputSpec("ldl_results", "gwas_results"),),
        ),
    ),
)
```

## Custom check — minimal interface

Subclass `CheckModel`, implement `applies_to` + `evaluate`, and return a
`CheckResult` built with `CheckResult.success` / `.fail` / `.skip` / `.error`. Add `Metric` values for history. Put a YAML-visible class in
`TestkitDefinitions(checks=(MyCheck,))` or name it through `providers.checks`.

```python
from pathlib import Path
import polars as pl
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.provider import TestkitDefinitions
from empiroar.testkit.core.value_objects import CheckResult, Metric

PARQUET_OUTPUT_TYPES = frozenset({"gwas_results", "loco_offsets", "roar_dataset"})


class MinParquetRows(CheckModel):
    output_key: str = "gwas_results"
    min_rows: int = 1
    name: str = "min_parquet_rows"

    def applies_to(self, output_type: str) -> bool:
        return output_type in PARQUET_OUTPUT_TYPES

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        output = ctx.outputs.get(self.output_key)
        if output is None:
            return CheckResult.fail(details={"error": f"missing {self.output_key!r}"})
        files = sorted(Path(output.output_path).rglob("*.parquet"))
        if not files:
            return CheckResult.fail(consumed=(self.output_key,),
                               details={"error": f"no parquet under {output.output_path}"})
        rows = sum(int(pl.scan_parquet(p).select(pl.len()).collect().item()) for p in files)
        metric = Metric(name="parquet_row_count", value=float(rows), unit="rows",
                        source=self.name, direction="higher_is_better")
        if rows >= self.min_rows:
            return CheckResult.success(metrics=(metric,), consumed=(self.output_key,))
        return CheckResult.fail(metrics=(metric,), consumed=(self.output_key,),
                           details={"row_count": rows, "min_rows": self.min_rows})




def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(checks=(MinParquetRows,))
```

Wire in Python:

```python
from empiroar.testkit.core.primitives import CheckSpec
from test_cases.checks import MinParquetRows

checks = (
    CheckSpec(name="gwas_has_rows", kind="assessment", primary_output="gwas_results",
              check=MinParquetRows(output_key="gwas_results", min_rows=1, name="gwas_has_rows"),
              compare_to_baseline=False, blocking=True),
)
```

Wire in YAML after configuring `test_cases.checks:project_provider` under
`providers.definitions` (or the `module:attribute` ref
`test_cases.checks:MinParquetRows` under `providers.checks`, which registers the
class under its `__name__`):

```yaml
checks:
  - name: gwas_has_rows
    kind: assessment
    primary_output: gwas_results
    compare_to_baseline: false
    blocking: true
    check: MinParquetRows
    params: {output_key: gwas_results, min_rows: 1, name: gwas_has_rows}
```

### Baselines in checks

Set `compare_to_baseline=True` (Python) / `compare_to_baseline: true` (YAML) when the check needs `ctx.baseline`. Handle first run:

```python
if ctx.baseline is None:
    return CheckResult.skip(skip_reason="no baseline")
```

`baseline_kind`: `correctness` for content/rows/p-values/schemas; `performance` for runtime/memory/throughput.

### Result semantics

- `success` — output present and satisfies the rule.
- `fail` — output present but violates the rule.
- `skip` — cannot assess fairly (e.g. missing baseline). Use `skip_reason`.
- `error` — the check could not run at all (harness/wiring problem). Gates like `fail`.

`params_for_config()` controls which fields round-trip to YAML `params`; default serializes all non-`None` fields. Override to drop fields that should not appear in YAML.

## Shared-module rule

When a strategy, check, reader, or config builder is reused across **more than one** test case, place it in a shared module/subpackage under `test_cases/` and include it in that package's provider bundle:

```text
test_cases/
  provider.py        # TestkitDefinitions provider
  strategies.py      # shared custom strategies (or strategies/ subpackage)
  checks.py          # shared custom checks
  readers.py         # shared custom output readers (if any)
```

Do not duplicate the same class across per-case modules. The reference implementation keeps its strategy, checks, and fixtures with the case in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/` (`invocation.py`, `checks.py`, `fixtures.py`) and exposes them through `empiroar/e2e/provider.py`. (`empiroar/e2e/shared/` holds only `cohort.py`.) The root `testkit.settings.yaml` declares only the `e2e-vcf-cohort@v1` catalog dataset.

## Gotchas

- Include strategy classes in `TestkitDefinitions.strategies` or use `providers.strategies` before YAML strategy refs expand.
- Strategy keys are `(tool, strategy)`; duplicates error.
- `applies_to` checks output **type** (`gwas_results`), not emit name; `primary_output` is the emit name; `output_key` must be `primary_output` or in `also_consumes`.
- YAML check names must be supplied by `TestkitDefinitions.checks` or `providers.checks` for the current build.
- Artifact checks do not support `also_consumes`; use `kind: assessment` for peer-output checks.
- Keep strategy code focused on config assembly; let the base classes invoke empiroar and produce `RunRef`s.

See `python/docs/empiroar-testkit/extensions/custom-strategies.md`, `extensions/config-builders.md`, `extensions/output-readers.md`, `checks/custom-checks.md`.
