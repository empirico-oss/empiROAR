# Custom strategies

Custom strategies teach testkit a new way to run an existing empiroar tool. Use one when the built-in `default` strategies and the shipped `grid_perf` strategy do not assemble the tool config you need.

Most cases do not need a custom strategy. Start with [built-in strategies](../authoring/built-in-strategies.md), [YAML authoring](../authoring/yaml-authoring.md), and full `ToolExecution` rows. Add a strategy only when the config assembly is reusable, needs typed parameters, reads grid axes, or fans one Dagster asset out into several tool invocations.

## Complete example

Create a strategy module in your project, for example `test_cases/strategies/smoke_gwas.py`.

```python
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from empiroar.core import GwasConfig
from empiroar.testkit.core.invokers import (
    BaseGwasInvocationStrategy,
    BuildContext,
    ToolSpec,
)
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
        inputs={
            "genetic": "$genetic",
            "phenotype": "$phenotype",
        },
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset(),
        params_type=SmokeGwasParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        params = self.params_from(ctx.exe)
        phenotypes = [params.phenotype] if params.phenotype else None

        yield GwasConfig(
            ctx.upstream_path("genetic"),
            ctx.upstream_path("phenotype"),
            ctx.out_dir,
            phenotypes=phenotypes,
            threads=params.threads,
        )
```

Expose the strategy from a provider bundle, for example `test_cases/provider.py`.

```python
from empiroar.testkit.provider import TestkitDefinitions
from test_cases.strategies.smoke_gwas import SmokeGwasStrategy


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(strategies=(SmokeGwasStrategy,))
```

Load that entrypoint through settings.

```yaml
# testkit.settings.yaml
providers:
  definitions:
    - test_cases.provider:project_provider
  case_files:
    - cases/gwas_smoke.yaml
```

Use the strategy from YAML with a `strategy` row.

```yaml
# cases/gwas_smoke.yaml
cases:
  - name: gwas_smoke
    labels: {area: gwas}
    datasets:
      genetic: local-genetic@v1
      phenotype: local-phenotype@v1
    tool_executions:
      - tool: gwas
        strategy: smoke
        params:
          phenotype: LDL
          threads: 4
    checks: []
```

Then run through the normal framework-owned definitions module.

```bash
testkit settings validate
testkit list
testkit run --in-process --select "case:gwas_smoke"
```

## How strategies work

A strategy has two parts.

The `ToolSpec` declares the reusable authoring shape. It names the tool and strategy key, default inputs, emitted outputs, grid axes the strategy reads, and the typed parameter model.

`build_configs(ctx)` turns a resolved tool execution into one or more typed empiroar configs. The base strategy then calls `exec_tool()` for each config. Prefer the tool-specific base classes:

- `BaseConvertInvocationStrategy`
- `BaseWgrInvocationStrategy`
- `BaseGwasInvocationStrategy`

Those classes delegate execution to the shared pyo3 invocation helpers. That keeps run metadata and `RunRef` handling consistent with the rest of testkit.

Use `BuildContext` instead of reading raw execution dictionaries in several places. It gives you:

- `ctx.inputs`, with dataset and upstream refs resolved to filesystem paths at runtime.
- `ctx.upstream_path("slot")`, which fails if a required input is still unresolved.
- `ctx.out_dir`, the directory allocated for this asset run.
- `ctx.axis_values`, the grid values for this expanded asset.
- `ctx.resource_profile_timeseries`, the standard resource-profile output path.
- `ctx.code_version`, the empiroar version information recorded for the run.

## When to choose another extension point

Use a full `ToolExecution` with the `default` strategy when each case can provide the typed config directly and the wiring is not reused.

Use a [config builder](./config-builders.md) when only GWAS config assembly changes and the strategy shape still fits.

Use an [output reader](./output-readers.md) when the tool emits a new output type that checks, downstream tools, or baseline promotion need to open.

Use [advanced Dagster integration](./dagster-integration.md) only when you need to merge testkit definitions with non-testkit Dagster assets or use a non-default definitions module.

## Python authoring with strategy instances

Python cases can instantiate strategies directly. This is useful for branch names, renamed emits, or one-off input overrides.

```python
from empiroar.testkit.core.primitives import DatasetRef, OutputSpec, TestCase
from test_cases.strategies.smoke_gwas import SmokeGwasStrategy


case = TestCase.from_strategies(
    name="gwas_smoke_python",
    datasets={
        "genetic": DatasetRef.parse("local-genetic@v1"),
        "phenotype": DatasetRef.parse("local-phenotype@v1"),
    },
    strategies=(
        SmokeGwasStrategy(
            execution_label="ldl",
            tool_emits=(OutputSpec("ldl_results", "gwas_results"),),
        ),
    ),
)
```

Instance overrides map to the same concepts as YAML strategy rows:

- `tool_defaults` supplies default params for this strategy instance.
- `tool_inputs` replaces the strategy's default input refs.
- `tool_emits` replaces the strategy's emitted outputs.
- `execution_label` disambiguates repeated uses of the same tool.
- `config_builder` is available on strategies that choose to support named config builders.

## YAML strategy rows

YAML strategy rows are compact references to registered strategies.

```yaml
tool_executions:
  - tool: gwas
    strategy: smoke
    inputs:
      phenotype: $alternate_phenotype
    emits:
      - alternate_gwas_results
    params:
      phenotype: HDL
      threads: 8
    execution_label: hdl
```

`inputs` partially override the registered strategy defaults. `emits` rename outputs while keeping the output types from the strategy template. `params` are validated by the strategy `params_type`.

If you need `emit_output_types` or raw `config`, use a full YAML tool row instead of a strategy-reference row. See [Output readers](./output-readers.md) for output type declarations and [YAML authoring](../authoring/yaml-authoring.md) for row shapes.

## Grids and axes

If `build_configs()` reads `ctx.axis_values["trait_count"]`, declare that axis in `ToolSpec.reads_axes`.

```python
spec: ClassVar[ToolSpec] = ToolSpec(
    tool="gwas",
    variant="by_trait_count",
    inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
    emits=(OutputSpec("gwas_results"),),
    reads_axes=frozenset({"trait_count"}),
    params_type=SmokeGwasParams,
)
```

When Python cases use `TestCase.from_strategies`, testkit validates that grid axes targeting a tool are declared by `ToolSpec.reads_axes` on the strategy. This is the sole axis declaration; selected GWAS config builders do not participate in grid-axis validation. YAML-authored cases should still keep these declarations accurate. A missing axis value will fail when the strategy reads `ctx.axis_values`.

For grid behavior and asset key expansion, see [Grids and axes](../authoring/grids-and-axes.md).

## Multi-call strategies

A strategy may yield more than one config from `build_configs()`. Testkit runs each config in order inside the same Dagster asset. Override `compose_ref()` when the output path for the asset should represent the combined result instead of the last sub-run.

No strategy shipped in this repository yields more than one config. The sketch below is illustrative, not shipped. `MultiCallConvertStrategy` and its `multi_call` variant name are fictional: it runs convert once per input population and returns the last sub-run's ref with every sub-run carried forward.

```python
@dataclass(frozen=True, slots=True)
class MultiCallConvertStrategy(BaseConvertInvocationStrategy):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="convert",
        variant="multi_call",
        inputs={"pop1": "$pop1", "pop2": "$pop2"},
        emits=(OutputSpec("roar_dataset"),),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[ConvertConfig]:
        for population in ("pop1", "pop2"):
            yield build_convert_config(ctx.upstream_path(population), ctx.out_dir, population)
```

`build_convert_config` is a placeholder for your own config factory. Because it does not override `compose_ref()`, the default keeps the last call's `output_path` and still records every sub-call for metrics.

## Gotchas

- Make strategy classes available through `TestkitDefinitions.strategies` or `providers.strategies` before YAML strategy refs are expanded.
- Strategy keys are `(tool, strategy)`. Duplicate keys raise an error.
- The CLI invocation mechanism currently supports GWAS configs. Use the pyo3 mechanism for convert and WGR strategies unless CLI support exists for that tool.
- Keep strategy code focused on config assembly. Let the base strategy classes invoke empiroar and produce `RunRef` values.

## Related docs

- [Built-in strategies](../authoring/built-in-strategies.md)
- [Config builders](./config-builders.md)
- [Output readers](./output-readers.md)
- [Grids and axes](../authoring/grids-and-axes.md)
- [Tool wiring](../authoring/tool-wiring.md)
- [Case providers](../authoring/case-registration.md)
- [Advanced Dagster integration](./dagster-integration.md)
- API reference: **API DOCS PLACEHOLDER LINK**
