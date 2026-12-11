# Multi-tool case example

!!! warning "Illustrative, not shipped"
    This page shows how a `convert` to `wgr` to `gwas` pipeline is wired in testkit. None of the strategies, dataset aliases, or the case below ship in this repository: the only shipped case is `pheno_assoc_grid_perf`, which has a single tool. The strategy classes are defined inline so the example is self-contained. Adapt the names and config assembly to your project.

Use this page when you are ready to author a multi-tool case with upstream wiring (`@emit`), dataset slots (`$slot`), and a grid that fans tools out together. Start with [minimal YAML case](minimal-yaml-case.md) or [minimal Python case](minimal-python-case.md) if you only need registration basics.

## What this example contains

- One `convert` asset.
- Two `wgr` assets, one per `phenotype` axis value (`asthma`, `copd`).
- Two `gwas` assets, each matched to the `wgr` asset with the same `phenotype`.
- Three inline strategies (`MyConvertStrategy`, `MyWgrStrategy`, `MyGwasStrategy`) that assemble typed `ConvertConfig`, `WgrConfig`, and `GwasConfig` objects.
- The built-in `PValueConcordance` check on `gwas_results`.
- Fictional catalog rows and default slot mappings in `testkit.settings.yaml`.

## Project layout

```text
my-testkit-project/
  testkit.settings.yaml
  cases/
    my_pipeline.yaml
  test_cases/
    __init__.py
    pipeline_strategies.py
    provider.py
```

## Strategies

Save this as `test_cases/pipeline_strategies.py`. Each strategy declares its input slots (`$...`), upstream refs (`@...`), emitted output, and the grid axes it reads through `ToolSpec`:

```python
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from empiroar.core import ConvertConfig, GwasConfig, WgrConfig
from empiroar.testkit.core.invokers import (
    BaseConvertInvocationStrategy,
    BaseGwasInvocationStrategy,
    BaseWgrInvocationStrategy,
    BuildContext,
    ToolSpec,
)
from empiroar.testkit.core.primitives import OutputSpec


@dataclass(frozen=True, slots=True)
class MyConvertStrategy(BaseConvertInvocationStrategy):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="convert",
        variant="my_convert",
        inputs={"vcf": "$genotypes"},
        emits=(OutputSpec("roar_dataset"),),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[ConvertConfig]:
        yield ConvertConfig(ctx.out_dir, vcf_glob=f"{ctx.upstream_path('vcf')}/*.vcf")


@dataclass(frozen=True, slots=True)
class MyWgrStrategy(BaseWgrInvocationStrategy):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="wgr",
        variant="my_wgr",
        inputs={
            "roar": "@roar_dataset",
            "phenotypes": "$phenotypes",
            "covariates": "$covariates",
        },
        emits=(OutputSpec("loco_offsets"),),
        reads_axes=frozenset({"phenotype"}),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[WgrConfig]:
        yield WgrConfig(
            ctx.upstream_path("roar"),
            ctx.upstream_path("phenotypes"),
            ctx.upstream_path("covariates"),
            ctx.out_dir,
            phenotypes=[ctx.axis_values["phenotype"]],
        )


@dataclass(frozen=True, slots=True)
class MyGwasStrategy(BaseGwasInvocationStrategy):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="my_gwas",
        inputs={
            "roar": "@roar_dataset",
            "offsets": "@loco_offsets",
            "phenotypes": "$phenotypes",
            "covariates": "$covariates",
        },
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset({"phenotype"}),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        yield GwasConfig(
            ctx.upstream_path("roar"),
            ctx.upstream_path("phenotypes"),
            ctx.out_dir,
            covariate_data=ctx.upstream_path("covariates"),
            loco_root=ctx.upstream_path("offsets"),
            phenotypes=[ctx.axis_values["phenotype"]],
        )
```

## Provider

Save this as `test_cases/provider.py`. The bundle registers the strategies and loads the YAML case file; the path is relative to the provider module.

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.pipeline_strategies import (
    MyConvertStrategy,
    MyGwasStrategy,
    MyWgrStrategy,
)


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        case_files=("../cases/my_pipeline.yaml",),
        strategies=(MyConvertStrategy, MyWgrStrategy, MyGwasStrategy),
    )
```

## YAML case

Save this as `cases/my_pipeline.yaml`.

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: my_pipeline
      labels:
        area: gwas
        case: my_pipeline
        speed: slow
      description: Illustrative convert to wgr to gwas case.
      datasets: {}
      grid:
        axes:
          - name: phenotype
            values: [asthma, copd]
            tools: [wgr, gwas]
            label: ""
        exclude: []
      tool_executions:
        - tool: convert
          strategy: my_convert
        - tool: wgr
          strategy: my_wgr
        - tool: gwas
          strategy: my_gwas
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
```

`datasets: {}` is the deferred-default sentinel: testkit fills it from `catalog.default_input_mapping` before assets are expanded.

## Settings

Save this as `testkit.settings.yaml`. The aliases are fictional placeholders; point each `source` at your own data.

```yaml
paths:
  root: ./.testkit

providers:
  definitions:
    - test_cases.provider:project_provider

catalog:
  datasets:
    - alias: my-genotypes
      version: v1
      kind: directory
      source: data/geno
    - alias: my-phenotypes
      version: v1
      kind: directory
      source: data/pheno
    - alias: my-covariates
      version: v1
      kind: directory
      source: data/covar
  default_input_mapping:
    genotypes: my-genotypes@v1
    phenotypes: my-phenotypes@v1
    covariates: my-covariates@v1
```

## Python version

Use this version if you prefer to keep case construction in Python. Do not load the YAML file at the same time unless you change one of the case names. Put the case in `test_cases/my_pipeline.py`:

```python
from __future__ import annotations

from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.primitives import Axis, CheckSpec, Grid, TestCase

from test_cases.pipeline_strategies import (
    MyConvertStrategy,
    MyGwasStrategy,
    MyWgrStrategy,
)


def my_pipeline_case() -> TestCase:
    return TestCase.from_strategies(
        name="my_pipeline",
        labels={"area": "gwas", "case": "my_pipeline", "speed": "slow"},
        description="Illustrative convert to wgr to gwas case.",
        datasets={},
        strategies=(MyConvertStrategy(), MyWgrStrategy(), MyGwasStrategy()),
        grid=Grid(
            axes=(
                Axis(
                    "phenotype",
                    values=("asthma", "copd"),
                    tools=("wgr", "gwas"),
                    label="",
                ),
            ),
        ),
        checks=(
            CheckSpec(
                name="pvalues_align",
                kind="assessment",
                primary_output="gwas_results",
                compare_to_baseline=True,
                baseline_kind="correctness",
                check=PValueConcordance(rtol=1e-3, atol=1e-6),
            ),
        ),
    )
```

Then return `TestkitDefinitions(cases=(my_pipeline_case(),), strategies=(...))` from the provider instead of `case_files=`.

## Run and inspect

Validate settings:

```bash
testkit settings validate
```

List assets:

```bash
testkit list
```

The expanded assets for this illustrative case are:

```text
my_pipeline/convert
my_pipeline/wgr_asthma
my_pipeline/wgr_copd
my_pipeline/gwas_asthma
my_pipeline/gwas_copd
```

`testkit list` prints Dagster-safe asset key segments. Use `--json` when you need exact strings from the current definitions:

```bash
testkit list --json
```

Run the convert asset only:

```bash
testkit run --select "my_pipeline/convert" --json
```

Run the whole case in-process. The same tag token also works without `--in-process`; subprocess mode rewrites it to the matched asset keys:

```bash
testkit run --in-process --select "case:my_pipeline" --json
```

Run the GWAS assets in-process with an asset-prefix selection:

```bash
testkit run --in-process --select "my_pipeline/gwas*" --json
```

After a successful run, inspect history:

```bash
testkit history --case my_pipeline
testkit history --case my_pipeline --latest --json
```

Promote a baseline for each GWAS asset you want to gate:

```bash
testkit promote \
  --asset "my_pipeline/gwas_asthma" \
  --kind correctness \
  --run <run_id> \
  --output-type gwas_results
```

Use the asset key from `testkit list --json` or the run report when promoting.

## How the pieces fit

The settings catalog makes the `my-*` aliases available. `catalog.default_input_mapping` binds them to the slots (`genotypes`, `phenotypes`, `covariates`) that the strategies read through `$slot` inputs.

`convert` runs once because no grid axis targets it. `wgr` and `gwas` both list the `phenotype` axis, so each fans out into one asset per value.

The `@roar_dataset` and `@loco_offsets` references live in the strategy `ToolSpec` defaults. They wire `convert` output into `wgr`, then the matching `wgr` output into each `gwas` asset: testkit matches upstream and downstream assets on the shared `phenotype` value.

The explicit check attaches to every expanded `gwas_results` output. First successful runs usually skip baseline-backed checks with `no baseline`; promote a known-good run, then rerun to compare.

## When to use the shipped case instead

Read the shipped `pheno_assoc_grid_perf` case in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/` when you want a runnable reference with a grid, a strategy, and checks. Use this page when you are learning multi-tool wiring.

## Related docs

- [Custom test cases](../authoring/custom-test-cases.md)
- [YAML authoring](../authoring/yaml-authoring.md)
- [Python authoring deep dive](../authoring/python-authoring-deep-dive.md)
- [Built-in strategies](../authoring/built-in-strategies.md)
- [Grids and axes](../authoring/grids-and-axes.md)
- [Tool wiring](../authoring/tool-wiring.md)
- [Datasets and catalogs](../configuration/datasets-and-catalogs.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
