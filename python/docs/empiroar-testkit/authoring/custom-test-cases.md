# Custom test cases

Custom cases let you run the same empiroar tools and checks against data, axes, and scenarios that matter to your project.

Use this page when you want a new case built from existing tools, strategies, datasets, and checks. If you only need to change paths or dataset aliases, start with [datasets and catalogs](../configuration/datasets-and-catalogs.md). If you need a new way to assemble tool configs, use [custom strategies](../extensions/custom-strategies.md).

## What a custom case contains

A test case names the scenario and declares:

- Dataset slots, such as `genetic` or `covariate`, mapped to catalog refs like `my-genotypes@v1`.
- Tool executions, ordered the way data flows through the pipeline.
- Inputs, where `$slot` reads a dataset and `@emit` reads an earlier tool output.
- Emits, the named outputs downstream tools and checks can consume.
- Optional grid axes, which expand one tool row into many assets.
- Optional checks, such as `PValueConcordance`, `PerfVsBaseline`, or the shipped `PhenoAssocGridRows`.

YAML and Python both create the same `TestCase` model. YAML is best for declarative cases that should be easy to diff and review. Python is better when you need helpers, loops, shared constants, custom strategies, or testable factories. Catalogs normally belong in settings.

The shipped reference case is `pheno_assoc_grid_perf`. It is authored in Python under `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/` (`case.py`, `invocation.py`, `checks.py`, `fixtures.py`) and registered by `empiroar.e2e.provider:e2e_provider`.

## How to write a custom case in YAML

This example reuses the shipped `grid_perf` strategy (`PhenoAssocGridStrategy`, tool `pheno-assoc`) and the shipped `PhenoAssocGridRows` check, but limits the grid to the smallest cell: `grid_size=3x2` and `block_size=b1`. The strategy generates its own inputs, so the case needs no datasets. The strategy and check names resolve because the repository settings already load `e2e_provider`.

Create `cases/my_pheno_grid_smoke.yaml`:

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: my_pheno_grid_smoke
      labels:
        area: pheno-assoc
        case: my_pheno_grid_smoke
        speed: smoke
        suite: pheno_assoc
      description: Smallest cell of the pheno-assoc grid perf case.
      datasets: {}
      grid:
        axes:
          - name: grid_size
            values: [3x2]
            tools: [pheno-assoc]
            label: grid
          - name: block_size
            values: [b1]
            tools: [pheno-assoc]
            label: block
        exclude: []
      tool_executions:
        - tool: pheno-assoc
          strategy: grid_perf
      checks:
        - name: pheno_assoc_grid_rows
          kind: assessment
          primary_output: pheno_assoc_results
          compare_to_baseline: false
          check: PhenoAssocGridRows
          params: {}
```

Register the file in `testkit.settings.yaml`:

```yaml
paths:
  root: ~/.empiroar_testkit/my-project

providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider
  case_files:
    - cases/my_pheno_grid_smoke.yaml
```

Then list or run the case:

```bash
testkit list
testkit run --in-process --select "case:my_pheno_grid_smoke" --json
```

`testkit list` shows the expanded asset `my_pheno_grid_smoke/pheno_assoc_b1_block_3x2_grid` next to the four shipped `pheno_assoc_grid_perf/...` assets.

## How to write the same case in Python

Use Python when a case should share helpers with tests, build grids
programmatically, or ship project-specific strategies and checks in one provider
bundle. Catalogs remain settings-authored.

Create `test_cases/my_pheno_grid_smoke.py`:

```python
from __future__ import annotations

from empiroar.e2e.cases.pheno_assoc_grid_perf.checks import PhenoAssocGridRows
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import PhenoAssocGridStrategy
from empiroar.testkit.core.primitives import Axis, CheckSpec, Grid, TestCase


def my_pheno_grid_smoke_case() -> TestCase:
    return TestCase.from_strategies(
        name="my_pheno_grid_smoke_py",
        labels={
            "area": "pheno-assoc",
            "case": "my_pheno_grid_smoke_py",
            "speed": "smoke",
            "suite": "pheno_assoc",
        },
        description="Smallest cell of the pheno-assoc grid perf case.",
        datasets={},
        strategies=(PhenoAssocGridStrategy(),),
        grid=Grid(
            axes=(
                Axis("grid_size", values=("3x2",), tools=("pheno-assoc",), label="grid"),
                Axis("block_size", values=("b1",), tools=("pheno-assoc",), label="block"),
            ),
        ),
        checks=(
            CheckSpec(
                name="pheno_assoc_grid_rows",
                kind="assessment",
                primary_output="pheno_assoc_results",
                compare_to_baseline=False,
                check=PhenoAssocGridRows(),
            ),
        ),
    )
```

The Python case is named `my_pheno_grid_smoke_py` so it can be loaded next to the YAML one; loading two cases with the same name fails definition building.

Create `test_cases/provider.py`:

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.my_pheno_grid_smoke import my_pheno_grid_smoke_case


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(cases=(my_pheno_grid_smoke_case(),))
```

The provider does not list `PhenoAssocGridStrategy` in `strategies=`: `e2e_provider` already registers it, and registering the same `(tool, strategy)` key twice is an error. A distribution that owns its own strategy lists it in its own bundle.

Register both providers in `testkit.settings.yaml`:

```yaml
paths:
  root: ~/.empiroar_testkit/my-project

providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider
    - test_cases.provider:project_provider
```

## How the example works

The strategy declares its own inputs, emits, and axes through `ToolSpec`, so the tool row is just `tool: pheno-assoc` plus `strategy: grid_perf`. The strategy reads the `grid_size` and `block_size` axis values from the build context and writes a self-generated predictor/response/covariate fixture, which is why `datasets` is empty. Use [built-in strategies](./built-in-strategies.md) to see what the available strategies expect. Use [tool wiring](./tool-wiring.md) when you need to override `inputs`, `emits`, or output types.

The grid has one value per axis, so it is easy to inspect. The shipped case uses `3x2` and `25x25` for `grid_size` and `b1` and `b8` for `block_size`, which expands to four assets. See [grids and axes](./grids-and-axes.md) for the expansion rules.

The `suite: pheno_assoc` label matters: Dagster derives the asset group from it, and group names reject hyphens, so a case for the `pheno-assoc` tool needs a hyphen-free `suite` label (the shipped case does the same).

The explicit check applies to `pheno_assoc_results`. `PhenoAssocGridRows` is baseline-free (`compare_to_baseline=False`), so it works on the first run. If you omit checks, testkit still adds default checks for output types with a default policy. See [checks and baselines](../checks/checks-and-baselines.md) for baseline promotion and first-run behavior.

For a convert to wgr to gwas pipeline with datasets and upstream wiring, see the [multi-tool case example](../examples/multi-tool-case.md), which is illustrative and not shipped.

## Gotchas

- Every `$slot` referenced by a tool input must appear in `datasets`.
- Every `@emit` must refer to an output emitted by an earlier tool row.
- Emit names must be unique across the case.
- If the same tool appears more than once, give each row a distinct `execution_label` or primary emit name.
- A grid axis can target a tool only when the selected strategy's `ToolSpec.reads_axes` declares that it reads the axis.
- Normal projects should not edit `empiroar.testkit.dagster.definitions` or create a project `workspace.yaml`. Use [case providers](./case-registration.md).

## Related docs

- [YAML authoring](./yaml-authoring.md)
- [Python authoring deep dive](./python-authoring-deep-dive.md)
- [Case providers](./case-registration.md)
- [Built-in strategies](./built-in-strategies.md)
- [Grids and axes](./grids-and-axes.md)
- [Tool wiring](./tool-wiring.md)
- [Datasets and catalogs](../configuration/datasets-and-catalogs.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
- [Custom strategies](../extensions/custom-strategies.md)
