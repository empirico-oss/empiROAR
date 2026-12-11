# Python authoring deep dive

Python authoring gives you the same case model as YAML, with normal Python tools around it: constants, helper functions, type checking, unit tests, custom strategies, and generated YAML snapshots.

Use Python when YAML would repeat too much, when you need typed empiroar config objects, or when a project wants one provider module that bundles cases, strategies, and YAML files together. Keep catalogs settings-authored.

## What Python authoring adds

Python cases are built from the core authoring objects:

- `TestCase` names the case and holds datasets, tool executions, checks, labels, and an optional grid.
- `ToolExecution` describes one tool row.
- `OutputSpec` names an emitted output and its output type.
- `Grid` and `Axis` describe expansion.
- `CheckSpec` attaches a check to an emitted output.

For exact constructor fields, see **API DOCS PLACEHOLDER LINK**.

## How to write a complete Python case

This module builds a small `pheno-assoc` case from the shipped `PhenoAssocGridStrategy` and `PhenoAssocGridRows` check in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/`. It is the smallest cell of the shipped `pheno_assoc_grid_perf` grid.

Create `test_cases/my_pheno_smoke.py`:

```python
from empiroar.e2e.cases.pheno_assoc_grid_perf.checks import PhenoAssocGridRows
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import PhenoAssocGridStrategy
from empiroar.testkit.core.primitives import Axis, CheckSpec, Grid, TestCase


def smoke_grid() -> Grid:
    return Grid(
        axes=(
            Axis("grid_size", values=("3x2",), tools=("pheno-assoc",), label="grid"),
            Axis("block_size", values=("b1", "b8"), tools=("pheno-assoc",), label="block"),
        ),
    )


def smoke_checks() -> tuple[CheckSpec, ...]:
    return (
        CheckSpec(
            name="pheno_assoc_grid_rows",
            kind="assessment",
            primary_output="pheno_assoc_results",
            compare_to_baseline=False,
            check=PhenoAssocGridRows(),
        ),
    )


def my_pheno_smoke_case() -> TestCase:
    return TestCase.from_strategies(
        name="my_pheno_smoke",
        labels={"area": "pheno-assoc", "case": "my_pheno_smoke", "speed": "smoke", "suite": "pheno_assoc"},
        description="Small pheno-assoc grid smoke case.",
        datasets={},
        strategies=(PhenoAssocGridStrategy(),),
        grid=smoke_grid(),
        checks=smoke_checks(),
    )
```

Create `test_cases/provider.py`:

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.my_pheno_smoke import my_pheno_smoke_case


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(cases=(my_pheno_smoke_case(),))
```

`PhenoAssocGridStrategy` and `PhenoAssocGridRows` are already registered by `empiroar.e2e.provider:e2e_provider`, so this bundle does not list them again. Registering the same `(tool, strategy)` key twice is an error.

Register both modules in `testkit.settings.yaml`:

```yaml
providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider
    - test_cases.provider:project_provider
```

Run it with the normal CLI:

```bash
testkit list
testkit run --in-process --select "case:my_pheno_smoke" --json
```

## How `TestCase.from_strategies` helps

`TestCase.from_strategies()` is the best default for Python authoring with registered strategies. It converts each strategy to a `ToolExecution`, checks that all required `$slot` inputs exist in `datasets`, and checks that grid axes target tools that declare those axes.

```python
case = TestCase.from_strategies(
    name="my_case",
    strategies=(PhenoAssocGridStrategy(),),
    datasets={},
    grid=smoke_grid(),
)
```

Use this form when the strategy already knows its default inputs, emits, parameter type, and config assembly.

## How to override one strategy instance

Strategy instances can override default inputs, emits, params, and execution labels. This is useful when the same tool appears twice in one case. `PhenoAssocGridStrategy` exposes `tool_emits`, `tool_inputs`, `tool_defaults`, and `execution_label` for this:

```python
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import PhenoAssocGridStrategy
from empiroar.testkit.core.primitives import OutputSpec

small_blocks = PhenoAssocGridStrategy(
    execution_label="small_blocks",
    tool_emits=(OutputSpec("pheno_assoc_results_a", "pheno_assoc_results"),),
)
large_blocks = PhenoAssocGridStrategy(
    execution_label="large_blocks",
    tool_emits=(OutputSpec("pheno_assoc_results_b", "pheno_assoc_results"),),
)
```

The output name changes, but the output type stays `pheno_assoc_results`, so readers, checks, and baseline promotion still use the pheno-assoc results reader. In a multi-tool pipeline (illustrative, not shipped) the same pattern rewires a downstream tool with `tool_inputs={"offsets": "@loco_offsets_a"}`.

## How to build a `ToolExecution` directly

Direct `ToolExecution` construction is useful when you have a custom strategy that expects explicit config, or when you want to author the exact row instead of using a strategy helper.

```python
from empiroar.testkit.core.primitives import DatasetRef, OutputSpec, TestCase, ToolExecution

case = TestCase(
    name="direct_wiring_example",
    labels={"case": "direct_wiring_example"},
    datasets={"genetic": DatasetRef.parse("my-genotypes@v1")},
    tool_executions=(
        ToolExecution(
            tool="wgr",
            strategy="default",
            inputs={"roar": "$genetic"},
            emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            config={
                # The core default strategy expects a typed WgrConfig here.
                # Use Python when you need to provide typed config objects.
                "wgr_config": build_my_wgr_config(),
            },
        ),
    ),
)
```

The dataset alias `my-genotypes@v1` and `build_my_wgr_config()` are placeholders for your own catalog entry and config factory.

Prefer `from_strategies()` when a registered strategy can assemble the config for you. Direct rows are lower level and easier to get wrong.

## How to use `ToolExecution.from_strategy`

`ToolExecution.from_strategy()` converts one strategy instance to one tool row. It is useful for small helpers or tests that need to inspect a row before it goes into a `TestCase`.

```python
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import PhenoAssocGridStrategy
from empiroar.testkit.core.primitives import ToolExecution

execution = ToolExecution.from_strategy(
    PhenoAssocGridStrategy(),
    params={"threads": 4},
)

assert execution.tool == "pheno-assoc"
assert execution.strategy == "grid_perf"
assert execution.config["params"]["threads"] == 4
```

## How to include YAML with Python cases

A provider bundle can carry Python cases and package-relative YAML files together:

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.my_pheno_smoke import my_pheno_smoke_case

def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        cases=(my_pheno_smoke_case(),),
        case_files=("../cases/nightly.yaml",),
    )
```

Do not contribute the same YAML file through both a bundle and
`providers.case_files`.

## How to export canonical YAML

Use `case_to_component_yaml_document()` when you want to snapshot a Python-authored case, review the resolved full rows, or compare Python and YAML parity in tests.

```python
from pathlib import Path

from empiroar.testkit.dagster.component import case_to_component_yaml_document

from test_cases.my_pheno_smoke import my_pheno_smoke_case

yaml_text = case_to_component_yaml_document(my_pheno_smoke_case())
Path("cases/my_pheno_smoke.generated.yaml").write_text(
    yaml_text,
    encoding="utf-8",
)
```

Generated YAML is best treated as an artifact or review aid. If you hand-edit it, it becomes a normal YAML-authored case.

## How to keep Python cases testable

Keep case factories pure. A function like `my_pheno_smoke_case()` should return a `TestCase` without reading environment variables or touching the filesystem. Put the build-scoped declaration in a provider function.

Split shared pieces into helpers:

- `datasets()` for dataset refs.
- `smoke_grid()` or `nightly_grid()` for axis coverage.
- `checks()` for check policy.
- `strategies()` for reusable strategy instance lists.

Unit tests can then assert the parts users care about:

```python
def test_smoke_case_has_two_pheno_assoc_assets() -> None:
    expanded = my_pheno_smoke_case().expand_test_case()
    assets = [asset for asset in expanded.assets if asset.tool == "pheno-assoc"]
    assert len(assets) == 2  # block_size b1 and b8 at grid_size 3x2
```

## Related docs

- [Custom test cases](./custom-test-cases.md)
- [YAML authoring](./yaml-authoring.md)
- [Case providers](./case-registration.md)
- [Built-in strategies](./built-in-strategies.md)
- [Grids and axes](./grids-and-axes.md)
- [Tool wiring](./tool-wiring.md)
- [Custom strategies](../extensions/custom-strategies.md)
