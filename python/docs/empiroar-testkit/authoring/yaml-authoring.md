# YAML authoring

YAML case files are the portable form of empiroar-testkit authoring. They are easy to review, work well in config-heavy projects, and load through bundle `case_files` or `providers.case_files` in `testkit.settings.yaml`.

Use YAML when the case is mostly declarations: dataset refs, grid axes, strategy rows, emits, and checks. Use Python when you need loops, shared helpers, custom factories, or typed empiroar config objects. See [Python authoring deep dive](./python-authoring-deep-dive.md) for those patterns.

## What a YAML case file contains

Testkit accepts two YAML shapes.

The full component document is the canonical shape:

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: example_case
      labels: {}
      datasets: {}
      tool_executions: []
      checks: []
```

A shorter top-level `cases` fragment is also accepted when you do not need the component wrapper:

```yaml
cases:
  - name: example_case
    labels: {}
    datasets: {}
    tool_executions: []
    checks: []
```

Both forms parse into the same case configuration model.

## How to write a complete YAML case

This small case reuses the shipped `grid_perf` strategy and `PhenoAssocGridRows` check from `empiroar.e2e.provider:e2e_provider`. The settings file must load that provider so the strategy and check names resolve (see [custom test cases](./custom-test-cases.md)). The strategy generates its own inputs, so `datasets` is empty.

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: my_pheno_smoke
      labels:
        area: pheno-assoc
        case: my_pheno_smoke
        speed: smoke
        suite: pheno_assoc
      description: Small strategy-ref YAML case.
      datasets: {}
      grid:
        axes:
          - name: grid_size
            values: [3x2]
            tools: [pheno-assoc]
            label: grid
          - name: block_size
            values: [b1, b8]
            tools: [pheno-assoc]
            label: block
        exclude: []
      tool_executions:
        - tool: pheno-assoc
          strategy: grid_perf
          params:
            threads: 4
      checks:
        - name: pheno_assoc_grid_rows
          kind: assessment
          primary_output: pheno_assoc_results
          compare_to_baseline: false
          check: PhenoAssocGridRows
          params: {}
```

Load settings-owned YAML from `testkit.settings.yaml`:

```yaml
providers:
  case_files:
    - cases/my_pheno_smoke.yaml
```

Relative paths in `providers.case_files` resolve from the directory that contains the discovered settings file.

## How fields map to behavior

`name` is the stable case id. Use a short snake-case name, for example
`my_pheno_smoke`. Case names must be unique across Python and YAML definitions
resolved for a build.

`labels` become selection tags on the generated assets and jobs. A label such as `case: my_pheno_smoke` lets you run `testkit run --in-process --select "case:my_pheno_smoke"`.

`description` is optional. Keep it short enough to explain what the case covers.

`datasets` maps case-local slots to dataset refs. A slot named `genetic` can be used by tool inputs as `$genetic`. Dataset refs use `alias` or `alias@version` syntax. See [datasets and catalogs](../configuration/datasets-and-catalogs.md).

`grid` declares axes that expand tool rows into assets. The `tools` list on each axis controls which tools vary over that axis. See [grids and axes](./grids-and-axes.md).

`tool_executions` declares the pipeline. Rows run in order for wiring purposes, so an `@emit` can only refer to an output from an earlier row. See [tool wiring](./tool-wiring.md).

`checks` attaches named checks to emitted outputs. Baseline-backed checks may skip until you promote a baseline. See [checks and baselines](../checks/checks-and-baselines.md).

## How strategy-ref rows work

A strategy-ref row names a registered `(tool, strategy)` pair and lets the strategy supply defaults:

```yaml
tool_executions:
  - tool: pheno-assoc
    strategy: grid_perf
    params:
      threads: 4
```

You can override selected pieces without writing a full row. The next example is illustrative, not shipped: `my_gwas` is a project-defined strategy and `my_builder` a project-registered GWAS config builder.

```yaml
tool_executions:
  - tool: gwas
    strategy: my_gwas
    inputs:
      offsets: "@alternate_loco_offsets"
    emits: [alternate_gwas_results]
    execution_label: alternate_gwas
    config_builder: my_builder
    params:
      threads: 8
```

For strategy-ref rows:

- `inputs` merges with the strategy defaults.
- `emits` replaces emit names while preserving output types when possible.
- `params` merges with the strategy's parameter defaults.
- `execution_label` disambiguates repeated rows for the same tool.
- `config_builder` is stored in the tool config for strategies that use named builders, such as a project-defined gwas strategy that reads a builder registered through `gwas_config_builders`.

Use the `strategy` field for YAML strategy rows.

## How full tool rows work

A full row declares `inputs`, `emits`, and `config` itself. This example is illustrative, not shipped; the strategy name, slots and builder are fictional:

```yaml
tool_executions:
  - tool: gwas
    strategy: my_gwas
    inputs:
      roar: "@roar_dataset"
      offsets: "@loco_offsets"
      genetic: $genetic
      phenotype: $phenotype
      covariate: $covariate
    emits: [renamed_gwas_results]
    emit_output_types: [gwas_results]
    config:
      params:
        threads: 4
      execution_label: renamed_gwas
      config_builder: my_builder
```

Use a full row when you want complete control over inputs, emit names, output types, and config payload. The row still uses the named strategy at runtime.

`emit_output_types` is useful when the output name differs from the reader type. In the example above, downstream tools and checks refer to `@renamed_gwas_results`, but testkit reads the output as `gwas_results`.

Avoid full YAML rows for core `default` strategies unless you know the strategy accepts a plain YAML config. The core `default` strategies expect typed empiroar config objects in Python. For that path, write the case in Python.

## How to load YAML with a provider bundle

When a Python distribution owns the YAML file, expose it from its provider bundle:

```python
from empiroar.testkit.provider import TestkitDefinitions


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(case_files=("../cases/my_pheno_smoke.yaml",))
```

Bundle-relative paths resolve from the provider module. Use
`providers.case_files` when the settings file, rather than a package, owns the
path. Do not declare the same YAML file twice.

## When to switch to Python

Move to Python when:

- You need to build typed `ConvertConfig`, `WgrConfig`, or `GwasConfig` objects directly.
- The case repeats the same pattern many times and YAML would hide errors in copy-paste.
- Dataset refs or grids should come from shared constants.
- You need custom strategies, config builders, readers, or checks in the same module.
- You want unit tests for case factories.

For constructor-level details, see **API DOCS PLACEHOLDER LINK**.

## Related docs

- [Custom test cases](./custom-test-cases.md)
- [Python authoring deep dive](./python-authoring-deep-dive.md)
- [Case providers](./case-registration.md)
- [Built-in strategies](./built-in-strategies.md)
- [Tool wiring](./tool-wiring.md)
- [Grids and axes](./grids-and-axes.md)
