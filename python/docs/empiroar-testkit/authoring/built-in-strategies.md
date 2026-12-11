# Built-in strategies

Strategies turn a declarative tool row into one or more typed empiroar tool configs at runtime. Before writing a custom strategy, check whether one of the existing strategies already matches the way you want to call your tool.

This page is a practical authoring reference. For custom implementation details, see [custom strategies](../extensions/custom-strategies.md). For exact class signatures, see **API DOCS PLACEHOLDER LINK**.

## What strategies are available

There are two groups users will see in normal projects.

Core `default` strategies are registered by testkit's built-in strategy bootstrap:

| Tool | Strategy | Best use |
|------|----------|----------|
| `convert` | `default` | Python-authored direct rows with a typed `ConvertConfig` in `config["convert_config"]`. |
| `wgr` | `default` | Python-authored direct rows with a typed `WgrConfig` in `config["wgr_config"]`. |
| `gwas` | `default` | Python-authored direct rows with a typed `GwasConfig` in `config["gwas_config"]` or as the config object. |
| `meta` | `default` | Python-authored direct rows with a typed `MetaConfig`. |
| `pheno-assoc` | `default` | Python-authored direct rows with a typed `PhenoAssocConfig`. |

The `pheno_assoc_grid_perf` reference case's strategy lives in the `empiroar-e2e` distribution, in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/invocation.py`. Its provider bundle (`empiroar.e2e.provider:e2e_provider`) supplies it before YAML or Python cases are built:

| Tool | Strategy | Class | Best use |
|------|----------|-------|----------|
| `pheno-assoc` | `grid_perf` | `PhenoAssocGridStrategy` | Run pheno-assoc over a self-generated predictor x response grid at a chosen block size. |

That is the only non-default strategy this repository ships. A YAML strategy-ref row for it is:

```yaml
tool_executions:
  - tool: pheno-assoc
    strategy: grid_perf
```

## How to choose a strategy

Use a packaged strategy when its inputs, emits, axes, and config assembly match your case.

Use a strategy-ref YAML row when you only need to adjust params, inputs, emits, `execution_label`, or `config_builder`.

Use a full tool row when you need complete control over the row but still want a registered strategy to execute it.

Use Python direct rows with a core `default` strategy when you already have typed empiroar config objects.

Write a custom strategy when config assembly needs project-specific logic, a new output shape, multi-call behavior, or different axis semantics.

## How core `default` strategies work

The core `default` strategies do not declare default inputs or emits. That is intentional. They are low-level adapters around typed config objects.

A Python direct row for `gwas` looks like this:

```python
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution

execution = ToolExecution(
    tool="gwas",
    strategy="default",
    inputs={},
    emits=(OutputSpec("gwas_results", "gwas_results"),),
    config={"gwas_config": build_my_gwas_config()},  # placeholder: your own config factory
)
```

Do not use a short YAML strategy-ref row for the core defaults:

```yaml
# This is not enough for the default strategy.
- tool: gwas
  strategy: default
```

The default strategy needs a typed config object, so Python is usually the right authoring form.

## How the `grid_perf` strategy works

`PhenoAssocGridStrategy` generates its own predictor, response, and covariate fixtures (no upstream dataset), then runs pheno-assoc over them with resource profiling on.

| Field | Value |
|-------|-------|
| Inputs | None. |
| Emits | `pheno_assoc_results` with output type `pheno_assoc_results`. |
| Reads axes | `grid_size` (`3x2`, `25x25`) and `block_size` (`b1`, `b8`). |
| Params | `threads`. |

Example YAML:

```yaml
- tool: pheno-assoc
  strategy: grid_perf
  params:
    threads: 4
```

The grid axes that target `pheno-assoc` select the fixture shape and the block size for each expanded asset. See the shipped case in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/case.py` and [custom test cases](./custom-test-cases.md) for a runnable variant.

## How to override inputs and emits

Use overrides when a case has branches or repeated tools. The example below repeats the shipped strategy with two emit names:

```yaml
tool_executions:
  - tool: pheno-assoc
    strategy: grid_perf
    execution_label: pheno_a
    emits: [pheno_assoc_results_a]
  - tool: pheno-assoc
    strategy: grid_perf
    execution_label: pheno_b
    emits: [pheno_assoc_results_b]
```

When a strategy has one default output, overriding `emits` keeps the original output type. In the example, `pheno_assoc_results_a` and `pheno_assoc_results_b` still have output type `pheno_assoc_results`. The execution label becomes part of the asset key, for example `pheno_assoc_pheno_a_b1_block_3x2_grid`. As with the shipped case, the case needs a hyphen-free `suite` label such as `pheno_assoc`.

In a multi-tool pipeline (illustrative, not shipped), the same override rewires a downstream tool to a specific upstream output, for example `inputs: {offsets: "@loco_offsets_a"}` on a `gwas` row. See the [multi-tool case example](../examples/multi-tool-case.md).

Use `emit_output_types` in a full row when you need to be explicit. See [YAML authoring](./yaml-authoring.md).

## Axis requirements

Every grid axis that targets a tool must be declared by that tool's strategy.

For `grid_perf`:

| Axis | Tools |
|------|-------|
| `grid_size` | `pheno-assoc` |
| `block_size` | `pheno-assoc` |

The core `default` strategies declare no axes, so a grid axis cannot target a tool that uses `default`.

## Limitations

- Core `default` strategies are Python-first because they need typed config objects.
- The `grid_perf` strategy assumes the `grid_size` and `block_size` axis values it defines (`3x2`, `25x25`, `b1`, `b8`); other values raise an error.
- YAML strategy refs require a resolved provider to supply the strategy before definitions are built.
- The CLI invocation mechanism currently supports GWAS CLI configs. Use `pyo3` for other tools unless your strategy explicitly supports CLI execution.

## Related docs

- [Custom test cases](./custom-test-cases.md)
- [YAML authoring](./yaml-authoring.md)
- [Python authoring deep dive](./python-authoring-deep-dive.md)
- [Grids and axes](./grids-and-axes.md)
- [Tool wiring](./tool-wiring.md)
- [Custom strategies](../extensions/custom-strategies.md)
- [Config builders](../extensions/config-builders.md)
