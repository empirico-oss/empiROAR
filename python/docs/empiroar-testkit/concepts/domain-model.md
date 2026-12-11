# Domain model

empiroar-testkit gives regression tests a small shared vocabulary. You use the same concepts in Python, YAML, CLI output, Dagster asset names, and history.

At a high level:

```text
datasets -> tool executions -> emitted outputs -> downstream tools
                                     |
                                     v
                                  checks -> metrics, artifacts, baselines, history
```

Use this page when you need stable names for the objects you see before writing a custom case. For constructor fields and exact type signatures, see **API DOCS PLACEHOLDER LINK**.

## What the model describes

### Test cases

A `TestCase` is the authored test recipe. It has a name, optional description, labels, dataset bindings, tool executions, optional grid, and optional checks.

In YAML, one case appears under `attributes.cases`:

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: my_pipeline
      labels: {area: gwas, case: my_pipeline, speed: slow}
      datasets:
        genetic: my-genotypes@v1
      tool_executions:
        - tool: convert
          strategy: my_convert
```

The case name, dataset alias and `my_convert` strategy above are illustrative, not shipped. The shipped case is `pheno_assoc_grid_perf`, which is authored in Python and has no dataset bindings.

In Python, you build the same model with `TestCase`, or with `TestCase.from_strategies()` when registered strategies should fill in the tool rows.

### Datasets and dataset refs

A `DatasetRef` names a catalog dataset by `alias` or `alias@version`, for example `my-genotypes@v1`.

The case maps short dataset slots to those refs:

```yaml
datasets:
  genetic: my-genotypes@v1
  covariate: my-covariates@v1
```

Tool inputs refer to those slots with `$`:

```yaml
inputs:
  genetic: $genetic
  covariate: $covariate
```

At run time the dataset registry resolves each slot to a filesystem path and records the dataset id and version on the tool execution. See [datasets and catalogs](../configuration/datasets-and-catalogs.md) for catalog setup and override rules.

### Tool executions

A `ToolExecution` is one authored tool row. It names the tool, declares inputs, declares emitted outputs, and chooses a strategy.

```yaml
tool_executions:
  - tool: wgr
    strategy: my_wgr
  - tool: gwas
    strategy: my_gwas
```

The strategy names `my_wgr` and `my_gwas` are illustrative project-defined strategies. The built-in `default` strategies (`convert`, `wgr`, `gwas`, `meta`, `pheno-assoc`) are Python-first because they need typed config objects.

Two input reference forms matter:

| Prefix | Meaning | Example |
|--------|---------|---------|
| `$` | Case dataset slot resolved through the dataset registry | `$genetic` |
| `@` | Output emitted by an earlier tool execution | `@loco_offsets` |

`@` references create the pipeline. If `wgr` emits `loco_offsets`, a later `gwas` row can consume `@loco_offsets`.

### Outputs and emits

An emitted output has two names:

- The emit name is the name downstream tools and checks use, such as `gwas_results`.
- The output type selects the reader and default checks, such as `gwas_results`, `loco_offsets`, or `roar_dataset`.

The names are often the same:

```python
OutputSpec("gwas_results", "gwas_results")
```

They can differ when you need more than one output of the same type:

```python
OutputSpec("gwas_results_a", "gwas_results")
```

In that case, downstream inputs and `CheckSpec.primary_output` use `gwas_results_a`, while readers and default check policy still use the `gwas_results` output type. See [tool wiring](../authoring/tool-wiring.md) and [output readers](../extensions/output-readers.md) for deeper examples.

### Grids and axes

A `Grid` expands one case into multiple tool assets. Each `Axis` declares:

- `name`: the axis key, such as `trait_suite`.
- `values`: allowed values.
- `tools`: the tools that vary on that axis.
- `label`: optional text used in asset key segments.

The shipped `pheno_assoc_grid_perf` case uses two axes, `grid_size` (`3x2`, `25x25`) and `block_size` (`b1`, `b8`), both targeting the `pheno-assoc` tool, so it expands to four assets. In a multi-tool pipeline an axis that targets only a downstream tool lets one upstream asset be shared by several downstream assets; an axis that targets several tools fans each of them out.

`Grid.exclude` prunes invalid or unwanted combinations. See [grids and axes](../authoring/grids-and-axes.md) for expansion details and asset key examples.

### Checks

A `CheckSpec` wires check logic to an emitted output. It is not the check logic itself.

```yaml
checks:
  - name: pvalues_align
    kind: assessment
    primary_output: gwas_results
    compare_to_baseline: true
    baseline_kind: correctness
    check: PValueConcordance
    params: {rtol: 1.0e-3, atol: 1.0e-6}
```

The main fields are:

| Field | Meaning |
|-------|---------|
| `name` | Display name and history key for the check |
| `kind` | `assessment` for success/fail/skip/error, or `artifact` for a produced artifact asset |
| `primary_output` | Emit name the check reads and attaches to |
| `also_consumes` | Optional peer emit names the check also reads |
| `compare_to_baseline` | Whether the check should load a blessed baseline |
| `baseline_kind` | `correctness` or `performance` |
| `blocking` | Whether a failed assessment blocks downstream assets |
| `check` and `params` | The check implementation and its configuration |

If a case omits explicit checks, default checks are added by output type. For example, `gwas_results` gets p-value concordance and performance comparison defaults. See [checks and baselines](../checks/checks-and-baselines.md).

### Check logic, context, and results

`Check` is the logic object. It answers two questions:

- Does this check apply to an output type?
- Given a `CheckContext`, what `CheckResult` should it return?

`CheckContext` gives the check loaded outputs, an optional baseline reader, code version, and environment class. `CheckResult` records an assessment, optional skip reason, metrics, artifacts, and details.

A baseline-backed check usually returns `skip` with `skip_reason="no baseline"` on the first run. Promote a baseline after a trusted run, then rerun to compare against it.

### Metrics and baselines

A `Metric` is a named measurement with a value and optional unit, source, and direction. Tool outputs can produce metrics such as `duration_seconds` and `mem_resident_max_gib`. Checks can add metrics such as p-value deltas.

A baseline is a blessed prior output instance. The baseline registry stores a pointer to that output with provenance such as asset key, run id, environment class, build profile, and baseline kind. Baselines are promoted explicitly through operations commands rather than inferred from the latest run.

## How to use the model

### Choose YAML or Python

YAML and Python produce the same core objects.

Use YAML when the case is mostly declarative:

- Dataset slots.
- Existing `strategy` rows.
- Grid axes and exclusions.
- Built-in checks with simple params.

Use Python when the case needs helper functions, shared constants, loops, custom strategies, or custom check instances.

### Register cases

Most projects should register cases through settings and let the framework-owned definitions module build the Dagster definitions.

For settings-owned YAML cases, add files to `providers.case_files`:

```yaml
providers:
  case_files:
    - cases/my_case.yaml
```

For Python cases, expose a provider function that returns a bundle:

```yaml
providers:
  definitions:
    - test_cases.provider:project_provider
```

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.my_case import make_case

def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(cases=(make_case(),))
```

A bundle can include both `cases` and package-relative `case_files`. See
[case providers](../authoring/case-registration.md).

### Follow the normal flow

1. Bind case dataset slots to `DatasetRef` ids.
2. Declare tool rows in upstream-to-downstream order.
3. Use `$slot` for datasets and `@emit` for upstream tool outputs.
4. Declare outputs with stable emit names and output types.
5. Add a grid only when one case should cover a matrix of values.
6. Attach checks with `CheckSpec` or YAML `checks` rows.
7. Register the case through settings.
8. Run with `testkit run` or inspect in Dagster.

## Limitations and gotchas

- Every `$slot` used by a tool input must appear in `TestCase.datasets`.
- Every `@emit` must refer to an output emitted by an earlier tool row.
- Emit names must be unique across the case.
- If the same tool appears more than once, give each row a distinct `execution_label` or primary emit name.
- `CheckSpec.primary_output` uses an emit name, not an output type.
- A check's `applies_to()` is checked against the output type.
- An output's emit name and output type often match, but they do not have to.
- Default checks are added by output type when explicit checks do not override them.
- The framework owns `empiroar.testkit.dagster.definitions` on the default path. Do not create a project-specific Dagster definitions module unless you need advanced Dagster integration.

## Related docs

- [Execution model](execution-model.md)
- [Selection](selection.md)
- [YAML authoring](../authoring/yaml-authoring.md)
- [Python authoring](../getting-started/python-authoring.md)
- [Case providers](../authoring/case-registration.md)
- [Datasets and catalogs](../configuration/datasets-and-catalogs.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
