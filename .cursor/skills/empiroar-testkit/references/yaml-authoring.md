# YAML authoring reference

YAML cases are the default authoring form. They load through a provider bundle's
`case_files` or settings `providers.case_files` (not both for one file).

## Two accepted shapes

Full component document (canonical, used by the reference YAML):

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

Short top-level fragment:

```yaml
cases:
  - name: example_case
    labels: {}
    datasets: {}
    tool_executions: []
    checks: []
```

Both parse into the same case model.

## Field map

| Field | Purpose |
|-------|---------|
| `name` | Stable snake_case id; unique across all Python + YAML registrations. |
| `labels` | Selection tags on generated assets/jobs. `case:<name>` enables `--select "case:<name>"`. |
| `description` | Optional short summary. |
| `datasets` | Maps case-local `$slot` → dataset ref (`alias` or `alias@version`) from the catalog. Empty means use the complete settings default mapping. |
| `grid` | Axes that expand tool rows into assets. `axes[].tools` controls which tools vary. `exclude` drops combos. |
| `tool_executions` | Ordered pipeline. `@emit` refs can only target earlier rows. Use `strategy` for strategy-ref rows. |
| `checks` | Named checks over emitted outputs. Baseline-backed checks skip until promotion. |

## Strategy-ref rows (preferred)

Names a registered `(tool, strategy)` pair; the strategy supplies defaults.

```yaml
- tool: pheno-assoc
  strategy: grid_perf
  params:
    threads: 4
```

Override pieces without rewriting the whole row. This example is illustrative, not shipped (`my_gwas` and `my_builder` are project-defined):

```yaml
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

- `inputs` merges with strategy defaults.
- `emits` replaces emit names, preserving output types when possible.
- `params` merges with the strategy's parameter defaults; validated by the strategy `params_type`.
- `execution_label` disambiguates repeated rows for the same tool.
- `config_builder` stored in tool config for strategies that use named builders (for example a project-defined gwas strategy).

## Full tool rows

When you need complete control over inputs, emit names, output types, and the config payload (illustrative, not shipped; strategy name, slots and builder are fictional):

```yaml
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

`emit_output_types` is useful when the emit name differs from the reader type: downstream/checks refer to `@renamed_gwas_results`, but testkit reads it as `gwas_results`.

Do **not** use short YAML strategy-ref rows for the core `default` strategies — they need typed config objects. For that path, author in Python.

## Repeated tools / branches

Repeat the same strategy with distinct `execution_label` values and emit names. This loads against the shipped strategy (the case needs a hyphen-free `suite` label such as `pheno_assoc`, because the tool name `pheno-assoc` is not a valid Dagster group name):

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

The execution label appears in the asset key, e.g. `branchy/pheno_assoc_pheno_a_b1_block_3x2_grid`. In a multi-tool pipeline (illustrative, not shipped) the same pattern branches a downstream row with `inputs: {offsets: "@loco_offsets_a"}`.

When a strategy has one default output, overriding `emits` keeps the original output type (`pheno_assoc_results_a` is still output type `pheno_assoc_results`).

## Loading YAML

Via settings (relative paths resolve from the settings file directory):

```yaml
providers:
  case_files:
    - cases/my_pheno_smoke.yaml
```

Via a provider bundle:

```python
from empiroar.testkit.provider import TestkitDefinitions


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(case_files=("../cases/my_pheno_smoke.yaml",))
```

## When to switch to Python

- Need typed `ConvertConfig`/`WgrConfig`/`GwasConfig` built directly.
- Same pattern repeated many times; YAML hides copy-paste errors.
- Dataset refs or grids should come from shared constants.
- Need custom strategies/config builders/readers/checks in the same module.
- Want unit tests for case factories.

See `python/docs/empiroar-testkit/authoring/yaml-authoring.md` and `authoring/grids-and-axes.md`, `authoring/tool-wiring.md` for the full treatment.
