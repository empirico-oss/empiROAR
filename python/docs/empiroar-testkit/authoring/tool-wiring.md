# Tool wiring

Tool wiring connects datasets, upstream outputs, emitted outputs, and checks. You need it when a strategy default is not quite right, when a case has branches, or when a check needs more than one output.

This page describes the user-visible wiring rules. For choosing strategies, see [built-in strategies](./built-in-strategies.md). For grid matching across expanded assets, see [grids and axes](./grids-and-axes.md).

## What a tool row contains

A full tool row has:

- `tool`, such as `convert`, `wgr`, or `gwas`.
- `strategy`, the registered strategy variant to run.
- `inputs`, mapping tool input names to dataset or upstream refs.
- `emits`, the output names this row produces.
- `emit_output_types`, optional output reader types for renamed emits in YAML.
- `config`, strategy-specific config payload.

All strategy names in this page (`my_convert`, `my_wgr`, `my_gwas`), dataset aliases and slots are illustrative, not shipped. The shipped strategies are the `default` strategies and `PhenoAssocGridStrategy`; see [built-in strategies](./built-in-strategies.md).

YAML:

```yaml
tool_executions:
  - tool: wgr
    strategy: my_wgr
    inputs:
      roar: "@roar_dataset"
      genetic: $genetic
      phenotype_bt: $phenotype_bt
      phenotype_qt: $phenotype_qt
      covariate: $covariate
      phenotype_list_bt: $phenotype_list_bt
      phenotype_list_qt: $phenotype_list_qt
      variant_list: $variant_list
    emits: [loco_offsets]
    config:
      params:
        threads: 4
```

Python:

```python
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution

execution = ToolExecution(
    tool="wgr",
    strategy="my_wgr",
    inputs={
        "roar": "@roar_dataset",
        "genetic": "$genetic",
        "phenotype_bt": "$phenotype_bt",
        "phenotype_qt": "$phenotype_qt",
        "covariate": "$covariate",
        "phenotype_list_bt": "$phenotype_list_bt",
        "phenotype_list_qt": "$phenotype_list_qt",
        "variant_list": "$variant_list",
    },
    emits=(OutputSpec("loco_offsets", "loco_offsets"),),
    config={"params": {"threads": 4}},
)
```

Most cases can use shorter strategy-ref rows and override only the fields that differ:

```yaml
tool_executions:
  - tool: wgr
    strategy: my_wgr
    params:
      threads: 4
```

## How `$slot` dataset refs work

A `$slot` input reads a dataset declared on the case:

```yaml
datasets:
  genetic: my-genotypes@v1

tool_executions:
  - tool: wgr
    strategy: my_wgr
    inputs:
      genetic: $genetic
```

At runtime, the dataset registry resolves `my-genotypes@v1` to a local path. Testkit replaces `$genetic` with that path before invoking the tool.

Rules:

- The part after `$` must match a key in the case `datasets` map.
- Dataset refs can be `alias` or `alias@version`.
- Dataset path resolution is documented in [datasets and catalogs](../configuration/datasets-and-catalogs.md).

## How `@emit` upstream refs work

An `@emit` input reads an output emitted by an earlier tool row:

```yaml
tool_executions:
  - tool: convert
    strategy: my_convert
    emits: [roar_dataset]
  - tool: wgr
    strategy: my_wgr
    inputs:
      roar: "@roar_dataset"
    emits: [loco_offsets]
  - tool: gwas
    strategy: my_gwas
    inputs:
      offsets: "@loco_offsets"
    emits: [gwas_results]
```

At definition time, testkit turns `@roar_dataset` and `@loco_offsets` into Dagster asset dependencies. At runtime, the output IO manager loads the upstream output handle, constructs the registered reader for its output type, and passes the upstream output path to the downstream tool input.

Rules:

- The upstream emit must be produced by an earlier tool row.
- Emit names must be unique across the case.
- If grids are present, testkit matches upstream and downstream assets on shared axis values.

## How output names and output types differ

An output has two names:

- The output name, used by `@emit` refs and `primary_output`.
- The output type, used to choose a reader for checks, downstream loading, baselines, and promotion.

In Python, `OutputSpec("gwas_results")` uses the same value for both:

```python
OutputSpec("gwas_results")
```

Use the second argument when you rename the output but want the same reader:

```python
OutputSpec("gwas_results_a", "gwas_results")
```

In YAML strategy-ref rows, emit overrides preserve output types when the strategy has enough information:

```yaml
- tool: gwas
  strategy: my_gwas
  emits: [gwas_results_a]
```

In full YAML rows, use `emit_output_types`:

```yaml
- tool: gwas
  strategy: my_gwas
  inputs:
    offsets: "@loco_offsets"
  emits: [gwas_results_a]
  emit_output_types: [gwas_results]
  config:
    params: {}
```

The built-in reader keys are `gwas_results`, `loco_offsets`, `meta_results`, `pheno_assoc_results`, and `roar_dataset`. See [output readers](../extensions/output-readers.md) to register a new type.

## How checks attach to outputs

A check uses `primary_output` to attach to one emitted output:

```yaml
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

The check class must apply to the primary output type. For example, `PValueConcordance` applies to `gwas_results`.

If the check has an `output_key` parameter, that key must be either the `primary_output` or one of the names in `also_consumes`.

## How to wire peer outputs with `also_consumes`

Some checks compare or inspect a peer output in the same expanded case. Add that output to `also_consumes`:

```python
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.primitives import CheckSpec

peer_check = CheckSpec(
    name="peer_perf",
    kind="assessment",
    primary_output="gwas_results",
    also_consumes=("loco_offsets",),
    check=PerfVsBaseline(output_key="loco_offsets"),
)
```

Testkit resolves `loco_offsets` relative to the asset being checked. With a grid, it uses the same shared-axis matching rules as downstream tool inputs.

Current limitation: `also_consumes` is for assessment checks. Artifact checks reject `also_consumes`.

## How to wire branches

When the same tool appears more than once, give each row a distinct `execution_label` or primary emit name:

```yaml
tool_executions:
  - tool: wgr
    strategy: my_wgr
    execution_label: loco_a
    emits: [loco_offsets_a]
  - tool: wgr
    strategy: my_wgr
    execution_label: loco_b
    emits: [loco_offsets_b]
  - tool: gwas
    strategy: my_gwas
    execution_label: gwas_a
    inputs:
      offsets: "@loco_offsets_a"
    emits: [gwas_results_a]
  - tool: gwas
    strategy: my_gwas
    execution_label: gwas_b
    inputs:
      offsets: "@loco_offsets_b"
    emits: [gwas_results_b]
```

The execution label becomes part of the logical asset key:

```text
dual_branch/wgr:loco_a[single_trait]
```

## Gotchas

- `$slot` refs are case dataset slots, not catalog aliases.
- `@emit` refs point to output names, not output types.
- Every `@emit` must refer to an earlier tool row.
- Output names must be unique across the case.
- Renaming an output without preserving its output type can break readers, checks, and baseline promotion.
- Repeated tools need distinct `execution_label` values or distinct primary emit names.
- Default checks attach to a tool's primary output type. Explicit checks with the same name override defaults.

## Related docs

- [Custom test cases](./custom-test-cases.md)
- [YAML authoring](./yaml-authoring.md)
- [Python authoring deep dive](./python-authoring-deep-dive.md)
- [Built-in strategies](./built-in-strategies.md)
- [Grids and axes](./grids-and-axes.md)
- [Datasets and catalogs](../configuration/datasets-and-catalogs.md)
- [Output readers](../extensions/output-readers.md)
