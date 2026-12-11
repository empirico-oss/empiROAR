# Grids and axes

Grids let one case cover a set of related scenarios without copy-pasting the same tool rows. A grid expands each tool row over the axes that target that tool.

Use a grid when the scenarios share the same pipeline shape and differ only by named dimensions such as input size, block size, chromosome, model option, or parameter set. Use separate cases when the scenario has a different purpose, different checks, different datasets, or different ownership.

## What a grid contains

A grid is a list of axes plus optional exclusions.

Each axis has:

- `name`, the key strategies read from `axis_values`.
- `values`, the allowed values.
- `tools`, the tool names this axis expands.
- `label`, the display suffix used in asset keys. Use `""` to use only the value.

The shipped `pheno_assoc_grid_perf` case (`python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/case.py`) declares a grid of two axes, both targeting `pheno-assoc`, and no exclusions:

```python
from empiroar.testkit.core.primitives import Axis, Grid

grid = Grid(
    axes=(
        Axis("grid_size", values=("3x2", "25x25"), tools=("pheno-assoc",), label="grid"),
        Axis("block_size", values=("b1", "b8"), tools=("pheno-assoc",), label="block"),
    ),
    exclude=(),
)
```

The YAML form of the same grid is below. It also shows an `exclude` rule, which the shipped case does not use (illustrative, not shipped):

```yaml
grid:
  axes:
    - name: grid_size
      values: [3x2, 25x25]
      tools: [pheno-assoc]
      label: grid
    - name: block_size
      values: [b1, b8]
      tools: [pheno-assoc]
      label: block
  exclude:
    - grid_size: 25x25
      block_size: b1
```

## How per-tool expansion works

Each tool expands only over axes that list that tool.

Given the shipped grid above:

- `pheno-assoc` expands over `grid_size` and `block_size`, so the one tool row becomes 2 x 2 = 4 assets.
- A tool not listed on any axis runs once.

In a multi-tool case (illustrative, not shipped), a `convert` tool that no axis lists runs once, while `wgr` and `gwas` can fan out over the axes that list them.

`testkit list` shows the four shipped assets:

| Asset |
|-------|
| `pheno_assoc_grid_perf/pheno_assoc_b1_block_25x25_grid` |
| `pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid` |
| `pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid` |
| `pheno_assoc_grid_perf/pheno_assoc_b8_block_3x2_grid` |

## How exclusions work

`Grid.exclude` removes matching combinations after the grid creates the cartesian product for a tool. An exclusion can name a subset of axes:

```yaml
exclude:
  - grid_size: 25x25
    block_size: b1
```

That rule removes every tool combination where both values match, even if the tool has other axes.

Validation catches exclusions that reference unknown axes or values outside an axis's declared `values`.

## How axis values reach a strategy

For each expanded tool asset, testkit injects the selected axis values into the tool execution config as `axis_values`.

Strategy and config-builder code reads them through the build context:

```python
axis_values = ctx.axis_values
grid_size = axis_values["grid_size"]
block_size = axis_values["block_size"]
```

This is user-visible because a grid axis can target a tool only if the selected strategy's `ToolSpec.reads_axes` declares that it reads the axis. `ToolSpec.reads_axes` is the sole declaration. If not, definition building fails before the run starts.

For example, `PhenoAssocGridStrategy` declares `reads_axes=frozenset({"grid_size", "block_size"})`, and the built-in `default` strategies declare no axes, so a grid axis cannot target a tool that uses a `default` strategy.

See [built-in strategies](./built-in-strategies.md) for the current strategies and [config builders](../extensions/config-builders.md) for builder metadata.

## How upstream matching works

When a downstream tool consumes an upstream output with `@emit`, testkit matches upstream and downstream assets by the axes they share.

The shipped case has a single tool, so it has no upstream matching. The example below is illustrative, not shipped: a hypothetical convert to wgr to gwas case where `wgr` and `gwas` both list `trait_count`, and only `gwas` lists `fallback_regime`. All gwas variants for the same `trait_count` then consume the same matching wgr output.

```text
my_pipeline/wgr[multi_trait]
```

feeds gwas assets such as:

```text
my_pipeline/gwas[all-firth,multi_trait]
my_pipeline/gwas[all-score,multi_trait]
```

This matching keeps the pipeline compact. You do not need to wire every expanded asset by hand.

## How asset key segments are built

Logical asset keys use this shape:

```text
<case_name>/<tool>[<axis_segment>,<axis_segment>]
```

If the same tool appears more than once, the execution identity appears after the tool (illustrative):

```text
dual_branch/wgr:loco_a[single_trait]
```

Axis segments are sorted by axis name for stable keys. Each segment comes from the axis label. The first two rows below match the shipped case's real assets; the last two are illustrative:

| Axis | Value | Label | Segment |
|------|-------|-------|---------|
| `block_size` | `b1` | `block` | `b1_block` |
| `grid_size` | `25x25` | `grid` | `25x25_grid` |
| `fallback_regime` | `all-firth` | `""` | `all-firth` |
| `trait_count` | `single` | omitted | `single_trait_count` |

Because testkit sanitizes the key for Dagster, `testkit list` shows the shipped assets as `pheno_assoc_grid_perf/pheno_assoc_b1_block_25x25_grid`.

Dagster stores a sanitized asset key internally, but testkit selection and reports use the logical case and tool names.

## How to select grid subsets

Labels select whole cases or groups:

```bash
testkit run --in-process --select "case:pheno_assoc_grid_perf"
testkit run --in-process --select "speed:slow"
```

Asset-key prefixes select parts of the graph:

```bash
testkit list
testkit run --in-process --select "pheno_assoc_grid_perf/pheno_assoc_b1*"
```

Use labels for stable operational selections. Use asset prefixes when debugging a specific tool or branch.

## Gotchas

- Axis names must be unique.
- Axis values must be unique within an axis.
- Each axis must target at least one tool.
- Exclusions must reference known axes and declared values.
- A grid axis cannot target a tool unless the strategy's `ToolSpec.reads_axes` declares that it reads the axis.
- Shared upstream matching uses shared axis names only. If two tools should match on an axis, include that axis in both tools.
- Adding an axis can multiply runtime quickly. Start with one or two values, then expand coverage.

## Related docs

- [Custom test cases](./custom-test-cases.md)
- [YAML authoring](./yaml-authoring.md)
- [Python authoring deep dive](./python-authoring-deep-dive.md)
- [Built-in strategies](./built-in-strategies.md)
- [Tool wiring](./tool-wiring.md)
- [Config builders](../extensions/config-builders.md)
