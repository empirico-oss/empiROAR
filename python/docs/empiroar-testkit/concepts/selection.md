# Selection

Selection chooses which testkit assets to list or run. It is intentionally small: select by asset path, asset path prefix, tag value, or tag value prefix. Those tokens work in both subprocess mode and `--in-process`. Subprocess mode resolves the match to Dagster asset keys before launch; `--in-process` matches the same tokens in the current process.

Use selection when you want to:

- Run one case instead of every registered case.
- Run one slice of a grid, such as every `b1` block-size asset of a case.
- Target labels such as `case:pheno_assoc_grid_perf` or `speed:slow`.
- Produce a smaller JSON report for CI or local debugging.

For what assets are and how cases expand into assets, see [execution model](execution-model.md).

## What selection matches

### Asset paths

Every tool execution becomes a logical asset path. Simple cases look like:

```text
smoke/convert
smoke/gwas
```

Grid cases are derived from logical keys with axis segments:

```text
pheno_assoc_grid_perf/pheno_assoc_b1_block_25x25_grid
pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid
pheno_assoc_grid_perf/pheno_assoc_b8_block_25x25_grid
pheno_assoc_grid_perf/pheno_assoc_b8_block_3x2_grid
```

These are the four assets the shipped `pheno_assoc_grid_perf` case expands to (`block_size` x `grid_size`). Dagster sanitizes grid segments in the asset paths shown by `testkit list`. For exact single-asset selection, copy the path from `testkit list`. For most runs, prefer tags or path prefixes.

Asset path selection matches either the full path or a suffix:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
testkit run --select "pheno_assoc_b1_block_3x2_grid"
```

Use full paths in scripts when more than one case may have a matching asset name. Copy full paths from `testkit list` when selecting grid-expanded assets.

### Asset path prefixes

A token ending in `*` matches asset paths that start with the prefix before `*`.

Run all assets in a case:

```bash
testkit run --select "pheno_assoc_grid_perf/*"
```

Run only the `b1` block-size assets in that case:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1*"
```

Prefix matching is literal. `pheno_assoc_grid_perf/pheno_assoc_b1*` matches paths that start with `pheno_assoc_grid_perf/pheno_assoc_b1`.

### Tags from case labels

`TestCase.labels` become tags on the assets and case job. The shipped `pheno_assoc_grid_perf` case declares these labels in Python (`labels={"area": "pheno-assoc", "case": "pheno_assoc_grid_perf", "speed": "slow", "suite": "pheno_assoc"}`). The YAML equivalent is:

```yaml
name: pheno_assoc_grid_perf
labels: {area: pheno-assoc, case: pheno_assoc_grid_perf, speed: slow, suite: pheno_assoc}
```

A selection token with `key:value` matches assets whose tag has exactly that value:

```bash
testkit run --select "case:pheno_assoc_grid_perf"
testkit run --select "speed:slow"
testkit run --select "area:pheno-assoc"
```

Tags are the best way to select a whole case because they do not depend on a tool name or grid axis segment.

### Tag prefixes

A tag token ending in `*` matches tag values that start with the prefix before `*`.

```bash
testkit run --select "case:pheno_assoc*"
```

This is useful when you group related cases with consistent label values.

## How to use selection

### List selected assets

Use `testkit list` to inspect what is loaded:

```bash
testkit list
testkit list --json
```

`testkit list` currently lists loaded assets. To check a selection before a run, use `testkit run` without `--json` and read the run plan:

```bash
testkit run --select "case:pheno_assoc_grid_perf"
```

The plan includes `matched_cases` and each matched asset path.

### Run a case by label

```bash
testkit run --select "case:pheno_assoc_grid_perf"
```

This matches all assets tagged with `case=pheno_assoc_grid_perf`: the four pheno-assoc grid assets, plus any artifact assets the case defines.

### Run by speed class

```bash
testkit run --select "speed:slow"
```

Use speed labels to split expensive cases from quick local checks. This depends on authors applying consistent labels.

### Run one tool family or grid slice

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1*"
```

Use this when you are debugging one slice of a grid, or, in a multi-tool case, when upstream outputs already exist and you are debugging one tool's checks. If upstream dependencies are missing, Dagster may need to materialize dependencies or the run may fail depending on run mode and asset state.

### Combine tokens

Separate tokens with spaces or commas. A match on any token includes the asset.

```bash
testkit run --select "case:pheno_assoc_grid_perf speed:slow"
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid,pheno_assoc_grid_perf/pheno_assoc_b8*"
```

This is an OR selection, not an AND selection. Use precise labels and prefixes when you need a narrow run.

## Selection syntax reference

| Form | Matches | Example |
|------|---------|---------|
| `path` | Exact asset path or suffix | `pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid`, `pheno_assoc_b1_block_3x2_grid` |
| `path*` | Asset paths with that prefix | `pheno_assoc_grid_perf/pheno_assoc_b1*` |
| `key:value` | Tag value exactly equal to `value` | `case:pheno_assoc_grid_perf` |
| `key:value*` | Tag value starting with `value` | `case:pheno_assoc*` |
| `a b` | Assets matching either token | `case:pheno_assoc_grid_perf speed:slow` |
| `a,b` | Same as space-separated tokens | `case:pheno_assoc_grid_perf,speed:slow` |

Empty selection means all loaded assets.

## Examples with `pheno_assoc_grid_perf`

Run the full reference case:

```bash
testkit run --select "case:pheno_assoc_grid_perf"
```

Run only the fast smoke asset:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
```

Run all `b8` block-size assets:

```bash
testkit run --select "pheno_assoc_grid_perf/pheno_assoc_b8*"
```

Run every slow case:

```bash
testkit run --select "speed:slow"
```

Emit a machine-readable report:

```bash
testkit run --select "case:pheno_assoc_grid_perf" --json
```

## What happens when nothing matches

If selection matches no assets, the run plan reports:

```text
matched_cases: 0
  (no catalog cases matched this selection)
```

A no-match selection usually means one of these is true:

- The case is not registered in `testkit.settings.yaml`.
- The labels differ from the selection token.
- The asset path uses a different case name or sanitized segment than expected.
- The `*` prefix is too narrow.

Start with:

```bash
testkit list
testkit list --json
```

Then copy the exact asset path or label value into `--select`. See [troubleshooting](../getting-started/troubleshooting.md) for settings validation.

## Choosing the right selector

Use `case:<name>` for normal whole-case runs. It is stable across tool renames and grid changes as long as the case label stays stable.

Use `speed:<class>` or `area:<area>` for broad operational groups.

Use asset path prefixes for focused debugging, such as rerunning every `b1` asset in one case.

Use exact asset paths for single-tool experiments and baseline promotion workflows.

## Limitations and gotchas

- Selection tokens are ORed together. `area:pheno-assoc speed:slow` means `area:pheno-assoc` or `speed:slow`.
- Tag matching requires a colon. `case:pheno_assoc_grid_perf` is a tag selector. `pheno_assoc_grid_perf` is an asset path or suffix selector.
- A token ending in `*` is a prefix match, not a glob. Other wildcard forms are not supported.
- Suffix matching can select more than you expect. a short token such as `3x2_grid` may match assets in more than one case.
- Labels come from case definitions. If an author omits `case`, `speed`, or `area`, those tag selectors cannot match.
- Selection controls what testkit asks Dagster to run. It does not change dataset resolution, checks, baselines, or output readers.

## Related docs

- [Execution model](execution-model.md)
- [CLI reference](../operations/cli-reference.md)
- [Run modes](../operations/run-modes.md)
- [Troubleshooting](../getting-started/troubleshooting.md)
