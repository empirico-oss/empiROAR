# Minimal YAML case

This page shows the smallest YAML case that the default `testkit` entrypoint can load from `testkit.settings.yaml`.

Use it when you want to learn the YAML document shape, settings-driven registration, `testkit list`, and the baseline command flow before adding real tool configuration. If you need to pass a typed empiroar config object, use the [minimal Python case](minimal-python-case.md). Current YAML can describe full tool rows and strategy refs, but it cannot embed a Python `GwasConfig` object for the default strategy.

## What this example contains

- One YAML Component document.
- One case named `minimal_yaml_gwas`.
- One `gwas` tool execution.
- One baseline-backed correctness check.
- One `testkit.settings.yaml` snippet that loads the YAML through `providers.case_files`.

The example has no grid and no custom definitions module.

## Project files

Create this layout in a project directory that has `empiroar-testkit` installed:

```text
my-testkit-project/
  testkit.settings.yaml
  cases/
    minimal_gwas.yaml
```

## Full YAML file

Save this as `cases/minimal_gwas.yaml`.

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: minimal_yaml_gwas
      labels:
        area: gwas
        case: minimal_yaml_gwas
        speed: local
      description: Single GWAS output used to learn YAML registration.
      datasets: {}
      tool_executions:
        - tool: gwas
          strategy: default
          inputs: {}
          emits: [gwas_results]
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

## Settings file

Save this as `testkit.settings.yaml` next to the `cases/` directory.

```yaml
paths:
  root: ./.testkit

providers:
  case_files:
    - cases/minimal_gwas.yaml
```

Paths in `providers.case_files` resolve relative to the discovered settings
file. The default `testkit` commands load
`empiroar.testkit.dagster.definitions`, which resolves the configured providers
and builds definitions from their cases.

## Run the example

Validate the settings first:

```bash
testkit settings validate
```

List the loaded case:

```bash
testkit list
testkit list --json
```

Expected output includes one asset:

```text
minimal_yaml_gwas/gwas
```

Run the selected asset:

```bash
testkit run --select "minimal_yaml_gwas/gwas" --json
```

As written, this case is a registration and YAML-shape example. The run reaches the `gwas` asset, then the default `gwas` strategy expects a Python `GwasConfig` in `ToolExecution.config`. YAML cannot provide that object today, so a real run needs one of these alternatives:

- Move the case to Python and pass `config={"gwas_config": GwasConfig(...)}`. See [minimal Python case](minimal-python-case.md).
- Reference a registered strategy that builds its config from YAML-friendly params, as the shipped `grid_perf` strategy does. See [custom test cases](../authoring/custom-test-cases.md) for a runnable YAML case that uses `strategy: grid_perf`.
- Keep this YAML file as a skeleton and add the real strategy once your project has one.

## History and promotion behavior

After a successful run with real configuration, inspect history:

```bash
testkit history --case minimal_yaml_gwas
testkit history --case minimal_yaml_gwas --latest --json
```

On the first successful run, `pvalues_align` is expected to skip with `no baseline` because `compare_to_baseline` is true and no correctness baseline has been promoted yet.

Promote that first run when the output is known-good:

```bash
testkit promote \
  --asset "minimal_yaml_gwas/gwas" \
  --kind correctness \
  --run <run_id> \
  --output-type gwas_results
```

To promote every tool output from a successful run at once, add `--promote` to `testkit run` instead. See [Baseline promotion](../operations/baseline-promotion.md).

Run the asset again. The correctness check should compare the new `gwas_results` output with the promoted baseline.

## Important pieces

`type` and `attributes.cases` identify the document as a testkit Component YAML file. You can also load a top-level `cases:` list, but the Component form is the one the other YAML examples in these docs use.

`datasets` is empty because this skeleton does not resolve `$dataset_slot` inputs. Add dataset slots when a strategy or full tool row references static inputs.

`tool_executions` declares the tool asset. The emit name `gwas_results` is also the output type, so testkit can attach `PValueConcordance` and use the GWAS output reader after a real run.

`checks` attaches one explicit baseline-backed check to the `gwas_results` output. If you omit checks for a `gwas_results` output, testkit adds default `PValueConcordance` and `PerfVsBaseline` checks.

## When to use an alternative

Use [minimal Python case](minimal-python-case.md) when you need typed empiroar config objects, shared path constants, helper functions, or direct imports from `empiroar`.

Use [multi-tool case example](multi-tool-case.md) (illustrative, not shipped) when you need upstream wiring with `@loco_offsets` or several tools in one case. Use [custom test cases](../authoring/custom-test-cases.md) when you want a grid and a strategy that converts YAML-friendly rows into executable configs.

Read `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/` when you want to inspect the shipped `pheno_assoc_grid_perf` case. It is a reference case, not the first tutorial.

## Related docs

- [Quickstart](../getting-started/quickstart.md)
- [Domain model](../concepts/domain-model.md)
- [Case providers](../authoring/case-registration.md)
- [YAML authoring](../authoring/yaml-authoring.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
- [Minimal Python case](minimal-python-case.md)
