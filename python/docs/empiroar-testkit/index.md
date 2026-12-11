# empiroar-testkit

empiroar-testkit runs regression and performance checks for empiroar cases. A case can describe one tool call, a multi-tool pipeline, or a larger grid such as the shipped `pheno_assoc_grid_perf` reference case.

Use these docs when you want to:

- Run a local smoke test before changing empiroar.
- Add a small YAML or Python test case to a project.
- Compare GWAS or WGR outputs to promoted baselines.
- Inspect run history, metrics, and artifacts.
- Use Dagster only when the graph or checks need visual debugging.

For exact constructor fields and generated API details, see **API DOCS PLACEHOLDER LINK**. The pages below focus on user workflows.

## Start here

1. Read [Prerequisites](getting-started/prerequisites.md) to install the package and understand when real empiroar bindings are required.
2. Follow the [Quickstart](getting-started/quickstart.md) to run a small fixture-backed YAML case.
3. Read [Python authoring](getting-started/python-authoring.md) if Python is a better fit than YAML for your case.
4. Use [Dagster vs CLI](getting-started/dagster-vs-cli.md) to choose the right interface for day-to-day runs.
5. Keep [Troubleshooting](getting-started/troubleshooting.md) nearby for settings, selection, dataset, strategy, and baseline issues.

The quickstart uses a small local case. The shipped `pheno_assoc_grid_perf` case is useful reference material, but it runs real pheno-assoc workloads and is too large for a first run.

## Common tasks

| Task | Start with |
|------|------------|
| Install and initialize settings | [Prerequisites](getting-started/prerequisites.md) |
| Run one local fixture-backed case | [Quickstart](getting-started/quickstart.md) |
| Write a case in Python | [Python authoring](getting-started/python-authoring.md) |
| Understand cases, tools, outputs, checks, and baselines | [Domain model](concepts/domain-model.md) |
| Configure providers for Python cases or YAML files | [Case providers](authoring/case-registration.md) |
| Declare a whole distribution's contributions in one bundle | [Provider definitions](extensions/provider-definitions.md) |
| Write YAML cases | [YAML authoring](authoring/yaml-authoring.md) |
| Add datasets or catalog entries | [Datasets and catalogs](configuration/datasets-and-catalogs.md) |
| Add or tune checks | [Checks and baselines](checks/checks-and-baselines.md) |
| Promote a baseline | [Baseline promotion](operations/baseline-promotion.md) |
| Query prior runs | [History](operations/history.md) |
| Select a subset of assets | [Selection](concepts/selection.md) |
| Use the Dagster UI | [Dagster vs CLI](getting-started/dagster-vs-cli.md) |

## What users own

Most projects own only a few files:

```text
my-empiroar-tests/
  testkit.settings.yaml
  test_cases/
    provider.py
    cases.py
    strategies.py
  cases/
    smoke.yaml
```

`testkit.settings.yaml` names the providers testkit resolves for a build: `providers.definitions` points at `test_cases/provider.py`, which returns one `TestkitDefinitions` bundle of the cases, strategies, checks, config builders, and readers the project owns. Nothing is registered by importing a module. The framework owns the default Dagster definitions module and workspace file, so the normal path does not require a project-local `workspace.yaml` or a custom `defs` export.

## Where reference material lives

- The shipped reference case is `pheno_assoc_grid_perf`, a Python-authored case in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/`.
- The only catalog dataset the repository ships is `e2e-vcf-cohort@v1`; see [built-in catalogs](configuration/built-in-catalogs.md).
- YAML tool rows use `strategy`.
- Older case names and older strategy configuration examples are stale and should not be copied into new cases.
