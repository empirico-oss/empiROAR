# Case providers

Providers are the normal boundary between your project and empiroar-testkit. A
provider is an explicit, build-scoped declaration of the cases, YAML files,
strategies, checks, GWAS config builders, and readers that a distribution
contributes. Testkit owns the Dagster definitions module and workspace handling.

Most projects should not create a custom `defs`, edit
`empiroar.testkit.dagster.definitions`, or maintain a local `workspace.yaml`.
Configure providers, then use `testkit list`, `testkit run`, or `testkit dev`.

## What provider resolution does

When the CLI or Dagster loads `empiroar.testkit.dagster.definitions`, testkit:

1. Resolves settings.
2. Resolves each `providers.definitions` bundle and each explicit
   `providers.*` reference for this build.
3. Loads YAML files contributed by bundles and `providers.case_files`.
4. Builds Dagster assets, checks, and per-case jobs from the resolved
   definitions.

Provider modules are imported through explicit `module:attribute` references;
they are not imported to make registration happen. Nothing mutates a
process-global registry. See [provider definition bundles](../extensions/provider-definitions.md)
for the complete model.

## How to lay out a project

```text
my-empiroar-tests/
  testkit.settings.yaml
  test_cases/
    smoke.py
  provider.py
  cases/
    nightly.yaml
```

The directory containing `testkit.settings.yaml` is the project root for
relative `providers.case_files` paths. Relative `case_files` in a provider
bundle instead resolve from the provider module's directory.

## Configure a provider bundle

Create `provider.py`:

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.smoke import smoke_case
from test_cases.strategies import SmokeGwasStrategy


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        cases=(smoke_case(),),
        case_files=("cases/nightly.yaml",),
        strategies=(SmokeGwasStrategy,),
    )
```

Expose a zero-argument function that returns `TestkitDefinitions`; do not rely
on import-time work. Configure it in `testkit.settings.yaml`:

```yaml
paths:
  root: ~/.empiroar_testkit/my-empiroar-tests

providers:
  definitions:
    - provider:project_provider
```

The canonical repository setting is:

```yaml
providers:
  definitions: [empiroar.e2e.provider:e2e_provider]
```

Use a bundle for a package that contributes related entities. For a local,
one-off override, settings can name entities individually:

```yaml
providers:
  cases: [test_cases.smoke:smoke_case]
  strategies: [test_cases.strategies:SmokeGwasStrategy]
  checks: [test_cases.checks:MinParquetRows]
  gwas_config_builders:
    single_trait: test_cases.builders:single_trait
  readers:
    json_summary: test_cases.readers:json_summary_reader
  case_files: [cases/local.yaml]
```

The per-entity references are `module:attribute` values. An explicit provider
entry cannot replace an entry supplied by a bundle; duplicate provider entries
are errors. A provider may shadow a built-in check or reader name.

## Add Python and YAML cases

Put Python `TestCase` values in `TestkitDefinitions.cases`:

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.smoke import smoke_case


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(cases=(smoke_case(),))
```

Put YAML paths in `case_files` on that same bundle when the package owns the
files, or use `providers.case_files` for settings-owned YAML:

```python
def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(case_files=("cases/nightly.yaml",))
```

```yaml
providers:
  case_files:
    - cases/nightly.yaml
```

Do not list the same case or YAML file from more than one provider. Case names
must be unique across all resolved Python and YAML cases.

## Add strategies

Bundle custom strategies with the cases that use them:

```python
def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        cases=(smoke_case(),),
        strategies=(SmokeGwasStrategy,),
    )
```

Or point `providers.strategies` at a strategy class for a local override.
YAML strategy rows are expanded after providers have been resolved, so the
strategy is available without bootstrap ordering.

## Run configured cases

```bash
testkit list
testkit run --in-process --select "case:registered_smoke" --json
testkit dev
```

`testkit dev` materializes a cached workspace file that points to
`empiroar.testkit.dagster.definitions`; you do not need to create one.

## Advanced Dagster modules

Use the default path unless you must merge testkit definitions with other
Dagster assets or deploy a custom Dagster module. An advanced module should
resolve the same settings providers before it builds definitions. See
[advanced Dagster integration](../extensions/dagster-integration.md).

## Related docs

- [Provider definition bundles](../extensions/provider-definitions.md)
- [Custom test cases](./custom-test-cases.md)
- [YAML authoring](./yaml-authoring.md)
- [Python authoring deep dive](./python-authoring-deep-dive.md)
- [Settings](../configuration/settings.md)
