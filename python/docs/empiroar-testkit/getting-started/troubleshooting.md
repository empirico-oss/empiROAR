# Troubleshooting

Use this page when setup, listing, running, checks, or history do not behave as expected. Each entry gives the symptom, likely cause, and fix.

## Check the active settings first

Run:

```bash
testkit settings validate
testkit settings show --provenance
```

If your case project is not the current directory, pass the settings file explicitly:

```bash
testkit --settings /path/to/testkit.settings.yaml settings show --provenance
```

Settings file discovery uses this order:

1. `--settings` on the `testkit` command.
2. `TESTKIT_SETTINGS_FILE`.
3. `./testkit.settings.yaml`.
4. `~/.empiroar_testkit/testkit.settings.yaml`.

If the wrong file is active, use `--settings` while debugging. It is explicit and easy to see in logs.

## `settings file not found`

Likely causes:

- `--settings` points to a missing file.
- `TESTKIT_SETTINGS_FILE` points to a missing file.
- You are running from a directory that does not contain `testkit.settings.yaml`.

Fix:

```bash
testkit settings init --output /path/to/testkit.settings.yaml
testkit --settings /path/to/testkit.settings.yaml settings validate
```

If you use relative paths in `providers.case_files`, remember that they resolve
from the directory containing the settings file.

## `empiroar.bin is required when empiroar.mechanism=cli`

Likely cause:

Your settings select CLI execution:

```yaml
empiroar:
  mechanism: cli
```

but no executable path is configured.

Fix:

```yaml
empiroar:
  mechanism: cli
  bin: /path/to/empiroar
```

Or set:

```bash
export TESTKIT_EMPIROAR__BIN=/path/to/empiroar
```

If you intended to use pyo3 bindings, set:

```yaml
empiroar:
  mechanism: pyo3
```

Real pyo3 tool execution requires the empiroar Python bindings. See [Prerequisites](prerequisites.md).

## Import errors from provider references

Likely causes:

- The module path is not on `PYTHONPATH`.
- The module raises an exception while importing.
- The module imports optional dependencies that are not installed.

Fix:

```bash
PYTHONPATH=/path/to/project testkit \
  --settings /path/to/project/testkit.settings.yaml \
  settings validate
```

Keep provider modules small. A good `test_cases/provider.py` imports case
factories and returns `TestkitDefinitions` with the cases and extensions it
owns. Avoid expensive work at import time.

## `provider ... could not be resolved`

Typical error:

```text
providers.checks provider 'not_a_module:missing' could not be resolved: No module named 'not_a_module'
```

Every `providers.*` entry is a `module:attribute` reference. The message always
names the settings key and the offending ref, so read it left to right: the key
tells you which block to edit, the ref tells you what failed to resolve.

Likely causes:

- The module cannot be imported (see the section above).
- The module imports, but the attribute does not exist, or is spelled
  differently. The attribute part accepts dots, so `pkg.mod:Outer.inner` is
  valid.
- The ref has no `:` separator, which surfaces as
  `could not be resolved: not enough values to unpack (expected 2, got 1)`.
  `providers.strategies` is the only key that also accepts a bare module name,
  which it treats as a module scan; every other key requires
  `module:attribute`.

Fix: `settings validate` resolves every provider without running anything, so it is
the cheapest way to iterate.

```bash
testkit --settings /path/to/testkit.settings.yaml settings validate
```

## Provider is the wrong type

Typical errors:

```text
providers.checks provider 'pathlib:Path' must be a CheckModel subclass, got class pathlib:Path
providers.gwas_config_builders 'bogus' provider 'builtins:len' must be callable as builder(build_context, params), got builtins:builtin_function_or_method instance
providers.definitions provider 'test_cases.provider:project_provider' must be a TestkitDefinitions or a zero-argument callable returning one, got empiroar.testkit.core.primitives:TestCase instance
```

Each `providers.*` key type-checks what its ref resolves to, at resolution time,
before anything is registered. A ref that resolves to the wrong kind of object
would otherwise fail later with an unrelated `AttributeError` naming neither the
setting nor the ref.

Expected shapes per key:

| Key | Must resolve to |
|-----|-----------------|
| `definitions` | `TestkitDefinitions`, or a zero-argument callable returning one |
| `cases` | A callable returning a `TestCase` |
| `strategies` | A strategy class or instance (or a bare module name to scan) |
| `checks` | A `CheckModel` subclass, registered under its `__name__` |
| `gwas_config_builders` | A callable accepting `builder(build_context, params)` |
| `readers` | A callable accepting `factory(path)` and returning an `OutputReader` |

A reader's *product* cannot be type-checked until it is called, so a factory that
returns a non-reader resolves fine and then fails on first use with a `TypeError`:

```text
providers.readers 'bogus_output' provider 'my_project.readers:read_bogus' produced builtins:int instance, which is not an OutputReader (needs output_path)
```

Checks are validated with a subclass test, not by constructing them, so a check
whose required fields arrive from YAML `params` resolves normally.

## Two providers claim the same name

Typical error:

```text
providers.checks provider 'my_project.checks:MinParquetRows' could not be registered: check type 'MinParquetRows' is already registered by providers.definitions provider 'my_project.provider:project_provider'
```

Duplicate check names, reader output types, config-builder names, strategy
`(tool, variant)` keys, and case names are hard build-time errors. The message
names *both* the provider that failed and the provider that already owns the key.
Silent last-wins on a name key is the bug class the provider model removed, so
there is no override flag.

Likely causes:

- A bundle and an explicit `providers.*` ref both supply the same entity. Remove
  one — usually the explicit ref, since the bundle travels with the code.
- Two bundles merged with `TestkitDefinitions.merge` claim the same key, which
  reads `TestkitDefinitions.merge: check type 'MinParquetRows' is provided by
  more than one bundle` (kinds: `case name`, `invocation strategy key`,
  `check type`, `gwas config builder`, `reader output type`).
- Two strategy classes declare the same `(tool, variant)` in their `spec`. Give
  one a distinct `variant`.

Overriding a *built-in* check or reader name is allowed: built-ins carry no
provenance, so the first provider to claim the name wins. A second provider
claiming it then collides with the first. Built-in strategy keys are not
overridable — the strategy registry rejects duplicate keys itself.

Related docs: [Provider definitions](../extensions/provider-definitions.md).

## YAML file is not loaded

Likely causes:

- The path is missing from `providers.case_files` or a bundle's `case_files`.
- The path is relative to a different directory than you expected.
- The YAML document is not a TestkitComponent document and does not contain a top-level `cases` list.

Fix:

```yaml
providers:
  definitions:
    - test_cases.provider:project_provider
  case_files:
    - cases/fixture_gwas_smoke.yaml
```

Then run:

```bash
testkit --settings /path/to/testkit.settings.yaml settings validate
testkit --settings /path/to/testkit.settings.yaml list
```

## Unknown invocation strategy

Typical error:

```text
unknown invocation strategy ('gwas', 'fixture_copy')
```

Likely causes:

- No resolved provider supplied the strategy.
- The provider bundle or `providers.strategies` entry does not include the
  strategy.
- The YAML uses the wrong strategy name.
- The strategy class is abstract or missing `spec`. For a bare-module scan under
  `providers.strategies`, the class must be defined in that module; an explicit
  `module:attribute` reference may point to an imported or re-exported class.

Fix:

Include the strategy class in a provider bundle:

```python
from empiroar.testkit.provider import TestkitDefinitions
from .fixture_strategy import FixtureGwasStrategy


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(strategies=(FixtureGwasStrategy,))
```

Then configure the provider:

```yaml
providers:
  definitions:
    - test_cases.provider:project_provider
```

YAML strategy rows use `strategy`:

```yaml
tool_executions:
  - tool: gwas
    strategy: fixture_copy
```

Do not copy older draft YAML that used a different field name for this value.

## Unknown check type

Typical error:

```text
unknown check type 'MyCheck'
```

Likely cause:

YAML check configs look up check names in the definitions resolved for the
current build. The built-in check types are `PValueConcordance`,
`PerfVsBaseline`, `ParquetTableCompare`, and `ParquetBytesIdentical`.

Fix:

- Use a built-in check key in YAML.
- For custom checks, include the class in `TestkitDefinitions.checks` or name it
  in `providers.checks`.
- For Python-only cases, pass a check instance directly in `CheckSpec`.

Related docs: [Checks and baselines](../checks/checks-and-baselines.md), [Custom checks](../checks/custom-checks.md).

## Dataset slot is missing

Typical error:

```text
tool 'wgr' input 'roar' references unknown dataset slot 'genetic'
```

Likely cause:

A tool input uses a `$slot` reference, but the case `datasets` map does not define that slot.

Fix:

```yaml
datasets:
  genetic: my-genotypes@v1

tool_executions:
  - tool: wgr
    inputs:
      roar: $genetic
```

The left side under `datasets` is the slot name. The right side is the catalog alias, optionally with `@version`.

## Dataset id is unknown or path cannot resolve

Likely causes:

- The alias/version tuple is not in the settings or registrar catalog.
- An unversioned alias matches multiple versions.
- The selected explicit source does not exist, or convention discovery found zero or ambiguous payloads.

Resolution order for a cataloged dataset is:

1. Select the exact `alias@version`, or require a sole version for an unversioned alias.
2. Resource local override, exact ref first and alias second.
3. Alias-only `TESTKIT_DATASETS__<ALIAS>` override.
4. Explicit or convention source materialization, with cache reuse where applicable.

Fix:

- Declare the alias/version under `catalog.datasets` in settings.
- Include an exact version when sibling versions exist, such as `my-genotypes@v1`.
- Correct the explicit `source`, or correct the convention prefix contents for the declared `kind`.
- Use `TESTKIT_DATASETS__<ALIAS>` for a temporary local path override.

Example settings catalog entry:

```yaml
catalog:
  datasets:
    - alias: my-genotypes
      version: v1
      kind: directory
      source: /local/path/to/genetic
```

If an alias contains punctuation that is awkward in shell environment variables, prefer an explicit local `source` in catalog YAML.

Related docs: [Datasets and catalogs](../configuration/datasets-and-catalogs.md).

## Selection matches nothing

Symptoms:

- `testkit run` prints `matched_cases: 0`.
- JSON output contains no cases.

Likely causes:

- The case is not loaded.
- The selection token does not match any asset path or tag.
- The asset path was sanitized differently in Dagster output.

Fix:

List first:

```bash
testkit list --json
```

Then select by a visible asset key or tag (`fixture_gwas_smoke` is the [quickstart](quickstart.md) case, not a shipped one):

```bash
testkit run --in-process --select "case:fixture_gwas_smoke"
testkit run --select "fixture_gwas_smoke/gwas"
testkit run --in-process --select "pheno_assoc_grid_perf/pheno_assoc*"
```

Selection supports exact asset paths, suffix matches, prefix matches with `*`, exact `key:value` tag matches, and tag prefix matches with `key:value*`.

Related docs: [Selection](../concepts/selection.md).

## Checks skip with `no baseline`

Likely cause:

The check is baseline-backed and no correctness or performance baseline has been promoted yet.

Fix:

1. Run the case once.
2. Inspect the output and run report.
3. Promote the run as a baseline.
4. Rerun the case.

Example:

```bash
testkit promote \
  --asset "fixture_gwas_smoke/gwas" \
  --kind correctness \
  --run "$RUN_ID"

testkit promote \
  --asset "fixture_gwas_smoke/gwas" \
  --kind performance \
  --run "$RUN_ID"
```

A skipped first-run baseline check is normal. A failed check after promotion means testkit compared the current output to the promoted baseline and found a regression or mismatch.

Related docs: [Baseline promotion](../operations/baseline-promotion.md), [Checks and baselines](../checks/checks-and-baselines.md).

## `testkit run` exits nonzero even though Dagster succeeded

Likely cause:

Dagster materialized the asset, but one or more checks failed. By default, `testkit run` treats failed checks as a failed regression run.

Fix:

- Keep the default behavior for CI and regression gating.
- Use `--dagster-success-only` only when you want the exit code to ignore check failures.

```bash
testkit run --in-process --select "case:fixture_gwas_smoke" --dagster-success-only
```

## `testkit dev` cannot find a workspace

Current default behavior:

`testkit dev` materializes a cached workspace file under the configured testkit root and points Dagster at it.

Fix:

```bash
testkit settings validate
testkit dev
```

You should not need a project-local `workspace.yaml` for the default path. If you are running raw `dagster dev`, create one intentionally:

```bash
testkit settings init --with-workspace
dagster dev -w workspace.yaml
```

Related docs: [Dagster vs CLI](dagster-vs-cli.md).

## Copied docs mention old case names

Use current names from the codebase:

- Shipped case name: `pheno_assoc_grid_perf` (Python-authored, in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/`).
- Shipped catalog dataset: `e2e-vcf-cohort@v1`.
- YAML strategy row field: `strategy`.

If a copied command or draft page uses removed real-data case names, imports from removed shared strategy modules, or an older strategy field, treat that text as stale and use the current names above.

## Related docs

- [Prerequisites](prerequisites.md)
- [Quickstart](quickstart.md)
- [Settings](../configuration/settings.md)
- [Datasets and catalogs](../configuration/datasets-and-catalogs.md)
- [Selection](../concepts/selection.md)
- [Run reports](../operations/run-reports.md)
- [Baseline promotion](../operations/baseline-promotion.md)
- [Dagster vs CLI](dagster-vs-cli.md)
