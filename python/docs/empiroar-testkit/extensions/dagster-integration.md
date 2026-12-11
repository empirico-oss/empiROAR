# Advanced Dagster integration

This page is an escape hatch. Most testkit projects should not create a custom Dagster definitions module.

Use the default path when you only need to add cases, YAML files, custom strategies, catalogs, checks, config builders, or output readers. Put those definitions in a provider bundle and list it in `testkit.settings.yaml`.

```yaml
providers:
  definitions:
    - test_cases.provider:project_provider
  case_files:
    - cases/gwas_smoke.yaml
```

Then use the default commands.

```bash
testkit list
testkit run --in-process --select "case:gwas_smoke"
testkit dev
```

The default commands load `empiroar.testkit.dagster.definitions`, which calls settings-driven case loading and builds Dagster definitions for the registered cases.

## When to use this page

Use advanced Dagster integration when you need to:

- Merge testkit assets with unrelated Dagster assets in the same `Definitions` object.
- Run testkit through an existing Dagster deployment that controls its own module layout.
- Construct a `TestkitComponent` directly for a specialized integration test or migration.
- Run `testkit run --module ...` against a non-default definitions module.

Do not use this path just to add normal test cases. See [Case providers](../authoring/case-registration.md).

## What the default definitions module does

The framework-owned module is `empiroar.testkit.dagster.definitions`.

At import time it:

1. Loads configured cases from settings.
2. Resolves `providers.definitions` and explicit `providers.*` entries.
3. Loads YAML from bundle `case_files` and `providers.case_files`.
4. Builds definitions with resolved Python and YAML cases.
5. Seeds built-in strategies, checks, and readers, then applies the settings-authored catalog.
6. Builds the runtime resources used by testkit assets, checks, outputs, baselines, and history.

That is why normal projects do not need a project-local `workspace.yaml` or `testkit_definitions.py`.

## Merge testkit with other Dagster definitions

Use `build_definitions(settings, plugins)` when you want the normal
provider-resolution behavior but need to merge the result with other Dagster
definitions.

```python
# my_project/defs.py
from __future__ import annotations

import dagster as dg

from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.dagster.definitions import build_definitions
from empiroar.testkit.settings import get_settings
from my_project.other_defs import defs as other_defs


settings = get_settings()
plugins = resolve_plugins(settings)
testkit_defs = build_definitions(settings, plugins)
defs = dg.Definitions.merge(testkit_defs, other_defs)
```

Run it explicitly.

```bash
testkit list --module my_project.defs
testkit run --in-process --module my_project.defs --select "case:gwas_smoke"
```

This keeps the normal provider path intact. Have `my_project.provider` return a
`TestkitDefinitions` bundle, or resolve the configured providers before merging.
Normal catalogs belong in settings.

## Build a custom testkit runtime

Use `build_testkit_runtime()` when an advanced integration needs explicit storage or history roots.

```python
from pathlib import Path

from empiroar.testkit.dagster.runtime_config import build_testkit_runtime


runtime = build_testkit_runtime(
    storage_root=Path("/mnt/testkit/storage"),
    history_root=Path("/mnt/testkit/history_store"),
)
```

The runtime contains the Dagster resources used by testkit:

- `empiroar_tool`
- `dataset_registry`
- `output_addressing`
- `history_store`
- `baseline_registry`
- `output_io`

Most users should set these roots through settings or CLI flags instead.

## Build definitions directly from Python cases

Use `TestkitComponent.from_test_cases()` when you already have `TestCase`
objects and deliberately assemble the runtime and plugins yourself.

```python
# my_project/direct_defs.py
from __future__ import annotations

from empiroar.testkit.dagster.component import TestkitComponent
from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import get_settings
from my_project.cases import smoke_case


settings = get_settings()
plugins = resolve_plugins(settings)
runtime = build_testkit_runtime(settings=settings, plugins=plugins)
component = TestkitComponent.from_test_cases([smoke_case()], runtime)
defs = component.build(plugins=plugins)
```

This is lower-level than `build_definitions(settings, plugins)`. You own the
case list and runtime configuration; resolve providers once and pass the same
plugins to both the runtime and component. Catalogs remain settings-authored.

## Load component YAML manually

Use manual YAML loading only when your Dagster module needs to choose files itself. This helper expects a full Component document, not a top-level `cases:` fragment.

```python
# my_project/yaml_defs.py
from __future__ import annotations

from pathlib import Path

import yaml

from empiroar.testkit.dagster.component import (
    TestkitComponent,
    case_config_from_yaml_document,
)
from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import get_settings


document = yaml.safe_load(
    Path("cases/component_gwas_smoke.yaml").read_text(encoding="utf-8")
)
case_configs = case_config_from_yaml_document(document)

settings = get_settings()
plugins = resolve_plugins(settings)
runtime = build_testkit_runtime(settings=settings, plugins=plugins)
component = TestkitComponent(cases=case_configs, runtime=runtime)
defs = component.build(plugins=plugins)
```

If the YAML uses custom strategy refs, include them in the resolved providers
and pass the same `plugins` value to the runtime and component.

## Bootstrap checklist for custom modules

When you bypass the default definitions module, you own bootstrap order.

- Resolve provider readers before outputs of that type are opened.
- Resolve provider config builders before GWAS strategies select them.
- Resolve provider strategies before YAML strategy refs are expanded.
- Configure dataset catalogs before assets resolve dataset refs.
- Build the runtime with the same storage and history roots your CLI or deployment expects.

`build_definitions(settings, plugins)` preserves the
normal build-scoped provider model. Direct `TestkitComponent` construction does
less for you.

## `testkit run --module`

`--module` tells `testkit` to load a different Python module with a `defs` export.

```bash
testkit run --in-process --module my_project.defs --select "case:gwas_smoke"
```

Use it for advanced integrations and CI jobs that intentionally target a custom definitions module. The default remains:

```text
empiroar.testkit.dagster.definitions
```

If your project loads cases through settings providers, omit `--module`.

## Limitations and gotchas

- Custom definitions modules are outside the normal onboarding path. Keep them small and documented in your project.
- A module passed with `--module` must export `defs`.
- If you construct `TestkitComponent` directly, settings-driven providers and YAML case files are not resolved for you.
- Manual YAML loading with `case_config_from_yaml_document()` expects a full `type: empiroar.testkit.dagster.TestkitComponent` document. `load_case_configs_from_paths()` also accepts a top-level `cases:` fragment.
- `testkit dev` manages the default workspace for the framework-owned module. If you run raw `dagster dev` against a custom module, you own the Dagster workspace configuration.

## Related docs

- [Case providers](../authoring/case-registration.md)
- [Dagster vs CLI](../getting-started/dagster-vs-cli.md)
- [Run modes](../operations/run-modes.md)
- [Custom strategies](./custom-strategies.md)
- [Config builders](./config-builders.md)
- [Output readers](./output-readers.md)
- API reference: **API DOCS PLACEHOLDER LINK**
