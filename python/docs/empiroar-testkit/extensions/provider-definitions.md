# Provider definition bundles

A **provider bundle** is one `TestkitDefinitions` value that carries everything a
distribution contributes to testkit: its cases, its YAML case files, its
invocation strategies, its checks, its GWAS config builders, and its output
readers. A settings file names the bundle once:

```yaml
providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider
```

That replaces one `module:attribute` ref per entity. The declaration then lives
next to the code that owns it, so adding a strategy or a check to a case is a
one-file change instead of a package change plus a settings-file change
somewhere else.

Resolution stays explicit: the framework imports the module named in the ref and
reads (or calls) the named attribute. Nothing is discovered by importing a module
for its side effects, and nothing mutates a process-global registry.

## Why a bundle rather than per-entity refs

`build_definitions` round-trips every `TestCase` back through the string-keyed
`CaseConfig`, so a case's strategy and check *names* have to be resolvable at
build time. With per-entity refs, a case listed under `providers.cases` fails at
build time unless its strategy and check classes are listed too — the settings
file ends up encoding a dependency graph the Python package already knows, and
nothing checks that the enumeration is complete. A missing entry surfaces as a
build failure in a different file from the change that caused it.

Use a bundle for a *distribution* — anything shipped as a package with more than
one entity. Keep the per-entity `providers.*` refs for a one-off local override,
such as pointing a single output type at a different reader in a developer's own
settings file.

## Writing a provider module

```python
# my_suite/provider.py
from __future__ import annotations

from empiroar.testkit.provider import TestkitDefinitions

from my_suite.cases.smoke import smoke_case
from my_suite.checks import RowCountWithinTolerance
from my_suite.config import build_smoke_gwas_config
from my_suite.invocation import SmokeGwasStrategy


def my_suite_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        cases=(smoke_case(),),
        case_files=("cases/extra.yaml",),
        strategies=(SmokeGwasStrategy,),
        checks=(RowCountWithinTolerance,),
        gwas_config_builders={"smoke": build_smoke_gwas_config},
    )
```

Expose the bundle as a **function**, not a module-level instance, so importing
the module stays inert. Do not put it in `__init__.py`: re-exporting from
`__init__.py` is against the repository's Python rules, and an import-time
instance would make importing the package do work.

## Accepted ref forms

Each `providers.definitions` entry is a `module:attribute` ref that must resolve
to either:

- a `TestkitDefinitions` instance, or
- a zero-argument callable returning one, called exactly once per build.

A bare `module` ref is **not** supported. "The bundle in this module" would
reintroduce sensitivity to whatever a module happens to export, which is the
property the explicit-ref design removes.

Anything else is rejected by name:

```text
providers.definitions provider 'my_suite.provider:CASE_NAMES' must be a
TestkitDefinitions or a zero-argument callable returning one, got builtins:list
instance
```

## Fields and accepted shapes

Every field defaults to empty, and every entry is normalized and validated in the
constructor — in your provider module, where you can see which entry is wrong.

| Field | Accepts | Normalized to |
|-------|---------|---------------|
| `cases` | iterable of `TestCase` | `tuple[TestCase, ...]` |
| `case_files` | iterable of paths | `tuple[UPath, ...]`, relative entries resolved later (see below) |
| `strategies` | iterable of `InvocationStrategy` **classes or instances** | `tuple[InvocationStrategy, ...]`; a class is constructed with `()` |
| `checks` | iterable of check classes, **or** name → class | name → class; the iterable form keys each class by `__name__` |
| `gwas_config_builders` | name → callable, **or** name → `RegisteredConfigBuilder` | name → `RegisteredConfigBuilder` |
| `readers` | output type → `factory(path)` | output type → factory whose product is checked against `OutputReader` |

Notes:

- The `checks` mapping form is the escape hatch for registering a class under a
  name other than `__name__`.
- Check classes are **not** constructed during validation. A parameterized check
  takes its required fields from a YAML `CheckConfig.params`, which does not
  exist yet at declaration time; the parameters are validated later, where they
  are available.
- A `RegisteredConfigBuilder` value lets a bundle supply `ConfigBuilderMetadata`,
  such as `axis_defaults` or a description. A `module:attribute` string ref
  structurally cannot carry that. Its `.name` must equal its mapping key, and its
  `.tool` must be `"gwas"`. Grid axes are declared only by a strategy's
  `ToolSpec.reads_axes`.
- A reader factory's return type cannot be checked at declaration time (any
  one-argument callable has the right shape), so the bundle wraps it and checks
  the produced object the first time the factory is called.

Rejections name the field and the entry, for example:

```text
TestkitDefinitions.checks entry 0 must be a CheckModel subclass, got class pathlib:Path
TestkitDefinitions.gwas_config_builders entry 'bogus' must be callable as builder(build_context, params), got builtins:builtin_function_or_method instance
TestkitDefinitions.cases duplicate test case names: 'smoke_case'
```

## Case-file base directory

A bundle's **relative** `case_files` resolve against the directory of the module
that defined the bundle, so a distribution can ship its own YAML without the
consuming settings file knowing its layout. Absolute paths and URIs pass through
untouched.

This differs from `providers.case_files`, which resolves relative paths from the
project root (the directory holding the active settings file). That is the right
base for a path authored *in* the settings file, and the only one its author can
predict.

## Collision rules

Names are tracked per resolution, so a collision names both contributors:

- **Two providers claiming one name is an error.** That covers bundle vs. bundle,
  bundle vs. an explicit `providers.*` ref, and ref vs. ref. It applies to check
  names, reader output types, GWAS config-builder names, and strategy
  `(tool, variant)` keys.

  ```text
  providers.checks provider 'my_suite.checks:RowCountWithinTolerance' could not be
  registered: check type 'RowCountWithinTolerance' is already registered by
  providers.definitions provider 'my_suite.provider:my_suite_provider'
  ```

- **Shadowing a built-in default is allowed**, and the provider wins. A bundle
  may take over a built-in check name (`PerfVsBaseline`, `PValueConcordance`, ...)
  or a built-in reader output type (`gwas_results`, `loco_offsets`, ...).
  Built-in *strategy* keys are the exception: the strategy registry has always
  rejected a duplicate `(tool, variant)`, and that has not changed.

There is deliberately no way for a per-entity ref to override a bundle's entry.
Silent last-wins on a name key is the bug class this design exists to remove.

## Composing sub-bundles

`merge` folds bundles together and rejects any duplicate case name, strategy key,
check name, builder name, or reader output type, so a large distribution can
build its bundle from per-case bundles:

```python
def my_suite_provider() -> TestkitDefinitions:
    return smoke_provider().merge(perf_provider(), grid_provider())
```

## Worked example

`empiroar-e2e` is the in-repository example. `empiroar/e2e/provider.py` declares
every case the suite ships, the per-case invocation strategies, and the
per-case checks, in one `TestkitDefinitions` value. Today that is the
`pheno_assoc_grid_perf` case, `PhenoAssocGridStrategy`, and the
`PhenoAssocGridRows` and `PhenoAssocDuration` checks. Read that file for the current set; it grows with the
suite, so it is the only accurate inventory.

What matters here is the shape, not the size: the repository-root
`testkit.settings.yaml` names the whole bundle in three lines, where the same
declaration previously took 22, and adding a case now touches only the
distribution that owns it.

## Related docs

- [Settings reference](../configuration/settings-reference.md)
- [Custom strategies](custom-strategies.md)
- [Config builders](config-builders.md)
- [Output readers](output-readers.md)
