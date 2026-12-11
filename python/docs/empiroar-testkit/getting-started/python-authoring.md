# Python authoring

Python authoring creates the same testkit objects that YAML creates. Use it when a case needs shared constants, helper functions, loops, typed config objects, or custom strategy registration that would make YAML hard to read.

This page mirrors the [Quickstart](quickstart.md) case with Python `TestCase`, `ToolExecution`, `OutputSpec`, and `CheckSpec` objects. For exact constructor fields, see **API DOCS PLACEHOLDER LINK**.

## When to use Python

Use YAML when the case is mostly declarative:

- A few tool rows.
- Existing strategies.
- Small parameter maps.
- No helper logic.

Use Python when you need:

- Reusable case factories.
- Shared dataset or check helpers.
- Conditional config assembly.
- Loops that build similar tool executions.
- Direct construction of pyo3 config objects.
- Custom strategies, checks, config builders, or readers supplied by the same
  provider bundle. Catalogs belong in settings.

Python and YAML can coexist in one `TestkitDefinitions` provider bundle, or
settings can load YAML through `providers.case_files`.

## Project layout

This guide assumes the same temporary project used in the quickstart:

```text
/tmp/empiroar-testkit-quickstart/
  testkit.settings.yaml
  test_cases/
    provider.py
    cases.py
    fixture_strategy.py
```

If you did not run the quickstart, create `test_cases/fixture_strategy.py` from [Quickstart](quickstart.md#add-the-fixture-strategy) first. The Python case below uses the same `fixture_copy` strategy.

## Configure settings

For a Python-only case, `testkit.settings.yaml` needs a provider bundle:

```yaml
paths:
  root: /tmp/empiroar-testkit-state

empiroar:
  mechanism: pyo3
  build_profile: dev

providers:
  definitions:
    - test_cases.provider:quickstart_provider
```

The provider module must be importable. In the examples below, `PYTHONPATH` points at the temporary project directory.

## Write the Python case

The `fixture_gwas_smoke_*` names below are illustrative; they match the [quickstart](quickstart.md) case, not a shipped case.

Create `test_cases/cases.py`:

```bash
cat > "$QUICKSTART_DIR/test_cases/cases.py" <<'PY'
from __future__ import annotations

from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.primitives import CheckSpec, OutputSpec, TestCase, ToolExecution


def fixture_gwas_smoke_case() -> TestCase:
    return TestCase(
        name="fixture_gwas_smoke_python",
        labels={
            "area": "gwas",
            "case": "fixture_gwas_smoke_python",
            "speed": "fast",
        },
        description="Small offline GWAS fixture smoke test authored in Python.",
        tool_executions=(
            ToolExecution(
                tool="gwas",
                strategy="fixture_copy",
                inputs={},
                emits=(OutputSpec("gwas_results", "gwas_results"),),
            ),
        ),
        checks=(
            CheckSpec(
                name="pvalues_align",
                check=PValueConcordance(rtol=1.0e-3, atol=1.0e-6),
                kind="assessment",
                primary_output="gwas_results",
                compare_to_baseline=True,
                baseline_kind="correctness",
            ),
        ),
    )
PY
```

The case has one tool execution. It emits `gwas_results`, so testkit can use the GWAS result reader and default `gwas_results` checks. The explicit `pvalues_align` check compares the output to a promoted correctness baseline after one exists.

## Provide the case

Create `test_cases/provider.py`:

```bash
cat > "$QUICKSTART_DIR/test_cases/provider.py" <<'PY'
from empiroar.testkit.provider import TestkitDefinitions
from .fixture_strategy import FixtureGwasStrategy
from .cases import fixture_gwas_smoke_case


def quickstart_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        cases=(fixture_gwas_smoke_case(),),
        strategies=(FixtureGwasStrategy,),
    )
PY
```

The provider returns the Python case and `FixtureGwasStrategy` explicitly for
this definitions build. The framework-owned definitions module resolves it and
builds Dagster definitions without import-time registration.

## List and run it

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  list --json

PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  run \
  --in-process \
  --select "case:fixture_gwas_smoke_python" \
  --json
```

The first run behaves like the YAML quickstart: baseline-backed checks can skip with `no baseline` until you promote a baseline. For initial setup, `testkit run --promote` can bless every tool output from the run in one step. See [Baseline promotion](../operations/baseline-promotion.md).

## Export the Python case to YAML

Use `case_to_component_yaml_document()` when you want to compare Python and YAML forms or hand a declarative version to another project:

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit python - <<'PY'
from empiroar.testkit.dagster.component import case_to_component_yaml_document
from test_cases.cases import fixture_gwas_smoke_case

print(case_to_component_yaml_document(fixture_gwas_smoke_case()))
PY
```

The generated document uses the same component YAML shape as the quickstart.
You can save it under `cases/` and load it through `providers.case_files` if you
want the case to become declarative.

## Current limits and gotchas

- `testkit settings init` creates settings only. It does not scaffold `test_cases/` yet.
- Provider functions should be small, deterministic, and free of import-time
  work.
- Duplicate case names across Python and YAML registrations fail when definitions are built.
- YAML can reference resolved strategies, but it cannot define Python strategy
  classes. Supply custom strategies through a provider first.
- For real empiroar execution, fixture strategies are not enough. Use built-in or custom strategies that build real empiroar configs, and build the pyo3 bindings or configure the CLI.

## Related docs

- [Quickstart](quickstart.md)
- [Domain model](../concepts/domain-model.md)
- [Case providers](../authoring/case-registration.md)
- [YAML authoring](../authoring/yaml-authoring.md)
- [Python authoring deep dive](../authoring/python-authoring-deep-dive.md)
- [Minimal Python case](../examples/minimal-python-case.md)
