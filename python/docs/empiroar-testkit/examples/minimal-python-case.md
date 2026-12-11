# Minimal Python case

This page shows the smallest Python case that uses the default `testkit` entrypoint and a typed empiroar `GwasConfig`.

Use Python for a first runnable case when your tool needs Python objects, helper functions, shared path constants, or config assembly that YAML cannot express. The case below has one `gwas` asset and no grid.

## What this example contains

- One Python case module.
- One `test_cases/provider.py` provider entrypoint.
- One `testkit.settings.yaml` file with a provider bundle reference.
- Commands that use `testkit list`, `testkit run`, `testkit history`, and `testkit promote` without `--module`.

## Project files

Create this layout in a project directory that has `empiroar-testkit` installed:

```text
my-testkit-project/
  testkit.settings.yaml
  test_cases/
    provider.py
    minimal_gwas.py
```

## Full Python case module

Save this as `test_cases/minimal_gwas.py`.

```python
from __future__ import annotations

import os
from pathlib import Path

from empiroar.core import GwasConfig

from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.primitives import (
    CheckSpec,
    OutputSpec,
    TestCase,
    ToolExecution,
)


def _path(env_var: str, fallback: str) -> str:
    return str(Path(os.environ.get(env_var, fallback)).expanduser())


def _phenotypes() -> list[str]:
    raw = os.environ.get("TESTKIT_EXAMPLE_PHENOTYPES", "phenotype_1")
    return [item.strip() for item in raw.split(",") if item.strip()]


def minimal_gwas_case() -> TestCase:
    gwas_config = GwasConfig(
        _path("TESTKIT_EXAMPLE_GENETIC", "data/input/genetic.roar"),
        _path("TESTKIT_EXAMPLE_PHENOTYPE", "data/input/phenotypes.parquet"),
        "testkit-overwrites-this-output",
        covariate_data=_path(
            "TESTKIT_EXAMPLE_COVARIATE",
            "data/input/covariates.parquet",
        ),
        phenotypes=_phenotypes(),
        write_mode="error-if-exists",
    )

    return TestCase(
        name="minimal_python_gwas",
        labels={
            "area": "gwas",
            "case": "minimal_python_gwas",
            "speed": "local",
        },
        description="Single GWAS run configured in Python.",
        tool_executions=(
            ToolExecution(
                tool="gwas",
                strategy="default",
                inputs={},
                emits=(OutputSpec("gwas_results", "gwas_results"),),
                config={"gwas_config": gwas_config},
            ),
        ),
        checks=(
            CheckSpec(
                name="pvalues_align",
                check=PValueConcordance(rtol=1e-3, atol=1e-6),
                kind="assessment",
                primary_output="gwas_results",
                compare_to_baseline=True,
                baseline_kind="correctness",
            ),
        ),
    )
```

The output directory in `GwasConfig` is a placeholder. Testkit replaces it with the run-specific storage path when the asset materializes.

## Provider entrypoint

Save this as `test_cases/provider.py`.

```python
from empiroar.testkit.provider import TestkitDefinitions

from test_cases.minimal_gwas import minimal_gwas_case


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(cases=(minimal_gwas_case(),))
```

The provider function is called for the current definitions build. It returns
the case explicitly; imports do not mutate shared extension state.

## Settings file

Save this as `testkit.settings.yaml`.

```yaml
paths:
  root: ./.testkit

providers:
  definitions:
    - test_cases.provider:project_provider

empiroar:
  mechanism: pyo3
  build_profile: dev
```

Before running the asset, point the example at real local inputs:

```bash
export TESTKIT_EXAMPLE_GENETIC=/path/to/genetic.roar
export TESTKIT_EXAMPLE_PHENOTYPE=/path/to/phenotypes.parquet
export TESTKIT_EXAMPLE_COVARIATE=/path/to/covariates.parquet
export TESTKIT_EXAMPLE_PHENOTYPES=phenotype_1
```

## Run the example

Validate settings and imports:

```bash
testkit settings validate
```

List the configured asset:

```bash
testkit list
testkit list --json
```

Expected output includes:

```text
minimal_python_gwas/gwas
```

Run the asset:

```bash
testkit run --select "minimal_python_gwas/gwas" --json
```

For local debugging, `--in-process` keeps execution in the current Python process:

```bash
testkit run --in-process --select "minimal_python_gwas/gwas" --json
```

## Expected check behavior

The case declares `pvalues_align`. Because `gwas_results` has default policies, testkit also attaches `perf_within_baseline` unless you explicitly override that check name.

On the first successful run, baseline-backed checks usually skip with `no baseline`. That is expected. First run output gives you a candidate baseline.

Inspect history:

```bash
testkit history --case minimal_python_gwas
testkit history --case minimal_python_gwas --latest --json
```

Promote the first known-good run:

```bash
testkit promote \
  --asset "minimal_python_gwas/gwas" \
  --kind correctness \
  --run <run_id> \
  --output-type gwas_results
```

Or promote every tool output from a successful run in one step:

```bash
testkit run --select "case:minimal_python_gwas" --promote
```

If you want performance gating too, promote a performance baseline from the same run or from a run that reflects the machine class you expect to compare against:

```bash
testkit promote \
  --asset "minimal_python_gwas/gwas" \
  --kind performance \
  --run <run_id> \
  --output-type gwas_results
```

Run again after promotion. The correctness check compares p-values against the promoted `gwas_results` output. The performance check compares runtime metadata against the promoted performance baseline.

## When to use YAML instead

Use [minimal YAML case](minimal-yaml-case.md) when your case only needs declarative shape, registered strategy refs, and YAML-friendly params.

Use YAML plus registered strategies when you want portable case files and your project already has a strategy that builds typed configs from simple YAML values.

Use Python when the config requires Python objects, loops, environment-specific path logic, or helper functions. The example on this page is the current default for a single real `GwasConfig` run.

## Related docs

- [Python authoring](../getting-started/python-authoring.md)
- [Domain model](../concepts/domain-model.md)
- [Case providers](../authoring/case-registration.md)
- [Python authoring deep dive](../authoring/python-authoring-deep-dive.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
- [Minimal YAML case](minimal-yaml-case.md)
