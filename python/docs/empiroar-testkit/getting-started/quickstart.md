# Quickstart

This quickstart runs one small fixture-backed YAML case. It does not need S3 data, real GWAS inputs, or the shipped `pheno_assoc_grid_perf` reference case.

You will create a temporary case project with:

- `testkit.settings.yaml` to load the project.
- One Python provider module that supplies a tiny fixture strategy.
- One YAML case with one `gwas` tool execution and one explicit check.
- CLI commands to list, run, inspect history, promote baselines, and rerun.

The fixture strategy writes packaged GWAS results instead of invoking empiroar. Use this as an onboarding smoke test. When you move to real `convert`, `wgr`, or `gwas` execution, build the bindings with `just py-dev` as described in [Prerequisites](prerequisites.md).

## Set up the project

Run these commands from the repository root:

```bash
cd /workspace
uv sync

export QUICKSTART_DIR=/tmp/empiroar-testkit-quickstart
export TESTKIT_STATE_DIR=/tmp/empiroar-testkit-state

rm -rf "$QUICKSTART_DIR" "$TESTKIT_STATE_DIR"
mkdir -p "$QUICKSTART_DIR/test_cases" "$QUICKSTART_DIR/cases"
```

Create a starter settings file, then replace it with the quickstart settings:

```bash
uv run testkit settings init \
  --output "$QUICKSTART_DIR/testkit.settings.yaml"

cat > "$QUICKSTART_DIR/testkit.settings.yaml" <<YAML
paths:
  root: $TESTKIT_STATE_DIR

empiroar:
  mechanism: pyo3
  build_profile: dev

providers:
  definitions:
    - test_cases.provider:quickstart_provider
  case_files:
    - cases/fixture_gwas_smoke.yaml
YAML
```

`providers.definitions` supplies the custom strategy for this build.
`providers.case_files` loads the YAML case relative to `testkit.settings.yaml`.

## Add the fixture strategy

Create `test_cases/provider.py`:

```bash
cat > "$QUICKSTART_DIR/test_cases/provider.py" <<'PY'
from empiroar.testkit.provider import TestkitDefinitions
from .fixture_strategy import FixtureGwasStrategy


def quickstart_provider() -> TestkitDefinitions:
    return TestkitDefinitions(strategies=(FixtureGwasStrategy,))
PY
```

Create `test_cases/fixture_strategy.py`:

```bash
cat > "$QUICKSTART_DIR/test_cases/fixture_strategy.py" <<'PY'
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.invokers import BuildContext, InvocationStrategy, ToolSpec
from empiroar.testkit.core.primitives import OutputSpec
from empiroar.testkit.core.value_objects import CodeVersion
from empiroar.dev.fixtures import ensure_parquet_results


@dataclass(frozen=True, slots=True)
class FixtureGwasStrategy(InvocationStrategy[Path]):
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="fixture_copy",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[Path]:
        yield Path(ctx.out_dir)

    def exec_tool(
        self,
        output_dir: Path,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        ensure_parquet_results(output_dir)
        return RunRef(
            run_id=output_dir.name,
            output_path=str(output_dir),
            code_version=code_version,
            tool=tool,
        )
PY
```

This is the only Python needed for the YAML quickstart. The strategy is deliberately small: it writes a known GWAS fixture to the output directory and returns a normal testkit run reference.

## Add the YAML case

Create `cases/fixture_gwas_smoke.yaml`:

```bash
cat > "$QUICKSTART_DIR/cases/fixture_gwas_smoke.yaml" <<'YAML'
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: fixture_gwas_smoke
      labels:
        area: gwas
        case: fixture_gwas_smoke
        speed: fast
      description: Small offline GWAS fixture smoke test.
      tool_executions:
        - tool: gwas
          strategy: fixture_copy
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
YAML
```

The YAML uses `strategy`, the current field name for strategy rows. Testkit also adds the default performance check for the `gwas_results` output type.

## Validate and inspect settings

Use `PYTHONPATH` so the temporary `test_cases` package can be imported:

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  settings validate

PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  settings show --provenance
```

`settings validate` should print:

```text
settings valid
```

## List the case

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  list --json
```

You should see one asset with an asset key like `fixture_gwas_smoke/gwas` and labels including `case: fixture_gwas_smoke`.

## Run the case

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  run \
  --in-process \
  --select "case:fixture_gwas_smoke" \
  --json-output "$QUICKSTART_DIR/run-report.json"

python -m json.tool "$QUICKSTART_DIR/run-report.json"
```

The first run should complete, but baseline-backed checks may be reported as skipped with `no baseline`. That is normal. A first run creates candidate outputs. Promotion records which output should be used as the baseline for later comparisons.

`testkit run` returns a nonzero exit code if Dagster succeeds but a check fails. If you only want the exit code to reflect Dagster materialization success, add `--dagster-success-only`.

## Inspect history

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  history \
  --case fixture_gwas_smoke \
  --latest
```

History is stored under `paths.history_store_root`, derived here from `$TESTKIT_STATE_DIR`.

## Promote and rerun

Extract the run id from the report:

```bash
export RUN_ID=$(
  QUICKSTART_DIR="$QUICKSTART_DIR" python - <<'PY'
import json
import os
from pathlib import Path

report = json.loads((Path(os.environ["QUICKSTART_DIR"]) / "run-report.json").read_text())
print(report["run_id"])
PY
)
```

Promote correctness and performance baselines:

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  promote \
  --asset "fixture_gwas_smoke/gwas" \
  --kind correctness \
  --run "$RUN_ID"

PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  promote \
  --asset "fixture_gwas_smoke/gwas" \
  --kind performance \
  --run "$RUN_ID"
```

When bootstrapping a new project, you can promote every tool output from the run in one step instead:

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  run \
  --in-process \
  --select "case:fixture_gwas_smoke" \
  --promote \
  --json
```

The report JSON includes a `promoted` array with the baselines written. See [Baseline promotion](../operations/baseline-promotion.md).

Rerun the case:

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  run \
  --in-process \
  --select "case:fixture_gwas_smoke" \
  --json
```

The rerun should compare against the promoted baselines.

## Isolate local experiments

For one-off runs, override output and history roots without editing settings:

```bash
PYTHONPATH="$QUICKSTART_DIR" uv run --package empiroar-testkit testkit \
  --settings "$QUICKSTART_DIR/testkit.settings.yaml" \
  run \
  --in-process \
  --select "case:fixture_gwas_smoke" \
  --storage-root /tmp/testkit-storage \
  --history-store-root /tmp/testkit-history \
  --json
```

This is useful for CI jobs and throwaway local experiments.

## Where next

- Prefer Python over YAML for assembled config, helpers, loops, or shared constants: [Python authoring](python-authoring.md).
- Learn the object model behind the files you created: [Domain model](../concepts/domain-model.md).
- Register more cases: [Case providers](../authoring/case-registration.md).
- Configure real datasets: [Datasets and catalogs](../configuration/datasets-and-catalogs.md).
- Tune checks and baselines: [Checks and baselines](../checks/checks-and-baselines.md).
- Decide between CLI and Dagster UI: [Dagster vs CLI](dagster-vs-cli.md).
- Inspect run history in more detail: [History](../operations/history.md).
