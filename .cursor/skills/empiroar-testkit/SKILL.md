---
name: empiroar-testkit
description: >-
  Author and run empiroar regression/performance test cases with the
  `empiroar-testkit` CLI and Python SDK. Use when adding a test case (YAML or
  Python), wiring a convert→wgr→gwas pipeline, providing strategies/checks,
  running `testkit list|run|history|promote|dev`, or extending testkit with a
  custom strategy/check/output reader. Prefer YAML for new cases; reuse the
  built-in checks and the `default` strategy before writing new code. The
  in-repo example case is
  `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/`.
  Deep user-facing docs live in `python/docs/empiroar-testkit/`.
---

# empiroar-testkit

`empiroar-testkit` runs regression and performance checks for empiroar. A **case** describes one tool call, a multi-tool pipeline (e.g. `convert→wgr→gwas`), or a grid of runs. YAML and Python definitions are resolved into one build-scoped provider model, then run through the framework-owned Dagster definitions.

## Mental model

Four building blocks compose every case:

- **Strategies** — assemble typed empiroar configs (`ConvertConfig`/`WgrConfig`/`GwasConfig`) from a tool row. Registered as `(tool, strategy)` pairs, e.g. `gwas` + `default` or `pheno-assoc` + `grid_perf`.
- **Datasets** — case-local slots (`$genetic`) bound to dataset refs (`alias@version`, e.g. the repository's `e2e-vcf-cohort@v1`) via a catalog.
- **Grid** — axes (`grid_size`, `block_size`, …) that fan one tool row into many Dagster assets. Each axis lists the `tools` it varies.
- **Checks** — assertions over emitted outputs, optionally compared to a promoted **baseline** (`PValueConcordance`, `PerfVsBaseline`, `ParquetTableCompare`, plus the case-local `PhenoAssocGridRows` and `PhenoAssocDuration`).

A `TestCase` wires strategies + datasets + grid + checks into `tool_executions`. The framework expands it into Dagster assets, runs empiroar, records history, and evaluates checks.

## Project layout (what the agent owns)

```text
my-empiroar-tests/
  testkit.settings.yaml      # points testkit at provider definitions + YAML files
  test_cases/
    provider.py              # zero-argument TestkitDefinitions provider
    strategies.py            # custom strategies, if any (shared module)
    checks.py                # custom checks, if any (shared module)
  cases/
    smoke.yaml               # YAML cases
```

Do **not** create a custom `defs`, edit `empiroar.testkit.dagster.definitions`, or add a `workspace.yaml`. Register through settings; the framework owns the definitions module and workspace.

## Decision: YAML vs Python

**Prefer YAML** when the case is declarative — dataset refs, grid axes, strategy-ref rows, emits, and checks.

Move to Python only when you need:
- typed `ConvertConfig`/`WgrConfig`/`GwasConfig` objects built directly (the core `default` strategies are Python-first),
- loops/shared helpers/shared constants,
- custom strategies, config builders, readers, or checks in the same module,
- unit tests for case factories.

## Author a case in YAML (default path)

`cases/my_pheno_smoke.yaml` — a small case that reuses the shipped `grid_perf` strategy and `PhenoAssocGridRows` check from `empiroar.e2e.provider:e2e_provider` (verified to load with `testkit list`):

```yaml
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: my_pheno_smoke
      labels: {area: pheno-assoc, case: my_pheno_smoke, speed: smoke, suite: pheno_assoc}
      description: Small strategy-ref YAML case.
      datasets: {}
      grid:
        axes:
          - name: grid_size
            values: [3x2]
            tools: [pheno-assoc]
            label: grid
          - name: block_size
            values: [b1, b8]
            tools: [pheno-assoc]
            label: block
        exclude: []
      tool_executions:
        - tool: pheno-assoc
          strategy: grid_perf
          params:
            threads: 4
      checks:
        - name: pheno_assoc_grid_rows
          kind: assessment
          primary_output: pheno_assoc_results
          compare_to_baseline: false
          check: PhenoAssocGridRows
          params: {}
```

The `suite` label must be hyphen-free (here `pheno_assoc`): Dagster derives the asset group from it and rejects the tool name `pheno-assoc`.

Key field rules:
- `name` — stable snake_case id, unique across all Python and YAML registrations.
- `labels` — selection tags; `case:<name>` enables `--select "case:<name>"`.
- `datasets` — `$slot` bindings to `alias` or `alias@version` refs. An empty map opts into the complete `catalog.default_input_mapping`; non-empty maps are not merged with defaults.
- `grid.axes[].tools` — which tools vary over the axis. Each axis targeting a tool must be declared in that tool's strategy `ToolSpec.reads_axes`, the sole grid-validation source.
- `tool_executions` — ordered pipeline. `@emit` refs can only point to an earlier row's output. Use the `strategy` field for strategy-ref rows.
- `checks` — named checks over emitted outputs. Baseline-backed checks `skip` until a baseline is promoted.

A strategy-ref row can override pieces without rewriting the whole row. This example is illustrative, not shipped (`my_gwas` and `my_builder` are project-defined):

```yaml
- tool: gwas
  strategy: my_gwas
  inputs:
    offsets: "@alternate_loco_offsets"
  emits: [alternate_gwas_results]
  execution_label: alternate_gwas
  config_builder: my_builder
  params:
    threads: 8
```

`inputs` merges with strategy defaults; `emits` renames outputs (preserving output types); `params` merges with the strategy's parameter defaults; `execution_label` disambiguates repeated tools.

See [references/yaml-authoring.md](references/yaml-authoring.md) for the full field map, strategy-ref vs full tool rows, and `emit_output_types`.

## Register cases

`testkit.settings.yaml`:

```yaml
paths:
  root: ~/.empiroar_testkit/my-empiroar-tests
empiroar:
  mechanism: pyo3
  build_profile: dev
providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider   # registers grid_perf + PhenoAssoc* checks
    - test_cases.provider:project_provider
  case_files:
    - cases/my_pheno_smoke.yaml

# Declare catalog.datasets and catalog.default_input_mapping here. The root
# repository testkit.settings.yaml declares only `e2e-vcf-cohort@v1` and loads
# `empiroar.e2e.provider:e2e_provider` (the pheno_assoc_grid_perf case).
```

`providers.definitions` resolves zero-argument functions returning
`TestkitDefinitions`; `providers.case_files` loads settings-owned YAML directly.
Settings discovery order: `--settings` flag → `TESTKIT_SETTINGS_FILE` →
`./testkit.settings.yaml` → `~/.empiroar_testkit/testkit.settings.yaml`.

`test_cases/provider.py` — return Python cases and any project-owned strategies
in a bundle. Catalog rows come from settings. The shipped strategy and checks are
already registered by `e2e_provider`, so list them in `providers.definitions`
(next to this bundle) rather than in `strategies=`: registering the same
`(tool, strategy)` key twice is an error.

```python
from empiroar.testkit.provider import TestkitDefinitions
from test_cases.smoke import smoke_case


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(cases=(smoke_case(),))
```

```yaml
providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider
    - test_cases.provider:project_provider
```

Omit this bundle when settings load only the YAML form via `providers.case_files`.

Use `TestkitDefinitions` bundle fields (`cases`, `case_files`, `strategies`,
`checks`, `gwas_config_builders`, `readers`) or matching `providers.*` fields.
See [references/extension-points.md](references/extension-points.md#provider-bundles)
for accepted shapes, the `module:attribute` ref forms, and collision rules.

## Run via the CLI

```bash
testkit settings validate                     # 0 only when settings/imports/YAML are valid
testkit list --json                           # asset keys + labels for selection
testkit run --in-process --select "case:my_pheno_smoke" --json
testkit history --case my_pheno_smoke --latest
testkit promote --asset "pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid" --kind correctness --run "$RUN_ID" --output-type pheno_assoc_results
testkit dev                                   # Dagster UI (long-running, debugging only)
```

Selection tokens (work with or without `--in-process`): exact asset key, prefix `pheno_assoc_grid_perf/*`, tag `key:value`, tag prefix `key:value*`. Multiple tokens separated by spaces or commas.

Exit codes: `run` returns 1 when Dagster fails or when checks make the report `FAIL` (unless `--dagster-success-only`); `settings validate` returns 1 on parse/path/import/YAML errors.

See [references/cli.md](references/cli.md) for the full command/flag map.

## Baseline loop

Baseline-backed checks (`compare_to_baseline: true`) `skip` with "no baseline" on the first run. To establish baselines:

```bash
# Bootstrap every tool output in one run:
testkit run --in-process --select "case:pheno_assoc_grid_perf" --promote --json

# Or promote a single output from a known run id:
ASSET="pheno_assoc_grid_perf/pheno_assoc_b1_block_3x2_grid"
testkit promote --asset "$ASSET" --kind correctness  --run "$RUN_ID" --output-type pheno_assoc_results
testkit promote --asset "$ASSET" --kind performance --run "$RUN_ID" --output-type pheno_assoc_results
```

`--promote` writes both correctness and performance baselines for every recorded tool execution. Subsequent runs compare against them.

## Extending testkit: strategies and checks

**Default to reuse.** Before writing code, check the packaged strategies and built-in checks:

- The core `default` strategies (`convert`, `wgr`, `gwas`, `meta`, `pheno-assoc`; Python-first, they take a typed config object) and the one shipped non-default strategy, `grid_perf` (`PhenoAssocGridStrategy` in `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/invocation.py`).
- Built-in checks: `PValueConcordance` (gwas_results/meta_results p-values), `PerfVsBaseline` (runtime/memory vs baseline), `ParquetTableCompare` (file sets + row counts). Configure their params before adding a class. The `pheno_assoc_grid_perf` case also ships `PhenoAssocGridRows` and `PhenoAssocDuration` (`checks.py` in the case package).
- Default checks are auto-attached by output type (`gwas_results` and `meta_results` → pvalues + perf; `loco_offsets` → perf; `pheno_assoc_results` → `parquet_tables_match` + perf). You usually only add a check row to override params.

### Minimal-interface rule

When you must add Python, implement the **fewest interfaces necessary**:

- **Custom strategy** — subclass the tool-specific base and override only `build_configs` (and `compose_ref` only for multi-call). Do not reimplement `exec_tool`, `invoke`, `params_from`, or `as_tool_execution` — the base classes already delegate to the shared pyo3 invokers.
  - `BaseConvertInvocationStrategy`, `BaseWgrInvocationStrategy`, `BaseGwasInvocationStrategy` (also `BaseMetaInvocationStrategy`, `BaseLdInvocationStrategy`, `BaseLdClumpInvocationStrategy`, `BasePhenoAssocInvocationStrategy`, `BaseMrInvocationStrategy`).
- **Custom check** — subclass `CheckModel`, implement `applies_to` + `evaluate`. Return a `CheckResult` built with `CheckResult.success` / `.fail` / `.skip` / `.error`. Add `Metric` values for history. Include it in `TestkitDefinitions(checks=(MyCheck,))` or `providers.checks` for YAML.
- **Config builder** (GWAS config assembly only) — prefer over a new strategy when the strategy shape still fits.
- **Output reader** — only when the tool emits a new output type that checks/downstream/baselines must open.

### Promote shared implementations

When a strategy, check, reader, or config builder is reused across **more than one** test case, put it in a shared module/subpackage under `test_cases/` (e.g. `test_cases/strategies.py`, `test_cases/checks.py`, or `test_cases/strategies/` as a subpackage) and include it in the distribution's provider bundle. Do not duplicate the same class across per-case modules.

A minimal custom strategy (`test_cases/strategies.py`; illustrative, not shipped):

```python
from __future__ import annotations
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from empiroar.core import GwasConfig
from empiroar.testkit.core.invokers import BaseGwasInvocationStrategy, BuildContext, ToolSpec
from empiroar.testkit.core.primitives import FrozenModel, OutputSpec


class SmokeGwasParams(FrozenModel):
    phenotype: str | None = None
    threads: int | None = None


@dataclass(frozen=True, slots=True)
class SmokeGwasStrategy(BaseGwasInvocationStrategy):
    tool_defaults: SmokeGwasParams = field(default_factory=SmokeGwasParams)
    tool_inputs: Mapping[str, str] | None = None
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="smoke",
        inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset(),
        params_type=SmokeGwasParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        params = self.params_from(ctx.exe)
        yield GwasConfig(
            ctx.upstream_path("genetic"),
            ctx.upstream_path("phenotype"),
            ctx.out_dir,
            phenotypes=[params.phenotype] if params.phenotype else None,
            threads=params.threads,
        )
```

Supply the strategy from a provider bundle, then use it from YAML:

```python
# test_cases/provider.py
from empiroar.testkit.provider import TestkitDefinitions
from test_cases.strategies import SmokeGwasStrategy


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(strategies=(SmokeGwasStrategy,))
```

```yaml
- tool: gwas
  strategy: smoke
  params: {phenotype: LDL, threads: 4}
```

A minimal custom check (`test_cases/checks.py`; illustrative, not shipped):

```python
from pathlib import Path
import polars as pl
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.provider import TestkitDefinitions
from empiroar.testkit.core.value_objects import CheckResult, Metric

PARQUET_OUTPUT_TYPES = frozenset({"gwas_results", "loco_offsets", "roar_dataset"})


class MinParquetRows(CheckModel):
    output_key: str = "gwas_results"
    min_rows: int = 1
    name: str = "min_parquet_rows"

    def applies_to(self, output_type: str) -> bool:
        return output_type in PARQUET_OUTPUT_TYPES

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        output = ctx.outputs.get(self.output_key)
        if output is None:
            return CheckResult.fail(details={"error": f"missing {self.output_key!r}"})
        files = sorted(Path(output.output_path).rglob("*.parquet"))
        rows = sum(int(pl.scan_parquet(p).select(pl.len()).collect().item()) for p in files)
        metric = Metric(name="parquet_row_count", value=float(rows), unit="rows",
                        source=self.name, direction="higher_is_better")
        if rows >= self.min_rows:
            return CheckResult.success(metrics=(metric,), consumed=(self.output_key,))
        return CheckResult.fail(metrics=(metric,), consumed=(self.output_key,),
                           details={"row_count": rows, "min_rows": self.min_rows})


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(checks=(MinParquetRows,))
```

Wire in YAML after adding `test_cases.checks:project_provider` to
`providers.definitions`:

```yaml
checks:
  - name: gwas_has_rows
    kind: assessment
    primary_output: gwas_results
    compare_to_baseline: false
    blocking: true
    check: MinParquetRows
    params: {output_key: gwas_results, min_rows: 1, name: gwas_has_rows}
```

For exact signatures (`ToolSpec`, `BuildContext`, `CheckModel`, `CheckContext`, `CheckResult`, primitives) and the full extension guidance, see [references/sdk-interfaces.md](references/sdk-interfaces.md) and [references/extension-points.md](references/extension-points.md).

## Reference implementation

The shipped `pheno_assoc_grid_perf` case is the one in-repo reference for a grid case with a custom strategy and checks. It has a single tool (`pheno-assoc`) and no dataset bindings; there is no shipped multi-tool example (the docs' `examples/multi-tool-case.md` is illustrative).

- `python/empiroar-e2e/empiroar/e2e/cases/pheno_assoc_grid_perf/`
  - `case.py` — `pheno_assoc_grid_perf_case()` builds `TestCase.from_strategies(...)` with a `grid_size` (`3x2`, `25x25`) x `block_size` (`b1`, `b8`) grid and two checks; labels `area:pheno-assoc`, `case:pheno_assoc_grid_perf`, `speed:slow`, `suite:pheno_assoc`.
  - `invocation.py` — `PhenoAssocGridStrategy` (tool `pheno-assoc`, variant `grid_perf`, reads both axes, emits `pheno_assoc_results`, param `threads`).
  - `checks.py` — `PhenoAssocGridRows` (baseline-free row-count check) and `PhenoAssocDuration` (performance baseline).
  - `fixtures.py` — generates the predictor/response/covariate inputs the strategy runs on.
- `python/empiroar-e2e/empiroar/e2e/provider.py` — `e2e_provider()` returns the case, strategy, and checks as one `TestkitDefinitions`.
- Root `testkit.settings.yaml` — loads that provider and declares the only catalog dataset, `e2e-vcf-cohort@v1`.

`testkit list` shows four assets: `pheno_assoc_grid_perf/pheno_assoc_{b1,b8}_block_{3x2,25x25}_grid`.

Read these before authoring a non-trivial case. Copy their structure, not stale examples.

## Where deep docs live

`python/docs/empiroar-testkit/` is the full user-facing doc tree. Load the page that matches the task:

| Task | Doc |
|------|-----|
| Install / bindings | `getting-started/prerequisites.md` |
| First local run | `getting-started/quickstart.md` |
| YAML cases | `authoring/yaml-authoring.md` |
| Python cases | `getting-started/python-authoring.md`, `authoring/python-authoring-deep-dive.md` |
| Case providers | `authoring/case-registration.md` |
| Built-in strategies | `authoring/built-in-strategies.md` |
| Custom strategies | `extensions/custom-strategies.md` |
| Config builders | `extensions/config-builders.md` |
| Output readers | `extensions/output-readers.md` |
| Grids and axes | `authoring/grids-and-axes.md` |
| Tool wiring | `authoring/tool-wiring.md` |
| Checks and baselines | `checks/checks-and-baselines.md` |
| Custom checks | `checks/custom-checks.md` |
| Metrics | `checks/metrics.md` |
| Datasets and catalogs | `configuration/datasets-and-catalogs.md` |
| Settings reference | `configuration/settings-reference.md` |
| CLI reference | `operations/cli-reference.md` |
| Run modes / reports | `operations/run-modes.md`, `operations/run-reports.md` |
| History | `operations/history.md` |
| Baseline promotion | `operations/baseline-promotion.md` |
| Dagster vs CLI | `getting-started/dagster-vs-cli.md` |
| Troubleshooting | `getting-started/troubleshooting.md` |

## Gotchas

- YAML strategy refs (`strategy: <variant>`) require the strategy in a resolved provider bundle or `providers.strategies` before definitions build.
- Core `default` strategies are Python-only (they need typed config objects). Do not write `strategy: default` YAML rows.
- Grid axes targeting a tool must be declared in that strategy's `ToolSpec.reads_axes`, the sole grid-validation source, or `TestCase.from_strategies` raises.
- Case names must be unique across Python and YAML. Do not load the same YAML through both a bundle and `providers.case_files`.
- Provider bundles accept strategy classes or instances; classes must be constructible without arguments.
- Strategy keys are `(tool, strategy)`; duplicate keys error.
- `applies_to` checks **output type** (`gwas_results`), not emit name; `primary_output` is the emit name.
- YAML cannot construct a check unless it is supplied through the current build's provider definitions.
- Artifact checks do not support `also_consumes`; use `kind: assessment` for peer-output checks.
- First run with baseline-backed checks reports `skip` / "no baseline" — promote, then rerun.
- Tag, tag-prefix, and path-prefix tokens work in both subprocess and `--in-process` mode (subprocess mode rewrites them to asset keys); `--in-process` is for debugging.
- Older case names and strategy-config examples in the wild are stale — model new cases on `pheno_assoc_grid_perf` only.
- A case for a hyphenated tool such as `pheno-assoc` needs a hyphen-free `suite` label (Dagster group name), or definitions fail to build.
