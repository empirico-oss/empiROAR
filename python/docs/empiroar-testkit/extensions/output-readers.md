# Output readers

Output readers tell testkit how to open a tool output after the tool has written files. Downstream tools, checks, metadata capture, and baseline promotion use readers through output types.

Built-in output types are:

- `gwas_results`, opened with `GwasResults.from_path`.
- `loco_offsets`, opened with `WgrResults.from_path`.
- `meta_results`, opened with `MetaResults.from_path`.
- `roar_dataset`, opened with `RoarDataset.from_path`.
- `pheno_assoc_results`, opened with `PhenoAssocResults.from_path`.
- `ld_pairs`, opened with `LdPairsResults.from_path`.
- `ld_clump`, opened with `LdClumpResults.from_path`.
- `mr_results`, opened with `MrResults.from_run_root`.
- `mr_instruments`, opened with `MrInstrumentsResults.from_run_root`.

Register a new output reader when a custom strategy emits a new output type and something else needs to read it.

## Complete example

Create a reader module such as `test_cases/readers/json_summary.py`.

```python
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from empiroar.testkit.provider import TestkitDefinitions


@dataclass(frozen=True, slots=True)
class JsonSummaryReader:
    output_path: str
    metadata: None = None

    def read(self) -> dict[str, Any]:
        summary_path = Path(self.output_path) / "summary.json"
        return json.loads(summary_path.read_text(encoding="utf-8"))

    def value(self, name: str) -> float:
        payload = self.read()
        return float(payload[name])


def json_summary_reader(path: str) -> JsonSummaryReader:
    return JsonSummaryReader(path)




def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(readers={"json_summary": json_summary_reader})
```

Configure `test_cases.readers.json_summary:project_provider` under
`providers.definitions` so the reader belongs to the definitions build.

Declare the output type from the custom strategy that writes `summary.json`.

```python
from typing import ClassVar

from empiroar.testkit.core.invokers import ToolSpec
from empiroar.testkit.core.primitives import OutputSpec


class GwasSummaryStrategy:
    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="summary",
        inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
        emits=(OutputSpec("summary", "json_summary"),),
        reads_axes=frozenset(),
    )
```

A custom check can then read the typed output.

```python
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.value_objects import CheckResult, Metric
from test_cases.readers.json_summary import JsonSummaryReader


class SummaryThreshold(CheckModel):
    output_key: str = "summary"
    metric: str
    max_value: float

    @property
    def name(self) -> str:
        return "SummaryThreshold"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "json_summary"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        reader = ctx.outputs[self.output_key]
        if not isinstance(reader, JsonSummaryReader):
            raise TypeError(f"expected JsonSummaryReader, got {type(reader).__name__}")
        value = reader.value(self.metric)
        metrics = (
            Metric(
                name=self.metric,
                value=value,
                source="summary",
                direction="lower_is_better",
            ),
        )
        if value <= self.max_value:
            return CheckResult.success(metrics=metrics)
        return CheckResult.fail(metrics=metrics, details={"max_value": self.max_value})
```

See [Custom checks](../checks/custom-checks.md) for provider-based check wiring.

## What an output reader must provide

The minimum reader shape is the `OutputReader` protocol:

```python
output_path: str
```

Your reader can expose any extra methods that your checks or downstream code need. The example above adds `read()` and `value()`.

A reader may also expose `metadata`. When it is present and not `None`, testkit's output IO code expects an object that can return run metadata by `run_id`, or can produce records through `to_records()`. Built-in empiroar readers provide that. For simple project readers, omit `metadata` (or set it to `None`) until you need duration, memory, or environment-class metadata from the output.

## Reading a ROAR dataset summary

Checks that need a ROAR dataset's `metadata.json` (sample IDs, file mappings,
entity count) call `empiroar.testkit.read_roar_summary(reader)` on a
`roar_dataset` reader. It returns the parsed `RoarDatasetSummary`, or `None`
when the dataset has no `metadata.json`, and raises `TypeError` for a reader
that is not a ROAR reader. Use it instead of reading attributes off the reader:
how a reader exposes the summary can change between releases, and this helper
changes together with it. `RoarDataset` has no `metadata` attribute, which is
reserved for run metadata.

## How output types are used

An output has two names:

- The emit name, such as `summary`, is how tools and checks refer to this output inside a case.
- The output type, such as `json_summary`, selects the reader factory.

They can be the same, but they do not have to be.

```python
OutputSpec("summary", "json_summary")
```

Testkit uses output types in several places:

- `OutputIOManager.load_input()` returns a typed reader for upstream assets.
- Assessment checks receive readers in `CheckContext.outputs`.
- Baseline-backed checks open the baseline output with the same output type as the current output.
- Baseline promotion opens the retained output to infer environment information when possible.
- Output metadata capture reads run metadata when the reader exposes it.

## YAML output type declarations

Strategy-reference YAML rows inherit output types from the registered strategy template (`my_gwas` below is an illustrative project-defined strategy). If you rename an emit on a strategy row, the output type follows the template.

```yaml
tool_executions:
  - tool: gwas
    strategy: my_gwas
    emits:
      - branch_a_results
```

If the template emit was `OutputSpec("gwas_results", "gwas_results")`, `branch_a_results` still has output type `gwas_results`.

For a full YAML tool row, set `emit_output_types` beside `emits`.

```yaml
tool_executions:
  - tool: gwas
    strategy: summary
    inputs:
      genetic: $genetic
      phenotype: $phenotype
    emits:
      - summary
    emit_output_types:
      - json_summary
    config:
      params: {}
```

The `emits` and `emit_output_types` lists must have the same length. The `config` block must match what the selected strategy expects.

## When to add a new output type

Add a new output type when:

- A custom strategy writes files that are not GWAS results, LOCO offsets, or a ROAR dataset.
- A custom check needs to inspect that output as a structured object.
- A downstream tool should receive a reader instead of a raw path.
- You need baseline promotion or metadata capture to understand the output.

Do not add a new output type just to rename an emit. Use `OutputSpec("new_emit", "existing_type")` or YAML `emits` overrides for that.

## Registration and bootstrap

Readers are supplied by `TestkitDefinitions(readers={"json_summary":
json_summary_reader})` or a `providers.readers` reference. The provider is
resolved for each definitions build rather than mutating process-wide state.

If you use a custom definitions module, resolve its settings providers and pass
the resulting plugins to the runtime and definitions build. See [Advanced
Dagster integration](./dagster-integration.md).

## Gotchas

- Unknown output types fail when testkit tries to open the output.
- The reader factory receives the output directory path as a string.
- Keep output type names stable. Baselines and history refer to them.
- If a check's `applies_to()` returns `False` for the output type, the case fails validation.
- If a renamed emit still contains GWAS results, keep output type `gwas_results`.

## Related docs

- [Custom strategies](./custom-strategies.md)
- [Custom checks](../checks/custom-checks.md)
- [Checks and baselines](../checks/checks-and-baselines.md)
- [Tool wiring](../authoring/tool-wiring.md)
- [YAML authoring](../authoring/yaml-authoring.md)
- [Python authoring deep dive](../authoring/python-authoring-deep-dive.md)
- API reference: **API DOCS PLACEHOLDER LINK**
