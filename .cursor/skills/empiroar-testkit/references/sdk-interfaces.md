# SDK interfaces

Exact signatures the agent codes against. Source of truth is `python/empiroar-testkit/empiroar/testkit/core/`. For full generated API docs see the user-facing doc tree.

## Provider definitions

`from empiroar.testkit.provider import TestkitDefinitions`: distributions expose
a zero-argument provider function returning a bundle. Its fields are `cases`,
`case_files`, `strategies`, `checks`, `gwas_config_builders`, and `readers`.
Settings resolve bundles through `providers.definitions` or one-off entries
through the matching `providers.*` field. See
[extension-points.md](extension-points.md#provider-bundles) for accepted shapes,
ref forms, and collision rules; `empiroar/testkit/provider.py` is the source of
truth.

## Primitives (`core/primitives.py`)

```python
@dataclass(frozen=True, slots=True)
class DatasetRef:
    id: str
    version: str | None = None
    @classmethod
    def parse(cls, spec: str) -> DatasetRef   # "alias" or "alias@version"

@dataclass(frozen=True, slots=True)
class OutputSpec:
    name: str
    output_type: str = ""                     # defaults to name when empty
    def effective_output_type(self) -> str

Output = OutputSpec  # alias

@dataclass(frozen=True, slots=True)
class Axis:
    name: str
    values: tuple[str, ...]
    tools: tuple[str, ...]                    # which tools vary over this axis
    label: str | None = None                  # None/"" => no suffix in asset key

@dataclass(frozen=True, slots=True)
class Grid:
    axes: tuple[Axis, ...]
    exclude: tuple[Mapping[str, str], ...] = ()

@dataclass(frozen=True, slots=True)
class ToolExecution:
    tool: str
    inputs: Mapping[str, str]                 # "$slot" or "@emit"
    emits: tuple[OutputSpec, ...]
    strategy: str = "default"
    config: Mapping[str, Any] = {}
    datasets_used: Mapping[str, DatasetRef] = {}
    @classmethod
    def from_strategy(cls, strategy, *, inputs=None, emits=None, params=None,
                      execution_label=None, config_extra=None) -> ToolExecution

@dataclass(frozen=True, slots=True)
class CheckSpec:
    name: str
    check: Check
    kind: CheckKind                           # "assessment" | "artifact"
    primary_output: str                       # emit name
    also_consumes: tuple[str, ...] = ()
    compare_to_baseline: bool = False
    blocking: bool = False
    baseline_kind: BaselineKind = "correctness"  # "correctness" | "performance"

@dataclass(frozen=True, slots=True)
class TestCase:
    name: str
    tool_executions: tuple[ToolExecution, ...]
    checks: tuple[CheckSpec, ...] = ()
    datasets: Mapping[str, DatasetRef] = {}
    labels: Mapping[str, str] = {}
    grid: Grid | None = None
    description: str = ""

    @classmethod
    def from_strategies(cls, *, name, strategies, datasets, grid=None,
                        labels=None, description="", checks=None) -> TestCase
```

`TestCase.from_strategies` validates: each strategy's `$`-refs exist in `datasets`; grid axes targeting a tool are declared in that strategy's `ToolSpec.reads_axes` (the sole grid-validation source); unique emit names; unique execution identities for repeated tools; checks against emits.

Input ref conventions (`core/primitives.py`):
- `"$slot"` → dataset binding.
- `"@emit"` → upstream tool output.
- `is_input_dataset_ref(ref)` / `is_output_ref(ref)` helpers.

## Strategies (`core/invokers.py`)

```python
@dataclass(frozen=True, slots=True)
class ToolSpec:
    tool: str                                 # "convert" | "wgr" | "gwas" | "meta" | "pheno-assoc" | ...
    variant: str                              # strategy key, e.g. "default", "grid_perf", "smoke"
    inputs: Mapping[str, str]                 # default "$slot"/"@emit" wiring
    emits: tuple[OutputSpec, ...]
    reads_axes: frozenset[str]                # grid axes build_configs consumes
    params_type: type = NoParams              # FrozenModel/dataclass for config["params"]

@dataclass(frozen=True, slots=True)
class BuildContext:
    exe: ToolExecution
    out_dir: str
    code_version: CodeVersion
    config_builders: ConfigBuilderRegistry | None = None  # runtime GWAS builder resolution
    @property
    def inputs(self) -> Mapping[str, str]     # resolved at runtime (paths, not refs)
    @property
    def axis_values(self) -> dict[str, str]   # from exe.config["axis_values"]
    @property
    def resource_profile_timeseries(self) -> str
    def upstream_path(self, slot: str) -> str # raises if unresolved

class InvocationStrategy(ABC, Generic[ConfigT]):
    spec: ClassVar[ToolSpec]
    @classmethod
    def tool_name(cls) -> str
    @abstractmethod
    def build_configs(self, ctx: BuildContext) -> Iterable[ConfigT]
    @abstractmethod
    def exec_tool(self, config, *, code_version, tool) -> RunRef
    def compose_ref(self, refs: list[RunRef], *, ctx: BuildContext) -> RunRef  # default: refs[-1]
    def invoke(self, exe, out_dir, code_version) -> RunRef                     # template method
    def params_from(self, exe: ToolExecution) -> Any                           # merges defaults + config["params"]
    def as_tool_execution(self, *, inputs=None, emits=None, params=None,
                          execution_label=None, config_extra=None) -> ToolExecution

class BaseConvertInvocationStrategy(InvocationStrategy[ConvertConfig]): ...
class BaseWgrInvocationStrategy(InvocationStrategy[WgrConfig]): ...
class BaseGwasInvocationStrategy(InvocationStrategy[GwasConfig]): ...
```

The base classes implement `exec_tool` against the shared pyo3 invokers. **Only override `build_configs`** (and `compose_ref` for multi-call). The instance override fields the framework reads: `tool_defaults`, `tool_inputs`, `tool_emits`, `execution_label`, and (GWAS) `config_builder`.

`RunRef` (`core/invocation.py`): `run_id`, `output_path`, `code_version`, `tool`. Use `_composite_run_ref(refs=..., out_dir=..., code_version=..., tool=...)` (keyword-only; `refs` is a `Sequence[RunRef]`) for multi-call `compose_ref`.

## Checks (`core/checks/base.py`, `core/value_objects.py`)

```python
class CheckModel(BaseModel):                  # frozen pydantic model
    model_config = ConfigDict(frozen=True)
    def params_for_config(self) -> dict[str, Any]   # round-trips to YAML params

@dataclass(frozen=True, slots=True)
class CheckContext:
    outputs: Mapping[str, OutputReader]       # primary_output always present; also_consumes when configured
    baseline: OutputReader | None             # None when no baseline / not comparing
    code_version: CodeVersion
    env_class: EnvironmentClass

@runtime_checkable
class Check(Protocol):
    @property
    def name(self) -> str: ...
    def applies_to(self, output_type: str) -> bool: ...
    def evaluate(self, ctx: CheckContext) -> CheckResult: ...

@dataclass(frozen=True, slots=True)
class CheckResult:
    assessment: Assessment | None             # "success" | "fail" | "skip" | "error"
    metrics: tuple[Metric, ...] = ()
    artifacts: tuple[str, ...] = ()
    consumed: tuple[str, ...] = ()
    baseline_ref: str | None = None
    skip_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def success(cls, details=None, metrics=(), artifacts=(), consumed=(), baseline_ref=None) -> CheckResult: ...
    @classmethod
    def fail(cls, details=None, metrics=(), artifacts=(), consumed=(), baseline_ref=None) -> CheckResult: ...
    @classmethod
    def skip(cls, skip_reason, details=None, metrics=(), artifacts=(), consumed=(), baseline_ref=None) -> CheckResult: ...
    @classmethod
    def error(cls, error, details=None, consumed=()) -> CheckResult: ...

@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    value: float
    unit: str | None = None
    source: str | None = None
    direction: MetricDirection | None = None  # "lower_is_better" | "higher_is_better" | "neutral"
```

## Built-in checks and default policy (`core/checks/policy.py`)

```python
DEFAULT_CHECK_TYPES: dict[str, type[Check]] = {
    "PValueConcordance": PValueConcordance,
    "PerfVsBaseline": PerfVsBaseline,
    "ParquetTableCompare": ParquetTableCompare,
    "ParquetBytesIdentical": ParquetBytesIdentical,
}

OUTPUT_TYPE_DEFAULT_POLICIES = {
    "gwas_results":        (PValueConcordance + PerfVsBaseline defaults),
    "meta_results":        (PValueConcordance + PerfVsBaseline defaults),
    "loco_offsets":        (PerfVsBaseline default),
    "pheno_assoc_results": (ParquetTableCompare + PerfVsBaseline defaults),
}
```

Default checks are auto-attached by output type; a case `checks` row overrides
defaults by `name`. `DEFAULT_CHECK_TYPES` is an internal implementation detail,
not a mutable extension API. Supply custom YAML check types through
`TestkitDefinitions(checks=(MyCheck,))` or `providers.checks`; providers may
shadow a built-in check name.

## Built-in checks

- `PValueConcordance(rtol=1e-3, atol=1e-6, r2_threshold=None, output_key="gwas_results", name="pvalues_align")` — `applies_to("gwas_results")`; skips when no baseline; emits `max_pvalue_abs_delta`.
- `PerfVsBaseline(criteria=..., severity=None, output_key="gwas_results", name="perf_within_baseline", baseline_env_class=None, baseline_build_profile=None, baseline_invocation_mechanism=None)` — `applies_to({"gwas_results","loco_offsets"})`; compares `duration_seconds` (+ `mem_resident_max_gib` for release) vs baseline; skips on env/build/mechanism mismatch.
- `ParquetTableCompare(output_key="", name="parquet_tables_match")` — `applies_to` any parquet output type; compares the set of relative part-file paths and per-file row counts vs baseline; skips when no baseline.
- `ParquetBytesIdentical(output_key="", name="parquet_bytes_identical")` — `applies_to` any parquet output type; stronger than `ParquetTableCompare`: hashes every non-excluded part file and requires the digests to match the baseline exactly. `metadata.json` is not hashed (never byte-identical across runs). Skips when no baseline.

## Value objects (`core/value_objects.py`)

```python
@dataclass(frozen=True, slots=True)
class CodeVersion:
    commit: str = ""
    tool_version: str = ""
    build_profile: str = "dev"
    feature_flags: str = ""
    target_arch: str = ""
    invocation_mechanism: str = "pyo3"
```
