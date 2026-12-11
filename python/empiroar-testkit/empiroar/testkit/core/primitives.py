"""Core testkit primitives and per-tool grid expansion."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from empiroar.testkit.core.invokers import InvocationStrategy

from pydantic import BaseModel, ConfigDict

from empiroar.testkit.core.checks.base import Check, HasOutputKey
from empiroar.testkit.core.dataset_identity import validate_dataset_identity_segment
from empiroar.testkit.core.interfaces import BaselineKind

CheckKind = Literal["assessment", "artifact"]
AssetLookupKey = tuple[str, frozenset[tuple[str, str]], str | None]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AxisValueError(ValueError):
    """Raised when an axis value is outside the declared subset."""


def is_input_dataset_ref(ref: str) -> bool:
    """Check if a given input reference is meant to refer to a dataset slot (vs. an output emitted by an upstream tool).
    Input refs are denoted by a $ prefix.

    Args:
        ref: The input reference string to check.

    Returns:
        True if the input reference is meant to refer to a dataset slot, False otherwise.
    """
    return ref.startswith("$")


def required_dataset_slots(inputs: Mapping[str, str]) -> frozenset[str]:
    """Dataset slot names referenced by ``$`` refs in tool inputs."""
    return frozenset(ref[1:] for ref in inputs.values() if is_input_dataset_ref(ref))


def is_output_ref(ref: str) -> bool:
    """Check if a given input reference is meant to refer to an output emitted by an upstream tool (vs. a dataset slot).
    Output refs are denoted by an @ prefix.

    Args:
        ref: The input reference string to check.

    Returns:
        True if the input reference is meant to refer to an output emitted by an upstream tool, False otherwise.
    """
    return ref.startswith("@")


@dataclass(frozen=True, slots=True)
class DatasetRef:
    alias: str
    version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "alias",
            validate_dataset_identity_segment(self.alias, field="alias"),
        )
        if self.version is not None:
            object.__setattr__(
                self,
                "version",
                validate_dataset_identity_segment(self.version, field="version"),
            )

    @classmethod
    def parse(cls, spec: str) -> DatasetRef:
        if "@" not in spec:
            return cls(alias=spec)
        dataset_id, version = spec.rsplit("@", 1)
        if not dataset_id or not version:
            msg = f"invalid dataset ref {spec!r}; expected 'id' or 'id@version'"
            raise ValueError(msg)
        return cls(alias=dataset_id, version=version)

    def __str__(self) -> str:
        return f"{self.alias}@{self.version}" if self.version else self.alias


@dataclass(frozen=True, slots=True)
class OutputSpec:
    name: str
    output_type: str = ""

    def __post_init__(self) -> None:
        if not self.output_type:
            object.__setattr__(self, "output_type", self.name)

    def effective_output_type(self) -> str:
        return self.output_type


Output = OutputSpec


@dataclass(frozen=True, slots=True)
class Axis:
    name: str
    values: tuple[str, ...]
    tools: tuple[str, ...]
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            msg = "axis name must be non-empty"
            raise ValueError(msg)
        if not self.values:
            msg = f"axis {self.name!r} must declare at least one value"
            raise ValueError(msg)
        if len(set(self.values)) != len(self.values):
            msg = f"axis {self.name!r} values must be unique"
            raise ValueError(msg)
        if not self.tools:
            msg = f"axis {self.name!r} must declare at least one tool"
            raise ValueError(msg)

    def validate_value(self, value: str) -> None:
        if value not in self.values:
            msg = (
                f"axis {self.name!r} value {value!r} is outside the declared subset "
                f"{list(self.values)}"
            )
            raise AxisValueError(msg)

    def asset_key_segment(self, value: str) -> str:
        """Build one axis contribution to a tool asset key (presentation only)."""
        suffix = self.name if self.label is None else self.label
        if suffix == "":
            return value
        return f"{value}_{suffix}"


@dataclass(frozen=True, slots=True)
class Grid:
    axes: tuple[Axis, ...]
    exclude: tuple[Mapping[str, str], ...] = ()

    def __post_init__(self) -> None:
        names = [axis.name for axis in self.axes]
        if len(set(names)) != len(names):
            msg = "grid axis names must be unique"
            raise ValueError(msg)
        axis_by_name = {axis.name: axis for axis in self.axes}
        for exclusion in self.exclude:
            for axis_name, axis_value in exclusion.items():
                if axis_name not in axis_by_name:
                    msg = (
                        f"exclusion references unknown axis {axis_name!r}; "
                        f"known axes: {sorted(axis_by_name)}"
                    )
                    raise ValueError(msg)
                axis_by_name[axis_name].validate_value(axis_value)

    def axis_by_name(self) -> dict[str, Axis]:
        return {axis.name: axis for axis in self.axes}


@dataclass(frozen=True, slots=True)
class ToolExecution:
    tool: str
    inputs: Mapping[str, str]
    emits: tuple[OutputSpec, ...]
    strategy: str = "default"
    config: Mapping[str, Any] = field(default_factory=dict)
    datasets_used: Mapping[str, DatasetRef] = field(default_factory=dict)

    @classmethod
    def from_strategy(
        cls,
        strategy: InvocationStrategy,
        *,
        inputs: Mapping[str, str] | None = None,
        emits: tuple[OutputSpec, ...] | None = None,
        params: Mapping[str, Any] | None = None,
        execution_label: str | None = None,
        config_extra: Mapping[str, Any] | None = None,
    ) -> ToolExecution:
        """Build a tool row from a registered :class:`~empiroar.testkit.core.invokers.InvocationStrategy`."""
        return strategy.as_tool_execution(
            inputs=inputs,
            emits=emits,
            params=params,
            execution_label=execution_label,
            config_extra=config_extra,
        )

    def get_config_value(self, key: str) -> Any:
        return self.config.get(key)

    def emits_output(self, output_name: str) -> bool:
        return any(spec.name == output_name for spec in self.emits)

    def primary_output_spec(self) -> OutputSpec:
        if not self.emits:
            msg = f"tool {self.tool!r} must declare at least one output"
            raise ValueError(msg)
        return self.emits[0]


@dataclass(frozen=True, slots=True)
class CheckSpec:
    name: str
    check: Check
    kind: CheckKind
    primary_output: str
    also_consumes: tuple[str, ...] = ()
    compare_to_baseline: bool = False
    blocking: bool = False
    baseline_kind: BaselineKind = "correctness"

    @staticmethod
    def validate_check_spec(
        spec: CheckSpec,
        emit_specs: Mapping[str, OutputSpec],
    ) -> None:
        """Ensure a check applies to its declared outputs and can be evaluated."""
        if spec.primary_output not in emit_specs:
            known = ", ".join(sorted(emit_specs))
            msg = (
                f"check {spec.name!r} primary_output {spec.primary_output!r} "
                f"is not emitted by any tool (known emits: {known})"
            )
            raise ValueError(msg)

        if spec.kind == "artifact" and spec.also_consumes:
            msg = (
                f"check {spec.name!r} kind='artifact' does not support also_consumes "
                f"{list(spec.also_consumes)!r}; use kind='assessment' for peer-output checks"
            )
            raise ValueError(msg)

        primary_type = emit_specs[spec.primary_output].effective_output_type()
        check_type = type(spec.check).__name__
        if not spec.check.applies_to(primary_type):
            msg = (
                f"check {spec.name!r} ({check_type}) does not apply to output type "
                f"{primary_type!r} (primary_output={spec.primary_output!r})"
            )
            raise ValueError(msg)

        output_key = resolved_output_key(spec.check, spec.primary_output)
        allowed_output_keys = {spec.primary_output, *spec.also_consumes}
        if output_key not in allowed_output_keys:
            allowed = ", ".join(sorted(allowed_output_keys))
            msg = (
                f"check {spec.name!r} output_key {output_key!r} must be one of "
                f"primary_output or also_consumes ({allowed})"
            )
            raise ValueError(msg)

        if output_key not in emit_specs:
            known = ", ".join(sorted(emit_specs))
            msg = (
                f"check {spec.name!r} output_key {output_key!r} "
                f"is not emitted by any tool (known emits: {known})"
            )
            raise ValueError(msg)

        for consumed in spec.also_consumes:
            if consumed not in emit_specs:
                known = ", ".join(sorted(emit_specs))
                msg = (
                    f"check {spec.name!r} also_consumes {consumed!r} "
                    f"is not emitted by any tool (known emits: {known})"
                )
                raise ValueError(msg)


def _validate_strategy_required_slots(
    strategies: Sequence[InvocationStrategy],
    datasets: Mapping[str, DatasetRef],
) -> None:
    """Check that each strategy's input ``$`` refs are present in datasets."""
    dataset_keys = set(datasets)
    for strategy in strategies:
        exe = strategy.as_tool_execution()
        missing = required_dataset_slots(exe.inputs) - dataset_keys
        if missing:
            strategy_label = type(strategy).__name__
            msg = (
                f"strategy {strategy_label!r} requires dataset slots "
                f"{sorted(missing)!r} not present in datasets "
                f"(have {sorted(dataset_keys)!r})"
            )
            raise ValueError(msg)


def _validate_strategy_axis_tools(
    strategies: Sequence[InvocationStrategy],
    grid: Grid | None,
) -> None:
    """Check that grid axes target tools that declare the axis in reads_axes."""
    if grid is None:
        return

    strategy_tools = {type(strategy).tool_name() for strategy in strategies}
    for axis in grid.axes:
        for tool in axis.tools:
            if tool not in strategy_tools:
                continue
            matching = [
                strategy
                for strategy in strategies
                if type(strategy).tool_name() == tool
            ]
            if any(axis.name in strategy.spec.reads_axes for strategy in matching):
                continue
            strategy_label = type(matching[0]).__name__
            declared = sorted(matching[0].spec.reads_axes)
            msg = (
                f"grid axis {axis.name!r} targets tool {tool!r} but strategy "
                f"{strategy_label!r} does not declare that axis in reads_axes "
                f"(declared: {declared!r})"
            )
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class TestCase:
    __test__ = False

    name: str
    tool_executions: tuple[ToolExecution, ...]
    checks: tuple[CheckSpec, ...] = ()
    datasets: Mapping[str, DatasetRef] = field(default_factory=dict)
    labels: Mapping[str, str] = field(default_factory=dict)
    grid: Grid | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.datasets:
            self._validate_dataset_input_slots()
        self._validate_unique_emit_names()
        self._validate_execution_labels()
        self._validate_test_case_checks()

    @classmethod
    def from_strategies(
        cls,
        *,
        name: str,
        strategies: Sequence[InvocationStrategy],
        datasets: Mapping[str, DatasetRef] | None = None,
        grid: Grid | None = None,
        labels: Mapping[str, str] | None = None,
        description: str = "",
        checks: Sequence[CheckSpec] | None = None,
    ) -> TestCase:
        """Build a case from strategies, dataset bindings, and an optional grid.

        Each strategy is converted via :meth:`~empiroar.testkit.core.invokers.InvocationStrategy.as_tool_execution`.
        Validates strategy-required dataset slots and grid axis declarations.
        Case-level invariants are enforced by :meth:`__post_init__`.

        """
        if datasets:
            _validate_strategy_required_slots(strategies, datasets)
        elif datasets is None:
            datasets = {}
        _validate_strategy_axis_tools(strategies, grid)

        return cls(
            name=name,
            tool_executions=tuple(
                strategy.as_tool_execution() for strategy in strategies
            ),
            datasets=dict(datasets),
            grid=grid,
            labels=dict(labels or {}),
            description=description,
            checks=tuple(checks or ()),
        )

    def _validate_unique_emit_names(self) -> None:
        self.emit_specs_by_name()

    def _validate_dataset_input_slots(self) -> None:
        dataset_keys = set(self.datasets)
        for execution in self.tool_executions:
            for input_name, input_ref in execution.inputs.items():
                if not is_input_dataset_ref(input_ref):
                    continue
                slot = input_ref[1:]
                if slot not in dataset_keys:
                    msg = (
                        f"tool {execution.tool!r} input {input_name!r} references "
                        f"unknown dataset slot {slot!r}"
                    )
                    raise ValueError(msg)

    def _validate_execution_labels(self) -> None:
        duplicate_tools = _duplicate_tools(self.tool_executions)
        if not duplicate_tools:
            return

        labels_by_tool: dict[str, set[str]] = {}
        for template in self.tool_executions:
            if template.tool not in duplicate_tools:
                continue
            label = _execution_identity(template, duplicate_tools=duplicate_tools)
            if label is None:
                msg = (
                    f"tool {template.tool!r} appears more than once; each row needs a "
                    "distinct execution_label or primary emit name"
                )
                raise ValueError(msg)
            labels = labels_by_tool.setdefault(template.tool, set())
            if label in labels:
                msg = (
                    f"duplicate execution identity {label!r} for tool {template.tool!r}"
                )
                raise ValueError(msg)
            labels.add(label)

    def _resolve_upstream_key(
        self,
        input_ref: str,
        *,
        tool_assets: Mapping[AssetLookupKey, str],
        downstream_tool: str,
        downstream_axis_values: Mapping[str, str],
    ) -> str | None:
        if not input_ref.startswith("@"):
            return None
        output_name = input_ref[1:]
        emitting_template = _find_emitting_execution(output_name, self.tool_executions)
        lookup_key = _upstream_lookup_key(
            grid=self.grid,
            emitting_template=emitting_template,
            downstream_tool=downstream_tool,
            downstream_axis_values=downstream_axis_values,
            duplicate_tools=_duplicate_tools(self.tool_executions),
        )
        resolved = tool_assets.get(lookup_key)
        if resolved is None:
            msg = (
                f"upstream asset not found for output {output_name!r} "
                f"consumed by tool {downstream_tool!r} "
                f"(lookup {lookup_key!r})"
            )
            raise ValueError(msg)
        return resolved

    def _validate_test_case_checks(self) -> None:
        """Validate explicit checks against emits declared on the case."""
        if not self.checks:
            return
        emit_specs = self.emit_specs_by_name()
        for spec in self.checks:
            CheckSpec.validate_check_spec(spec, emit_specs)

    def emit_specs_by_name(
        self,
    ) -> dict[str, OutputSpec]:
        """Index emit specs by output name, rejecting duplicate names across tools."""
        by_name: dict[str, OutputSpec] = {}
        emit_tool: dict[str, str] = {}
        for template in self.tool_executions:
            for spec in template.emits:
                prior_tool = emit_tool.get(spec.name)
                if prior_tool is not None:
                    msg = (
                        f"duplicate emit name {spec.name!r} from tools "
                        f"{prior_tool!r} and {template.tool!r}"
                    )
                    raise ValueError(msg)
                by_name[spec.name] = spec
                emit_tool[spec.name] = template.tool
        return by_name

    def expand_test_case(self) -> ExpandedTestCase:
        self._validate_dataset_input_slots()
        if not self.tool_executions:
            msg = f"test case {self.name!r} must declare at least one tool execution"
            raise ValueError(msg)

        tool_assets: dict[AssetLookupKey, str] = {}
        expanded_assets: list[ExpandedToolAsset] = []
        duplicate_tools = _duplicate_tools(self.tool_executions)
        axis_by_name = self.grid.axis_by_name() if self.grid is not None else {}
        for template in self.tool_executions:
            if self.grid is None:
                axis_combos: list[dict[str, str]] = [{}]
            else:
                relevant_axes = _axes_for_tool(self.grid, template.tool)
                axis_combos = _axis_combinations(relevant_axes)
                axis_combos = [
                    combo
                    for combo in axis_combos
                    if not _is_excluded(combo, self.grid.exclude)
                ]

            for axis_values in axis_combos:
                if self.grid is not None:
                    for axis_name, axis_value in axis_values.items():
                        self.grid.axis_by_name()[axis_name].validate_value(axis_value)

                identity = _execution_identity(
                    template,
                    duplicate_tools=duplicate_tools,
                )
                asset_key = derive_asset_key(
                    self.name,
                    template.tool,
                    axis_values,
                    axes=axis_by_name,
                    identity=identity,
                )
                lookup_key = (template.tool, frozenset(axis_values.items()), identity)
                if lookup_key in tool_assets:
                    msg = (
                        f"duplicate expanded asset for tool {template.tool!r} "
                        f"with axis values {dict(axis_values)!r}"
                    )
                    raise ValueError(msg)
                tool_assets[lookup_key] = asset_key

                upstream_keys: dict[str, str] = {}
                for input_name, input_ref in template.inputs.items():
                    upstream_key = self._resolve_upstream_key(
                        input_ref,
                        tool_assets=tool_assets,
                        downstream_tool=template.tool,
                        downstream_axis_values=axis_values,
                    )
                    if upstream_key is not None:
                        upstream_keys[input_name] = upstream_key

                expanded_assets.append(
                    ExpandedToolAsset(
                        tool=template.tool,
                        asset_key=asset_key,
                        axis_values=dict(axis_values),
                        tool_execution=template,
                        upstream_keys=upstream_keys,
                    )
                )

        return ExpandedTestCase(
            name=self.name,
            assets=tuple(expanded_assets),
            checks=self.checks,
            datasets=dict(self.datasets),
            labels=dict(self.labels),
            grid=self.grid,
        )


def finalize_test_case(
    case: TestCase,
    default_input_mapping: Mapping[str, str],
) -> TestCase:
    """Resolve deferred dataset bindings and enforce strict slot validation."""
    datasets = (
        dict(case.datasets)
        if case.datasets
        else {
            slot: DatasetRef.parse(ref) for slot, ref in default_input_mapping.items()
        }
    )
    finalized = replace(case, datasets=datasets)
    finalized._validate_dataset_input_slots()
    return finalized


@dataclass(frozen=True, slots=True)
class ExpandedToolAsset:
    tool: str
    asset_key: str
    axis_values: Mapping[str, str]
    tool_execution: ToolExecution
    upstream_keys: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ExpandedTestCase:
    name: str
    assets: tuple[ExpandedToolAsset, ...]
    checks: tuple[CheckSpec, ...]
    datasets: Mapping[str, DatasetRef]
    labels: Mapping[str, str]
    grid: Grid | None = None


def derive_asset_key(
    case_name: str,
    tool: str,
    axis_values: Mapping[str, str],
    *,
    axes: Mapping[str, Axis] | None = None,
    identity: str | None = None,
) -> str:
    tool_segment = f"{tool}:{identity}" if identity else tool
    if not axis_values:
        return f"{case_name}/{tool_segment}"
    segments: list[str] = []
    for axis_name in sorted(axis_values):
        value = axis_values[axis_name]
        if axes is not None and axis_name in axes:
            segments.append(axes[axis_name].asset_key_segment(value))
        else:
            segments.append(f"{value}_{axis_name}")
    parts = ",".join(segments)
    return f"{case_name}/{tool_segment}[{parts}]"


def _duplicate_tools(tool_executions: Sequence[ToolExecution]) -> frozenset[str]:
    counts: dict[str, int] = {}
    for template in tool_executions:
        counts[template.tool] = counts.get(template.tool, 0) + 1
    return frozenset(tool for tool, count in counts.items() if count > 1)


def _execution_identity(
    template: ToolExecution,
    *,
    duplicate_tools: frozenset[str] | set[str],
) -> str | None:
    if template.tool not in duplicate_tools:
        return None
    label = template.config.get("execution_label")
    if label is not None:
        return str(label)
    return template.primary_output_spec().name


def _axes_for_tool(grid: Grid, tool: str) -> tuple[Axis, ...]:
    return tuple(axis for axis in grid.axes if tool in axis.tools)


def _axis_combinations(axes: Sequence[Axis]) -> list[dict[str, str]]:
    if not axes:
        return [{}]
    names = [axis.name for axis in axes]
    value_lists = [axis.values for axis in axes]
    return [
        dict(zip(names, combo, strict=True))
        for combo in itertools.product(*value_lists)
    ]


def _is_excluded(
    combo: Mapping[str, str],
    exclude: Sequence[Mapping[str, str]],
) -> bool:
    return any(
        all(
            combo.get(axis_name) == axis_value for axis_name, axis_value in rule.items()
        )
        for rule in exclude
    )


def _shared_axis_names(
    grid: Grid, upstream_tool: str, downstream_tool: str
) -> tuple[str, ...]:
    upstream_axes = {axis.name for axis in grid.axes if upstream_tool in axis.tools}
    downstream_axes = {axis.name for axis in grid.axes if downstream_tool in axis.tools}
    return tuple(sorted(upstream_axes & downstream_axes))


def _subset_axis_values(
    axis_values: Mapping[str, str],
    axis_names: Sequence[str],
) -> dict[str, str]:
    return {name: axis_values[name] for name in axis_names if name in axis_values}


def _find_emitting_execution(
    output_name: str,
    tool_executions: Sequence[ToolExecution],
) -> ToolExecution:
    for template in tool_executions:
        if template.emits_output(output_name):
            return template
    msg = f"no tool emits output {output_name!r}"
    raise ValueError(msg)


def _upstream_lookup_key(
    *,
    grid: Grid | None,
    emitting_template: ToolExecution,
    downstream_tool: str,
    downstream_axis_values: Mapping[str, str],
    duplicate_tools: frozenset[str],
) -> AssetLookupKey:
    upstream_tool = emitting_template.tool
    identity = _execution_identity(
        emitting_template,
        duplicate_tools=duplicate_tools,
    )
    if grid is None:
        return upstream_tool, frozenset(), identity
    shared_axes = _shared_axis_names(grid, upstream_tool, downstream_tool)
    upstream_axis_values = _subset_axis_values(downstream_axis_values, shared_axes)
    return upstream_tool, frozenset(upstream_axis_values.items()), identity


def _unique_tool_executions(
    assets: Sequence[ExpandedToolAsset],
) -> tuple[ToolExecution, ...]:
    seen: set[int] = set()
    result: list[ToolExecution] = []
    for asset in assets:
        template_id = id(asset.tool_execution)
        if template_id in seen:
            continue
        seen.add(template_id)
        result.append(asset.tool_execution)
    return tuple(result)


def _index_expanded_assets(
    assets: Sequence[ExpandedToolAsset],
) -> dict[AssetLookupKey, str]:
    tool_executions = _unique_tool_executions(assets)
    duplicate_tools = _duplicate_tools(tool_executions)
    index: dict[AssetLookupKey, str] = {}
    for asset in assets:
        identity = _execution_identity(
            asset.tool_execution,
            duplicate_tools=duplicate_tools,
        )
        lookup_key = (
            asset.tool,
            frozenset(asset.axis_values.items()),
            identity,
        )
        index[lookup_key] = asset.asset_key
    return index


def resolve_peer_emit_asset_key(
    expanded: ExpandedTestCase,
    emit_name: str,
    *,
    relative_to: ExpandedToolAsset,
) -> str:
    """Resolve the asset key for a peer emit relative to a downstream asset."""
    tool_assets = _index_expanded_assets(expanded.assets)
    tool_executions = _unique_tool_executions(expanded.assets)
    emitting_template = _find_emitting_execution(emit_name, tool_executions)
    duplicate_tools = _duplicate_tools(tool_executions)
    lookup_key = _upstream_lookup_key(
        grid=expanded.grid,
        emitting_template=emitting_template,
        downstream_tool=relative_to.tool,
        downstream_axis_values=relative_to.axis_values,
        duplicate_tools=duplicate_tools,
    )
    resolved = tool_assets.get(lookup_key)
    if resolved is None:
        msg = (
            f"peer asset not found for emit {emit_name!r} "
            f"relative to tool {relative_to.tool!r} "
            f"(lookup {lookup_key!r})"
        )
        raise ValueError(msg)
    return resolved


def resolved_output_key(check: Check, primary_output: str) -> str:
    """Resolve the output slot a check reads, defaulting to ``primary_output``."""
    if isinstance(check, HasOutputKey):
        key = check.output_key
        if key:
            return key
    return primary_output
