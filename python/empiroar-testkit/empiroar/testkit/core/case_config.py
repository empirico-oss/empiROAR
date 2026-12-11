"""Dagster-free parsed YAML case models and YAML-file loading entry point.

``AxisConfig``, ``GridConfig``, ``ToolExecutionConfigFull``,
``ToolExecutionConfigStrategyRef``, ``CheckConfig``, and ``CaseConfig`` are the
canonical parsed representation of a YAML case document. This module must not
import ``dagster`` or ``empiroar.testkit.settings``. The Dagster invariant is
tested by ``tests/test_definitions.py::test_case_config_import_loads_no_dagster``
and ``tests/test_core_no_dagster_imports.py::test_core_modules_do_not_import_dagster``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from empiroar.testkit.core.checks.base import Check
from empiroar.testkit.core.checks.policy import (
    build_check_instance,
    serialize_check_params,
)
from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.core.primitives import (
    Axis,
    CheckSpec,
    DatasetRef,
    Grid,
    OutputSpec,
    TestCase,
    ToolExecution,
    finalize_test_case,
)
from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry


def _parse_emits(emits: Sequence[str]) -> tuple[OutputSpec, ...]:
    return tuple(OutputSpec(name=name, output_type=name) for name in emits)


def _parse_emits_from_names(
    emit_names: Sequence[str],
    *,
    template_emits: tuple[OutputSpec, ...],
) -> tuple[OutputSpec, ...]:
    if not emit_names:
        return ()
    if len(template_emits) == 1:
        template = template_emits[0]
        output_type = template.output_type or template.name
        return tuple(OutputSpec(name, output_type) for name in emit_names)
    if len(emit_names) == len(template_emits):
        return tuple(
            OutputSpec(name, spec.output_type or spec.name)
            for name, spec in zip(emit_names, template_emits, strict=True)
        )
    return _parse_emits(emit_names)


class AxisConfig(BaseModel):
    name: str
    values: list[str]
    tools: list[str]
    label: str | None = None

    @classmethod
    def from_axis(cls, axis: Axis) -> AxisConfig:
        return cls(
            name=axis.name,
            values=list(axis.values),
            tools=list(axis.tools),
            label=axis.label,
        )

    def to_axis(self) -> Axis:
        return Axis(
            name=self.name,
            values=tuple(self.values),
            tools=tuple(self.tools),
            label=self.label,
        )


class GridConfig(BaseModel):
    axes: list[AxisConfig]
    exclude: list[dict[str, str]] = []

    @classmethod
    def from_grid(cls, grid: Grid) -> GridConfig:
        return cls(
            axes=[AxisConfig.from_axis(axis) for axis in grid.axes],
            exclude=[dict(rule) for rule in grid.exclude],
        )

    def to_grid(self) -> Grid:
        return Grid(
            axes=tuple(axis.to_axis() for axis in self.axes),
            exclude=tuple(dict(rule) for rule in self.exclude),
        )


class ToolExecutionConfigFull(BaseModel):
    """Self-contained tool execution entry (inputs, emits, config)."""

    tool: str
    strategy: str = "default"
    inputs: dict[str, str]
    emits: list[str]
    emit_output_types: list[str] | None = None
    config: dict[str, Any] = {}

    @classmethod
    def from_tool_execution(cls, tool: ToolExecution) -> ToolExecutionConfigFull:
        return cls(
            tool=tool.tool,
            strategy=tool.strategy,
            inputs=dict(tool.inputs),
            emits=[spec.name for spec in tool.emits],
            emit_output_types=[spec.output_type or spec.name for spec in tool.emits],
            config=dict(tool.config),
        )

    def to_tool_execution(self) -> ToolExecution:
        if self.emit_output_types is not None and len(self.emit_output_types) == len(
            self.emits
        ):
            resolved_emits = tuple(
                OutputSpec(name, output_type)
                for name, output_type in zip(
                    self.emits, self.emit_output_types, strict=True
                )
            )
        else:
            resolved_emits = _parse_emits(self.emits)
        return ToolExecution(
            tool=self.tool,
            inputs=dict(self.inputs),
            emits=resolved_emits,
            strategy=self.strategy,
            config=dict(self.config),
        )


class ToolExecutionConfigStrategyRef(BaseModel):
    """Compressed entry referencing a registered invocation strategy by name."""

    tool: str
    strategy: str
    inputs: dict[str, str] | None = None
    emits: list[str] | None = None
    params: dict[str, Any] | None = None
    execution_label: str | None = None
    config_builder: str | None = None

    def expand_strategy_ref(
        self,
        registry: InvocationStrategyRegistry,
    ) -> ToolExecutionConfigFull:
        strategy = registry.resolve(self.tool, self.strategy)
        kwargs: dict[str, Any] = {}
        if self.inputs is not None:
            kwargs["inputs"] = {**dict(strategy._resolved_inputs()), **self.inputs}
        if self.emits is not None:
            kwargs["emits"] = _parse_emits_from_names(
                self.emits,
                template_emits=strategy._resolved_emits(),
            )
        if self.params is not None:
            kwargs["params"] = self.params
        if self.execution_label is not None:
            kwargs["execution_label"] = self.execution_label
        if self.config_builder is not None:
            kwargs["config_extra"] = {"config_builder": self.config_builder}
        return ToolExecutionConfigFull.from_tool_execution(
            strategy.as_tool_execution(**kwargs)
        )

    def to_tool_execution(
        self,
        registry: InvocationStrategyRegistry,
    ) -> ToolExecution:
        return self.expand_strategy_ref(registry).to_tool_execution()


ToolExecutionConfig = ToolExecutionConfigFull | ToolExecutionConfigStrategyRef


def _parse_tool_execution_entry(raw: object) -> ToolExecutionConfig:
    if isinstance(raw, ToolExecutionConfigFull | ToolExecutionConfigStrategyRef):
        return raw
    if not isinstance(raw, Mapping):
        msg = f"tool execution entry must be a mapping, got {type(raw).__name__}"
        raise TypeError(msg)
    if "strategy" in raw:
        if "config" in raw or "emit_output_types" in raw:
            return ToolExecutionConfigFull.model_validate(raw)
        return ToolExecutionConfigStrategyRef.model_validate(raw)
    return ToolExecutionConfigFull.model_validate(raw)


class CheckConfig(BaseModel):
    name: str
    kind: Literal["assessment", "artifact"] = "assessment"
    primary_output: str
    also_consumes: list[str] = []
    compare_to_baseline: bool = False
    blocking: bool = False
    baseline_kind: Literal["correctness", "performance"] = "correctness"
    check: str
    params: dict[str, Any] = {}

    @classmethod
    def from_check_spec(cls, spec: CheckSpec) -> CheckConfig:
        """Build a YAML-serializable check config from a core ``CheckSpec``."""
        return cls(
            name=spec.name,
            kind=spec.kind,
            primary_output=spec.primary_output,
            also_consumes=list(spec.also_consumes),
            compare_to_baseline=spec.compare_to_baseline,
            blocking=spec.blocking,
            baseline_kind=spec.baseline_kind,
            check=type(spec.check).__name__,
            params=serialize_check_params(spec.check),
        )

    def to_check_spec(
        self,
        checks: Mapping[str, type[Check]] | None = None,
    ) -> CheckSpec:
        return CheckSpec(
            name=self.name,
            check=build_check_instance(self.check, self.params, checks=checks),
            kind=self.kind,
            primary_output=self.primary_output,
            also_consumes=tuple(self.also_consumes),
            compare_to_baseline=self.compare_to_baseline,
            blocking=self.blocking,
            baseline_kind=self.baseline_kind,
        )


class CaseConfig(BaseModel):
    name: str
    labels: dict[str, str] = {}
    datasets: dict[str, str] = {}
    grid: GridConfig | None = None
    tool_executions: list[ToolExecutionConfigFull | ToolExecutionConfigStrategyRef]
    checks: list[CheckConfig] = []
    description: str = ""

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        from_attributes: bool | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
        extra: Literal["forbid", "ignore", "allow"] | None = "forbid",
    ) -> CaseConfig:
        if isinstance(obj, Mapping) and isinstance(obj.get("tool_executions"), list):
            normalized = dict(obj)
            normalized["tool_executions"] = [
                _parse_tool_execution_entry(entry)
                for entry in normalized["tool_executions"]
            ]
            obj = normalized
        return super().model_validate(
            obj,
            strict=strict,
            extra=extra,
            from_attributes=from_attributes,
            context=context,
            by_alias=by_alias,
            by_name=by_name,
        )

    def to_test_case(
        self,
        registry: InvocationStrategyRegistry,
        *,
        default_input_mapping: Mapping[str, str] | None = None,
        checks: Mapping[str, type[Check]] | None = None,
    ) -> TestCase:
        """Convert a validated component config model into a core ``TestCase``."""
        datasets = {name: DatasetRef.parse(ref) for name, ref in self.datasets.items()}
        grid = self.grid.to_grid() if self.grid is not None else None
        resolved_executions: list[ToolExecution] = []
        for entry in self.tool_executions:
            parsed = _parse_tool_execution_entry(entry)
            if isinstance(parsed, ToolExecutionConfigStrategyRef):
                resolved_executions.append(
                    parsed.expand_strategy_ref(registry).to_tool_execution()
                )
            else:
                resolved_executions.append(parsed.to_tool_execution())
        check_specs = tuple(check.to_check_spec(checks=checks) for check in self.checks)
        case = TestCase(
            name=self.name,
            tool_executions=tuple(resolved_executions),
            checks=check_specs,
            datasets=datasets,
            labels=dict(self.labels),
            grid=grid,
            description=self.description,
        )
        return finalize_test_case(case, default_input_mapping or {})

    @classmethod
    def from_test_case(cls, case: TestCase) -> CaseConfig:
        """Convert a core ``TestCase`` into a component config model."""
        return cls(
            name=case.name,
            labels=dict(case.labels),
            datasets={name: str(ref) for name, ref in case.datasets.items()},
            grid=GridConfig.from_grid(case.grid) if case.grid is not None else None,
            tool_executions=[
                ToolExecutionConfigFull.from_tool_execution(tool)
                for tool in case.tool_executions
            ],
            checks=[CheckConfig.from_check_spec(check) for check in case.checks],
            description=case.description,
        )

    def resolve_strategy_refs(
        self,
        registry: InvocationStrategyRegistry,
    ) -> CaseConfig:
        """Expand strategy-reference tool entries into full ToolExecutionConfig rows."""
        resolved_executions: list[ToolExecutionConfigFull] = []
        for entry in self.tool_executions:
            parsed = _parse_tool_execution_entry(entry)
            if isinstance(parsed, ToolExecutionConfigStrategyRef):
                resolved_executions.append(parsed.expand_strategy_ref(registry))
            else:
                resolved_executions.append(parsed)
        return self.model_copy(update={"tool_executions": resolved_executions})

    def validate_checks(
        self,
        checks: Mapping[str, type[Check]] | None = None,
    ) -> None:
        """Validate all check names against the build-scoped check mapping.

        Surfaces unknown check names at build time (with the same known-names
        message the deleted pydantic validator produced) rather than mid-
        asset-execution. Call from ``_build_case_definitions`` and
        ``testkit settings validate``.
        """
        for check_config in self.checks:
            build_check_instance(check_config.check, check_config.params, checks=checks)


def case_config_from_yaml_document(document: Mapping[str, Any]) -> list[CaseConfig]:
    """Parse a Component YAML document into CaseConfig models.

    Lives in ``core`` rather than the Dagster layer because it is pure
    document-to-model parsing and touches no Dagster type.
    """
    attributes = document.get("attributes")
    if not isinstance(attributes, Mapping):
        msg = "component YAML must include an attributes mapping"
        raise ValueError(msg)
    cases = attributes.get("cases")
    if not isinstance(cases, list):
        msg = "component attributes must include a cases list"
        raise ValueError(msg)
    return [CaseConfig.model_validate(case) for case in cases]


def load_case_configs_from_paths(
    paths: Sequence[PathLike],
    *,
    base_dir: PathLike,
) -> list[CaseConfig]:
    """Parse YAML files into CaseConfig models."""
    resolved_base = to_upath(base_dir)
    configs: list[CaseConfig] = []
    for raw_path in paths:
        path = to_upath(raw_path)
        if not path.is_absolute():
            path = resolved_base / path
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, Mapping):
            msg = f"YAML document must be a mapping: {path}"
            raise ValueError(msg)
        configs.extend(_case_configs_from_document(document))
    return configs


def _case_configs_from_document(document: Mapping[str, Any]) -> list[CaseConfig]:
    """Dispatch on document shape.

    A TestkitComponent document delegates to ``case_config_from_yaml_document``,
    which handles only that form. A bare document carrying a top-level ``cases``
    list is validated directly.
    """
    if document.get("type") == "empiroar.testkit.dagster.TestkitComponent":
        return case_config_from_yaml_document(document)
    cases = document.get("cases")
    if isinstance(cases, list):
        return [CaseConfig.model_validate(case) for case in cases]
    msg = "YAML must be a TestkitComponent document or contain a top-level cases list"
    raise ValueError(msg)


def case_config_to_yaml_mapping(case_config: CaseConfig) -> dict[str, Any]:
    """Serialize a CaseConfig to a YAML-friendly mapping."""
    return case_config.model_dump(mode="json", exclude_none=True)
