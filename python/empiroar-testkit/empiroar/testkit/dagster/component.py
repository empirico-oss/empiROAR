"""TestkitComponent: Pydantic config to Dagster assets, checks, and jobs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from empiroar.testkit.dagster.runtime_config import TestkitRuntime

if TYPE_CHECKING:
    from empiroar.testkit.settings import EmpiroarSettings

import dagster as dg
import yaml
from dagster import AssetExecutionContext
from dagster.components import Component, ComponentLoadContext

from empiroar.testkit.core.checks.base import OutputReader
from empiroar.testkit.core.checks.policy import effective_checks
from empiroar.testkit.core.case_config import (
    AxisConfig,  # noqa: F401 - re-exported
    CaseConfig,
    _parse_tool_execution_entry,  # noqa: F401 - re-exported for tests
    case_config_from_yaml_document,  # noqa: F401 - re-exported
    case_config_to_yaml_mapping,  # noqa: F401 - re-exported
)
from empiroar.testkit.core.config_builders import ConfigBuilderRegistry
from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.invokers import (
    InvocationStrategy,
    PROCESS_THREAD_BUDGET_METADATA_KEY,
    code_version_from_settings,
)
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.readers import DEFAULT_READERS, ReaderFactory, get_reader
from empiroar.testkit.core.run_metadata import (
    AmbiguousRunMetadataError,
    MissingRunMetadataError,
    run_metadata_accessor,
    select_run_metadata_records,
)
from empiroar.testkit.core.logs import (
    clear_override_logger,
    get_logger,
    set_override_logger,
)
from empiroar.testkit.core.primitives import (
    CheckSpec,
    DatasetRef,
    ExpandedTestCase,
    ExpandedToolAsset,
    OutputSpec,
    TestCase,
    ToolExecution,
    is_input_dataset_ref,
    is_output_ref,
    resolve_peer_emit_asset_key,
)
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.capture import failure_hook_placeholder
from empiroar.testkit.dagster.checks import (
    artifact_asset,
    assessment_check,
    blessed_baseline_metadata,
)
from empiroar.testkit.dagster.baseline import DeltaBaselineRegistry
from empiroar.testkit.dagster.resources import (
    DatasetRegistryResource,
    EmpiroarToolResource,
)
from empiroar.testkit.dagster.utils import canonical_case_id
from empiroar.testkit.plugins import TestkitPlugins, validate_case_configs


class TestkitComponent(Component, dg.Resolvable, dg.Model):
    """Component front-end building core primitives into Dagster definitions."""

    cases: list[CaseConfig]
    runtime: TestkitRuntime

    def build(self, *, plugins: TestkitPlugins | None = None) -> dg.Definitions:
        from empiroar.testkit.plugins import resolve_plugins

        resolved_plugins = plugins if plugins is not None else resolve_plugins()
        validate_case_configs(self.cases, checks=resolved_plugins.checks)

        assets: list[dg.AssetsDefinition] = []
        asset_checks: list[dg.AssetChecksDefinition] = []
        jobs: list[dg.JobDefinition | dg.UnresolvedAssetJobDefinition] = []

        for case_config in self.cases:
            resolved = case_config.resolve_strategy_refs(resolved_plugins.strategies)
            expanded = resolved.to_test_case(
                resolved_plugins.strategies,
                default_input_mapping=self.runtime.default_input_mapping,
                checks=resolved_plugins.checks,
            ).expand_test_case()
            case_assets, case_checks, case_artifacts = _build_case_definitions(
                expanded, plugins=resolved_plugins
            )
            assets.extend(case_assets)
            asset_checks.extend(case_checks)
            assets.extend(case_artifacts)
            jobs.append(_build_case_job(expanded))

        return dg.Definitions(
            assets=assets,
            asset_checks=asset_checks,
            jobs=jobs,
            resources=self.runtime.resources,
        )

    def build_defs(
        self,
        context: ComponentLoadContext,
    ) -> dg.Definitions:
        return self.build()

    @classmethod
    def from_test_cases(
        cls, cases: Sequence[TestCase], runtime: TestkitRuntime
    ) -> TestkitComponent:
        return cls(
            cases=[CaseConfig.from_test_case(case) for case in cases], runtime=runtime
        )


def component_from_yaml_document(document: Mapping[str, Any]) -> TestkitComponent:
    """Parse a full Component YAML document into a TestkitComponent."""
    attributes = document.get("attributes")
    if not isinstance(attributes, Mapping):
        msg = "component YAML must include an attributes mapping"
        raise ValueError(msg)
    return TestkitComponent.model_validate(attributes)


def case_to_component_yaml_document(case: TestCase) -> str:
    """Generate canonical self-contained Component YAML from a TestCase."""
    case_config = CaseConfig.from_test_case(case)
    document = {
        "type": "empiroar.testkit.dagster.TestkitComponent",
        "attributes": {"cases": [case_config_to_yaml_mapping(case_config)]},
    }
    return yaml.safe_dump(document, sort_keys=False, default_flow_style=None)


def _sanitize_key_segment(segment: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", segment)
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")
    if not sanitized:
        msg = f"cannot sanitize asset key segment {segment!r}"
        raise ValueError(msg)
    return sanitized


def asset_key_from_string(key: str) -> dg.AssetKey:
    """Map a logical testkit asset key to a Dagster-safe AssetKey."""
    case_name, remainder = key.split("/", 1)
    return dg.AssetKey(
        [_sanitize_key_segment(case_name), _sanitize_key_segment(remainder)]
    )


def _emit_specs_for_expanded(expanded: ExpandedTestCase) -> dict[str, OutputSpec]:
    by_name: dict[str, OutputSpec] = {}
    for asset in expanded.assets:
        for emit_spec in asset.tool_execution.emits:
            by_name.setdefault(emit_spec.name, emit_spec)
    return by_name


def _consumed_outputs_for_check(
    expanded: ExpandedTestCase,
    *,
    spec: CheckSpec,
    relative_to: ExpandedToolAsset,
    emit_specs: Mapping[str, OutputSpec],
) -> dict[str, tuple[dg.AssetKey, str]]:
    consumed: dict[str, tuple[dg.AssetKey, str]] = {}
    for emit_name in spec.also_consumes:
        peer_key = resolve_peer_emit_asset_key(
            expanded,
            emit_name,
            relative_to=relative_to,
        )
        consumed[emit_name] = (
            asset_key_from_string(peer_key),
            emit_specs[emit_name].effective_output_type(),
        )
    return consumed


def _build_case_definitions(
    expanded: ExpandedTestCase,
    *,
    plugins: TestkitPlugins | None = None,
) -> tuple[
    list[dg.AssetsDefinition], list[dg.AssetChecksDefinition], list[dg.AssetsDefinition]
]:
    from empiroar.testkit.plugins import resolve_plugins

    resolved_plugins = plugins if plugins is not None else resolve_plugins()
    # Resolve each tool's invocation strategy once at build time and capture it
    # in the asset compute closure. ``ToolExecution.strategy`` is provenance
    # metadata only; the resolved object is threaded to ``EmpiroarToolResource.run``.
    strategies_by_asset_key: dict[str, InvocationStrategy] = {}
    for asset in expanded.assets:
        strategy = resolved_plugins.strategies.resolve(
            asset.tool_execution.tool, asset.tool_execution.strategy
        )
        strategies_by_asset_key[asset.asset_key] = strategy
    assets = [
        _build_tool_asset(
            asset,
            case_name=expanded.name,
            labels=expanded.labels,
            datasets=expanded.datasets,
            strategy=strategies_by_asset_key[asset.asset_key],
            config_builders=resolved_plugins.config_builders,
            empiroar_defaults=resolved_plugins.empiroar_defaults,
            readers=resolved_plugins.readers,
        )
        for asset in expanded.assets
    ]
    checks: list[dg.AssetChecksDefinition] = []
    artifacts: list[dg.AssetsDefinition] = []
    seen_check_keys: set[tuple[str, str]] = set()
    for asset in expanded.assets:
        for spec in effective_checks(
            expanded, asset.tool_execution, checks=resolved_plugins.checks
        ):
            asset_key = asset_key_from_string(asset.asset_key)
            dedupe_key = (asset.asset_key, spec.name)
            if dedupe_key in seen_check_keys:
                continue
            seen_check_keys.add(dedupe_key)
            emit_specs = _emit_specs_for_expanded(expanded)
            primary_emit = emit_specs[spec.primary_output]
            primary_output_type = primary_emit.effective_output_type()
            consumed_outputs = _consumed_outputs_for_check(
                expanded,
                spec=spec,
                relative_to=asset,
                emit_specs=emit_specs,
            )
            if spec.kind == "assessment":
                checks.append(
                    assessment_check(
                        spec,
                        asset_key,
                        primary_output_type=primary_output_type,
                        readers=resolved_plugins.readers,
                        consumed_outputs=consumed_outputs,
                    )
                )
            elif spec.kind == "artifact":
                artifacts.append(
                    artifact_asset(
                        spec,
                        asset_key,
                        primary_output_type=primary_output_type,
                        consumed_output_types={
                            name: output_type
                            for name, (_, output_type) in consumed_outputs.items()
                        },
                    )
                )
    return assets, checks, artifacts


def _build_case_job(expanded: ExpandedTestCase) -> dg.UnresolvedAssetJobDefinition:
    selection = [asset_key_from_string(asset.asset_key) for asset in expanded.assets]
    case_id = canonical_case_id(expanded.name, expanded.labels)
    tags = dict(expanded.labels)
    if case_id:
        tags["case_id"] = case_id
        tags.setdefault("case", case_id)
    return dg.define_asset_job(
        name=f"{expanded.name}_job",
        selection=selection,
        tags=tags,
        hooks={failure_hook_placeholder},
    )


def _build_tool_asset(
    expanded: ExpandedToolAsset,
    *,
    case_name: str,
    labels: Mapping[str, str],
    datasets: Mapping[str, DatasetRef],
    strategy: InvocationStrategy,
    config_builders: ConfigBuilderRegistry | None = None,
    empiroar_defaults: EmpiroarSettings | None = None,
    readers: Mapping[str, ReaderFactory] | None = None,
) -> dg.AssetsDefinition:
    output_spec = expanded.tool_execution.primary_output_spec()
    asset_key = asset_key_from_string(expanded.asset_key)
    code_version = (
        code_version_from_settings(empiroar_defaults=empiroar_defaults).commit
        or "local"
    )
    case_id = canonical_case_id(case_name, labels)
    asset_tags = dict(labels)
    if case_id:
        asset_tags["case_id"] = case_id
        asset_tags.setdefault("case", case_id)
    ins = {
        input_name: dg.AssetIn(
            key=asset_key_from_string(upstream_key),
        )
        for input_name, upstream_key in expanded.upstream_keys.items()
    }
    case_datasets = {name: str(ref) for name, ref in datasets.items()}
    asset_metadata: dict[str, Any] = {
        "output_type": output_spec.effective_output_type()
    }
    process_thread_budget = strategy.process_thread_budget(
        expanded.tool_execution,
        axis_values=expanded.axis_values,
    )
    if process_thread_budget is not None:
        asset_metadata[PROCESS_THREAD_BUDGET_METADATA_KEY] = process_thread_budget

    @dg.asset(
        key=asset_key,
        ins=ins,
        group_name=labels.get("suite", expanded.tool),
        tags=asset_tags,
        compute_kind="empiroar",
        io_manager_key="output_io",
        code_version=code_version,
        metadata=asset_metadata,
    )
    def _tool_asset(
        context,
        empiroar_tool: EmpiroarToolResource,
        output_addressing: OutputAddressing,
        baseline_registry: DeltaBaselineRegistry,
        dataset_registry: DatasetRegistryResource,
        **upstream_inputs: OutputReader,
    ) -> OutputHandle:
        log = set_override_logger(context.log)
        try:
            log.info(
                f"Running tool asset for tool {expanded.tool} with config:\n {expanded}"
            )
            return _run_tool_asset(
                context,
                empiroar_tool,
                output_addressing,
                baseline_registry=baseline_registry,
                dataset_registry=dataset_registry,
                expanded=expanded,
                output_spec=output_spec,
                case_name=case_name,
                labels=labels,
                case_datasets=case_datasets,
                strategy=strategy,
                config_builders=config_builders,
                readers=readers,
                **upstream_inputs,
            )
        finally:
            clear_override_logger()

    return _tool_asset


def _assert_inputs_resolved(inputs: Mapping[str, str], *, tool: str) -> None:
    """Fail fast when dataset or upstream refs were not resolved to paths."""
    for input_name, value in inputs.items():
        if is_input_dataset_ref(value) or is_output_ref(value):
            msg = (
                f"tool {tool!r} input {input_name!r} is unresolved: {value!r}; "
                "dataset slots and upstream emits must be wired before invocation"
            )
            raise ValueError(msg)


def _env_class_for_tool_runs(
    reader: OutputReader,
    *,
    tool_run_ids: Sequence[str],
    output_path: str,
) -> EnvironmentClass | None:
    """Environment class for an asset's own tool runs, or ``None`` to skip.

    The asset has just reported the runs it performed (``tool_run_ids``), so the
    sidecars are selected by those ids -- the multi-call-aware form of the
    agreement path -- rather than by the last run alone. A strategy that invokes
    its tool once per population reports several runs; deriving the environment
    class from all of them (and requiring agreement) is consistent with how the
    perf check scopes the same asset's metrics, and avoids attributing a
    baseline to whichever run happened to run last.

    Blessed-baseline metadata is an annotation rather than a result, so these
    failures skip the annotation instead of failing the materialization:

    - ``TypeError``: the output type carries no run metadata (convert, LD, roar).
    - ``MissingRunMetadataError``: no sidecar was written for the named runs.
    - ``AmbiguousRunMetadataError``: the asset's own runs disagree on environment
      class, so no single class is correct. Skipping attaches no baseline
      rather than the wrong machine's; the perf check recomputes the class at
      check time and surfaces a disagreement there.
    - ``FileNotFoundError``: retained for parity with the previous named-run path
      (the selection converts a missing sidecar into ``MissingRunMetadataError``
      when run ids are named, but the reader itself can still raise it).
    """
    try:
        records = select_run_metadata_records(
            run_metadata_accessor(reader),
            run_ids=tool_run_ids,
            output_path=output_path,
        )
        return EnvironmentClass.from_agreed_records(records, output_path=output_path)
    except (
        TypeError,
        FileNotFoundError,
        MissingRunMetadataError,
        AmbiguousRunMetadataError,
    ):
        return None


def _run_tool_asset(
    context: AssetExecutionContext,
    empiroar_tool: EmpiroarToolResource,
    output_addressing: OutputAddressing,
    baseline_registry: DeltaBaselineRegistry,
    dataset_registry: DatasetRegistryResource,
    *,
    expanded: ExpandedToolAsset,
    output_spec: OutputSpec,
    case_name: str,
    labels: Mapping[str, str],
    case_datasets: Mapping[str, DatasetRef | str],
    strategy: InvocationStrategy,
    config_builders: ConfigBuilderRegistry | None = None,
    readers: Mapping[str, ReaderFactory] | None = None,
    **upstream_inputs: OutputReader,
) -> OutputHandle:
    logger = get_logger(__name__)
    asset_key_str = "/".join(context.asset_key.path)
    output_dir = output_addressing.allocate(asset_key_str, context.run.run_id)
    resolved_config = {
        **dict(expanded.tool_execution.config),
        "axis_values": dict(expanded.axis_values),
    }
    resolved_inputs = dict(expanded.tool_execution.inputs)

    for input_name in expanded.upstream_keys:
        upstream = upstream_inputs.get(input_name)
        if upstream is not None:
            resolved_inputs[input_name] = upstream.output_path

    annotated, dataset_paths = dataset_registry.annotate_tool_execution(
        ToolExecution(
            tool=expanded.tool,
            inputs=resolved_inputs,
            emits=expanded.tool_execution.emits,
            strategy=expanded.tool_execution.strategy,
            config=resolved_config,
        ),
        dict(case_datasets),
    )

    for input_name, path in dataset_paths.items():
        resolved_inputs[input_name] = path
    _assert_inputs_resolved(resolved_inputs, tool=expanded.tool)

    exe = ToolExecution(
        tool=expanded.tool,
        inputs=resolved_inputs,
        emits=expanded.tool_execution.emits,
        strategy=expanded.tool_execution.strategy,
        config=resolved_config,
        datasets_used=annotated.datasets_used,
    )
    logger.debug(
        f"Resolved inputs for {expanded.tool}:\n {json.dumps(resolved_inputs, indent=2)}"
    )

    run_ref = empiroar_tool.run(
        exe, output_dir, strategy, context, config_builders=config_builders
    )
    code_version = run_ref.code_version
    case_id = canonical_case_id(case_name, labels) or expanded.tool
    handle = OutputHandle(
        root_dir=run_ref.output_path,
        output_type=output_spec.effective_output_type(),
        run_id=context.run.run_id,
        # The Dagster run id above identifies the materialization; these identify
        # the empiroar runs inside it, which is what names a metadata sidecar. A
        # strategy that invokes its tool once per population reports several, and
        # the asset's metrics have to account for all of them.
        tool_run_ids=run_ref.tool_run_ids,
        tool=run_ref.tool,
        case_id=case_id,
        commit=code_version.commit,
        tool_version=code_version.tool_version,
        build_profile=code_version.build_profile,
        feature_flags=code_version.feature_flags,
        target_arch=code_version.target_arch,
        invocation_mechanism=code_version.invocation_mechanism,
    )

    # The tool just reported every run it performed (``tool_run_ids``), so the
    # sidecars are selected by those ids and required to agree on environment
    # class -- the multi-call-aware form of the agreement path, consistent with
    # how the perf check scopes this asset's metrics. A strategy that invokes
    # its tool once per population reports several runs, and the baseline must
    # not be attributed to whichever happened to run last. See
    # ``_env_class_for_tool_runs`` for the tolerated-failure contract; an
    # annotation that cannot be derived is skipped rather than letting the
    # materialization fail over baseline metadata.
    reader = get_reader(
        output_spec.effective_output_type(),
        handle.root_dir,
        readers=readers or DEFAULT_READERS,
    )
    env_class: EnvironmentClass | None = _env_class_for_tool_runs(
        reader,
        tool_run_ids=run_ref.tool_run_ids,
        output_path=handle.root_dir,
    )

    if env_class is not None:
        context.add_output_metadata(
            dict(
                blessed_baseline_metadata(
                    baseline_registry,
                    asset_key=context.asset_key,
                    env_class=env_class,
                    build_profile=code_version.build_profile,
                )
            )
        )

    return handle
