"""Dagster wrappers over core check logic."""

import inspect
import json
import logging
from collections.abc import Callable, Mapping

import dagster as dg
from dagster import AssetCheckExecutionContext, AssetExecutionContext

from empiroar.testkit.core.checks.base import Check, CheckContext, OutputReader
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.interfaces import (
    BaselineRecord,
    CheckResultRecord,
    MetricRecord,
    OutputHandle,
)
from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.logs import (
    clear_override_logger,
    get_logger,
    set_override_logger,
)
from empiroar.testkit.core.primitives import CheckSpec, resolved_output_key
from empiroar.testkit.core.readers import DEFAULT_READERS, ReaderFactory, get_reader
from empiroar.testkit.core.run_metadata import (
    MissingRunMetadataError,
    run_metadata_accessor,
    select_run_metadata_records,
)
from empiroar.testkit.core.value_objects import CheckResult, CodeVersion
from empiroar.testkit.dagster.baseline import DeltaBaselineRegistry
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.resources import EmpiroarToolResource

BASELINE_REF_METADATA_KEY = "baseline_ref"
BLESSED_CORRECTNESS_BASELINE_KEY = "blessed_correctness_baseline"
BLESSED_PERFORMANCE_BASELINE_KEY = "blessed_performance_baseline"


def check_result_to_asset_check(
    result: CheckResult,
    *,
    check_name: str,
    asset_key: dg.AssetKey,
) -> dg.AssetCheckResult:
    metadata = _check_result_metadata(result)
    if result.assessment == "skip":
        return dg.AssetCheckResult(
            passed=True,
            check_name=check_name,
            asset_key=asset_key,
            metadata=metadata,
            severity=dg.AssetCheckSeverity.WARN,
            description=result.skip_reason or "skipped",
        )

    passed = result.assessment == "success"
    severity = dg.AssetCheckSeverity.ERROR if not passed else dg.AssetCheckSeverity.WARN
    description = None
    if not passed:
        description = _failure_description(result)
    elif result.details.get("perf_warnings"):
        severity = dg.AssetCheckSeverity.WARN
        description = "; ".join(result.details["perf_warnings"])

    return dg.AssetCheckResult(
        passed=passed,
        check_name=check_name,
        asset_key=asset_key,
        metadata=metadata,
        severity=severity,
        description=description,
    )


def assessment_check(
    spec: CheckSpec,
    asset_key: dg.AssetKey | str,
    *,
    primary_output_type: str,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
    consumed_outputs: Mapping[str, tuple[dg.AssetKey, str]] | None = None,
) -> dg.AssetChecksDefinition:
    """Build a Dagster asset check from a core ``CheckSpec``.
    The resulting asset check will be attached to the given asset key, and will execute the check defined in the CheckSpec.
    They can be use to block downstream assets if the check fails, or just to produce a warning or metrics / metadata.
    Asset checks will appear in Dagster's asset execution graph for a run as a separate node with its own pass/fail state.

    Args:
        spec: The core ``CheckSpec`` to build a Dagster asset check from.
        asset_key: The asset key to attach the check to.
        primary_output_type: Effective output type for the primary emit (reader selection).
        consumed_outputs: Peer emit names mapped to ``(asset_key, output_type)`` for
            ``also_consumes`` wiring.

    Returns:
        A Dagster asset check definition.
    """
    resolved_key = dg.AssetKey.from_coercible(asset_key)
    peer_specs = list((consumed_outputs or {}).items())
    additional_ins: dict[str, dg.AssetIn] = {
        emit_name: dg.AssetIn(
            key=peer_key,
            metadata={"output_type": output_type},
        )
        for emit_name, (peer_key, output_type) in peer_specs
    }
    check_fn = _build_assessment_check_callable(
        spec=spec,
        resolved_key=resolved_key,
        primary_output_type=primary_output_type,
        readers=readers,
        peer_names=tuple(name for name, _ in peer_specs),
    )
    return dg.asset_check(
        asset=resolved_key,
        name=spec.name,
        blocking=spec.blocking,
        additional_ins=additional_ins or None,
    )(check_fn)


def _build_assessment_check_callable(
    *,
    spec: CheckSpec,
    resolved_key: dg.AssetKey,
    primary_output_type: str,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
    peer_names: tuple[str, ...],
) -> Callable[..., dg.AssetCheckResult]:
    """Build the compute function passed to ``@asset_check``.

    Checks may declare ``also_consumes`` peer emits; each peer becomes an
    ``additional_ins`` entry on the asset check whose *input name* is the emit
    name (for example ``loco_offsets``). Dagster validates that every
    ``additional_ins`` key appears as a parameter on the decorated function
    (see ``_build_asset_check_named_ins`` in Dagster's ``asset_check``
    decorator). Those names are not known until the ``CheckSpec`` is expanded,
    so we cannot write a single static function signature.

    The implementation therefore accepts peer readers via ``**peer_outputs``,
    then patches ``__signature__`` so ``inspect.signature`` reports one named
    parameter per peer. Dagster uses that signature when wiring inputs; at
    execution time peer values are passed as keyword arguments and collected in
    ``peer_outputs``.

    Args:
        spec: Check configuration (name, check instance, baseline policy, etc.)
            bound into the returned callable.
        resolved_key: Asset key the check is attached to; passed through to
            ``_execute_assessment`` for result metadata and baseline lookup.
        primary_output_type: Effective output type for the primary emit, used
            when loading the primary ``OutputReader`` and baseline.
        peer_names: Emit names from ``also_consumes`` that become both
            ``additional_ins`` keys on the asset check and named parameters on
            the patched signature.

    Returns:
        A callable suitable for ``@asset_check``: Dagster resources and the
        primary asset input as explicit parameters, peer emits as dynamically
        named parameters (via ``__signature__``), returning an
        ``AssetCheckResult``.
    """

    def _assessment_check(
        context: AssetCheckExecutionContext,
        empiroar_tool: EmpiroarToolResource,
        baseline_registry: DeltaBaselineRegistry,
        history_store: DeltaHistoryStore,
        primary: OutputReader,
        **peer_outputs: OutputReader,
    ) -> dg.AssetCheckResult:
        return _execute_assessment(
            context,
            empiroar_tool,
            baseline_registry=baseline_registry,
            history_store=history_store,
            primary=primary,
            spec=spec,
            asset_key=resolved_key,
            primary_output_type=primary_output_type,
            readers=readers,
            peer_outputs=peer_outputs,
        )

    params: list[inspect.Parameter] = [
        inspect.Parameter(
            "context",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=AssetCheckExecutionContext,
        ),
        inspect.Parameter(
            "empiroar_tool",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=EmpiroarToolResource,
        ),
        inspect.Parameter(
            "baseline_registry",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=DeltaBaselineRegistry,
        ),
        inspect.Parameter(
            "history_store",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=DeltaHistoryStore,
        ),
        inspect.Parameter(
            "primary",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            annotation=OutputReader,
        ),
        *(
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=OutputReader,
            )
            for name in peer_names
        ),
    ]
    setattr(_assessment_check, "__signature__", inspect.Signature(params))
    _assessment_check.__name__ = f"{spec.name}_check"
    return _assessment_check


def _execute_assessment(
    context: AssetCheckExecutionContext,
    empiroar_tool: EmpiroarToolResource,
    *,
    baseline_registry: DeltaBaselineRegistry,
    history_store: DeltaHistoryStore,
    primary: OutputHandle | OutputReader,
    spec: CheckSpec,
    asset_key: dg.AssetKey,
    primary_output_type: str,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
    peer_outputs: Mapping[str, OutputReader] | None = None,
) -> dg.AssetCheckResult:
    current = _primary_reader(primary, primary_output_type, readers)
    code_version = empiroar_tool.code_version()
    env_class = _env_class_from_reader(current)
    baseline_record = _resolve_baseline_record(
        baseline_registry,
        asset_key=asset_key,
        env_class=env_class,
        build_profile=code_version.build_profile,
        spec=spec,
    )
    baseline = _load_baseline_reader(baseline_record, primary_output_type, readers)
    check = _bind_baseline_provenance(spec.check, baseline_record)
    outputs = _build_check_outputs(
        spec,
        primary=current,
        peer_outputs=peer_outputs or {},
    )
    check_ctx = CheckContext(
        outputs=outputs,
        baseline=baseline,
        code_version=code_version,
        env_class=env_class,
    )
    if not isinstance(check, Check):
        raise TypeError(f"expected Check instance, got {type(check).__name__}")
    dagster_log = getattr(context, "log", None)
    if dagster_log is not None:
        logger = set_override_logger(dagster_log)
    else:
        logger = get_logger(__name__)
    try:
        _log_check_execution_debug(
            logger,
            check_name=spec.name,
            output_keys=sorted(outputs),
            code_version=code_version,
            env_class=env_class,
            baseline_exists=baseline is not None,
        )
        result = check.evaluate(check_ctx)
    finally:
        if dagster_log is not None:
            clear_override_logger()
    history_store.record_check(
        _check_result_record(
            context,
            result,
            spec=spec,
            asset_key=asset_key,
            baseline_record=baseline_record,
        )
    )
    return check_result_to_asset_check(
        result,
        check_name=spec.name,
        asset_key=asset_key,
    )


def _log_check_execution_debug(
    logger: logging.Logger,
    *,
    check_name: str,
    output_keys: list[str],
    code_version: CodeVersion,
    env_class: EnvironmentClass,
    baseline_exists: bool,
) -> None:
    logger.debug(
        "Executing check %r: output_keys=%s, code_version=%s, env_class=%s, "
        "baseline_exists=%s",
        check_name,
        output_keys,
        _code_version_summary(code_version),
        env_class.name,
        baseline_exists,
    )


def _code_version_summary(code_version: CodeVersion) -> str:
    return (
        f"commit={code_version.commit!r}, "
        f"tool_version={code_version.tool_version!r}, "
        f"build_profile={code_version.build_profile!r}, "
        f"invocation_mechanism={code_version.invocation_mechanism!r}"
    )


def _build_check_outputs(
    spec: CheckSpec,
    *,
    primary: OutputReader,
    peer_outputs: Mapping[str, OutputReader],
) -> dict[str, OutputReader]:
    outputs: dict[str, OutputReader] = {
        spec.primary_output: primary,
        **dict(peer_outputs),
    }
    output_key = resolved_output_key(spec.check, spec.primary_output)
    if output_key not in outputs:
        msg = (
            f"check {spec.name!r} output_key {output_key!r} is not available in "
            f"loaded outputs {sorted(outputs)}"
        )
        raise ValueError(msg)
    return outputs


def _primary_reader(
    primary: OutputHandle | OutputReader,
    output_type: str,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
) -> OutputReader:
    if isinstance(primary, OutputHandle):
        return get_reader(output_type, primary.root_dir, readers)
    return primary


def _env_class_from_reader(reader: OutputReader) -> EnvironmentClass:
    """Environment class for baseline lookup, or the ``local`` default.

    Check readers use the materialization's tool-runs marker to select their
    sidecars before requiring the selected records to agree. Only two failures
    are tolerable here:

    - ``TypeError``: the output type carries no machine info at all (convert,
      LD, roar). Those outputs simply have no environment class, and a default
      keeps their non-perf checks runnable.
    - ``MissingRunMetadataError``: no sidecar was written, so there is nothing
      to disagree about and nothing to misattribute.

    ``AmbiguousRunMetadataError`` deliberately propagates. Substituting a
    default when sidecars disagree would silently select a baseline recorded
    for a different machine, which is the misattribution this path exists to
    prevent.
    """
    try:
        records = select_run_metadata_records(
            run_metadata_accessor(reader),
            output_path=reader.output_path,
        )
        return EnvironmentClass.from_agreed_records(
            records,
            output_path=reader.output_path,
        )
    except (TypeError, MissingRunMetadataError):
        return EnvironmentClass(name="local")


def _bind_baseline_provenance(
    check: Check, baseline_record: BaselineRecord | None
) -> Check:
    if baseline_record is None:
        return check
    if not isinstance(check, PerfVsBaseline):
        return check
    if (
        check.baseline_env_class is not None
        and check.baseline_build_profile is not None
        and check.baseline_invocation_mechanism is not None
    ):
        return check
    return PerfVsBaseline(
        criteria=check.criteria,
        severity=check.severity,
        output_key=check.output_key,
        name=check.name,
        baseline_env_class=check.baseline_env_class
        or EnvironmentClass.from_name(baseline_record.env_class),
        baseline_build_profile=check.baseline_build_profile
        or baseline_record.build_profile,
        baseline_invocation_mechanism=check.baseline_invocation_mechanism
        or baseline_record.invocation_mechanism,
    )


def blessed_baseline_metadata(
    baseline_registry: DeltaBaselineRegistry,
    *,
    asset_key: dg.AssetKey | str,
    env_class: EnvironmentClass,
    build_profile: str,
) -> Mapping[str, dg.MetadataValue]:
    resolved_key = dg.AssetKey.from_coercible(asset_key)
    asset_key_str = "/".join(resolved_key.path)
    metadata: dict[str, dg.MetadataValue] = {}
    for kind, metadata_key in (
        ("correctness", BLESSED_CORRECTNESS_BASELINE_KEY),
        ("performance", BLESSED_PERFORMANCE_BASELINE_KEY),
    ):
        record = baseline_registry.resolve(
            asset_key=asset_key_str,
            env_class=env_class.name,
            build_profile=build_profile,
            kind=kind,  # type: ignore[arg-type]
        )
        if record is None:
            continue
        metadata[metadata_key] = dg.MetadataValue.text(
            json.dumps(
                {
                    "blessed_run_id": record.blessed_run_id,
                    "output_handle": record.output_handle,
                    "env_class": record.env_class,
                    "build_profile": record.build_profile,
                    "kind": record.kind,
                    "promoted_at": record.promoted_at,
                },
                sort_keys=True,
            )
        )
    return metadata


def _resolve_baseline_record(
    baseline_registry: DeltaBaselineRegistry,
    *,
    asset_key: dg.AssetKey,
    env_class: EnvironmentClass,
    build_profile: str,
    spec: CheckSpec,
) -> BaselineRecord | None:
    if not spec.compare_to_baseline:
        return None
    return baseline_registry.resolve(
        asset_key="/".join(asset_key.path),
        env_class=env_class.name,
        build_profile=build_profile,
        kind=spec.baseline_kind,
    )


def _load_baseline_reader(
    baseline_record: BaselineRecord | None,
    output_type: str,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
) -> OutputReader | None:
    if baseline_record is None:
        return None
    return get_reader(output_type, baseline_record.output_handle, readers)


def _check_result_record(
    context: AssetCheckExecutionContext | AssetExecutionContext,
    result: CheckResult,
    *,
    spec: CheckSpec,
    asset_key: dg.AssetKey,
    baseline_record: BaselineRecord | None,
) -> CheckResultRecord:
    baseline_ref = None
    if baseline_record is not None:
        baseline_ref = {
            "asset_key": baseline_record.asset_key,
            "blessed_run_id": baseline_record.blessed_run_id,
            "output_handle": baseline_record.output_handle,
            "kind": baseline_record.kind,
        }
    run_id = context.run.run_id
    asset_key_str = "/".join(asset_key.path)
    metric_records = tuple(
        MetricRecord(
            run_id=run_id,
            asset_key=asset_key_str,
            name=metric.name,
            value=metric.value,
            unit=metric.unit or "",
            source=metric.source or "check",
            direction=metric.direction or "",
        )
        for metric in result.metrics
    )
    return CheckResultRecord(
        run_id=run_id,
        check_key=spec.name,
        asset_key=asset_key_str,
        assessment=result.assessment,
        skip_reason=result.skip_reason,
        metric_names=tuple(metric.name for metric in result.metrics),
        artifact_names=tuple(result.artifacts),
        baseline_ref=baseline_ref,
        metrics=metric_records,
    )


def _check_result_metadata(result: CheckResult) -> Mapping[str, dg.MetadataValue]:
    metadata: dict[str, dg.MetadataValue] = {}
    for metric in result.metrics:
        metadata[metric.name] = dg.MetadataValue.float(metric.value)
    if result.baseline_ref is not None:
        metadata[BASELINE_REF_METADATA_KEY] = dg.MetadataValue.text(result.baseline_ref)
    if result.skip_reason is not None:
        metadata["skip_reason"] = dg.MetadataValue.text(result.skip_reason)
    if result.assessment is not None:
        metadata["assessment"] = dg.MetadataValue.text(result.assessment)
    return metadata


def _failure_description(result: CheckResult) -> str:
    if result.details:
        return json.dumps(result.details, sort_keys=True, default=str)
    return "check failed"


def artifact_asset(
    spec: CheckSpec,
    asset_key: dg.AssetKey | str,
    *,
    primary_output_type: str,
    consumed_output_types: Mapping[str, str] | None = None,
) -> dg.AssetsDefinition:
    resolved_key = dg.AssetKey.from_coercible(asset_key)
    artifact_key = dg.AssetKey([*resolved_key.path, spec.name])
    consumed = consumed_output_types or {}
    ins: dict[str, dg.AssetIn] = {
        "primary": dg.AssetIn(
            key=resolved_key,
            metadata={"output_type": primary_output_type},
        ),
    }
    for input_name, output_type in consumed.items():
        ins[input_name] = dg.AssetIn(metadata={"output_type": output_type})

    @dg.asset(
        key=artifact_key,
        ins=ins,
        io_manager_key="output_io",
        compute_kind="testkit",
    )
    def _artifact_asset(
        context: dg.AssetExecutionContext,
        empiroar_tool: EmpiroarToolResource,
        history_store: DeltaHistoryStore,
        primary: OutputHandle,
    ) -> OutputHandle:
        return _execute_artifact(
            context,
            empiroar_tool,
            history_store=history_store,
            primary=primary,
            spec=spec,
            asset_key=artifact_key,
            primary_output_type=primary_output_type,
        )

    return _artifact_asset


def _execute_artifact(
    context: dg.AssetExecutionContext,
    empiroar_tool: EmpiroarToolResource,
    *,
    history_store: DeltaHistoryStore,
    primary: OutputHandle,
    spec: CheckSpec,
    asset_key: dg.AssetKey,
    primary_output_type: str,
) -> OutputHandle:
    current = _primary_reader(primary, primary_output_type)
    code_version = empiroar_tool.code_version()
    env_class = EnvironmentClass()
    check_ctx = CheckContext(
        outputs={spec.primary_output: current},
        baseline=None,
        code_version=code_version,
        env_class=env_class,
    )
    check = spec.check
    if not isinstance(check, Check):
        raise TypeError(f"expected Check instance, got {type(check).__name__}")
    result = check.evaluate(check_ctx)
    history_store.record_check(
        _check_result_record(
            context,
            result,
            spec=spec,
            asset_key=asset_key,
            baseline_record=None,
        )
    )
    artifact_root = to_upath(primary.root_dir) / "artifacts" / spec.name
    artifact_root.mkdir(parents=True, exist_ok=True)
    artifact_dir = str(artifact_root)
    summary_path = artifact_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "assessment": result.assessment,
                "metrics": [metric.name for metric in result.metrics],
                "artifacts": list(result.artifacts),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return OutputHandle(
        root_dir=str(artifact_dir),
        output_type="artifact",
        run_id=context.run.run_id,
        tool="artifact",
        case_id=primary.case_id,
        commit=code_version.commit,
        tool_version=code_version.tool_version,
        build_profile=code_version.build_profile,
        feature_flags=code_version.feature_flags,
        target_arch=code_version.target_arch,
        invocation_mechanism=code_version.invocation_mechanism,
    )
