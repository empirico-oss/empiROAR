"""Output-type default check policy (Python-only registry)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from empiroar.testkit.core.checks.base import Check, CheckModel
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.checks.parquet import (
    ParquetBytesIdentical,
    ParquetTableCompare,
)
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.interfaces import BaselineKind
from empiroar.testkit.core.primitives import (
    CheckKind,
    CheckSpec,
    ExpandedTestCase,
    OutputSpec,
    ToolExecution,
)

DEFAULT_CHECK_TYPES: dict[str, type[Check]] = {
    "PValueConcordance": PValueConcordance,
    "PerfVsBaseline": PerfVsBaseline,
    "ParquetTableCompare": ParquetTableCompare,
    "ParquetBytesIdentical": ParquetBytesIdentical,
}


@dataclass(frozen=True, slots=True)
class DefaultCheckPolicy:
    """Declarative default check entry for an output type."""

    check_type: str
    params: Mapping[str, Any] = field(default_factory=dict)
    baseline_kind: BaselineKind = "correctness"
    compare_to_baseline: bool = True
    kind: CheckKind = "assessment"


OUTPUT_TYPE_DEFAULT_POLICIES: dict[str, tuple[DefaultCheckPolicy, ...]] = {
    "gwas_results": (
        DefaultCheckPolicy(
            check_type="PValueConcordance",
            params={"rtol": 1e-3, "atol": 1e-6, "name": "pvalues_align"},
            baseline_kind="correctness",
            compare_to_baseline=True,
        ),
        DefaultCheckPolicy(
            check_type="PerfVsBaseline",
            params={"name": "perf_within_baseline"},
            baseline_kind="performance",
            compare_to_baseline=True,
        ),
    ),
    "loco_offsets": (
        DefaultCheckPolicy(
            check_type="PerfVsBaseline",
            params={"name": "perf_within_baseline"},
            baseline_kind="performance",
            compare_to_baseline=True,
        ),
    ),
    "meta_results": (
        DefaultCheckPolicy(
            check_type="PValueConcordance",
            params={"rtol": 1e-3, "atol": 1e-6, "name": "pvalues_align"},
            baseline_kind="correctness",
            compare_to_baseline=True,
        ),
        DefaultCheckPolicy(
            check_type="PerfVsBaseline",
            params={"name": "perf_within_baseline"},
            baseline_kind="performance",
            compare_to_baseline=True,
        ),
    ),
    # pheno-assoc emits a typed run-metadata sidecar (PhenoAssocResults), so
    # both a correctness (parquet table/row-count) comparison and a
    # perf-vs-baseline check over duration/memory are auto-attached.
    "pheno_assoc_results": (
        DefaultCheckPolicy(
            check_type="ParquetTableCompare",
            params={"name": "parquet_tables_match"},
            baseline_kind="correctness",
            compare_to_baseline=True,
        ),
        DefaultCheckPolicy(
            check_type="PerfVsBaseline",
            params={"name": "perf_within_baseline"},
            baseline_kind="performance",
            compare_to_baseline=True,
        ),
    ),
}


def build_check_instance(
    check_type: str,
    params: Mapping[str, Any],
    checks: Mapping[str, type[Check]] | None = None,
) -> Check:
    """Construct a check instance from a registered type name and params.

    ``checks`` is the build-scoped check-type mapping (``plugins.checks``).
    """
    resolved_checks = checks or DEFAULT_CHECK_TYPES
    if check_type not in resolved_checks:
        known = ", ".join(sorted(resolved_checks))
        msg = f"unknown check type {check_type!r}; known: {known}"
        raise ValueError(msg)
    return resolved_checks[check_type](**dict(params))


def serialize_check_params(check: Check) -> dict[str, Any]:
    """Serialize a check instance to YAML ``CheckConfig.params``."""
    if isinstance(check, CheckModel):
        return check.params_for_config()
    msg = f"check type {type(check).__name__} does not support config serialization"
    raise TypeError(msg)


def resolve_default_check_specs(
    output_spec: OutputSpec,
    checks: Mapping[str, type[Check]] | None = None,
) -> tuple[CheckSpec, ...]:
    """Return default assessment checks for an emit's output type."""
    output_type = output_spec.effective_output_type()
    policies = OUTPUT_TYPE_DEFAULT_POLICIES.get(output_type, ())
    specs: list[CheckSpec] = []
    for policy in policies:
        params = dict(policy.params)
        params.setdefault("output_key", output_spec.name)
        check = build_check_instance(policy.check_type, params, checks=checks)
        if not check.applies_to(output_type):
            msg = (
                f"default check {policy.check_type!r} does not apply to output type "
                f"{output_type!r}"
            )
            raise ValueError(msg)
        specs.append(
            CheckSpec(
                name=check.name,
                check=check,
                kind=policy.kind,
                primary_output=output_spec.name,
                compare_to_baseline=policy.compare_to_baseline,
                baseline_kind=policy.baseline_kind,
            )
        )
    return tuple(specs)


def effective_checks(
    expanded: ExpandedTestCase,
    tool_execution: ToolExecution,
    checks: Mapping[str, type[Check]] | None = None,
) -> tuple[CheckSpec, ...]:
    """Match configured checks to a tool and merge applicable defaults."""
    primary_output = tool_execution.primary_output_spec()
    configured = [
        spec
        for spec in expanded.checks
        if tool_execution.emits_output(spec.primary_output)
    ]
    configured_names = {spec.name for spec in configured}
    merged = list(configured)
    for default in resolve_default_check_specs(primary_output, checks=checks):
        if default.name not in configured_names:
            merged.append(default)
    return tuple(merged)
