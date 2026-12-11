"""Performance checks over empiroar run metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

from empiroar.results import (
    GwasResults,
    LdClumpResults,
    LdPairsResults,
    MetaResults,
    PhenoAssocResults,
    WgrResults,
)
from empiroar.results.records.metadata import (
    GwasRunMetadata,
    LdClumpRunMetadata,
    LdReportRunMetadata,
    MetaRunMetadata,
    PhenoAssocRunMetadata,
    WgrRunMetadata,
)
from pydantic import Field

from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.checks.base import CheckContext, CheckModel, OutputReader
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.run_metadata import (
    AmbiguousRunMetadataError,
    MissingRunMetadataError,
    RunMetadataError,
    select_run_metadata_records,
)
from empiroar.testkit.core.run_metrics import (
    AggregatedRunMetrics,
    aggregate_run_metrics,
)
from empiroar.testkit.core.value_objects import CheckResult, Metric

Severity = Literal["error", "warn"]
RunMetadata = (
    GwasRunMetadata
    | WgrRunMetadata
    | MetaRunMetadata
    | PhenoAssocRunMetadata
    | LdClumpRunMetadata
    | LdReportRunMetadata
)

DEFAULT_TOLERANCE = 0.15
DURATION_FLOOR_SECONDS = 10.0
MEMORY_FLOOR_GIB = 3.0
SMALL_VALUE_TOLERANCE = 0.50

RELEASE_BUILD_PROFILES = frozenset({"release", "production"})
DEV_BUILD_PROFILES = frozenset({"dev", "debug"})

DEFAULT_OUTPUT_KEY = "gwas_results"
PERF_OUTPUT_TYPES = frozenset(
    {
        "gwas_results",
        "loco_offsets",
        "meta_results",
        "pheno_assoc_results",
        "ld_clump",
        "ld_pairs",
    }
)
DEFAULT_RELEASE_METRICS = ("duration_seconds", "mem_resident_max_gib")
DEFAULT_DEV_METRICS = ("duration_seconds",)


@dataclass(frozen=True, slots=True)
class MetricCriterion:
    max_ratio: float = 1.0 + DEFAULT_TOLERANCE

    def effective_max_ratio(self, *, metric_name: str, baseline_value: float) -> float:
        ratio = self.max_ratio
        if metric_name.endswith("_seconds") and baseline_value < DURATION_FLOOR_SECONDS:
            ratio = max(ratio, 1.0 + SMALL_VALUE_TOLERANCE)
        if "gib" in metric_name and baseline_value < MEMORY_FLOOR_GIB:
            ratio = max(ratio, 1.0 + SMALL_VALUE_TOLERANCE)
        return ratio


MetricCriteria = Mapping[str, MetricCriterion]


def default_metric_criteria() -> dict[str, MetricCriterion]:
    return {
        "duration_seconds": MetricCriterion(max_ratio=1.0 + DEFAULT_TOLERANCE),
        "mem_resident_max_gib": MetricCriterion(max_ratio=1.0 + DEFAULT_TOLERANCE),
    }


def severity_for_build_profile(build_profile: str) -> Severity:
    normalized = build_profile.lower()
    if normalized in RELEASE_BUILD_PROFILES:
        return "error"
    return "warn"


def metrics_for_build_profile(build_profile: str) -> tuple[str, ...]:
    normalized = build_profile.lower()
    if normalized in DEV_BUILD_PROFILES:
        return DEFAULT_DEV_METRICS
    return DEFAULT_RELEASE_METRICS


class PerfVsBaseline(CheckModel):
    criteria: MetricCriteria = Field(default_factory=default_metric_criteria)
    severity: Severity | None = None
    output_key: str = DEFAULT_OUTPUT_KEY
    name: str = "perf_within_baseline"
    baseline_env_class: EnvironmentClass | None = None
    baseline_build_profile: str | None = None
    baseline_invocation_mechanism: str | None = None

    def applies_to(self, output_type: str) -> bool:
        return output_type in PERF_OUTPUT_TYPES

    def params_for_config(self) -> dict[str, str | None]:
        return {
            "output_key": self.output_key,
            "name": self.name,
            "severity": self.severity,
        }

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        if ctx.baseline is None:
            return CheckResult.skip(skip_reason="no baseline")

        current_reader = ctx.outputs.get(self.output_key)
        if current_reader is None:
            return CheckResult.fail(
                details={"error": f"missing output key {self.output_key!r}"},
            )

        scope_skip = self._scope_skip_reason(ctx, ctx.baseline)
        if scope_skip is not None:
            return CheckResult.skip(
                skip_reason=scope_skip,
            )

        try:
            current_metrics = _aggregated_metrics(current_reader)
            baseline_metrics = _aggregated_metrics(ctx.baseline)
        except (RunMetadataError, ValueError) as exc:
            # ``RunMetadataError`` is not a ``ValueError`` by design, so it must
            # be named here; ambiguity is a fail, and the message says why.
            return CheckResult.fail(
                details={"error": str(exc)},
            )

        if current_metrics is None or baseline_metrics is None:
            return CheckResult.skip(
                skip_reason="no run metadata to compare",
            )

        if current_metrics.record_count != baseline_metrics.record_count:
            # Summed durations only mean the same thing over the same number of
            # calls. A changed call count (a population added to the axis, say)
            # makes the two figures incomparable, and comparing them anyway would
            # report a regression that is really a change of denominator.
            return CheckResult.skip(
                skip_reason=(
                    f"tool-call count changed: current aggregated "
                    f"{current_metrics.record_count} runs, baseline "
                    f"{baseline_metrics.record_count}; summed metrics are not "
                    f"comparable"
                ),
            )

        severity = self.severity or severity_for_build_profile(
            ctx.code_version.build_profile
        )
        metric_names = metrics_for_build_profile(ctx.code_version.build_profile)

        regressions: list[str] = []
        metrics: list[Metric] = []
        for metric_name in metric_names:
            baseline_value = _metric_value(baseline_metrics, metric_name)
            current_value = _metric_value(current_metrics, metric_name)
            if baseline_value is None or current_value is None:
                continue

            criterion = self.criteria.get(
                metric_name,
                MetricCriterion(max_ratio=1.0 + DEFAULT_TOLERANCE),
            )
            delta_ratio = current_value / baseline_value if baseline_value > 0 else 0.0
            metrics.append(
                Metric(
                    name=f"{metric_name}_ratio",
                    value=delta_ratio,
                    unit="ratio",
                    source="perf_vs_baseline",
                    direction="lower_is_better",
                )
            )
            metrics.append(
                Metric(
                    name=metric_name,
                    value=current_value,
                    unit="s" if metric_name.endswith("_seconds") else "GiB",
                    source="run_metadata",
                    direction="lower_is_better",
                )
            )

            if current_value <= baseline_value:
                continue

            max_ratio = criterion.effective_max_ratio(
                metric_name=metric_name,
                baseline_value=baseline_value,
            )
            if delta_ratio > max_ratio:
                pct = (delta_ratio - 1.0) * 100.0
                regressions.append(
                    f"{metric_name}: {current_value:.4f} exceeds baseline "
                    f"{baseline_value:.4f} by {pct:.1f}% "
                    f"(max ratio {max_ratio:.2f})"
                )

        baseline_ref = str(to_upath(ctx.baseline.output_path))
        if not regressions:
            return CheckResult.success(
                metrics=tuple(metrics),
                consumed=(self.output_key,),
                baseline_ref=baseline_ref,
            )

        if severity == "warn":
            return CheckResult.success(
                metrics=tuple(metrics),
                consumed=(self.output_key,),
                baseline_ref=baseline_ref,
                details={"perf_warnings": regressions},
            )

        return CheckResult.fail(
            metrics=tuple(metrics),
            consumed=(self.output_key,),
            baseline_ref=baseline_ref,
            details={"perf_regressions": regressions},
        )

    def _scope_skip_reason(
        self,
        ctx: CheckContext,
        baseline_reader: OutputReader,
    ) -> str | None:
        try:
            baseline_records = _run_metadata_records(baseline_reader)
            baseline_env = self.baseline_env_class
            if baseline_env is None:
                # Agreement is required only among the runs this materialization
                # performed, not among every sidecar sharing the directory.
                baseline_env = EnvironmentClass.from_agreed_records(
                    baseline_records,
                    output_path=baseline_reader.output_path,
                )
        except AmbiguousRunMetadataError as exc:
            # Surface the ambiguity itself; a generic "unavailable" skip would
            # hide that the baseline directory holds several runs. Listed first
            # so the sibling ``MissingRunMetadataError`` clause cannot shadow it.
            return str(exc)
        except (MissingRunMetadataError, ValueError):
            # A baseline with no sidecar, or a reader that carries no run
            # metadata, is genuinely out of scope rather than misreported.
            return "baseline metadata unavailable for perf scope"

        if baseline_env.name != ctx.env_class.name:
            return (
                f"env_class mismatch: current={ctx.env_class.name!r}, "
                f"baseline={baseline_env.name!r}"
            )

        expected_build_profile = (
            self.baseline_build_profile or ctx.code_version.build_profile
        )
        if expected_build_profile != ctx.code_version.build_profile:
            return (
                f"build_profile mismatch: current={ctx.code_version.build_profile!r}, "
                f"expected={expected_build_profile!r}"
            )

        expected_mechanism = (
            self.baseline_invocation_mechanism or ctx.code_version.invocation_mechanism
        )
        if expected_mechanism != ctx.code_version.invocation_mechanism:
            return (
                "invocation_mechanism mismatch: "
                f"current={ctx.code_version.invocation_mechanism!r}, "
                f"expected={expected_mechanism!r}"
            )

        if not ctx.env_class.matches_gating_scope(
            env_class=baseline_env.name,
            build_profile=ctx.code_version.build_profile,
            invocation_mechanism=ctx.code_version.invocation_mechanism,
            expected_build_profile=expected_build_profile,
            expected_mechanism=expected_mechanism,
        ):
            return "perf gating scope mismatch"

        return None


def _run_metadata_records(reader: OutputReader) -> list[RunMetadata]:
    """The run-metadata records belonging to this reader's materialization.

    A check receives only an ``OutputReader``, never the ``OutputHandle``, and a
    promoted baseline is a bare retained directory -- so the runs are named by the
    ``.testkit-tool-runs.json`` marker the IO manager wrote beside the bytes.
    Unmarked directories keep the previous behaviour exactly: one sidecar
    resolves, several raise.
    """
    if not isinstance(
        reader,
        (
            GwasResults,
            WgrResults,
            MetaResults,
            PhenoAssocResults,
            LdClumpResults,
            LdPairsResults,
        ),
    ):
        raise ValueError(
            "PerfVsBaseline expects GwasResults, WgrResults, MetaResults, "
            "PhenoAssocResults, LdClumpResults, or LdPairsResults, got "
            f"{type(reader).__name__}"
        )
    return select_run_metadata_records(
        reader.metadata,
        output_path=reader.output_path,
    )


def _aggregated_metrics(reader: OutputReader) -> AggregatedRunMetrics | None:
    return aggregate_run_metrics(_run_metadata_records(reader))


def _metric_value(metrics: AggregatedRunMetrics, metric_name: str) -> float | None:
    if metric_name == "duration_seconds":
        return metrics.duration_seconds
    if metric_name == "mem_resident_max_gib":
        return metrics.mem_resident_max_gib
    return None
