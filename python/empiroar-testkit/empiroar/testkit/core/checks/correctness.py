"""GWAS correctness checks over empiroar read-side results."""

from __future__ import annotations


from empiroar.results import GwasResults, MetaResults

from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.checks._gwas_partition_compare import (
    GwasComparisonSummary,
    ParquetPartitionReader,
    compare_gwas_results,
)
from empiroar.testkit.core.value_objects import CheckResult, Metric

P_VALUE_COLUMNS = ("p_value", "score_p_value", "firth_p_value", "fe_p_value")

# Result readers this check can compare against a promoted baseline: per-cohort
# GWAS results and IVW meta-analysis results. Both expose the partitioned
# parquet tree the comparison engine walks.
CONCORDANCE_OUTPUT_TYPES = frozenset({"gwas_results", "meta_results"})
_CONCORDANCE_READERS = (GwasResults, MetaResults)


class PValueConcordance(CheckModel):
    rtol: float = 1e-3
    atol: float = 1e-6
    r2_threshold: float | None = None
    output_key: str = "gwas_results"
    name: str = "pvalues_align"

    def applies_to(self, output_type: str) -> bool:
        return output_type in CONCORDANCE_OUTPUT_TYPES

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        if ctx.baseline is None:
            return CheckResult.skip(skip_reason="no baseline")

        current = ctx.outputs.get(self.output_key)
        if current is None:
            return CheckResult.fail(
                details={"error": f"missing output key {self.output_key!r}"},
            )
        if not isinstance(current, _CONCORDANCE_READERS):
            return CheckResult.fail(
                details={
                    "error": (
                        f"expected GwasResults or MetaResults at {self.output_key!r}, "
                        f"got {type(current).__name__}"
                    )
                },
            )
        if not isinstance(ctx.baseline, _CONCORDANCE_READERS):
            return CheckResult.fail(
                details={
                    "error": (
                        "expected GwasResults or MetaResults baseline, "
                        f"got {type(ctx.baseline).__name__}"
                    )
                },
            )

        current_reader: ParquetPartitionReader = current
        baseline_reader: ParquetPartitionReader = ctx.baseline
        summary = compare_gwas_results(
            baseline=baseline_reader,
            current=current_reader,
            rtol=self.rtol,
            atol=self.atol,
            r2_threshold=self.r2_threshold,
        )

        baseline_ref = str(to_upath(ctx.baseline.output_path))
        metrics = _metrics_from_summary(summary)

        if summary.passed:
            return CheckResult.success(
                metrics=metrics,
                consumed=(self.output_key,),
                baseline_ref=baseline_ref,
            )

        return CheckResult.fail(
            metrics=metrics,
            consumed=(self.output_key,),
            baseline_ref=baseline_ref,
            details={
                "baseline_only_rows": summary.baseline_only_rows,
                "current_only_rows": summary.current_only_rows,
                "columns_with_diffs": dict(summary.columns_with_diffs),
                "partition_diff_count": len(summary.partition_diffs),
            },
        )


def _metrics_from_summary(summary: GwasComparisonSummary) -> tuple[Metric, ...]:
    if summary.max_pvalue_abs_delta is None:
        return ()
    return (
        Metric(
            name="max_pvalue_abs_delta",
            value=summary.max_pvalue_abs_delta,
            direction="lower_is_better",
            source="pvalue_concordance",
        ),
    )
