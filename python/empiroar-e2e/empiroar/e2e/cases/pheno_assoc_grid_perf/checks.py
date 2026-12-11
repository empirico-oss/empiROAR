"""Checks for the pheno-assoc grid perf case.

- ``PhenoAssocGridRows`` (baseline-free, blocking): self-consistency of the
  emitted grid -- the result row count equals
  ``n_predictors * n_responses_fit - n_self_pairs_skipped`` and matches
  ``total_results_count`` in the run metadata. Catches silent dropped columns or
  block-boundary row loss without needing a promoted baseline. The engine skips
  pairs whose predictor and response are the same column (no model exists for
  regressing a column on itself), so the expected count is the grid *less* the
  axis intersection, not the bare product. ``n_responses_fit`` is the responses
  actually visited: ``append-skip-existing`` prunes already-written response
  partitions, and both the rows and the skipped diagonal are tallied over visited
  pairs only, so the requested ``n_responses`` would false-fail a resumed run.
- ``PhenoAssocDuration`` (perf): records ``duration_seconds`` from the run
  metadata for history and, once a performance baseline is promoted, guards
  against wall-clock regression. The built-in ``PerfVsBaseline`` only reads
  GWAS/WGR metadata, so pheno-assoc needs its own duration check (mirrors the
  convert case's ``ConvertDuration``).
"""

from __future__ import annotations

from typing import Any

import polars as pl
from upath import UPath

from empiroar.testkit.core.checks.base import CheckContext, CheckModel, OutputReader
from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.core.run_metadata import (
    MissingRunMetadataError,
    resolve_run_metadata,
    run_metadata_accessor,
)
from empiroar.testkit.core.value_objects import CheckResult, Metric

PHENO_ASSOC_OUTPUT_TYPE = "pheno_assoc_results"
# Wall-clock is noisy; only flag a regression well outside run-to-run jitter.
DEFAULT_MAX_RATIO = 1.5


def _run_metadata(reader: OutputReader) -> Any | None:
    """The run-metadata record for a pheno-assoc output, or None when absent.

    The reader's ``metadata`` is optional (a ``PhenoAssocResults``
    at runtime); we read the envelope record and let attribute access on the
    analysis payload stay dynamic rather than importing the concrete record type
    into the case package.

    Raises:
        AmbiguousRunMetadataError: Several runs wrote sidecars into this output
            directory. Row counts and durations are per-run, so picking one
            arbitrarily would report another run's numbers.
    """
    metadata = run_metadata_accessor(reader)
    if metadata is None:
        return None
    try:
        return resolve_run_metadata(
            metadata, run_id=None, output_path=reader.output_path
        )
    except MissingRunMetadataError:
        return None


def result_partition_files(output_path: PathLike) -> list[UPath]:
    """Return the result-partition parquet files under an output root.

    Globs the Hive partition layout (``sample_set_id=*/response_id=*/``) rather
    than a bare ``*.parquet`` rglob so a non-result parquet (for example a
    resource-profile timeseries) that lands under the output root cannot
    false-fail the row count. ``output_path`` may be an ``s3://``/``gs://`` URI;
    ``pathlib.Path(...).glob(...)`` returns an empty iterator for a remote root,
    so the path is coerced to :class:`upath.UPath` to dispatch the glob through
    fsspec.
    """
    return list(to_upath(output_path).glob("sample_set_id=*/response_id=*/*.parquet"))


class PhenoAssocGridRows(CheckModel):
    """Row count equals the grid less skipped self-pairs, and matches metadata."""

    output_key: str = "pheno_assoc_results"
    name: str = "pheno_assoc_grid_rows"

    def applies_to(self, output_type: str) -> bool:
        return output_type == PHENO_ASSOC_OUTPUT_TYPE

    def params_for_config(self) -> dict[str, object]:
        return {"output_key": self.output_key, "name": self.name}

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        reader = ctx.outputs.get(self.output_key)
        if reader is None:
            return CheckResult.fail(
                details={"error": f"missing output key {self.output_key!r}"},
            )

        run_metadata = _run_metadata(reader)
        if run_metadata is None:
            return CheckResult.fail(
                details={"error": "pheno_assoc metadata missing run record"},
            )

        analysis = run_metadata.analysis_specific
        # ``n_self_pairs_skipped`` is omitted from the sidecar (and so is None
        # here) when the axes are disjoint, which is the zero case.
        skipped = int(analysis.n_self_pairs_skipped or 0)
        # The identity is over the responses actually *visited*, not those
        # requested: ``append-skip-existing`` prunes already-written response
        # partitions, and both the row count and the skipped-diagonal tally range
        # over visited pairs only. Using ``n_responses`` would over-predict by
        # ``n_predictors`` per pruned column and false-fail every resumed run.
        # ``n_responses_fit`` is unavailable in two ways, both meaning "the
        # visited axis was not recorded": a sidecar written before the field
        # existed reports ``None``, and the analysis payload is typed ``Any`` here
        # so an older record type may not carry the attribute at all. Fall back to
        # the requested axis in either case — exact for the unpruned write modes
        # this case runs under, and no worse than the old behavior otherwise.
        n_responses_fit = getattr(analysis, "n_responses_fit", None)
        if n_responses_fit is None:
            n_responses_fit = analysis.n_responses
        expected = int(analysis.n_predictors) * int(n_responses_fit) - skipped
        reported = int(analysis.total_results_count)

        # Count only result-partition parquet files. A bare ``*.parquet`` rglob
        # would also pick up any non-result parquet (e.g. a resource-profile
        # timeseries) that lands under the output root and false-fail the count.
        files = sorted(result_partition_files(reader.output_path))
        emitted = sum(
            int(pl.scan_parquet(str(p)).select(pl.len()).collect().item())
            for p in files
        )

        rows_metric = Metric(
            name="pheno_assoc_result_rows",
            value=float(emitted),
            unit="rows",
            source=self.name,
            direction="higher_is_better",
        )

        if emitted == expected == reported:
            return CheckResult.success(
                metrics=(rows_metric,),
                consumed=(self.output_key,),
            )
        return CheckResult.fail(
            metrics=(rows_metric,),
            consumed=(self.output_key,),
            details={
                "emitted_rows": emitted,
                "expected_pairs": expected,
                "metadata_total_results_count": reported,
                "n_predictors": int(analysis.n_predictors),
                "n_responses": int(analysis.n_responses),
                "n_responses_fit": int(n_responses_fit),
                "n_self_pairs_skipped": skipped,
            },
        )


class PhenoAssocDuration(CheckModel):
    """Record pheno-assoc ``duration_seconds`` and guard against regression. Implements the ``Check`` interface"""

    output_key: str = "pheno_assoc_results"
    max_ratio: float = DEFAULT_MAX_RATIO
    name: str = "pheno_assoc_duration"

    def applies_to(self, output_type: str) -> bool:
        return output_type == PHENO_ASSOC_OUTPUT_TYPE

    def params_for_config(self) -> dict[str, object]:
        return {
            "output_key": self.output_key,
            "max_ratio": self.max_ratio,
            "name": self.name,
        }

    def _duration(self, reader: OutputReader) -> float | None:
        run_metadata = _run_metadata(reader)
        if run_metadata is None:
            return None
        duration = run_metadata.duration_seconds
        return None if duration is None else float(duration)

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        reader = ctx.outputs.get(self.output_key)
        if reader is None:
            return CheckResult.fail(
                details={"error": f"missing output key {self.output_key!r}"},
            )

        duration = self._duration(reader)
        if duration is None:
            return CheckResult.fail(
                details={"error": "pheno_assoc metadata missing duration_seconds"},
            )

        metric = Metric(
            name="duration_seconds",
            value=duration,
            unit="s",
            source="pheno_assoc_metadata",
            direction="lower_is_better",
        )

        if ctx.baseline is None:
            return CheckResult.skip(
                skip_reason="no baseline",
                metrics=(metric,),
                consumed=(self.output_key,),
            )

        baseline_duration = self._duration(ctx.baseline)
        if baseline_duration is None or baseline_duration <= 0.0:
            return CheckResult.skip(
                skip_reason="baseline duration unavailable",
                metrics=(metric,),
                consumed=(self.output_key,),
            )

        ratio = duration / baseline_duration
        ratio_metric = Metric(
            name="duration_seconds_ratio",
            value=ratio,
            unit="ratio",
            source="pheno_assoc_duration",
            direction="lower_is_better",
        )
        if ratio <= self.max_ratio:
            return CheckResult.success(
                metrics=(metric, ratio_metric),
                consumed=(self.output_key,),
            )
        return CheckResult.fail(
            metrics=(metric, ratio_metric),
            consumed=(self.output_key,),
            details={
                "duration_seconds": duration,
                "baseline_seconds": baseline_duration,
                "max_ratio": self.max_ratio,
            },
        )
