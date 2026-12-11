"""Genomic-control lambda estimates for empiroar association results."""

from __future__ import annotations

import html
import math
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

from empiroar.integrations.viz._qq_accumulator import (
    ALL_VARIANTS,
    Stratum,
    collect_strata,
)
from empiroar.integrations.viz._source import PlotScan, PlotSource
from empiroar.integrations.viz._stats import (
    MafStrata,
    lambda_gc,
    validate_quantiles,
)

DEFAULT_LAMBDA_QUANTILES: tuple[float, ...] = (0.5, 0.1, 0.01, 0.001)


@dataclass(frozen=True, slots=True)
class GcLambdaEstimate:
    """One inflation factor: a stratum of variants at one p-value quantile."""

    stratum: str
    quantile: float
    lambda_gc: float
    n_variants: int


@dataclass(frozen=True, slots=True)
class GcLambdaTable:
    """Lambda estimates for every (stratum, quantile) pair of one analysis."""

    estimates: tuple[GcLambdaEstimate, ...]

    def __iter__(self) -> Iterator[GcLambdaEstimate]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    @property
    def strata(self) -> list[str]:
        return list(dict.fromkeys(estimate.stratum for estimate in self.estimates))

    @property
    def quantiles(self) -> list[float]:
        return list(dict.fromkeys(estimate.quantile for estimate in self.estimates))

    def lambda_gc(self, quantile: float = 0.5, stratum: str = ALL_VARIANTS) -> float:
        """The estimate for one stratum and quantile (default: median, all variants).

        Raises:
            KeyError: If the table holds no such estimate.
        """
        for estimate in self.estimates:
            if estimate.stratum == stratum and estimate.quantile == quantile:
                return estimate.lambda_gc
        raise KeyError(
            f"no lambda for stratum={stratum!r}, quantile={quantile}; "
            f"strata={self.strata}, quantiles={self.quantiles}"
        )

    def to_dicts(self) -> list[dict[str, object]]:
        return [asdict(estimate) for estimate in self.estimates]

    def _repr_html_(self) -> str:
        quantiles = self.quantiles
        header = "".join(
            f"<th>&lambda;<sub>{quantile:g}</sub></th>" for quantile in quantiles
        )
        rows = []
        for stratum in self.strata:
            cells = {
                estimate.quantile: estimate
                for estimate in self.estimates
                if estimate.stratum == stratum
            }
            n_variants = next(iter(cells.values())).n_variants
            values = "".join(
                f"<td>{_format_lambda(cells[quantile].lambda_gc)}</td>"
                for quantile in quantiles
            )
            rows.append(
                f"<tr><td>{html.escape(stratum)}</td><td>{n_variants:,}</td>{values}</tr>"
            )
        return (
            "<table><thead><tr><th>stratum</th><th>variants</th>"
            f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )


def _format_lambda(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.3f}"


def estimate_lambdas(
    strata: Sequence[Stratum], quantiles: Sequence[float]
) -> GcLambdaTable:
    return GcLambdaTable(
        tuple(
            GcLambdaEstimate(
                stratum=stratum.label,
                quantile=float(quantile),
                lambda_gc=lambda_gc(stratum.neg_log10_p, float(quantile)),
                n_variants=int(stratum.neg_log10_p.size),
            )
            for stratum in strata
            for quantile in quantiles
        )
    )


def gc_lambda(
    source: PlotSource,
    *,
    p_column: str | None = None,
    maf_bins: Sequence[float] | None = None,
    quantiles: Sequence[float] = (0.5,),
) -> GcLambdaTable:
    """Estimate genomic-control lambdas without drawing anything.

    ``lambda_q = chi2_isf(p_(q)) / chi2_isf(q)`` (one degree of freedom), where
    ``p_(q)`` is the empirical q-quantile of the p-values; ``q = 0.5`` is the
    conventional median lambda, and smaller quantiles probe inflation further
    into the tail. Strata with fewer than 100 variants report ``nan``.

    Args:
        source: One phenotype in one sample set, for example
            ``gwas.results.filter(phenotypes("T2D") & sample_sets("EUR"))``.
        p_column: P-value column to use instead of the headline ``p_value``
            (``meta_p_value`` for meta-analysis results).
        maf_bins: Ascending minor-allele-frequency cut points in (0, 0.5], for
            example ``(0.001, 0.01, 0.05)``; adds one stratum per interval
            next to ``all``. Requires an ``aaf`` column.
        quantiles: P-value quantiles in (0, 1) at which to estimate lambda.

    Returns:
        A table of estimates; ``table.lambda_gc()`` is the median lambda over
        all variants.

    Raises:
        ValueError: If the source spans more than one phenotype / sample set,
            has no finite p-values, or lacks a requested column.
    """
    validate_quantiles(quantiles)
    strata = MafStrata.from_bins(maf_bins) if maf_bins is not None else None
    scan = PlotScan(source, p_column)
    return estimate_lambdas(collect_strata(scan, strata), quantiles)
