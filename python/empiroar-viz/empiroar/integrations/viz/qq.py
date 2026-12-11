"""QQ plots with genomic-control lambdas for empiroar association results."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from empiroar.integrations.viz._display import (
    figure_and_axes,
    group_title,
    mimebundle,
)
from empiroar.integrations.viz._qq_accumulator import collect_strata
from empiroar.integrations.viz._source import PlotScan, PlotSource
from empiroar.integrations.viz._stats import (
    MafStrata,
    QqSeries,
    qq_confidence_band,
    qq_series,
    validate_p_threshold,
    validate_quantiles,
)
from empiroar.integrations.viz.lambdas import (
    DEFAULT_LAMBDA_QUANTILES,
    GcLambdaTable,
    estimate_lambdas,
)

_NEG_LOG10_P = "$-\\log_{10}(p)$"


@dataclass(frozen=True, slots=True, eq=False)
class QqPlot:
    """A drawn QQ plot and the numbers behind it.

    Left as the last expression of a notebook cell it renders the figure with
    the lambda table underneath.
    """

    figure: Figure
    ax: Axes
    lambdas: GcLambdaTable
    n_variants: int
    n_missing_p: int
    n_points_drawn: int

    def _repr_mimebundle_(
        self, include: object = None, exclude: object = None
    ) -> dict[str, object]:
        summary = (
            f"<p>{self.n_variants:,} variants ({self.n_missing_p:,} without a "
            f"p-value); {self.n_points_drawn:,} points drawn</p>"
            f"{self.lambdas._repr_html_()}"
        )
        text = (
            f"QqPlot(n_variants={self.n_variants}, "
            f"lambda_gc={self.lambdas.lambda_gc(self.lambdas.quantiles[0]):.4f})"
        )
        return mimebundle(self.figure, summary, text)


def qq_plot(
    source: PlotSource,
    *,
    p_column: str | None = None,
    maf_bins: Sequence[float] | None = None,
    lambda_quantiles: Sequence[float] = DEFAULT_LAMBDA_QUANTILES,
    ci: float | None = 0.95,
    keep_all_below: float = 1e-3,
    resolution: float = 0.01,
    ax: Axes | None = None,
    title: str | None = None,
) -> QqPlot:
    """Draw a QQ plot of one phenotype's p-values with genomic-control lambdas.

    Only the p-value columns (and ``aaf`` when stratifying) are read. Every
    point with p below ``keep_all_below`` is drawn; the dense null bulk is
    thinned to a ``resolution`` grid in -log10 units, which leaves the curve
    visually unchanged while drawing a few thousand points instead of
    millions. Memory is about five bytes per variant.

    Args:
        source: One phenotype in one sample set, for example
            ``gwas.results.filter(phenotypes("T2D") & sample_sets("EUR"))``.
            A results accessor or any already-materialized result set.
        p_column: P-value column to use instead of the headline ``p_value``.
        maf_bins: Ascending minor-allele-frequency cut points in (0, 0.5], for
            example ``(0.001, 0.01, 0.05)``. Draws one series per stratum and
            adds per-stratum lambdas. Requires an ``aaf`` column.
        lambda_quantiles: P-value quantiles at which lambda is estimated; the
            first one is shown in the legend.
        ci: Level of the pointwise null confidence band, or ``None`` for none.
        keep_all_below: P-values below this are always drawn individually.
        resolution: Thinning grid spacing, in -log10 p units.
        ax: Axes to draw into. When omitted a new figure is created and shown
            by the returned object's notebook repr.
        title: Axes title; defaults to the phenotype and sample set.

    Returns:
        The figure, axes, lambda table and point counts.

    Raises:
        ValueError: If the source spans more than one phenotype / sample set,
            has no finite p-values, or lacks a requested column.
    """
    validate_quantiles(lambda_quantiles)
    if not lambda_quantiles:
        raise ValueError("lambda_quantiles must name at least one quantile")
    validate_p_threshold("keep_all_below", keep_all_below)
    strata = MafStrata.from_bins(maf_bins) if maf_bins is not None else None
    scan = PlotScan(source, p_column)
    collected = collect_strata(scan, strata)
    lambdas = estimate_lambdas(collected, lambda_quantiles)

    drawn = collected[1:] if strata is not None else collected
    series = [
        qq_series(
            stratum.label,
            stratum.neg_log10_p,
            keep_all_below=keep_all_below,
            resolution=resolution,
        )
        for stratum in drawn
        if stratum.neg_log10_p.size > 0
    ]

    figure, axes = figure_and_axes(ax, figsize=(5.5, 5.5))
    _draw(axes, series, lambdas, scan.n_variants, ci)
    axes.set_title(title if title is not None else group_title(scan.group))
    return QqPlot(
        figure=figure,
        ax=axes,
        lambdas=lambdas,
        n_variants=scan.n_variants,
        n_missing_p=scan.n_missing_p,
        n_points_drawn=sum(item.expected.size for item in series),
    )


def _draw(
    ax: Axes,
    series: list[QqSeries],
    lambdas: GcLambdaTable,
    n_variants: int,
    ci: float | None,
) -> None:
    max_expected = max(float(item.expected.max()) for item in series)
    if ci is not None:
        band = qq_confidence_band(n_variants, ci)
        ax.fill_between(
            band.expected,
            band.lower,
            band.upper,
            color="0.88",
            linewidth=0,
            label=f"{ci:.0%} null band",
        )
    ax.plot([0, max_expected], [0, max_expected], color="0.4", linewidth=0.8)

    headline = lambdas.quantiles[0]
    colors = (
        ["#1f4e79"]
        if len(series) == 1
        else colormaps["viridis"](np.linspace(0.0, 0.85, len(series)))
    )
    for item, color in zip(series, colors):
        lam = lambdas.lambda_gc(headline, item.label)
        ax.scatter(
            item.expected,
            item.observed,
            s=7,
            color=color,
            linewidths=0,
            label=f"{item.label} (n={item.n_variants:,}, {_lambda_label(headline, lam)})",
        )

    overall = "\n".join(
        _lambda_label(quantile, lambdas.lambda_gc(quantile))
        for quantile in lambdas.quantiles
    )
    ax.text(
        0.03,
        0.97,
        overall,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.8"},
    )
    ax.set_xlabel(f"Expected {_NEG_LOG10_P}")
    ax.set_ylabel(f"Observed {_NEG_LOG10_P}")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", fontsize=8, frameon=False)


def _lambda_label(quantile: float, value: float) -> str:
    shown = "n/a" if math.isnan(value) else f"{value:.3f}"
    return f"$\\lambda_{{{quantile:g}}}$ = {shown}"
