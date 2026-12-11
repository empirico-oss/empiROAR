"""Manhattan plots for empiroar association results."""

from __future__ import annotations

import html
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from empiroar.integrations.viz._display import (
    figure_and_axes,
    group_title,
    mimebundle,
)
from empiroar.integrations.viz._genome import GenomeLayout, display_name
from empiroar.integrations.viz._manhattan_accumulator import (
    ChromPoints,
    ManhattanAccumulator,
    ManhattanPoints,
)
from empiroar.integrations.viz._source import PlotScan, PlotSource
from empiroar.integrations.viz._stats import validate_p_threshold

_GREYS = ("#9a9a9a", "#cdcdcd")
_SUGGESTIVE_COLORS = ("#2b6cb0", "#63a4e0")
_SIGNIFICANT_COLOR = "#c53030"


@dataclass(frozen=True, slots=True)
class TopHit:
    """The lead variant of one annotated locus."""

    variant_id: str
    chrom: str
    position: int
    neg_log10_p: float


@dataclass(frozen=True, slots=True, eq=False)
class ManhattanPlot:
    """A drawn Manhattan plot and the numbers behind it.

    Left as the last expression of a notebook cell it renders the figure with
    a summary and the annotated loci underneath.
    """

    figure: Figure
    ax: Axes
    n_variants: int
    n_missing_p: int
    n_points_drawn: int
    top_hits: tuple[TopHit, ...]

    def _repr_mimebundle_(
        self, include: object = None, exclude: object = None
    ) -> dict[str, object]:
        rows = "".join(
            f"<tr><td>{html.escape(hit.variant_id)}</td>"
            f"<td>{html.escape(hit.chrom)}</td><td>{hit.position:,}</td>"
            f"<td>{hit.neg_log10_p:.2f}</td></tr>"
            for hit in self.top_hits
        )
        hits = (
            "<table><thead><tr><th>lead variant</th><th>chrom</th>"
            "<th>position</th><th>-log10 p</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            if self.top_hits
            else ""
        )
        summary = (
            f"<p>{self.n_variants:,} variants ({self.n_missing_p:,} without a "
            f"p-value); {self.n_points_drawn:,} points drawn</p>{hits}"
        )
        text = (
            f"ManhattanPlot(n_variants={self.n_variants}, "
            f"n_points_drawn={self.n_points_drawn})"
        )
        return mimebundle(self.figure, summary, text)


def manhattan_plot(
    source: PlotSource,
    *,
    p_column: str | None = None,
    significance: float = 5e-8,
    suggestive: float | None = 1e-5,
    keep_all_below: float = 1e-3,
    position_bin_bp: int = 1_000_000,
    y_resolution: float = 0.1,
    annotate_top: int = 0,
    annotate_window_bp: int = 1_000_000,
    ax: Axes | None = None,
    title: str | None = None,
) -> ManhattanPlot:
    """Draw a Manhattan plot of one phenotype's association results.

    Only p-value, chromosome, position and variant-id columns are read, one
    batch at a time. Every variant with p below ``keep_all_below`` is drawn at
    full resolution; the rest are reduced to one grey point per occupied
    ``position_bin_bp`` x ``y_resolution`` cell, which looks identical at plot
    scale and keeps both memory and the drawn point count independent of how
    many millions of variants the phenotype has.

    Args:
        source: One phenotype in one sample set, for example
            ``gwas.results.filter(phenotypes("T2D") & sample_sets("EUR"))``.
            A results accessor or any already-materialized result set.
        p_column: P-value column to use instead of the headline ``p_value``.
        significance: Genome-wide significance threshold; points below it
            are highlighted and a dashed line marks it.
        suggestive: Suggestive threshold drawn as a second line, with points
            between it and ``significance`` in an accent colour; ``None``
            disables it.
        keep_all_below: P-values below this are always drawn individually.
        position_bin_bp: Width in base pairs of a background thinning cell.
            The 1 Mb default is finer than one pixel of a 12-inch genome-wide
            axis at 200 dpi; lower it when drawing a single chromosome.
        y_resolution: Height in -log10 p of a background thinning cell.
        annotate_top: Label the lead variant of this many loci, chosen
            greedily by p-value with ``annotate_window_bp`` between leads on
            the same chromosome. Only loci past the suggestive threshold (or
            ``significance`` when ``suggestive`` is ``None``) are labelled.
        annotate_window_bp: Minimum distance between two annotated leads.
        ax: Axes to draw into. When omitted a new figure is created and shown
            by the returned object's notebook repr.
        title: Axes title; defaults to the phenotype and sample set.

    Returns:
        The figure, axes, point counts and annotated loci.

    Raises:
        ValueError: If the source spans more than one phenotype / sample set,
            has no finite p-values, or lacks a requested column.
    """
    significance_nlp = validate_p_threshold("significance", significance)
    suggestive_nlp = (
        validate_p_threshold("suggestive", suggestive)
        if suggestive is not None
        else None
    )
    keep_all_above = validate_p_threshold("keep_all_below", keep_all_below)
    scan = PlotScan(source, p_column)
    accumulator = ManhattanAccumulator(
        keep_all_above=keep_all_above,
        position_bin_bp=position_bin_bp,
        y_resolution=y_resolution,
    )
    for batch in scan.batches(with_location=True):
        accumulator.add(batch)
    points = accumulator.finish()
    layout = GenomeLayout.from_extents(points.max_positions)
    top_hits = _select_top_hits(
        points,
        min_neg_log10_p=suggestive_nlp
        if suggestive_nlp is not None
        else significance_nlp,
        count=annotate_top,
        window_bp=annotate_window_bp,
    )

    figure, axes = figure_and_axes(ax, figsize=(12.0, 4.5))
    _draw(axes, points, layout, significance_nlp, suggestive_nlp, top_hits)
    axes.set_title(title if title is not None else group_title(scan.group))
    return ManhattanPlot(
        figure=figure,
        ax=axes,
        n_variants=scan.n_variants,
        n_missing_p=scan.n_missing_p,
        n_points_drawn=points.kept.neg_log10_p.size
        + points.background.neg_log10_p.size,
        top_hits=tuple(top_hits),
    )


def _select_top_hits(
    points: ManhattanPoints, *, min_neg_log10_p: float, count: int, window_bp: int
) -> list[TopHit]:
    if count <= 0:
        return []
    kept = points.kept
    order = np.argsort(-kept.neg_log10_p, kind="stable")
    hits: list[TopHit] = []
    for index in order:
        nlp = float(kept.neg_log10_p[index])
        if nlp < min_neg_log10_p or len(hits) == count:
            break
        chrom = points.chrom_labels[int(kept.chrom_ids[index])]
        position = int(kept.positions[index])
        if any(
            hit.chrom == chrom and abs(hit.position - position) < window_bp
            for hit in hits
        ):
            continue
        hits.append(TopHit(points.kept_variant_ids[index], chrom, position, nlp))
    return hits


def _draw(
    ax: Axes,
    points: ManhattanPoints,
    layout: GenomeLayout,
    significance_nlp: float,
    suggestive_nlp: float | None,
    top_hits: list[TopHit],
) -> None:
    offsets = layout.offsets_for(points.chrom_labels)
    parity = layout.ranks_for(points.chrom_labels) % 2
    accent_floor = suggestive_nlp if suggestive_nlp is not None else significance_nlp

    def x_of(group: ChromPoints) -> np.ndarray:
        return offsets[group.chrom_ids] + group.positions

    kept = points.kept
    kept_grey = kept.neg_log10_p < accent_floor
    kept_significant = kept.neg_log10_p >= significance_nlp
    kept_accent = ~kept_grey & ~kept_significant
    for side in (0, 1):
        background = points.background
        on_bg = parity[background.chrom_ids] == side
        on_kept = parity[kept.chrom_ids] == side
        grey = kept_grey & on_kept
        ax.scatter(
            np.concatenate([x_of(background)[on_bg], x_of(kept)[grey]]),
            np.concatenate([background.neg_log10_p[on_bg], kept.neg_log10_p[grey]]),
            s=3,
            color=_GREYS[side],
            linewidths=0,
            rasterized=True,
        )
        accent = kept_accent & on_kept
        ax.scatter(
            x_of(kept)[accent],
            kept.neg_log10_p[accent],
            s=8,
            color=_SUGGESTIVE_COLORS[side],
            linewidths=0,
        )
    ax.scatter(
        x_of(kept)[kept_significant],
        kept.neg_log10_p[kept_significant],
        s=14,
        color=_SIGNIFICANT_COLOR,
        linewidths=0,
    )

    ax.axhline(
        significance_nlp, color=_SIGNIFICANT_COLOR, linestyle="--", linewidth=0.8
    )
    if suggestive_nlp is not None:
        ax.axhline(suggestive_nlp, color="0.5", linestyle="--", linewidth=0.8)
    for hit in top_hits:
        ax.annotate(
            hit.variant_id,
            (layout.offsets[hit.chrom] + hit.position, hit.neg_log10_p),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    highest = max(
        float(kept.neg_log10_p.max()) if kept.neg_log10_p.size else 0.0,
        float(points.background.neg_log10_p.max())
        if points.background.neg_log10_p.size
        else 0.0,
        significance_nlp,
    )
    ax.set_ylim(0, highest * 1.08 + 0.5)
    ax.set_xlim(0, layout.total)
    ax.set_xticks(layout.midpoints)
    ax.set_xticklabels([display_name(chrom) for chrom in layout.chroms], fontsize=8)
    ax.set_xlabel("Chromosome")
    ax.set_ylabel("$-\\log_{10}(p)$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
