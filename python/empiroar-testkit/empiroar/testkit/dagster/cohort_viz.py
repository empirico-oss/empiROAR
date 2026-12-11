"""Minimal cohort metric plot helper."""

from __future__ import annotations

import polars as pl
from upath import UPath

from empiroar.testkit.core.interfaces import CohortFilter
from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.dagster.history import DeltaHistoryStore


def cohort_metric_frame(
    history_store: DeltaHistoryStore,
    *,
    metric: str,
    cohort_filter: CohortFilter | None = None,
) -> pl.DataFrame:
    cohort = history_store.select_cohort(cohort_filter or CohortFilter())
    if cohort.is_empty():
        return pl.DataFrame(
            schema={
                "run_id": pl.Utf8,
                "case_id": pl.Utf8,
                "started_at": pl.Utf8,
                "value": pl.Float64,
            }
        )

    series = history_store.metric_timeseries(metric=metric)
    if series.is_empty():
        return pl.DataFrame(
            schema={
                "run_id": pl.Utf8,
                "case_id": pl.Utf8,
                "started_at": pl.Utf8,
                "value": pl.Float64,
            }
        )

    joined = series.join(
        cohort.select("run_id", "case_id", "started_at"),
        on="run_id",
        how="inner",
        suffix="_cohort",
    )
    return joined.select(
        pl.col("run_id"),
        pl.col("case_id"),
        pl.col("started_at"),
        pl.col("value"),
    ).sort("started_at")


def write_cohort_metric_svg(
    frame: pl.DataFrame,
    output_path: PathLike,
    *,
    title: str,
    width: int = 720,
    height: int = 360,
) -> UPath:
    path = to_upath(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.is_empty():
        path.write_text(
            _empty_svg(title=title, width=width, height=height),
            encoding="utf-8",
        )
        return path

    cases = frame.select("case_id").unique().to_series().to_list()
    palette = _palette(len(cases))
    case_to_color = {
        str(case_id): palette[index] for index, case_id in enumerate(cases)
    }

    margin_left = 56
    margin_right = 24
    margin_top = 36
    margin_bottom = 48
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    values = frame["value"].to_list()
    min_value = min(values)
    max_value = max(values)
    if min_value == max_value:
        min_value -= 1.0
        max_value += 1.0

    x_positions = _x_positions(frame, plot_width)
    y_scale = plot_height / (max_value - min_value)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<text x="{margin_left}" y="20" font-size="14">{_escape(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" '
        f'x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#444"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" '
        f'x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#444"/>',
    ]

    for index, row in enumerate(frame.iter_rows(named=True)):
        value = float(row["value"])
        x = margin_left + x_positions[index]
        y = margin_top + plot_height - ((value - min_value) * y_scale)
        color = case_to_color[str(row["case_id"])]
        lines.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" '
            f'title="{_escape(str(row["case_id"]))}: {value}"/>'
        )

    legend_y = height - 20
    for index, case_id in enumerate(cases):
        color = case_to_color[str(case_id)]
        x = margin_left + (index * 140)
        lines.append(
            f'<rect x="{x}" y="{legend_y - 10}" width="10" height="10" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{x + 14}" y="{legend_y}" font-size="11">{_escape(str(case_id))}</text>'
        )

    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _x_positions(frame: pl.DataFrame, plot_width: float) -> list[float]:
    count = frame.height
    if count <= 1:
        return [plot_width / 2.0]
    step = plot_width / float(count - 1)
    return [index * step for index in range(count)]


def _palette(count: int) -> list[str]:
    base = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    if count <= len(base):
        return base[:count]
    return [base[index % len(base)] for index in range(count)]


def _escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _empty_svg(*, title: str, width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'<text x="24" y="32" font-size="14">{_escape(title)} (no data)</text>'
        "</svg>"
    )
