"""Figure construction and notebook rendering shared by the plot results."""

from __future__ import annotations

import base64
import io

from matplotlib.axes import Axes
from matplotlib.figure import Figure


def figure_and_axes(
    ax: Axes | None, figsize: tuple[float, float]
) -> tuple[Figure, Axes]:
    """The caller's axes, or a fresh figure that pyplot does not track.

    A bare ``Figure`` is never auto-shown by the inline backend, so the plot
    result's own repr is the single place it renders.
    """
    if ax is not None:
        figure = ax.get_figure()
        assert isinstance(figure, Figure)
        return figure, ax
    figure = Figure(figsize=figsize, layout="constrained")
    return figure, figure.add_subplot()


def group_title(group: dict[str, str | None]) -> str:
    """Default axes title: the plotted phenotype and sample set."""
    return " / ".join(str(value) for value in group.values())


def figure_png(figure: Figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def mimebundle(figure: Figure, summary_html: str, text: str) -> dict[str, object]:
    """PNG plus an HTML view embedding the same PNG above ``summary_html``.

    Frontends render only the richest mimetype, so the HTML entry carries the
    figure itself rather than relying on the PNG entry beside it.
    """
    png = figure_png(figure)
    encoded = base64.b64encode(png).decode("ascii")
    return {
        "text/html": (
            f'<div><img src="data:image/png;base64,{encoded}"/>{summary_html}</div>'
        ),
        "image/png": png,
        "text/plain": text,
    }
