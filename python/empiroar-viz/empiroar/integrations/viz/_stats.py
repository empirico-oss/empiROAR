"""QQ and genomic-control numerics over -log10 p-value arrays (no plotting)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, chi2

MIN_VARIANTS_FOR_LAMBDA = 100
_CI_BAND_POINTS = 400


def lambda_gc(neg_log10_p: np.ndarray, quantile: float = 0.5) -> float:
    """Genomic-control inflation factor at one quantile of the p-value distribution.

    ``lambda_q = chi2_isf(p_(q)) / chi2_isf(q)`` with one degree of freedom,
    where ``p_(q)`` is the empirical q-quantile of the p-values; ``q = 0.5`` is
    the conventional median lambda. Because the chi-square transform is
    monotone, only the one quantile is ever converted.

    Args:
        neg_log10_p: -log10 p-values of one stratum.
        quantile: p-value quantile in (0, 1).

    Returns:
        The inflation factor, or ``nan`` below ``MIN_VARIANTS_FOR_LAMBDA`` variants.
    """
    validate_quantiles([quantile])
    if neg_log10_p.size < MIN_VARIANTS_FOR_LAMBDA:
        return math.nan
    observed_p = 10.0 ** -float(np.quantile(neg_log10_p, 1.0 - quantile))
    return float(chi2.isf(observed_p, 1) / chi2.isf(quantile, 1))


def validate_p_threshold(name: str, value: float) -> float:
    """Reject a p-value threshold outside (0, 1]; returns its -log10."""
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value}")
    return -math.log10(value)


def validate_quantiles(quantiles: Sequence[float]) -> None:
    """Reject lambda quantiles outside (0, 1) before any data is read."""
    bad = [quantile for quantile in quantiles if not 0.0 < quantile < 1.0]
    if bad:
        raise ValueError(f"lambda quantiles must be in (0, 1), got {bad}")


@dataclass(frozen=True, slots=True)
class MafStrata:
    """Minor-allele-frequency strata defined by ascending cut points in (0, 0.5]."""

    edges: tuple[float, ...]

    @classmethod
    def from_bins(cls, bins: Sequence[float]) -> MafStrata:
        edges = tuple(float(edge) for edge in bins)
        if not edges:
            raise ValueError("maf_bins must name at least one cut point")
        if any(not 0.0 < edge <= 0.5 for edge in edges):
            raise ValueError(f"maf_bins must lie in (0, 0.5], got {edges}")
        if any(lo >= hi for lo, hi in zip(edges, edges[1:])):
            raise ValueError(f"maf_bins must be strictly ascending, got {edges}")
        return cls(edges)

    @property
    def labels(self) -> list[str]:
        first = [f"MAF < {_percent(self.edges[0])}"]
        middle = [
            f"MAF {_percent(lo)}-{_percent(hi)}"
            for lo, hi in zip(self.edges, self.edges[1:])
        ]
        last = [f"MAF >= {_percent(self.edges[-1])}"]
        return first + middle + last

    def assign(self, aaf: np.ndarray) -> np.ndarray:
        """Stratum index per variant; ``-1`` where the allele frequency is missing."""
        maf = np.minimum(aaf, 1.0 - aaf)
        codes = np.searchsorted(np.asarray(self.edges), maf, side="right").astype(
            np.int8
        )
        codes[~np.isfinite(maf)] = -1
        return codes


def _percent(fraction: float) -> str:
    return f"{fraction * 100:g}%"


def expected_neg_log10_p(ranks: np.ndarray, n: int) -> np.ndarray:
    """Expected -log10 p of 0-based ascending-p ranks among ``n`` null tests."""
    return -np.log10((ranks + 0.5) / n)


def thin_qq_indices(
    observed_desc: np.ndarray,
    *,
    keep_all_above: float,
    resolution: float,
) -> np.ndarray:
    """Indices of a descending -log10 p array that draw the same QQ curve.

    Every point above ``keep_all_above`` is kept. Below it the curve is
    monotone in both coordinates, so for every ``resolution`` grid line on
    either axis the last point at or above it is kept: each omitted point is
    within ``resolution`` of the next kept point along both axes. The result size
    is bounded by the tail plus the axis ranges over ``resolution``, never by
    ``len(observed_desc)``, and the full expected array is never built.
    """
    n = observed_desc.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    ascending_negated = -observed_desc
    n_tail = int(np.searchsorted(ascending_negated, -keep_all_above, side="left"))

    max_expected = float(expected_neg_log10_p(np.zeros(1), n)[0])
    expected_grid = np.arange(0.0, max_expected + resolution, resolution)
    by_expected = np.floor(n * 10.0**-expected_grid - 0.5)

    low = float(observed_desc[-1])
    high = min(float(observed_desc[0]), keep_all_above)
    observed_grid = np.arange(
        math.floor(low / resolution) * resolution, high + resolution, resolution
    )
    by_observed = np.searchsorted(ascending_negated, -observed_grid, side="right") - 1

    candidates = np.concatenate(
        [
            np.arange(n_tail, dtype=np.float64),
            by_expected,
            by_observed.astype(np.float64),
            np.array([n - 1], dtype=np.float64),
        ]
    )
    return np.unique(np.clip(candidates, 0, n - 1).astype(np.int64))


@dataclass(frozen=True, slots=True)
class ConfidenceBand:
    """Pointwise null band of the QQ curve, in -log10 units."""

    expected: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def qq_confidence_band(n: int, level: float) -> ConfidenceBand:
    """Pointwise ``level`` band for the order statistics of ``n`` uniform p-values.

    The i-th smallest of ``n`` uniform p-values is ``Beta(i, n - i + 1)``. The
    band is evaluated at log-spaced ranks, which is where a -log10 axis spends
    its resolution, so its cost is fixed rather than proportional to ``n``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"ci must be in (0, 1), got {level}")
    ranks = np.unique(np.round(np.geomspace(1, n, min(n, _CI_BAND_POINTS))))
    tail = (1.0 - level) / 2.0
    return ConfidenceBand(
        expected=expected_neg_log10_p(ranks - 1, n),
        lower=-np.log10(beta.ppf(1.0 - tail, ranks, n - ranks + 1)),
        upper=-np.log10(beta.ppf(tail, ranks, n - ranks + 1)),
    )


@dataclass(frozen=True, slots=True)
class QqSeries:
    """The thinned QQ points of one stratum."""

    label: str
    n_variants: int
    expected: np.ndarray
    observed: np.ndarray


def qq_series(
    label: str,
    neg_log10_p: np.ndarray,
    *,
    keep_all_below: float,
    resolution: float,
) -> QqSeries:
    """Sort one stratum and thin it to the points a QQ plot needs."""
    observed_desc = np.sort(neg_log10_p)[::-1]
    n = observed_desc.size
    keep = thin_qq_indices(
        observed_desc,
        keep_all_above=-math.log10(keep_all_below),
        resolution=resolution,
    )
    return QqSeries(
        label=label,
        n_variants=n,
        expected=expected_neg_log10_p(keep.astype(np.float64), n),
        observed=observed_desc[keep].astype(np.float64),
    )
