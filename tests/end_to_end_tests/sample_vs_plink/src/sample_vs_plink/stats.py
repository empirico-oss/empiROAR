"""Distributional comparisons between two random variant samples.

These functions answer "did the two samplers keep *similar* variants?" in the
only sense that is well posed for independent RNGs: the two kept sets must have
the same distribution over chromosome and MAF as the full panel (and as each
other), and they must overlap only at the chance rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def per_chrom_counts(ids: set[str], chrom_of: dict[str, str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for vid in ids:
        c = chrom_of[vid]
        counts[c] = counts.get(c, 0) + 1
    return counts


@dataclass(frozen=True)
class ChiSquareResult:
    chi2: float
    pvalue: float
    observed: dict[str, int]
    expected: dict[str, float]

    @property
    def uniform(self) -> bool:
        """True when per-chromosome counts are consistent with proportional draw."""
        return self.pvalue > 0.05


def chrom_proportionality(
    selected: set[str], chrom_sizes: dict[str, int], chrom_of: dict[str, str]
) -> ChiSquareResult:
    """Chi-square goodness-of-fit: are per-chrom counts proportional to panel size?

    Expected count on a chromosome is ``|selected| * chrom_size / panel_size``.
    A biased sampler (e.g. one that over-draws a large contig) drives the
    p-value toward zero.
    """
    panel_size = sum(chrom_sizes.values())
    n_selected = len(selected)
    obs_counts = per_chrom_counts(selected, chrom_of)
    chroms = sorted(chrom_sizes)
    observed = np.array([obs_counts.get(c, 0) for c in chroms], dtype=float)
    expected = np.array(
        [n_selected * chrom_sizes[c] / panel_size for c in chroms], dtype=float
    )
    chi2, pvalue = stats.chisquare(observed, expected)
    return ChiSquareResult(
        chi2=float(chi2),
        pvalue=float(pvalue),
        observed={c: int(obs_counts.get(c, 0)) for c in chroms},
        expected={c: float(e) for c, e in zip(chroms, expected)},
    )


@dataclass(frozen=True)
class KsResult:
    statistic: float
    pvalue: float

    @property
    def same_distribution(self) -> bool:
        """True when the two MAF distributions are statistically indistinguishable."""
        return self.pvalue > 0.05


def maf_ks(selected: set[str], maf_of: dict[str, float], reference: set[str] | None = None) -> KsResult:
    """Two-sample KS test of selected MAF against a reference set of MAFs.

    ``reference`` defaults to the full panel. A MAF-biased sampler (keeping
    disproportionately common or rare variants) makes the p-value small.
    """
    ref_ids = reference if reference is not None else set(maf_of)
    sel = np.array([maf_of[v] for v in selected], dtype=float)
    ref = np.array([maf_of[v] for v in ref_ids], dtype=float)
    statistic, pvalue = stats.ks_2samp(sel, ref)
    return KsResult(statistic=float(statistic), pvalue=float(pvalue))


@dataclass(frozen=True)
class OverlapResult:
    observed: int
    expected: float
    std: float
    zscore: float
    panel_size: int
    size_a: int
    size_b: int

    @property
    def chance_level(self) -> bool:
        """True when the overlap is within 4 sd of the independent-draw mean."""
        return abs(self.zscore) <= 4.0


def overlap_vs_chance(a: set[str], b: set[str], panel_size: int) -> OverlapResult:
    """Compare observed overlap of two kept sets to the hypergeometric expectation.

    Under two *independent* uniform draws of sizes ``|a|`` and ``|b|`` from a
    panel of ``panel_size`` variants, the overlap is Hypergeometric. Observed
    overlap near this mean is positive evidence that both draws are uniform and
    genuinely independent (different RNGs) rather than one being a degenerate or
    biased subset of the other.
    """
    m = panel_size
    n = len(a)  # successes in population
    draw = len(b)  # number drawn
    observed = len(a & b)
    mean = draw * n / m
    var = draw * (n / m) * ((m - n) / m) * ((m - draw) / (m - 1)) if m > 1 else 0.0
    std = float(np.sqrt(var))
    z = (observed - mean) / std if std > 0 else 0.0
    return OverlapResult(
        observed=observed,
        expected=float(mean),
        std=std,
        zscore=float(z),
        panel_size=m,
        size_a=n,
        size_b=draw,
    )
