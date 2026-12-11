"""Lambda, MAF strata, QQ thinning and confidence-band numerics."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import chi2

from empiroar.integrations.viz._stats import (
    MIN_VARIANTS_FOR_LAMBDA,
    MafStrata,
    expected_neg_log10_p,
    lambda_gc,
    qq_confidence_band,
    qq_series,
    thin_qq_indices,
)
from viz_synthetic_gwas import null_neg_log10_p

QUANTILES = (0.5, 0.1, 0.01, 0.001)


def test_uniform_p_values_give_lambda_one() -> None:
    nlp = null_neg_log10_p(np.random.default_rng(0), 400_000)
    for quantile in QUANTILES:
        assert lambda_gc(nlp, quantile) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("inflation", [0.9, 1.2, 1.5])
def test_scaled_chi_square_recovers_inflation_at_every_quantile(
    inflation: float,
) -> None:
    nlp = null_neg_log10_p(np.random.default_rng(1), 400_000, inflation)
    for quantile in QUANTILES:
        assert lambda_gc(nlp, quantile) == pytest.approx(inflation, rel=0.03)


def test_median_lambda_matches_textbook_definition() -> None:
    nlp = null_neg_log10_p(np.random.default_rng(2), 50_000, 1.1)
    statistic = chi2.isf(10.0**-nlp, 1)
    assert lambda_gc(nlp, 0.5) == pytest.approx(
        float(np.median(statistic)) / 0.454936, rel=1e-3
    )


@pytest.mark.parametrize(("median_p", "expected"), [(0.5, 1.0), (0.49, 1.047457)])
def test_median_lambda_matches_pheweb_gc_value(
    median_p: float, expected: float
) -> None:
    # PheWeb pins gc_value(0.5) == 1 and gc_value(0.49) ~= 1.047457.
    p_value = np.concatenate([np.full(5_000, 0.1), [median_p], np.full(5_000, 0.9)])
    assert lambda_gc(-np.log10(p_value), 0.5) == pytest.approx(expected, abs=1e-5)


def test_lambda_is_nan_below_minimum_variant_count() -> None:
    nlp = np.full(MIN_VARIANTS_FOR_LAMBDA - 1, 0.3)
    assert math.isnan(lambda_gc(nlp))


@pytest.mark.parametrize("quantile", [0.0, 1.0, -0.1, 2.0])
def test_lambda_rejects_quantile_outside_open_unit_interval(quantile: float) -> None:
    with pytest.raises(ValueError, match="quantiles must be in"):
        lambda_gc(np.ones(1000), quantile)


def test_maf_strata_labels_and_assignment_fold_alt_frequency() -> None:
    strata = MafStrata.from_bins((0.001, 0.01, 0.05))
    assert strata.labels == [
        "MAF < 0.1%",
        "MAF 0.1%-1%",
        "MAF 1%-5%",
        "MAF >= 5%",
    ]
    aaf = np.array([0.0005, 0.9995, 0.005, 0.98, 0.3, 0.05, np.nan])
    assert strata.assign(aaf).tolist() == [0, 0, 1, 2, 3, 3, -1]


@pytest.mark.parametrize("bins", [(), (0.01, 0.001), (0.0, 0.1), (0.2, 0.6)])
def test_maf_strata_reject_invalid_bins(bins: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="maf_bins"):
        MafStrata.from_bins(bins)


def _observed_desc(n: int, seed: int = 0) -> np.ndarray:
    return np.sort(null_neg_log10_p(np.random.default_rng(seed), n, 1.05))[::-1]


def test_thinning_keeps_every_point_past_keep_all_threshold() -> None:
    observed = _observed_desc(200_000)
    keep = thin_qq_indices(observed, keep_all_above=3.0, resolution=0.01)
    n_tail = int((observed > 3.0).sum())
    assert np.array_equal(keep[:n_tail], np.arange(n_tail))
    assert keep[-1] == observed.size - 1


def test_thinned_point_count_does_not_grow_with_n() -> None:
    sizes = []
    for n in (100_000, 1_000_000):
        observed = _observed_desc(n)
        n_tail = int((observed > 3.0).sum())
        keep = thin_qq_indices(observed, keep_all_above=3.0, resolution=0.01)
        sizes.append(keep.size - n_tail)
    assert max(sizes) < 1_200
    assert sizes[1] < sizes[0] * 1.5


def test_omitted_points_lie_within_resolution_of_a_kept_point() -> None:
    resolution = 0.02
    observed = _observed_desc(300_000, seed=5)
    n = observed.size
    keep = thin_qq_indices(observed, keep_all_above=3.0, resolution=resolution)
    expected = expected_neg_log10_p(np.arange(n, dtype=np.float64), n)
    for a, b in zip(keep, keep[1:]):
        if b == a + 1:
            continue
        assert expected[a + 1] - expected[b] <= resolution + 1e-9
        assert observed[a + 1] - observed[b] <= resolution + 1e-9


def test_qq_series_is_sorted_and_counts_all_variants() -> None:
    nlp = null_neg_log10_p(np.random.default_rng(6), 50_000)
    series = qq_series("all", nlp, keep_all_below=1e-3, resolution=0.01)
    assert series.n_variants == 50_000
    assert np.all(np.diff(series.expected) <= 0)
    assert np.all(np.diff(series.observed) <= 0)
    assert series.observed[0] == pytest.approx(nlp.max())


def test_confidence_band_brackets_the_null_diagonal() -> None:
    band = qq_confidence_band(1_000_000, 0.95)
    assert band.expected.size <= 400
    assert np.all(band.lower < band.expected)
    assert np.all(band.expected < band.upper)


def test_confidence_band_covers_the_null_order_statistic_at_its_level() -> None:
    n, rank = 1_000, 10
    rng = np.random.default_rng(7)
    draws = np.sort(rng.uniform(size=(4_000, n)), axis=1)[:, rank - 1]
    band = qq_confidence_band(n, 0.9)
    at_rank = int(
        np.argmin(
            np.abs(band.expected - expected_neg_log10_p(np.array([rank - 1.0]), n)[0])
        )
    )
    nlp = -np.log10(draws)
    covered = (nlp >= band.lower[at_rank]) & (nlp <= band.upper[at_rank])
    assert covered.mean() == pytest.approx(0.9, abs=0.03)
