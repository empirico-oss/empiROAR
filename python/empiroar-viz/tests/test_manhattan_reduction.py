"""Chromosome layout and the streaming Manhattan point reduction."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from empiroar.integrations.viz._genome import (
    GenomeLayout,
    chrom_sort_key,
    display_name,
)
from empiroar.integrations.viz._manhattan_accumulator import (
    ManhattanAccumulator,
    ManhattanPoints,
)
from empiroar.integrations.viz._source import PlotBatch
from viz_synthetic_gwas import null_neg_log10_p


def test_chromosome_order_is_numeric_then_sex_mito_then_other_contigs() -> None:
    labels = [
        "chrX",
        "chr10",
        "chr2",
        "MT",
        "chrY",
        "chr1",
        "chrUn_gl000220",
        "XY",
        "22",
    ]
    assert sorted(labels, key=chrom_sort_key) == [
        "chr1",
        "chr2",
        "chr10",
        "22",
        "chrX",
        "chrY",
        "XY",
        "MT",
        "chrUn_gl000220",
    ]


def test_display_name_strips_chr_prefix_in_any_case() -> None:
    assert [display_name(c) for c in ("chr7", "CHRX", "Chr2", "7", "MT")] == [
        "7",
        "X",
        "2",
        "7",
        "MT",
    ]


def test_layout_offsets_are_monotone_in_canonical_order() -> None:
    layout = GenomeLayout.from_extents(
        {"chr2": 200, "chr1": 300, "chrX": 100}, gap_fraction=0.1
    )
    assert layout.chroms == ("chr1", "chr2", "chrX")
    assert layout.offsets["chr1"] == 0.0
    assert layout.offsets["chr2"] == pytest.approx(300 + 60)
    assert layout.offsets["chrX"] == pytest.approx(300 + 60 + 200 + 60)
    assert layout.total == pytest.approx(300 + 200 + 100 + 2 * 60)
    assert layout.midpoints[0] == pytest.approx(150)
    assert layout.ranks_for(["chrX", "chr1"]).tolist() == [2, 0]


def _batch(chroms: list[str], positions: np.ndarray, nlp: np.ndarray) -> PlotBatch:
    return PlotBatch(
        neg_log10_p=nlp,
        chrom=pa.array(chroms).dictionary_encode(),
        position=positions,
        variant_id=pa.array([f"{c}:{p}" for c, p in zip(chroms, positions)]),
    )


def _random_rows(n: int, seed: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    chroms = [f"chr{i}" for i in rng.integers(1, 23, size=n)]
    positions = rng.integers(1, 100_000_000, size=n)
    nlp = null_neg_log10_p(rng, n)
    return chroms, positions, nlp


def _reduce(batches: list[PlotBatch]) -> ManhattanPoints:
    accumulator = ManhattanAccumulator(
        keep_all_above=3.0, position_bin_bp=250_000, y_resolution=0.1
    )
    for batch in batches:
        accumulator.add(batch)
    return accumulator.finish()


def _background_set(points: ManhattanPoints) -> set[tuple[str, int, float]]:
    bg = points.background
    return {
        (points.chrom_labels[int(c)], int(p), round(float(y), 6))
        for c, p, y in zip(bg.chrom_ids, bg.positions, bg.neg_log10_p)
    }


def test_reduction_is_the_same_in_one_batch_or_many() -> None:
    chroms, positions, nlp = _random_rows(40_000, seed=1)
    whole = _reduce([_batch(chroms, positions, nlp)])
    pieces = _reduce(
        [
            _batch(chroms[i : i + 7_000], positions[i : i + 7_000], nlp[i : i + 7_000])
            for i in range(0, 40_000, 7_000)
        ]
    )
    assert _background_set(whole) == _background_set(pieces)
    assert sorted(whole.kept_variant_ids) == sorted(pieces.kept_variant_ids)
    assert whole.max_positions == pieces.max_positions


def test_every_row_past_threshold_is_kept_at_full_resolution() -> None:
    chroms, positions, nlp = _random_rows(50_000, seed=2)
    points = _reduce([_batch(chroms, positions, nlp)])
    expected = {f"{c}:{p}" for c, p, y in zip(chroms, positions, nlp) if y >= 3.0}
    assert set(points.kept_variant_ids) == expected
    assert np.all(points.kept.neg_log10_p >= 3.0)
    assert np.all(points.background.neg_log10_p <= 3.0)


def test_background_point_count_is_bounded_by_grid_not_rows() -> None:
    counts = []
    for n in (50_000, 400_000):
        chroms, positions, nlp = _random_rows(n, seed=3)
        counts.append(
            _reduce([_batch(chroms, positions, nlp)]).background.chrom_ids.size
        )
    cells = 22 * (100_000_000 // 250_000 + 1) * 30
    assert counts[1] < cells
    assert counts[1] < 400_000 / 2


def test_background_points_stay_inside_their_chromosome() -> None:
    chroms, positions, nlp = _random_rows(20_000, seed=4)
    points = _reduce([_batch(chroms, positions, nlp)])
    labels = points.chrom_labels
    for chrom_id, position in zip(
        points.background.chrom_ids, points.background.positions
    ):
        assert 0 <= position <= points.max_positions[labels[int(chrom_id)]]


def test_accumulator_rejects_non_positive_grid() -> None:
    with pytest.raises(ValueError, match="position_bin_bp"):
        ManhattanAccumulator(keep_all_above=3.0, position_bin_bp=0, y_resolution=0.1)
    with pytest.raises(ValueError, match="y_resolution"):
        ManhattanAccumulator(keep_all_above=3.0, position_bin_bp=1, y_resolution=0.0)
