"""Tests for empiroar.results.sort."""

from __future__ import annotations

import pytest

from empiroar.results.sort import Sort, sort_from_columns


def test_sort_single_column_descending() -> None:
    sort = Sort(columns=("p_value",), increasing=False)
    assert sort.to_pa_sort_keys() == [("p_value", "descending")]


def test_sort_per_column_directions() -> None:
    sort = Sort(columns=("p_value", "chrom"), increasing=(True, False))
    assert sort.to_pa_sort_keys() == [
        ("p_value", "ascending"),
        ("chrom", "descending"),
    ]


def test_sort_rejects_mismatched_increasing_tuple_length() -> None:
    with pytest.raises(ValueError, match="increasing tuple length"):
        Sort(columns=("a", "b"), increasing=(True,))


def test_sort_from_columns_requires_at_least_one_column() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        sort_from_columns()


def test_sort_from_columns_defaults_to_ascending() -> None:
    sort = sort_from_columns("p_value", "chrom")
    assert sort.columns == ("p_value", "chrom")
    assert sort.increasing is True
    assert sort.to_pa_sort_keys() == [
        ("p_value", "ascending"),
        ("chrom", "ascending"),
    ]
