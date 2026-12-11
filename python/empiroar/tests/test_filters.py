"""Tests for empiroar.results.filters."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import pyarrow
import pyarrow.dataset as ds
import pytest

from empiroar.results import GwasResults, filters as F
from empiroar.results.engines._compile import compile_filter
from empiroar.results.filters import Filter


def _table() -> pyarrow.Table:
    return pyarrow.table(
        {
            "phenotype_id": ["phen1", "phen2", "phen1", "phen3"],
            "chrom": ["chr1", "chr2", "chr2", "chr1"],
            "sample_set_id": ["eur", "eur", "afr", "afr"],
            "value": [1, 2, 3, 4],
        }
    )


def _filtered_row_values(filter: Filter) -> list[int]:
    dataset = ds.dataset(_table())
    expr = compile_filter(filter)
    out = dataset.to_table(filter=expr, columns=["value"])
    return out.column("value").to_pylist()


def test_compound_or_of_and_matches_expected_rows() -> None:
    filt = F.or_(
        F.and_(
            F.phenotypes("phen1", "phen2"),
            F.chroms("chr1", "chr2"),
        ),
        F.sample_set("eur"),
    )
    assert sorted(_filtered_row_values(filt)) == [1, 2, 3]


def test_not_excludes_matching_partition_rows() -> None:
    filt = F.and_(F.phenotypes("phen1"), F.not_(F.chroms("chr1")))
    assert _filtered_row_values(filt) == [3]


@pytest.mark.parametrize(
    ("alias", "plural", "value"),
    [
        (F.sample_set, F.sample_sets, "eur"),
        (F.outcome, F.outcomes, "cad"),
    ],
)
def test_alias_matches_plural_for_a_single_value(
    alias: Callable[..., Filter],
    plural: Callable[..., Filter],
    value: str,
) -> None:
    assert alias(value) == plural(value)


def test_filter_and_or_invert_operators() -> None:
    phen1 = F.phenotypes("phen1")
    chr1 = F.chroms("chr1")
    combined = phen1 & chr1
    assert isinstance(combined, Filter)
    assert sorted(_filtered_row_values(combined)) == [1]

    either = phen1 | F.sample_sets("afr")
    assert sorted(_filtered_row_values(either)) == [1, 3, 4]

    excluded = ~F.phenotypes("phen1")
    assert _filtered_row_values(excluded) == [2, 4]


def test_filter_equality_compares_expression_strings() -> None:
    left = F.phenotypes("phen1")
    right = F.phenotypes("phen1")
    other = F.chroms("chr1")
    assert left == right
    assert left != other


def test_filter_refuses_to_combine_with_non_filters() -> None:
    filt = F.phenotypes("phen1")
    with pytest.raises(TypeError):
        filt & object()
    with pytest.raises(TypeError):
        filt | object()
    assert (filt == object()) is False


@pytest.mark.parametrize(
    ("factory", "args"),
    [
        (F.phenotypes, ()),
        (F.chroms, ()),
        (F.outcomes, ()),
        (F.sample_sets, ()),
        (F.and_, ()),
        (F.or_, ()),
    ],
)
def test_empty_arguments_raise(
    factory: Callable[..., Filter],
    args: tuple[object, ...],
) -> None:
    with pytest.raises(ValueError):
        factory(*args)


class TestFilterCountRowsRoundTrip:
    """Round-trip filter tests against the real iter-1 fixture via GwasResults."""

    def test_chroms_filter_count_rows(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        assert gwas.results.filter(F.chroms("chr1")).count_rows() == 9

    def test_and_filter_count_rows(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        filt = F.and_(F.phenotypes("phen1"), F.chroms("chr1"))
        assert gwas.results.filter(filt).count_rows() == 3
