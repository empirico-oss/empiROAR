"""End-to-end tests for ``to_pandas`` on accessors and result sets."""

from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("pandas")

import pandas as pd

from empiroar.results import GwasResults, filters


def test_to_pandas_results_filter_sort(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.filter(filters.phenotypes("phen1")).sort("p_value").to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 6
    assert (df["phenotype_id"] == "phen1").all()
    assert df["p_value"].to_list() == [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]


def test_to_pandas_limit(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.to_pandas(limit=10)
    assert len(df) == 10


def test_to_pandas_has_no_implicit_row_limit(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    assert len(gwas.results.to_pandas()) == gwas.results.count_rows()


def test_to_pandas_forwards_pandas_options(iter1_gwas_fixture: pathlib.Path) -> None:
    """Options reach ``pyarrow.Table.to_pandas`` unchanged."""
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.results.to_pandas(strings_to_categorical=True)
    assert isinstance(df["phenotype_id"].dtype, pd.CategoricalDtype)
    plain = gwas.results.to_pandas()
    assert not isinstance(plain["phenotype_id"].dtype, pd.CategoricalDtype)


def test_to_pandas_does_not_force_self_destruct() -> None:
    """Only caller-supplied options are forwarded; no hidden defaults are added."""
    from empiroar.results._dataframes import ArrowDataFrameConversions

    class RecordingTable:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def to_pandas(self, **options: object) -> pd.DataFrame:
            self.calls.append(options)
            return pd.DataFrame()

    table = RecordingTable()

    class Source(ArrowDataFrameConversions):
        def _empiroar_arrow_table_for_integrations(self, limit: int | None = None):
            return table

    Source().to_pandas()
    Source().to_pandas(split_blocks=True)
    assert table.calls == [{}, {"split_blocks": True}]


def test_to_pandas_metadata(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    df = gwas.metadata.to_pandas()
    assert len(df) == 2


def test_to_pandas_metadata_limit(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    assert len(gwas.metadata.to_pandas(limit=1)) == 1


def test_to_pandas_result_set(iter1_gwas_fixture: pathlib.Path) -> None:
    gwas = GwasResults.from_path(str(iter1_gwas_fixture))
    rs = gwas.results.take(3)
    df = rs.to_pandas()
    assert len(df) == 3
    assert len(rs.to_pandas(limit=2)) == 2
