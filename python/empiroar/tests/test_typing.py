"""Runtime narrowing and static typing tests for accessor chain and ResultSet.

Static type errors (e.g. WgrResults.from_run(gwas_handle) is wrong type) are
validated via pyright in CI (`just py-pyright`). This file covers runtime
structural assertions that complement the static checks.
"""

from __future__ import annotations

import pathlib

import pytest

from empiroar.results import GwasResults, filters
from empiroar.results.accessors.results import ResultsAccessor
from empiroar.results.records.results import GwasResultRecord, ResultSet


class TestAccessorTypeNarrowing:
    """Verify runtime types and state produced by accessor chaining."""

    def test_base_accessor_is_results_accessor(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        assert isinstance(gwas.results, ResultsAccessor)
        assert gwas.results.filter_spec is None
        assert gwas.results.sort_spec is None

    def test_filter_returns_results_accessor_with_filter_spec(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        filtered = gwas.results.filter(filters.phenotypes("phen1"))
        assert isinstance(filtered, ResultsAccessor)
        assert filtered.filter_spec is not None
        assert filtered.sort_spec is None

    def test_sort_on_base_returns_results_accessor_with_sort_spec(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        sorted_acc = gwas.results.sort("p_value")
        assert isinstance(sorted_acc, ResultsAccessor)
        assert sorted_acc.filter_spec is None
        assert sorted_acc.sort_spec is not None

    def test_filter_then_sort_carries_both_specs(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        acc = gwas.results.filter(filters.phenotypes("phen1")).sort("p_value")
        assert isinstance(acc, ResultsAccessor)
        assert acc.filter_spec is not None
        assert acc.sort_spec is not None
        reverse = gwas.results.sort("p_value").filter(filters.phenotypes("phen1"))
        assert isinstance(reverse, ResultsAccessor)
        assert reverse.filter_spec is not None
        assert reverse.sort_spec is not None

    def test_chained_filter_raises_type_error(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        filtered = gwas.results.filter(filters.phenotypes("phen1"))
        with pytest.raises(TypeError, match="already has a filter"):
            filtered.filter(filters.chroms("1"))

    def test_chained_sort_raises_type_error(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        sorted_acc = gwas.results.sort("p_value")
        with pytest.raises(TypeError, match="already has a sort"):
            sorted_acc.sort("maf")


class TestResultSetTyping:
    """Verify ResultSet generic container behavior."""

    def test_take_returns_result_set(self, iter1_gwas_fixture: pathlib.Path) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        rs = gwas.results.take(3)
        assert isinstance(rs, ResultSet)

    def test_result_set_slice_returns_list(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        rs = gwas.results.take(5)
        sliced = rs[1:3]
        assert isinstance(sliced, list)
        assert len(sliced) == 2
        assert isinstance(rs[0], GwasResultRecord)

    def test_result_set_supports_arrow_materialization(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        gwas = GwasResults.from_path(str(iter1_gwas_fixture))
        rs = gwas.results.take(3)
        assert hasattr(rs, "_empiroar_arrow_table_for_integrations")
        table = rs._empiroar_arrow_table_for_integrations()
        assert table.num_rows == 3
        assert rs._empiroar_arrow_table_for_integrations(limit=2).num_rows == 2


# ---------------------------------------------------------------------------
# Static type error documentation (for pyright / CI)
# ---------------------------------------------------------------------------
#
# The following is a type error that pyright should flag when run in CI:
#
#   from empiroar.core import GwasConfig
#   from empiroar.results import WgrResults
#   handle = GwasConfig(...).run()
#   WgrResults.from_run(handle)  # ERROR: RunHandle[GwasConfig, ...] not assignable to RunHandle[WgrConfig, ...]
#
# `just py-pyright` verifies it statically. Since the from_run migration onto
# the native RunHandle the same mistake is also caught at runtime:
# every from_run validates the handle's tool identity and raises TypeError
# (see test_convert_run_handle.py's wrong-tool rejections and test_ld.py's
# cross-reader rejections).
