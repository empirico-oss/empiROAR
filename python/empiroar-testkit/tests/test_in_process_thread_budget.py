"""Regression coverage for process-global budgets in testkit in-process runs."""

from __future__ import annotations

import dagster as dg
import pytest

from empiroar.testkit.cli.commands import _validate_in_process_thread_budgets
from empiroar.testkit.dagster.reporting import list_cases_from_defs


THREAD_BUDGET_METADATA_KEY = "empiroar_process_thread_budget"


def _definitions_with_budgets(*budgets: int) -> dg.Definitions:
    assets = []
    for index, budget in enumerate(budgets):

        @dg.asset(
            name=f"budget_{index}",
            metadata={THREAD_BUDGET_METADATA_KEY: budget},
        )
        def budget_asset() -> None:
            return None

        assets.append(budget_asset)
    return dg.Definitions(assets=assets)


def test_in_process_two_budget_case_fails_before_materialization() -> None:
    definitions = _definitions_with_budgets(1, 8)

    with pytest.raises(
        SystemExit,
        match=(
            r"--in-process.*single process-global Rayon budget.*"
            r"budget_0=1.*budget_1=8.*subprocess"
        ),
    ):
        _validate_in_process_thread_budgets(
            definitions,
            list_cases_from_defs(definitions),
        )


def test_in_process_equal_budgets_are_accepted() -> None:
    definitions = _definitions_with_budgets(4, 4)

    _validate_in_process_thread_budgets(
        definitions,
        list_cases_from_defs(definitions),
    )
