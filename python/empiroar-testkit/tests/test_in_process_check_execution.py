"""Regression tests for check execution in the ``--in-process`` run path.

`--in-process` runs must execute asset checks: otherwise every asset reports
``NO_CHECKS`` and the run reports ``PASS`` even for ``blocking=True`` specs, so
a green from that command is not evidence any assertion held. Two independent
defects would produce that:

* the runner filtered every node through ``node_matches_selection``, which an
  ``AssetChecksDefinition`` can never satisfy — it carries no asset keys and no
  tags of its own — so checks were dropped whenever ``--select`` was given;
* ``dg.materialize`` defaults to ``raise_on_error=True``, so a check that did run
  and fail raised out of the runner instead of returning a failed outcome the
  caller can report on.
"""

from __future__ import annotations

import dagster as dg
import pytest

from empiroar.testkit.dagster.runner import RunOutcome, RunRequest, run_selected_assets
from empiroar.testkit.dagster.selection import (
    resolve_selection_tokens,
    select_nodes_to_materialize,
)
from in_process_check_definitions import (
    FAILING_ASSET_KEY,
    IN_PROCESS_CHECK_MODULE,
    PASSING_ASSET_KEY,
    defs,
)


def _assets() -> list[object]:
    return list(defs.assets or [])


def _checks() -> list[object]:
    return list(defs.asset_checks or [])


@pytest.mark.parametrize(
    "select",
    ["case:check_probe_passing", "check_probe/passing", "check_probe/*"],
)
def test_selection_includes_checks_of_selected_asset(select: str) -> None:
    nodes = select_nodes_to_materialize(
        _assets(), _checks(), resolve_selection_tokens(select)
    )
    check_keys = {
        check_key for node in nodes for check_key in getattr(node, "check_keys", ())
    }
    assert dg.AssetCheckKey(PASSING_ASSET_KEY, "probe_passes") in check_keys


def test_selection_excludes_checks_of_unselected_assets() -> None:
    nodes = select_nodes_to_materialize(
        _assets(), _checks(), resolve_selection_tokens("case:check_probe_passing")
    )
    asset_keys = {key for node in nodes for key in getattr(node, "keys", ())}
    check_keys = {
        check_key for node in nodes for check_key in getattr(node, "check_keys", ())
    }
    assert FAILING_ASSET_KEY not in asset_keys
    assert dg.AssetCheckKey(FAILING_ASSET_KEY, "probe_fails") not in check_keys


def test_selection_without_tokens_keeps_every_check() -> None:
    nodes = select_nodes_to_materialize(_assets(), _checks(), None)
    check_keys = {
        check_key for node in nodes for check_key in getattr(node, "check_keys", ())
    }
    assert check_keys == {
        dg.AssetCheckKey(PASSING_ASSET_KEY, "probe_passes"),
        dg.AssetCheckKey(FAILING_ASSET_KEY, "probe_fails"),
    }


def _run(select: str) -> tuple[RunOutcome, dg.DagsterInstance]:
    instance = dg.DagsterInstance.ephemeral()
    outcome = run_selected_assets(
        RunRequest(
            module=IN_PROCESS_CHECK_MODULE,
            select=select,
            resources={},
            instance=instance,
        )
    )
    return outcome, instance


def _evaluation(
    instance: dg.DagsterInstance, check_key: dg.AssetCheckKey
) -> dg.AssetCheckEvaluation | None:
    records = instance.event_log_storage.get_asset_check_execution_history(
        check_key, limit=1
    )
    assert records, f"no execution recorded for {check_key}"
    return records[0].evaluation


def test_in_process_run_executes_a_passing_blocking_check() -> None:
    outcome, instance = _run("case:check_probe_passing")
    assert outcome.success is True
    evaluation = _evaluation(
        instance, dg.AssetCheckKey(PASSING_ASSET_KEY, "probe_passes")
    )
    assert evaluation is not None
    assert evaluation.passed is True


def test_failing_blocking_check_fails_the_run_without_raising() -> None:
    outcome, instance = _run("case:check_probe_failing")
    assert outcome.success is False
    evaluation = _evaluation(
        instance, dg.AssetCheckKey(FAILING_ASSET_KEY, "probe_fails")
    )
    assert evaluation is not None
    assert evaluation.passed is False
