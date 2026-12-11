"""Definitions exercising in-process check execution.

Two independent assets, each with one ``blocking=True`` check: one that passes
and one that fails. Kept free of resources and fixtures so a test can materialize
either one through the real runner path without touching empiroar or S3.
"""

from __future__ import annotations

import dagster as dg

IN_PROCESS_CHECK_MODULE = "in_process_check_definitions"

PASSING_ASSET_KEY = dg.AssetKey(["check_probe", "passing"])
FAILING_ASSET_KEY = dg.AssetKey(["check_probe", "failing"])


@dg.asset(key=PASSING_ASSET_KEY, tags={"case": "check_probe_passing"})
def passing_asset() -> int:
    return 1


@dg.asset(key=FAILING_ASSET_KEY, tags={"case": "check_probe_failing"})
def failing_asset() -> int:
    return 1


@dg.asset_check(asset=passing_asset, name="probe_passes", blocking=True)
def probe_passes() -> dg.AssetCheckResult:
    return dg.AssetCheckResult(passed=True)


@dg.asset_check(asset=failing_asset, name="probe_fails", blocking=True)
def probe_fails() -> dg.AssetCheckResult:
    return dg.AssetCheckResult(passed=False, severity=dg.AssetCheckSeverity.ERROR)


defs = dg.Definitions(
    assets=[passing_asset, failing_asset],
    asset_checks=[probe_passes, probe_fails],
)
