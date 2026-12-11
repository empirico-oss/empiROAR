import dagster as dg

from empiroar.testkit.core.value_objects import CheckResult
from empiroar.testkit.dagster.checks import check_result_to_asset_check
from empiroar.testkit.dagster.reporting_models import CheckReport


def _asset_check(result: CheckResult) -> dg.AssetCheckResult:
    return check_result_to_asset_check(
        result,
        check_name="c",
        asset_key=dg.AssetKey(["a"]),
    )


def test_success_is_a_passing_warn_asset_check() -> None:
    result = _asset_check(CheckResult.success())

    assert result.passed is True
    assert result.severity is dg.AssetCheckSeverity.WARN


def test_success_with_perf_warnings_is_a_passing_warn_asset_check() -> None:
    result = _asset_check(CheckResult.success(details={"perf_warnings": ["slower"]}))

    assert result.passed is True
    assert result.severity is dg.AssetCheckSeverity.WARN
    assert result.description == "slower"


def test_fail_is_a_failing_error_asset_check() -> None:
    result = _asset_check(CheckResult.fail(details={"error": "boom"}))

    assert result.passed is False
    assert result.severity is dg.AssetCheckSeverity.ERROR


def test_error_is_a_failing_error_asset_check() -> None:
    result = _asset_check(CheckResult.error("boom"))

    assert result.passed is False
    assert result.severity is dg.AssetCheckSeverity.ERROR


def test_skip_is_a_passing_warn_asset_check() -> None:
    result = _asset_check(CheckResult.skip("no baseline"))

    assert result.passed is True
    assert result.severity is dg.AssetCheckSeverity.WARN
    assert result.description == "no baseline"


def test_assessment_statuses() -> None:
    assert CheckReport.from_row({"assessment": "success"}).status == "PASS"
    assert CheckReport.from_row({"assessment": "fail"}).status == "FAIL"
    assert CheckReport.from_row({"assessment": "error"}).status == "FAIL"
    assert CheckReport.from_row({"assessment": "skip"}).status == "SKIP"
    assert CheckReport.from_row({"assessment": "pass"}).status == "PASS"
    assert CheckReport.from_row({"assessment": None}).status == "SKIP"
