from empiroar.testkit.core.value_objects import CheckResult, Metric


def test_success_defaults() -> None:
    result = CheckResult.success()

    assert result.assessment == "success"
    assert result.details == {}
    assert result.metrics == ()
    assert result.artifacts == ()
    assert result.consumed == ()
    assert result.baseline_ref is None
    assert result.skip_reason is None


def test_success_round_trips_all_supported_values() -> None:
    metric = Metric(name="m", value=1.0)

    result = CheckResult.success(
        details={"a": 1},
        metrics=(metric,),
        consumed=("gwas_results",),
        baseline_ref="s3://b/x",
    )

    assert result.details == {"a": 1}
    assert result.metrics == (metric,)
    assert result.consumed == ("gwas_results",)
    assert result.baseline_ref == "s3://b/x"


def test_fail_round_trips_baseline_ref() -> None:
    result = CheckResult.fail(
        details={"error": "x"},
        baseline_ref="s3://b/x",
    )

    assert result.assessment == "fail"
    assert result.details == {"error": "x"}
    assert result.baseline_ref == "s3://b/x"


def test_skip_retains_reason_metrics_and_consumed() -> None:
    metric = Metric(name="m", value=1.0)

    result = CheckResult.skip(
        "no baseline",
        metrics=(metric,),
        consumed=("gwas_results",),
    )

    assert result.assessment == "skip"
    assert result.skip_reason == "no baseline"
    assert result.metrics == (metric,)
    assert result.consumed == ("gwas_results",)


def test_error_sets_error_details() -> None:
    result = CheckResult.error("boom")

    assert result.assessment == "error"
    assert result.details == {"error": "boom"}


def test_error_merges_details() -> None:
    result = CheckResult.error("boom", details={"k": "v"})

    assert result.details == {"error": "boom", "k": "v"}
