"""Unit tests for type-driven default check policy and applicability."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pytest

from empiroar.testkit.core.checks.base import CheckContext
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.checks.parquet import ParquetTableCompare, is_parquet_type
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.checks.policy import (
    build_check_instance,
    resolve_default_check_specs,
    serialize_check_params,
)
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.primitives import (
    CheckSpec,
    OutputSpec,
    TestCase,
    ToolExecution,
    resolved_output_key,
)
from empiroar.testkit.core.value_objects import CodeVersion


@dataclass
class _StubReader:
    output_path: str
    metadata: object | None = None


@pytest.mark.parametrize(
    ("output_type", "expected"),
    [
        ("roar_dataset", True),
        ("loco_offsets", True),
        ("gwas_results", True),
        ("artifact", False),
    ],
)
def test_is_parquet_type(output_type: str, expected: bool) -> None:
    assert is_parquet_type(output_type) is expected


def test_parquet_table_compare_applies_to_distinct_parquet_types() -> None:
    check = ParquetTableCompare()
    assert check.applies_to("roar_dataset")
    assert check.applies_to("loco_offsets")
    assert not check.applies_to("artifact")


def test_pvalue_concordance_applies_only_to_gwas_results() -> None:
    check = PValueConcordance()
    assert check.applies_to("gwas_results")
    assert not check.applies_to("loco_offsets")


def test_perf_vs_baseline_applies_to_gwas_and_wgr_outputs() -> None:
    check = PerfVsBaseline()
    assert check.applies_to("gwas_results")
    assert check.applies_to("loco_offsets")
    assert check.applies_to("pheno_assoc_results")
    assert check.applies_to("ld_clump")
    assert check.applies_to("ld_pairs")
    assert not check.applies_to("roar_dataset")


def test_resolve_default_check_specs_for_gwas_results() -> None:
    specs = resolve_default_check_specs(
        OutputSpec(name="gwas_results", output_type="gwas_results")
    )
    names = {spec.name for spec in specs}
    assert names == {"pvalues_align", "perf_within_baseline"}
    for spec in specs:
        assert spec.primary_output == "gwas_results"
        assert spec.compare_to_baseline is True
        assert spec.check.applies_to("gwas_results")


def test_resolve_default_check_specs_for_loco_offsets() -> None:
    specs = resolve_default_check_specs(
        OutputSpec(name="loco_offsets", output_type="loco_offsets")
    )
    assert [spec.name for spec in specs] == ["perf_within_baseline"]
    assert (
        resolved_output_key(specs[0].check, specs[0].primary_output) == "loco_offsets"
    )


def test_resolve_default_check_specs_for_pheno_assoc_results() -> None:
    specs = resolve_default_check_specs(
        OutputSpec(name="results", output_type="pheno_assoc_results")
    )
    names = {spec.name for spec in specs}
    assert names == {"parquet_tables_match", "perf_within_baseline"}
    for spec in specs:
        assert spec.primary_output == "results"
        assert spec.compare_to_baseline is True
        assert spec.check.applies_to("pheno_assoc_results")


@pytest.mark.parametrize(
    "check",
    [
        PValueConcordance(rtol=1e-3, atol=1e-6),
        PerfVsBaseline(output_key="gwas_results"),
        ParquetTableCompare(output_key="roar_dataset", name="parquet_tables_match"),
    ],
)
def test_check_params_round_trip(
    check: PValueConcordance | PerfVsBaseline | ParquetTableCompare,
) -> None:
    params = serialize_check_params(check)
    restored = type(check)(**params)
    assert restored == check


def test_build_check_instance_round_trips_serialized_params() -> None:
    check = PValueConcordance(rtol=2e-4, atol=3e-7, name="custom_pvalues")
    params = serialize_check_params(check)
    restored = build_check_instance("PValueConcordance", params)
    assert restored == check


def test_build_check_instance_unknown_name_lists_known_checks() -> None:
    local_checks = {"PValueConcordance": PValueConcordance}
    with pytest.raises(ValueError, match="unknown check type 'Nope'"):
        build_check_instance("Nope", {}, checks=local_checks)


def test_case_config_validate_checks_fails_at_build_time_with_known_names() -> None:
    from empiroar.testkit.core.case_config import (
        CaseConfig,
        CheckConfig,
        ToolExecutionConfigFull,
    )

    case = CaseConfig(
        name="bad_checks",
        tool_executions=[
            ToolExecutionConfigFull(
                tool="gwas",
                inputs={},
                emits=["gwas_results"],
            )
        ],
        checks=[
            CheckConfig(
                name="typo",
                check="PValueConcordac",  # typo: missing trailing 'e'
                primary_output="gwas_results",
            )
        ],
    )
    with pytest.raises(ValueError, match="unknown check type 'PValueConcordac'"):
        case.validate_checks(checks={"PValueConcordance": PValueConcordance})


def test_check_config_from_check_spec() -> None:
    from empiroar.testkit.core.case_config import CheckConfig

    spec = CheckSpec(
        name="pvalues_align",
        check=PValueConcordance(rtol=1e-3, atol=1e-6),
        kind="assessment",
        primary_output="gwas_results",
        compare_to_baseline=True,
        baseline_kind="correctness",
    )
    config = CheckConfig.from_check_spec(spec)
    assert config.name == spec.name
    assert config.check == "PValueConcordance"
    assert config.params == serialize_check_params(spec.check)
    assert build_check_instance(config.check, config.params) == spec.check


def test_validate_check_spec_rejects_inapplicable_check() -> None:
    emit_specs = {"loco_offsets": OutputSpec("loco_offsets", "loco_offsets")}
    spec = CheckSpec(
        name="pvalues_align",
        check=PValueConcordance(),
        kind="assessment",
        primary_output="loco_offsets",
    )
    with pytest.raises(
        ValueError, match="does not apply to output type 'loco_offsets'"
    ):
        CheckSpec.validate_check_spec(spec, emit_specs)


def test_validate_check_spec_rejects_unknown_primary_output() -> None:
    emit_specs = {"gwas_results": OutputSpec("gwas_results", "gwas_results")}
    spec = CheckSpec(
        name="pvalues_align",
        check=PValueConcordance(),
        kind="assessment",
        primary_output="missing_output",
    )
    with pytest.raises(ValueError, match="primary_output 'missing_output'"):
        CheckSpec.validate_check_spec(spec, emit_specs)


def test_validate_check_spec_rejects_output_key_not_in_declared_outputs() -> None:
    emit_specs = {
        "gwas_results": OutputSpec("gwas_results", "gwas_results"),
        "loco_offsets": OutputSpec("loco_offsets", "loco_offsets"),
    }
    spec = CheckSpec(
        name="perf_within_baseline",
        check=PerfVsBaseline(output_key="loco_offsets"),
        kind="assessment",
        primary_output="gwas_results",
    )
    with pytest.raises(ValueError, match="output_key 'loco_offsets' must be one of"):
        CheckSpec.validate_check_spec(spec, emit_specs)


def test_validate_check_spec_allows_peer_output_key_via_also_consumes() -> None:
    emit_specs = {
        "gwas_results": OutputSpec("gwas_results", "gwas_results"),
        "loco_offsets": OutputSpec("loco_offsets", "loco_offsets"),
    }
    spec = CheckSpec(
        name="perf_within_baseline",
        check=PerfVsBaseline(output_key="loco_offsets"),
        kind="assessment",
        primary_output="gwas_results",
        also_consumes=("loco_offsets",),
    )
    CheckSpec.validate_check_spec(spec, emit_specs)


def test_validate_check_spec_rejects_also_consumes_for_artifact_kind() -> None:
    emit_specs = {
        "gwas_results": OutputSpec("gwas_results", "gwas_results"),
        "loco_offsets": OutputSpec("loco_offsets", "loco_offsets"),
    }
    spec = CheckSpec(
        name="comparison_plot",
        check=PValueConcordance(),
        kind="artifact",
        primary_output="gwas_results",
        also_consumes=("loco_offsets",),
    )
    with pytest.raises(
        ValueError, match="kind='artifact' does not support also_consumes"
    ):
        CheckSpec.validate_check_spec(spec, emit_specs)


def test_output_spec_defaults_output_type_to_name() -> None:
    spec = OutputSpec("gwas_results")
    assert spec.output_type == "gwas_results"
    assert spec.effective_output_type() == "gwas_results"


def test_test_case_accepts_valid_checks() -> None:
    TestCase(
        name="example",
        tool_executions=(
            ToolExecution(
                tool="gwas",
                inputs={},
                emits=(OutputSpec("gwas_results", "gwas_results"),),
            ),
        ),
        checks=(
            CheckSpec(
                name="pvalues_align",
                check=PValueConcordance(),
                kind="assessment",
                primary_output="gwas_results",
            ),
        ),
    )


def test_test_case_rejects_inapplicable_check() -> None:
    with pytest.raises(
        ValueError, match="does not apply to output type 'loco_offsets'"
    ):
        TestCase(
            name="bad_case",
            tool_executions=(
                ToolExecution(
                    tool="wgr",
                    inputs={},
                    emits=(OutputSpec("loco_offsets", "loco_offsets"),),
                ),
            ),
            checks=(
                CheckSpec(
                    name="pvalues_align",
                    check=PValueConcordance(),
                    kind="assessment",
                    primary_output="loco_offsets",
                ),
            ),
        )


def test_parquet_table_compare_matches_identical_outputs(tmp_path: Path) -> None:
    baseline_root = tmp_path / "baseline"
    current_root = tmp_path / "current"
    for root in (baseline_root, current_root):
        root.mkdir()
        pl.DataFrame({"id": [1, 2], "value": [0.1, 0.2]}).write_parquet(
            root / "data.parquet"
        )

    check = ParquetTableCompare(output_key="dataset", name="parquet_tables_match")
    ctx = CheckContext(
        outputs={"dataset": _StubReader(str(current_root))},
        baseline=_StubReader(str(baseline_root)),
        code_version=CodeVersion(
            commit="abc",
            tool_version="0.1",
            build_profile="dev",
            feature_flags="",
            target_arch="aarch64",
            invocation_mechanism="pyo3",
        ),
        env_class=EnvironmentClass(name="local"),
    )
    result = check.evaluate(ctx)
    assert result.assessment == "success"
