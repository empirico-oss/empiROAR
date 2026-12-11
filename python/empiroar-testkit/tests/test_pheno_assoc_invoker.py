"""Integration tests for the testkit pheno-assoc invoker + reader wiring.

Exercises the full seam that makes pheno-assoc runnable through the testkit
(so e2e coverage goes through testkit rather than a bash script): the
``PhenoAssocDefaultInvocationStrategy`` -> ``invoke_pheno_assoc_pyo3`` path and
the ``pheno_assoc_results`` output reader / parquet-compare check applicability.
"""

from __future__ import annotations

import pathlib

import pytest

from empiroar.core import PhenoAssocConfig
from empiroar.results import PhenoAssocResults

from empiroar.testkit.core.checks.parquet import ParquetTableCompare, is_parquet_type
from empiroar.testkit.core.invokers import (
    EmpiroarInvoker,
    PhenoAssocDefaultInvocationStrategy,
    code_version_from_settings,
)
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution
from empiroar.testkit.core.readers import DEFAULT_READERS, get_reader
from empiroar.testkit.settings import (
    EmpiroarSettings,
    TestkitSettings,
    configure_settings,
    reset_settings,
)
from pheno_assoc_inputs import build_minimal_pheno_assoc_config

_PHENO_ASSOC_OUTPUT = OutputSpec(name="results", output_type="pheno_assoc_results")


@pytest.fixture
def minimal_pheno_assoc_config(tmp_path: pathlib.Path) -> PhenoAssocConfig:
    return build_minimal_pheno_assoc_config(tmp_path)


def test_default_strategy_spec_identity() -> None:
    strategy = PhenoAssocDefaultInvocationStrategy()
    assert strategy.spec.tool == "pheno-assoc"
    assert strategy.spec.variant == "default"


def test_pheno_assoc_results_is_parquet_comparable() -> None:
    assert is_parquet_type("pheno_assoc_results")
    assert ParquetTableCompare().applies_to("pheno_assoc_results")


def test_empiroar_invoker_pyo3_materializes_pheno_assoc(
    minimal_pheno_assoc_config: PhenoAssocConfig,
    tmp_path: pathlib.Path,
) -> None:
    reset_settings()
    configure_settings(
        settings=TestkitSettings(
            empiroar=EmpiroarSettings(
                build_profile="debug",
                feature_flags="pheno-analysis",
            )
        )
    )

    out_dir = tmp_path / "pheno_assoc_output"
    code_version = code_version_from_settings()
    invoker = EmpiroarInvoker(code_version=code_version, mechanism="pyo3")
    exe = ToolExecution(
        tool="pheno-assoc",
        inputs={},
        emits=(_PHENO_ASSOC_OUTPUT,),
        config={"pheno_assoc_config": minimal_pheno_assoc_config},
    )

    run_ref = invoker.invoke(exe, str(out_dir), PhenoAssocDefaultInvocationStrategy())

    assert run_ref.run_id
    # pheno-assoc echoes the output dir it was given (with a trailing slash from
    # the config shim); compare slash-insensitively.
    assert run_ref.output_path.rstrip("/") == str(out_dir).rstrip("/")
    assert run_ref.tool == "pheno-assoc"
    assert run_ref.code_version.invocation_mechanism == "pyo3"
    assert out_dir.is_dir()

    reader = get_reader("pheno_assoc_results", run_ref.output_path, DEFAULT_READERS)
    assert isinstance(reader, PhenoAssocResults)
    assert reader.output_path.rstrip("/") == str(out_dir).rstrip("/")

    # The typed reader now surfaces run metadata (duration + optional resource
    # profile): perf-vs-baseline can consume it. Assert the sidecar round-trips.
    metadata_records = list(reader.metadata.to_records())
    assert len(metadata_records) == 1
    run_metadata = metadata_records[0]
    assert run_metadata.run_id == run_ref.run_id
    assert run_metadata.duration_seconds >= 0.0

    # `sample_set_id` and `response_id` are partition columns: they live in the
    # Hive path, not in the file body. Globbing the explicit partition layout
    # (rather than a bare `rglob`) pins that the writer actually laid the tree
    # out that way, and keeps any non-result parquet under the output root out.
    assert sorted(out_dir.glob("sample_set_id=*/response_id=*/*.parquet")), (
        "pheno-assoc should emit at least one result parquet under sample_set_id=*/response_id=*/"
    )
    # Read through the typed reader rather than the raw files: partition columns
    # (`sample_set_id`, `response_id`) live in the Hive path, not the file body,
    # so only a partition-aware read surfaces the full logical schema.
    records = list(reader.results.to_records())
    # total_results_count in metadata equals the emitted result-row count.
    assert run_metadata.analysis_specific.total_results_count == len(records)
    # Both partition columns must come back reconstructed from the path. The
    # record dataclass is built positionally from the physical batch, so a
    # missing reconstruction surfaces as a translation error or a null rather
    # than a wrong value -- and nothing else here reads `sample_set_id`.
    assert {r.sample_set_id for r in records} == {"all_samples"}
    assert "qt_response" in {r.response_id for r in records}
    # Signal predictor x qt response recovers the planted covariate-adjusted beta.
    signal_rows = [
        r
        for r in records
        if r.predictor_id == "prot_signal" and r.response_id == "qt_response"
    ]
    assert len(signal_rows) == 1
    signal = signal_rows[0]
    assert signal.beta is not None
    assert abs(signal.beta - 2.0) < 0.2
    assert signal.r_adjusted is not None
    # A continuous predictor against a quantitative response has no case/control
    # split on either axis, and both type columns say so independently. Asserted
    # here because the record is built positionally, so a mis-ordered field lands as
    # a wrong value rather than an error.
    assert signal.predictor_type == "quantitative"
    assert signal.response_type == "quantitative"
    assert signal.n_predictor_cases is None
    assert signal.n_response_cases is None
    # No 2x2 exists for a quantitative axis, which is the column's only null cause.
    assert signal.fisher_p is None
    # Master-level moments of both columns, so a z-scored beta is invertible.
    assert signal.predictor_sd is not None
    assert signal.response_sd is not None
