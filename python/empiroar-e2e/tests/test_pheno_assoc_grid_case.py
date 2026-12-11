"""Unit coverage for the pheno_assoc_grid_perf case's fixtures and checks.

The case package ``empiroar.e2e.cases.pheno_assoc_grid_perf`` is an installed
distribution, so its modules import normally. The tests exercise the pure
pieces that a full ``testkit run`` would otherwise be the only place to
validate: the grid fixture shape, and the correctness/duration check logic
against a real pheno-assoc run.
"""

from __future__ import annotations

import pathlib
import types
from typing import Any, Protocol, cast

import polars as pl
import pytest
from empiroar.e2e.cases.pheno_assoc_grid_perf import checks as checks
from empiroar.e2e.cases.pheno_assoc_grid_perf import fixtures as fixtures
from empiroar.testkit.core.checks.base import CheckContext, OutputReader
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.value_objects import CodeVersion


def test_grid_spec_counts_split_binary_and_quantitative() -> None:
    spec = fixtures.GridSpec(n_predictors=25, n_responses=25, n_samples=100)
    # Every 3rd response is binary; 25 responses -> ceil(25/3)=9 binary, 16 QT.
    assert spec.n_binary_responses == 9
    assert spec.n_quantitative_responses == 16
    assert spec.n_binary_responses + spec.n_quantitative_responses == 25


def test_write_grid_trio_shapes(tmp_path: pathlib.Path) -> None:
    spec = fixtures.GridSpec(n_predictors=4, n_responses=3, n_samples=200)
    inputs = fixtures.write_grid_trio(tmp_path, spec)

    predictors = pl.read_parquet(str(inputs.predictor_dir / "predictors.parquet"))
    responses = pl.read_parquet(str(inputs.response_dir / "responses.parquet"))
    covariates = pl.read_parquet(str(inputs.covariate_dir / "covariates.parquet"))

    # person_id + one column per predictor / response.
    assert predictors.width == 1 + 4
    assert responses.width == 1 + 3
    assert covariates.width == 1 + 1
    assert predictors.height == responses.height == covariates.height == 200

    # The designated missing predictor carries leading nulls; others do not.
    missing_col = fixtures.predictor_name(1)
    assert predictors[missing_col].null_count() > 0
    assert predictors[fixtures.predictor_name(0)].null_count() == 0


class _MetadataAccessorLike(Protocol):
    """The accessor surface the checks consult on a reader's ``metadata``."""

    def to_records(self) -> list[object]: ...


class _FakeMetadataAccessor:
    """Accessor over a fixed set of records, one per run sharing a directory."""

    def __init__(self, *records: object) -> None:
        self._records = records

    def to_records(self) -> list[object]:
        return list(self._records)


class _FakeReader:
    def __init__(self, output_path: str, *records: object) -> None:
        self.output_path = output_path
        self.metadata: _MetadataAccessorLike | None = (
            _FakeMetadataAccessor(*records) if records else None
        )


def _run_grid(tmp_path: pathlib.Path, spec: Any, block_size: int) -> Any:
    """Run a real pheno-assoc over a generated grid; return a reader-like."""
    from empiroar.core import PhenoAssocConfig
    from empiroar.results import PhenoAssocResults

    inputs = fixtures.write_grid_trio(tmp_path / "inputs", spec)
    out_dir = tmp_path / "out"
    config = PhenoAssocConfig(
        str(inputs.predictor_dir),
        str(inputs.response_dir),
        str(out_dir),
        covariate_data=str(inputs.covariate_dir),
        covariates=["age"],
        sample_id_column="person_id",
        block_size=block_size,
        min_samples=10,
        normalize_predictors=False,
        normalize_responses=False,
        write_mode="overwrite",
        # One explicit thread budget for the whole shared pytest process
        # every native in-process run in the suite agrees on
        # 1, matching the pool the first run installs.
        threads=1,
    )
    config.run()
    return PhenoAssocResults.from_path(str(out_dir))


def _ctx(reader: object) -> CheckContext:
    return CheckContext(
        outputs={"pheno_assoc_results": cast(OutputReader, reader)},
        baseline=None,
        code_version=CodeVersion(
            tool_version="test", invocation_mechanism="pyo3", build_profile="debug"
        ),
        env_class=EnvironmentClass(),
    )


@pytest.mark.parametrize("block_size", [1, 4])
def test_grid_rows_check_passes_for_full_grid(
    tmp_path: pathlib.Path, block_size: int
) -> None:
    spec = fixtures.GridSpec(n_predictors=5, n_responses=4, n_samples=300)
    reader = _run_grid(tmp_path, spec, block_size)

    result = checks.PhenoAssocGridRows().evaluate(_ctx(reader))
    assert result.assessment == "success", result.details
    # 5 predictors x 4 responses = 20 rows, invariant to block size. The grid
    # fixture names its axes `pred_*` / `resp_*`, so the axes are disjoint and no
    # self-pair is skipped.
    (rows_metric,) = [m for m in result.metrics if m.name == "pheno_assoc_result_rows"]
    assert rows_metric.value == 20.0


def test_grid_rows_check_fails_on_row_mismatch(tmp_path: pathlib.Path) -> None:
    """A metadata that overstates the grid must fail the self-consistency check."""
    spec = fixtures.GridSpec(n_predictors=3, n_responses=2, n_samples=200)
    reader = _run_grid(tmp_path, spec, block_size=2)

    # Wrap the real reader but lie about the grid dimensions in metadata.
    real_record = next(iter(reader.metadata.to_records()))
    analysis = types.SimpleNamespace(
        n_predictors=99,
        n_responses=99,
        n_self_pairs_skipped=None,
        total_results_count=real_record.analysis_specific.total_results_count,
    )
    bad_record = types.SimpleNamespace(analysis_specific=analysis)
    bad_reader = _FakeReader(reader.output_path, bad_record)

    result = checks.PhenoAssocGridRows().evaluate(_ctx(bad_reader))
    assert result.assessment == "fail"
    assert result.details["expected_pairs"] == 99 * 99


def test_grid_rows_check_subtracts_skipped_self_pairs(tmp_path: pathlib.Path) -> None:
    """The expected count is the grid less the skipped diagonal.

    A run whose predictor and response axes overlap emits no diagonal row, so a
    check that expected the bare product would false-fail. Overstating the grid
    by exactly the skipped count must therefore still pass.
    """
    spec = fixtures.GridSpec(n_predictors=3, n_responses=2, n_samples=200)
    reader = _run_grid(tmp_path, spec, block_size=2)

    real_record = next(iter(reader.metadata.to_records()))
    emitted = int(real_record.analysis_specific.total_results_count)
    # Claim a 4x2 grid with 2 skipped self-pairs: 4 * 2 - 2 == 6 == the 3x2 rows
    # actually on disk.
    analysis = types.SimpleNamespace(
        n_predictors=4,
        n_responses=2,
        n_self_pairs_skipped=2,
        total_results_count=emitted,
    )
    patched_reader = _FakeReader(
        reader.output_path, types.SimpleNamespace(analysis_specific=analysis)
    )

    result = checks.PhenoAssocGridRows().evaluate(_ctx(patched_reader))
    assert result.assessment == "success", result.details


def _multi_run_reader(output_path: str) -> _FakeReader:
    """A reader whose directory holds two runs' sidecars."""
    return _FakeReader(
        output_path,
        types.SimpleNamespace(run_id="slow", duration_seconds=968.2),
        types.SimpleNamespace(run_id="fast", duration_seconds=1.7),
    )


def test_duration_check_refuses_ambiguous_metadata(tmp_path: pathlib.Path) -> None:
    """Two runs' sidecars must not yield one run's duration by accident.

    Before the fix the check read ``records[0]`` and would have reported 968.2s
    for a 1.7s run.
    """
    from empiroar.testkit.core.run_metadata import AmbiguousRunMetadataError

    reader = _multi_run_reader(str(tmp_path))

    with pytest.raises(AmbiguousRunMetadataError) as excinfo:
        checks.PhenoAssocDuration().evaluate(_ctx(reader))

    assert "fast" in str(excinfo.value) and "slow" in str(excinfo.value)


def test_duration_check_records_metric_without_baseline(tmp_path: pathlib.Path) -> None:
    spec = fixtures.GridSpec(n_predictors=3, n_responses=2, n_samples=200)
    reader = _run_grid(tmp_path, spec, block_size=2)

    result = checks.PhenoAssocDuration().evaluate(_ctx(reader))
    # No baseline -> skip, but the duration metric is still recorded for history.
    assert result.assessment == "skip"
    (metric,) = [m for m in result.metrics if m.name == "duration_seconds"]
    assert metric.value >= 0.0
