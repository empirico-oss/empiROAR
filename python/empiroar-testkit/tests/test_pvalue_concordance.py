"""Unit tests for PValueConcordance and GWAS partition comparison."""

from __future__ import annotations

import math
import pathlib
import shutil

import polars as pl
import pytest


from empiroar.results import GwasResults
from empiroar.testkit.core.checks.base import CheckContext
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.value_objects import CodeVersion


def _context(
    *,
    current: GwasResults,
    baseline: GwasResults | None,
) -> CheckContext:
    return CheckContext(
        outputs={"gwas_results": current},
        baseline=baseline,
        code_version=CodeVersion(),
        env_class=EnvironmentClass(),
    )


def _load(path: pathlib.Path) -> GwasResults:
    return GwasResults.from_path(str(path))


def _metric_value(result, name: str) -> float | None:
    for metric in result.metrics:
        if metric.name == name:
            return metric.value
    return None


def test_identical_results_pass(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    current = _load(iter1_gwas_fixture)
    baseline = _load(iter1_gwas_fixture)
    check = PValueConcordance()
    result = check.evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"
    assert result.skip_reason is None
    assert _metric_value(result, "max_pvalue_abs_delta") == 0.0


def test_within_tolerance_passes(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    current_dir = tmp_path / "within_tol"
    shutil.copytree(iter1_gwas_fixture, current_dir)
    _perturb_p_values(current_dir, delta=5e-7)

    check = PValueConcordance(rtol=1e-3, atol=1e-6)
    result = check.evaluate(
        _context(
            current=_load(current_dir),
            baseline=_load(iter1_gwas_fixture),
        )
    )

    assert result.assessment == "success"
    assert _metric_value(result, "max_pvalue_abs_delta") == pytest.approx(5e-7)


def test_outside_tolerance_fails(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    current_dir = tmp_path / "outside_tol"
    shutil.copytree(iter1_gwas_fixture, current_dir)
    _perturb_p_values(current_dir, delta=0.01)

    check = PValueConcordance(rtol=1e-3, atol=1e-6)
    result = check.evaluate(
        _context(
            current=_load(current_dir),
            baseline=_load(iter1_gwas_fixture),
        )
    )

    assert result.assessment == "fail"
    assert _metric_value(result, "max_pvalue_abs_delta") == pytest.approx(0.01)
    assert "p_value" in result.details.get("columns_with_diffs", {})


def test_missing_keys_fail(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    current_dir = tmp_path / "missing_keys"
    shutil.copytree(iter1_gwas_fixture, current_dir)
    _drop_partition(current_dir, phenotype_id="phen1", chrom="chr1")

    result = PValueConcordance().evaluate(
        _context(
            current=_load(current_dir),
            baseline=_load(iter1_gwas_fixture),
        )
    )

    assert result.assessment == "fail"
    assert result.details["baseline_only_rows"] > 0


def test_extra_keys_fail(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    current_dir = tmp_path / "extra_keys"
    shutil.copytree(iter1_gwas_fixture, current_dir)
    _add_row(
        current_dir,
        variant_id="rs999",
        phenotype_id="phen1",
        chrom="chr1",
        p_value=0.5,
    )

    result = PValueConcordance().evaluate(
        _context(
            current=_load(current_dir),
            baseline=_load(iter1_gwas_fixture),
        )
    )

    assert result.assessment == "fail"
    assert result.details["current_only_rows"] > 0


def test_null_nan_inf_parity_passes(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    baseline_dir = tmp_path / "special_baseline"
    current_dir = tmp_path / "special_current"
    shutil.copytree(iter1_gwas_fixture, baseline_dir)
    shutil.copytree(iter1_gwas_fixture, current_dir)

    overrides = {
        "p_value": float("nan"),
        "score_p_value": None,
        "firth_p_value": float("inf"),
        "fe_p_value": float("-inf"),
    }
    _set_row_values(baseline_dir, variant_id="rs1", overrides=overrides)
    _set_row_values(current_dir, variant_id="rs1", overrides=overrides)

    result = PValueConcordance().evaluate(
        _context(current=_load(current_dir), baseline=_load(baseline_dir))
    )

    assert result.assessment == "success"


@pytest.mark.parametrize(
    ("baseline_override", "current_override"),
    [
        ({"p_value": float("nan")}, {"p_value": 0.01}),
        ({"p_value": None}, {"p_value": 0.01}),
        ({"p_value": float("inf")}, {"p_value": 0.01}),
        ({"p_value": float("-inf")}, {"p_value": -0.01}),
    ],
)
def test_null_nan_inf_mismatch_fails(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
    baseline_override: dict[str, float | None],
    current_override: dict[str, float | None],
) -> None:
    baseline_dir = tmp_path / "baseline_mismatch"
    current_dir = tmp_path / "current_mismatch"
    shutil.copytree(iter1_gwas_fixture, baseline_dir)
    shutil.copytree(iter1_gwas_fixture, current_dir)

    _set_row_values(baseline_dir, variant_id="rs1", overrides=baseline_override)
    _set_row_values(current_dir, variant_id="rs1", overrides=current_override)

    result = PValueConcordance().evaluate(
        _context(current=_load(current_dir), baseline=_load(baseline_dir))
    )

    assert result.assessment == "fail"


def test_no_baseline_skips(iter1_gwas_fixture: pathlib.Path) -> None:
    current = _load(iter1_gwas_fixture)
    result = PValueConcordance().evaluate(_context(current=current, baseline=None))

    assert result.assessment == "skip"
    assert result.skip_reason == "no baseline"
    assert result.metrics == ()


def test_default_tolerances() -> None:
    check = PValueConcordance()
    assert check.rtol == 1e-3
    assert check.atol == 1e-6


def _perturb_p_values(root: pathlib.Path, *, delta: float) -> None:
    for parquet_path in root.rglob("*.parquet"):
        df = pl.read_parquet(parquet_path)
        df = df.with_columns((pl.col("p_value") + delta).alias("p_value"))
        df.write_parquet(parquet_path)


def _drop_partition(root: pathlib.Path, *, phenotype_id: str, chrom: str) -> None:
    partition_dir = (
        root / f"phenotype_id={phenotype_id}" / f"chrom={chrom}" / "sample_set_id=EUR"
    )
    if partition_dir.is_dir():
        shutil.rmtree(partition_dir)


def _add_row(
    root: pathlib.Path,
    *,
    variant_id: str,
    phenotype_id: str,
    chrom: str,
    p_value: float,
) -> None:
    partition_dir = (
        root / f"phenotype_id={phenotype_id}" / f"chrom={chrom}" / "sample_set_id=EUR"
    )
    parquet_path = next(partition_dir.glob("*.parquet"))
    df = pl.read_parquet(parquet_path)
    new_row = df.head(1).with_columns(
        pl.lit(variant_id).alias("genetic_entity_id"),
        pl.lit(p_value).alias("p_value"),
    )
    pl.concat([df, new_row], how="diagonal").write_parquet(parquet_path)


def _set_row_values(
    root: pathlib.Path,
    *,
    variant_id: str,
    overrides: dict[str, float | None],
) -> None:
    for parquet_path in root.rglob("*.parquet"):
        df = pl.read_parquet(parquet_path)
        if variant_id not in df["genetic_entity_id"].to_list():
            continue
        exprs = []
        for col, value in overrides.items():
            if value is None:
                expr = (
                    pl.when(pl.col("genetic_entity_id") == variant_id)
                    .then(None)
                    .otherwise(pl.col(col))
                    .alias(col)
                )
            elif math.isnan(value):
                expr = (
                    pl.when(pl.col("genetic_entity_id") == variant_id)
                    .then(float("nan"))
                    .otherwise(pl.col(col))
                    .alias(col)
                )
            else:
                expr = (
                    pl.when(pl.col("genetic_entity_id") == variant_id)
                    .then(value)
                    .otherwise(pl.col(col))
                    .alias(col)
                )
            exprs.append(expr)
        df = df.with_columns(exprs)
        df.write_parquet(parquet_path)
        return
    raise AssertionError(f"variant_id {variant_id!r} not found under {root}")
