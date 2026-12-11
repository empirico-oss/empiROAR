import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phenotype_slices_bench.equivalence import compare, compare_widths
from phenotype_slices_bench.equivalence import compare_workdir, main

PARTITION = "sample_set_id=all_samples/phenotype_id=qt_0000/chrom=chr1"
VARIANTS = [f"chr1:{p}:A:G" for p in (100, 200, 300, 400)]
SCHEMA = pa.schema(
    [
        ("genetic_entity_id", pa.string()),
        ("n_samples", pa.uint32()),
        ("regression_type", pa.string()),
        ("error_kind", pa.string()),
        ("beta", pa.float32()),
        ("standard_error", pa.float32()),
        ("chi_square", pa.float64()),
        ("p_value", pa.float64()),
        ("neg_log10_p_value", pa.float64()),
        ("aaf", pa.float32()),
    ]
)


def _rows(**overrides: list) -> dict[str, list]:
    p_value = [0.5, 1e-3, 2e-8, 0.9]
    rows = {
        "genetic_entity_id": VARIANTS,
        "n_samples": [100, 100, 98, 100],
        "regression_type": ["linear"] * 4,
        "error_kind": [None, None, None, "skipped"],
        "beta": [0.1, -0.2, 0.3, 1e-9],
        "standard_error": [0.1, 0.1, 0.05, 1.0],
        "chi_square": [0.45, 10.8, 31.2, 0.01],
        "p_value": p_value,
        "neg_log10_p_value": [-np.log10(p) for p in p_value],
        "aaf": [0.2, 0.3, 0.4, 0.5],
    }
    return {**rows, **overrides}


def _write(root: Path, rows: dict[str, list], partition: str = PARTITION) -> Path:
    leaf = root / partition
    leaf.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows, schema=SCHEMA), leaf / "part-0.parquet")
    return root


def _pair(tmp_path: Path, head: dict[str, list], base: dict | None = None):
    base_root = _write(tmp_path / "base", base or _rows())
    return base_root, _write(tmp_path / "head", head)


def _scaled(column: str, row: int, factor: float) -> dict[str, list]:
    values = list(_rows()[column])
    values[row] *= factor
    return _rows(**{column: values})


def test_identical_outputs_pass_whatever_the_row_order(tmp_path: Path) -> None:
    reversed_rows = {name: values[::-1] for name, values in _rows().items()}
    report = compare(*_pair(tmp_path, reversed_rows))
    assert report.passed, report.failures
    assert (report.rows_base, report.rows_head, report.partitions) == (4, 4, 1)
    assert report.max_relative_error == dict.fromkeys(report.thresholds, 0.0)
    assert json.loads(json.dumps(report.to_dict()))["passed"] is True


@pytest.mark.parametrize(
    ("column", "within", "beyond"),
    [
        ("beta", 5e-7, 2e-6),
        ("standard_error", 5e-7, 2e-6),
        ("chi_square", 5e-10, 2e-9),
        ("p_value", 5e-9, 2e-8),
    ],
)
def test_a_statistic_passes_within_its_threshold_and_fails_beyond(
    tmp_path: Path, column: str, within: float, beyond: float
) -> None:
    # Row 1, whose beta is as large as its standard error.
    assert compare(*_pair(tmp_path / "in", _scaled(column, 1, 1 + within))).passed
    report = compare(*_pair(tmp_path / "out", _scaled(column, 1, 1 + beyond)))
    assert [f for f in report.failures if f.startswith(column)]
    assert report.max_relative_error[column] > report.thresholds[column]


def test_beta_is_judged_against_the_larger_of_itself_and_its_standard_error(
    tmp_path: Path,
) -> None:
    # Row 3: beta 1e-9 with standard error 1: a shift of 1e-7 is 100x its beta
    # and 1e-7 of its standard error.
    head = _rows(beta=[0.1, -0.2, 0.3, 1e-9 + 1e-7])
    report = compare(*_pair(tmp_path, head))
    assert report.passed, report.failures
    assert 0 < report.max_relative_error["beta"] < 1e-6


def test_chi_square_below_one_is_judged_as_an_absolute_error(tmp_path: Path) -> None:
    # Row 3: chi_square 0.01; 5e-10 is 5e-8 of it but 5e-10 absolute.
    head = _rows(chi_square=[0.45, 10.8, 31.2, 0.01 + 5e-10])
    report = compare(*_pair(tmp_path / "in", head))
    assert report.passed, report.failures
    head = _rows(chi_square=[0.45, 10.8, 31.2, 0.01 + 2e-9])
    assert not compare(*_pair(tmp_path / "out", head)).passed


def test_a_missing_or_extra_key_fails(tmp_path: Path) -> None:
    head = {name: values[:-1] for name, values in _rows().items()}
    report = compare(*_pair(tmp_path / "missing", head))
    assert (report.keys_only_in_base, report.keys_only_in_head) == (1, 0)
    renamed = _rows(genetic_entity_id=[*VARIANTS[:-1], "chr1:500:A:G"])
    report = compare(*_pair(tmp_path / "renamed", renamed))
    assert (report.keys_only_in_base, report.keys_only_in_head) == (1, 1)
    assert not report.passed


def test_a_repeated_key_fails_on_either_side_even_when_the_key_set_is_equal(
    tmp_path: Path,
) -> None:
    repeated = {name: [*values, values[0]] for name, values in _rows().items()}
    for side, (base, head) in {
        "head": (None, repeated),
        "base": (repeated, _rows()),
    }.items():
        report = compare(*_pair(tmp_path / side, head, base))
        assert (report.keys_only_in_base, report.keys_only_in_head) == (0, 0)
        assert report.duplicate_keys == 1, side
        assert not report.passed, side


def test_a_missing_partition_fails(tmp_path: Path) -> None:
    base, head = _pair(tmp_path, _rows())
    _write(base, _rows(), "sample_set_id=all_samples/phenotype_id=qt_0001/chrom=chr1")
    report = compare(base, head)
    assert (report.partitions, report.keys_only_in_base) == (2, 4)
    assert not report.passed


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("n_samples", [100, 100, 99, 100]),
        ("error_kind", [None, None, "failed", "skipped"]),
        ("regression_type", ["linear", "linear", "linear", "firth"]),
        ("p_value", [0.5, 1e-3, None, 0.9]),
    ],
)
def test_counts_status_and_nulls_must_match_exactly(
    tmp_path: Path, column: str, value: list
) -> None:
    report = compare(*_pair(tmp_path, _rows(**{column: value})))
    assert report.exact_mismatches[column] == 1
    assert not report.passed


def test_floats_outside_the_gated_statistics_are_not_compared(tmp_path: Path) -> None:
    assert compare(*_pair(tmp_path, _rows(aaf=[0.9, 0.9, 0.9, 0.9]))).passed


def test_an_empty_comparison_fails(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert compare(tmp_path / "a", tmp_path / "b").failures == ["no result rows"]


def test_the_workdir_compares_each_arm_at_repeat_zero(tmp_path: Path) -> None:
    for arm, head in (("arm-a", _rows()), ("arm-b", _scaled("beta", 0, 2.0))):
        for label, rows in (("base", _rows()), ("head", head)):
            _write(tmp_path / "runs" / arm / label / "0" / "out", rows)
    reports = compare_workdir(tmp_path, "base", "head")
    assert {arm: report.passed for arm, report in reports.items()} == {
        "arm-a": True,
        "arm-b": False,
    }
    (tmp_path / "runs" / "arm-b" / "head" / "0" / "out").rename(tmp_path / "gone")
    with pytest.raises(FileNotFoundError, match="--keep-output"):
        compare_workdir(tmp_path, "base", "head")


def _width_runs(workdir: Path, unbatched: dict[str, list]) -> None:
    """The width-8 and unbatched miss30 arms at P=8, plus an arm with no partner."""
    for arm, rows in (
        ("qt-p8-w8-c4-a1-miss30", _rows()),
        ("qt-p8-unbatched-c4-a1-miss30", unbatched),
        ("qt-p8-w8-c4-a1-miss", _rows()),
    ):
        _write(workdir / "runs" / arm / "head" / "0" / "out", rows)


def test_the_cross_width_check_compares_one_binary_across_widths(
    tmp_path: Path,
) -> None:
    _width_runs(tmp_path / "pass", _scaled("beta", 0, 1 + 5e-7))
    _width_runs(tmp_path / "fail", _scaled("beta", 0, 1 + 2e-6))
    pair = "qt-p8-w8-c4-a1-miss30 vs qt-p8-unbatched-c4-a1-miss30"
    reports = compare_widths(tmp_path / "pass", "head")
    assert list(reports) == [pair] and reports[pair].passed
    assert not compare_widths(tmp_path / "fail", "head")[pair].passed
    with pytest.raises(FileNotFoundError, match="--keep-output"):
        compare_widths(tmp_path / "pass", "base")


def test_the_cross_width_command_exits_nonzero_on_failure_or_no_pairs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _width_runs(tmp_path / "pass", _rows())
    _width_runs(tmp_path / "fail", _scaled("beta", 0, 2.0))
    assert main(["--workdir", str(tmp_path / "pass"), "--cross-width", "head"]) == 0
    assert main(["--workdir", str(tmp_path / "fail"), "--cross-width", "head"]) == 1
    lone = tmp_path / "lone"
    _write(lone / "runs" / "qt-p8-w8-c4-a1" / "head" / "0" / "out", _rows())
    assert main(["--workdir", str(lone), "--cross-width", "head"]) == 1
    assert "no arms to compare" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--cross-width", "head"],
        ["--workdir", "w", "--cross-width", "head", "--base-label", "base"],
        ["--workdir", "w", "--base-label", "base"],
        ["--base", "a", "--head", "b", "--workdir", "w"],
    ],
)
def test_the_command_rejects_a_mix_of_modes(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        main(argv)


def test_the_command_exits_nonzero_on_failure_and_writes_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, head = _pair(tmp_path, _scaled("beta", 0, 2.0))
    report = tmp_path / "report.json"
    argv = ["--base", str(base), "--head", str(head), "--json", str(report)]
    assert main(argv) == 1
    assert "FAIL" in capsys.readouterr().out
    assert json.loads(report.read_text())["passed"] is False
    assert main(["--base", str(base), "--head", str(base)]) == 0
    with pytest.raises(SystemExit):
        main(["--base", str(base)])
