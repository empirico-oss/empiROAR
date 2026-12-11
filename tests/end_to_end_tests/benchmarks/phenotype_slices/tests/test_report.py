import json
import statistics
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phenotype_slices_bench.counters import REGRESSION_FIELDS
from phenotype_slices_bench.measure import Measurement
from phenotype_slices_bench.report import TIMING_GATE_METRICS, format_table, harness
from phenotype_slices_bench.report import reduce_tree
from phenotype_slices_bench.report import run_record, summarize
from test_counters import LINE


def _record(
    peak: float, timing: dict | None = None, passes: list | None = None
) -> dict:
    return {
        "git_commit_hash": "969f6023b",
        "wall_s": peak / 100,
        "scan_s": peak / 200,
        "kernel_peak_mib": peak,
        "polled_peak_mib": peak - 1,
        "scan_cpu_percent": peak / 10,
        "pass_peak_mib": [peak, peak + 1] if passes is None else passes,
        "test_timing": timing,
    }


def test_the_median_of_nested_records_is_taken_leaf_by_leaf() -> None:
    runs = [
        _record(300, {"pop0": {"score_total_ns": 9}}),
        _record(100, {"pop0": {"score_total_ns": 5}}),
        _record(200, {"pop0": {"score_total_ns": 7}}),
    ]
    assert reduce_tree(runs, statistics.median) == {
        "git_commit_hash": "969f6023b",
        "wall_s": 2.0,
        "scan_s": 1.0,
        "kernel_peak_mib": 200,
        "polled_peak_mib": 199,
        "scan_cpu_percent": 20.0,
        "pass_peak_mib": [200, 201],
        "test_timing": {"pop0": {"score_total_ns": 7}},
    }


def test_a_none_in_any_repeat_makes_that_subtree_none() -> None:
    timing = {"pop0": {"score_total_ns": 1}}
    for timings in ([timing, None, timing], [None, timing, timing], [None, None, None]):
        runs = [_record(100, t) for t in timings]
        assert reduce_tree(runs, statistics.median)["test_timing"] is None
    runs = [_record(100, passes=[1.0, None]), _record(100, passes=[2.0, 3.0])]
    assert reduce_tree(runs, statistics.median)["pass_peak_mib"] == [1.5, None]


def test_pass_windows_of_different_counts_have_no_median() -> None:
    runs = [_record(100, passes=[1.0]), _record(100, passes=[1.0, 2.0])]
    assert reduce_tree(runs, statistics.median)["pass_peak_mib"] is None


def test_the_summary_reports_spread_and_flags_rss_above_its_gate() -> None:
    # Kernel peaks 100, 105, 100: a spread of exactly the 5% gate, not above it.
    steady = [_record(100), _record(105), _record(100)]
    noisy = [_record(100), _record(108), _record(104)]
    rows = summarize(
        {
            ("steady", "base"): steady,
            ("noisy", "base"): noisy,
            ("once", "base"): steady[:1],
        }
    )
    by_arm = {row["arm"]: row for row in rows}
    assert by_arm["noisy"]["min"]["kernel_peak_mib"] == 100
    assert by_arm["noisy"]["max"]["kernel_peak_mib"] == 108
    assert round(by_arm["noisy"]["spread_pct"]["kernel_peak_mib"], 3) == round(
        800 / 104, 3
    )
    assert by_arm["noisy"]["spread_exceeds_gate"]["kernel_peak_mib"]
    assert by_arm["steady"]["gate_spread"]["kernel_peak_mib"] == 5.0
    assert by_arm["steady"]["spread_exceeds_gate"]["kernel_peak_mib"] is False
    assert "| 100 (5.00) | 99 (5.05) |" in format_table(rows)
    assert by_arm["once"]["spread_pct"]["kernel_peak_mib"] is None
    assert set(by_arm["once"]["spread_exceeds_gate"].values()) == {None}


def _timed(cpu: float, **per_set: dict[str, int]) -> dict:
    timing = {
        name: dict.fromkeys(TIMING_GATE_METRICS, 0) | c for name, c in per_set.items()
    }
    return {**_record(100, timing or None), "scan_cpu_percent": cpu}


def test_gate_spreads_are_percent_of_the_median_and_timing_sums_over_sets() -> None:
    score = "score_total_ns"
    null_fit = "firth_null_fit_lookup_or_prepare_ns"
    cases = (
        ([_timed(700, a={score: v}) for v in (100, 102, 104)], score, False, 400 / 102),
        # Each set spreads 5.8%; their sums do not move.
        (
            [
                _timed(700, a={score: 100}, b={score: 106}),
                _timed(700, a={score: 106}, b={score: 100}),
            ],
            score,
            False,
            0.0,
        ),
        ([_timed(700), _timed(700), _timed(700)], score, None, None),
        ([_timed(700, a={})] * 3, null_fit, False, 0.0),
        # A zero median has no relative spread.
        ([_timed(700, a={null_fit: v}) for v in (0, 0, 3)], null_fit, None, None),
    )
    for runs, metric, flag, spread in cases:
        row = summarize({("arm", "base"): runs})[0]
        assert row["spread_exceeds_gate"][metric] is flag, (metric, runs)
        assert row["gate_spread"][metric] == pytest.approx(spread), (metric, runs)


def _run_record(
    output: Path,
    log: str,
    status: str = "ok",
    scheduling: dict | None = None,
    **counts: int,
) -> dict:
    (output / "metadata").mkdir(exist_ok=True)
    timeseries = output / "resource_profile.parquet"
    pq.write_table(
        pa.table({"timestamp_unix_millis": [0], "cpu_percent": [0.0]}), timeseries
    )
    stats = dict.fromkeys(REGRESSION_FIELDS, 0) | counts
    sets = [{"sample_set_id": s, "regression_stats": stats} for s in ("pop0", "pop1")]
    analysis: dict = {"sample_sets": sets}
    if scheduling is not None:
        analysis["scheduling"] = scheduling
    metadata = {
        "git_commit_hash": "969f6023b",
        "status": status,
        "error_totals": None,
        "resource_profile": None,
        "analysis_specific": analysis,
    }
    path = output / "metadata" / "gwas_run__bench.jsonl"
    path.write_text(json.dumps(metadata) + "\n")
    return run_record(Measurement(1.0, 50.0, 49.0, (), ()), output, log, timeseries)


def test_a_record_needs_an_ok_status_and_a_timing_line_per_binary_set(
    tmp_path: Path,
) -> None:
    def record(log: str, status: str = "ok", **counts: int) -> dict:
        return _run_record(tmp_path, log, status, **counts)

    assert record("", n_linear_regressions=4)["test_timing"] is None
    both = f"{LINE}\n{LINE.replace('sample_set=pop0', 'sample_set=pop1')}"
    assert set(record(both, n_score_tests=4)["test_timing"]) == {"pop0", "pop1"}
    with pytest.raises(RuntimeError, match=r"\['pop1'\] ran binary tests"):
        record(LINE, n_score_tests=4)
    with pytest.raises(RuntimeError, match="completed_with_failures"):
        record("", "completed_with_failures", n_linear_regressions=4)


def test_only_a_budget_run_records_its_scheduling(tmp_path: Path) -> None:
    budget = {
        "estimated": {
            "source": "auto",
            "budget_bytes": 9 << 30,
            "baseline_bytes": 1 << 30,
            "per_phenotype_bytes": 1 << 20,
            "availability_pass_bytes": 1 << 24,
            "width": 32,
        },
        "executed": {"width": 32, "slice_count": 1, "genotype_passes": 1},
        "observed": {"peak_rss_bytes": 3 << 29},
    }
    width = {
        "estimated": {"source": "explicit", "width": 8},
        "executed": {"width": 8, "slice_count": 4, "genotype_passes": 4},
    }
    unsliced = _run_record(tmp_path, "", n_linear_regressions=4)
    assert "scheduling" not in unsliced
    assert _run_record(tmp_path, "", scheduling=width, n_linear_regressions=4) == (
        unsliced
    )
    record = _run_record(tmp_path, "", scheduling=budget, n_linear_regressions=4)
    assert record == {**unsliced, "scheduling": budget}


def test_the_harness_records_its_commit_and_whether_it_is_dirty(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        command = [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
        ]
        return subprocess.run(
            [*command, *args], check=True, capture_output=True, text=True
        ).stdout

    (tmp_path / "bench.py").write_text("x = 1\n")
    git("init", "-q")
    git("add", "bench.py")
    git("commit", "-q", "-m", "bench")
    clean = harness(tmp_path)
    assert clean["commit"] == git("rev-parse", "HEAD").strip()
    assert clean["dirty"] is False
    (tmp_path / "bench.py").write_text("x = 2\n")
    dirty = harness(tmp_path)
    assert dirty["dirty"] is True
    assert dirty["src_sha256"] != clean["src_sha256"]


def test_a_harness_outside_a_checkout_has_no_commit(tmp_path: Path) -> None:
    (tmp_path / "bench.py").write_text("x = 1\n")
    assert harness(tmp_path) | {"src_sha256": None} == {
        "commit": None,
        "dirty": None,
        "src_sha256": None,
    }
