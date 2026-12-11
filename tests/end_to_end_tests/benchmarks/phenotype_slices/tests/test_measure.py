import re
import sys
from pathlib import Path

import pytest

from phenotype_slices_bench.measure import MIB, kernel_peak_mib, run_measured


def _child(mib: int, hold_seconds: float, then: str = "pass") -> list[str]:
    script = (
        f"import time; block = b'x' * ({mib} << 20); {then}; time.sleep({hold_seconds})"
    )
    return [sys.executable, "-c", script]


def test_sequential_children_report_their_own_peaks(tmp_path: Path) -> None:
    # A peak above both children's: a child spawned straight from this process
    # on Linux, or a cumulative RUSAGE_CHILDREN reading, would report it.
    ballast = b"x" * (320 << 20)
    large = run_measured(_child(192, 0.3), tmp_path / "large.log")
    small = run_measured(_child(16, 0.3), tmp_path / "small.log")
    assert len(ballast) > 0
    assert large.kernel_peak_mib > 192
    assert small.kernel_peak_mib < 96


def test_polled_peak_agrees_with_the_kernel_peak(tmp_path: Path) -> None:
    run = run_measured(_child(160, 1.0), tmp_path / "child.log", interval=0.05)
    assert run.kernel_peak_mib > 160
    assert run.polled_peak_mib > 160
    assert abs(run.polled_peak_mib - run.kernel_peak_mib) <= 0.1 * run.kernel_peak_mib


def test_a_logged_milestone_is_tagged_while_the_child_runs(tmp_path: Path) -> None:
    then = "print('scan begins for pop0', flush=True)"
    milestones = (("scan_start", re.compile(r"scan begins for (\w+)")),)
    run = run_measured(
        _child(1, 0.5, then), tmp_path / "child.log", milestones=milestones
    )
    assert [event[1:] for event in run.events] == [("scan_start", "pop0")]
    assert run.events[0][0] < run.samples[-1][0]


def test_a_failing_or_unlaunchable_child_fails_the_measurement(tmp_path: Path) -> None:
    exits = (
        ([sys.executable, "-c", "import sys; sys.exit(3)"], 3),
        ([str(tmp_path / "missing-binary")], 127),
    )
    for argv, code in exits:
        with pytest.raises(RuntimeError, match=f"^exit {code}:"):
            run_measured(argv, tmp_path / "child.log")


def test_ru_maxrss_is_bytes_on_macos_and_kib_on_linux() -> None:
    assert kernel_peak_mib(3 * MIB, "darwin") == 3.0
    assert kernel_peak_mib(3 * 1024, "linux") == 3.0
