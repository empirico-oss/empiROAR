from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import interrupt_helper  # noqa: E402
from interrupt_helper import emit_when_path_exists, run_sigint_worker  # noqa: E402


def test_emit_when_path_exists_reports_native_progress(tmp_path: Path) -> None:
    emitted: list[str] = []
    stop = threading.Event()
    observer = threading.Thread(
        target=emit_when_path_exists,
        args=(tmp_path, "*.parquet", emitted.append, stop),
        kwargs={"timeout_s": 1.0},
    )
    observer.start()

    (tmp_path / "first.parquet").touch()
    observer.join(timeout=1.0)

    assert emitted == ["NATIVE_WORK_STARTED"]
    assert not observer.is_alive()


def test_emit_when_path_exists_reports_probe_timeout(tmp_path: Path) -> None:
    emitted: list[str] = []

    emit_when_path_exists(
        tmp_path,
        "*.parquet",
        emitted.append,
        threading.Event(),
        timeout_s=0.01,
    )

    assert emitted == ["ERROR native work probe timed out"]


def test_run_sigint_worker_measures_interrupt_and_waits_for_follow_up() -> None:
    script = """
import time

print("NATIVE_WORK_STARTED", flush=True)
try:
    time.sleep(30)
except KeyboardInterrupt:
    print("INTERRUPTED", flush=True)
print("RECOVERED", flush=True)
"""

    result = run_sigint_worker(
        [sys.executable, "-c", script],
        native_marker="NATIVE_WORK_STARTED",
        terminal_markers=("INTERRUPTED", "COMPLETED"),
        interrupted_marker="INTERRUPTED",
        follow_up_marker="RECOVERED",
        timeout_s=5.0,
    )

    assert result.terminal_line == "INTERRUPTED"
    assert result.follow_up_line == "RECOVERED"
    assert result.interrupt_latency_s is not None
    assert result.interrupt_latency_s < 2.0
    assert result.returncode == 0


def test_run_sigint_worker_times_out_without_blocking_on_worker_stdout() -> None:
    started = time.monotonic()

    with pytest.raises(TimeoutError, match="NATIVE_WORK_STARTED"):
        run_sigint_worker(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            native_marker="NATIVE_WORK_STARTED",
            terminal_markers=("INTERRUPTED", "COMPLETED"),
            interrupted_marker="INTERRUPTED",
            timeout_s=0.1,
        )

    assert time.monotonic() - started < 2.0


def test_run_sigint_worker_preserves_protocol_when_process_exits_before_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = """
print("NATIVE_WORK_STARTED", flush=True)
print("COMPLETED", flush=True)
"""

    def process_already_exited(_pid: int, _sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(interrupt_helper.os, "killpg", process_already_exited)

    result = run_sigint_worker(
        [sys.executable, "-c", script],
        native_marker="NATIVE_WORK_STARTED",
        terminal_markers=("INTERRUPTED", "COMPLETED"),
        interrupted_marker="INTERRUPTED",
        timeout_s=5.0,
    )

    assert result.terminal_line == "COMPLETED"
    assert result.interrupt_latency_s is None
    assert result.returncode == 0


def test_run_sigint_worker_cleanup_does_not_mask_original_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_killpg = interrupt_helper.os.killpg

    def process_exits_during_cleanup(pid: int, sig: int) -> None:
        real_killpg(pid, sig)
        raise ProcessLookupError

    monkeypatch.setattr(interrupt_helper.os, "killpg", process_exits_during_cleanup)

    with pytest.raises(TimeoutError, match="NATIVE_WORK_STARTED"):
        run_sigint_worker(
            [sys.executable, "-c", "import time; time.sleep(0.2)"],
            native_marker="NATIVE_WORK_STARTED",
            terminal_markers=("INTERRUPTED", "COMPLETED"),
            interrupted_marker="INTERRUPTED",
            timeout_s=0.01,
        )
