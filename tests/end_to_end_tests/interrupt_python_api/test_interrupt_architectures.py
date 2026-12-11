"""SIGINT coverage for distinct native execution architectures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from interrupt_helper import run_sigint_worker  # noqa: E402

_WORKER = Path(__file__).with_name("architecture_worker.py")
TARGET_INTERRUPT_LATENCY_S = 2.0
WORKER_TIMEOUT_S = 180.0


@pytest.mark.parametrize(
    ("architecture", "interrupted_line"),
    [
        ("pca", "INTERRUPTED CustomSignalError custom signal exception"),
        ("ld", "INTERRUPTED KeyboardInterrupt"),
        ("variant-filter", "INTERRUPTED KeyboardInterrupt"),
    ],
)
def test_distinct_native_architecture_interrupts_cleanly(
    architecture: str, interrupted_line: str
) -> None:
    result = run_sigint_worker(
        [sys.executable, str(_WORKER), architecture],
        native_marker="NATIVE_WORK_STARTED",
        terminal_markers=("INTERRUPTED", "COMPLETED"),
        interrupted_marker="INTERRUPTED",
        follow_up_marker="RECOVERED",
        timeout_s=WORKER_TIMEOUT_S,
        env=dict(os.environ),
    )

    assert result.terminal_line == interrupted_line, result.output_lines
    assert result.interrupt_latency_s is not None
    assert result.interrupt_latency_s < TARGET_INTERRUPT_LATENCY_S
    assert "OUTPUT_VALID" in result.output_lines
    assert result.follow_up_line == "RECOVERED"
    assert result.returncode == 0
