"""E2E baseline for Python-API run_gwas interruption."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from interrupt_helper import run_sigint_worker  # noqa: E402

_TEST_DIR = Path(__file__).resolve().parent
_WORKER = _TEST_DIR / "worker.py"

# The measured native GWAS baseline is documented in README.md. Two seconds is
# materially below the 4.614-second local uninterrupted runtime while retaining
# ample margin over the 50 ms Python signal polling interval.
TARGET_INTERRUPT_LATENCY_S = 2.0
# The subprocess timeout remains a guard for fixture setup, native progress, and
# worker shutdown. Once interruption is observed, the 2-second target is strict.
WORKER_TIMEOUT_S = 180.0


def test_run_gwas_is_interruptible_and_recovers() -> None:
    result = run_sigint_worker(
        [sys.executable, str(_WORKER)],
        native_marker="NATIVE_WORK_STARTED",
        terminal_markers=("INTERRUPTED", "COMPLETED"),
        interrupted_marker="INTERRUPTED",
        follow_up_marker="RECOVERED",
        timeout_s=WORKER_TIMEOUT_S,
        env=dict(os.environ),
    )

    assert result.terminal_line == "INTERRUPTED", result.output_lines
    assert result.interrupt_latency_s is not None
    assert "OUTPUT_VALID" in result.output_lines
    assert result.follow_up_line == "RECOVERED"
    assert result.returncode == 0
    assert result.interrupt_latency_s < TARGET_INTERRUPT_LATENCY_S
