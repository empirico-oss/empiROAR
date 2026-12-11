from __future__ import annotations

import os
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event


@dataclass(frozen=True)
class InterruptRunResult:
    """Observed subprocess protocol state without command-specific assertions."""

    terminal_line: str
    follow_up_line: str | None
    interrupt_latency_s: float | None
    returncode: int
    output_lines: tuple[str, ...]


def emit_when_path_exists(
    root: Path,
    pattern: str,
    emit: Callable[[str], None],
    stop: Event,
    *,
    timeout_s: float,
) -> None:
    """Emit a marker after a native output artifact proves work has started."""
    deadline = time.monotonic() + timeout_s
    while not stop.is_set() and time.monotonic() < deadline:
        if any(root.rglob(pattern)):
            emit("NATIVE_WORK_STARTED")
            return
        stop.wait(0.01)

    if not stop.is_set():
        emit("ERROR native work probe timed out")


class _OutputReader:
    def __init__(self, stream: Iterable[str]) -> None:
        self._lines: queue.Queue[str | None] = queue.Queue()
        self.output_lines: list[str] = []
        self._thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self._thread.start()

    def _read(self, stream: Iterable[str]) -> None:
        for line in stream:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def wait_for(self, prefixes: str | tuple[str, ...], timeout_s: float) -> str:
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {prefixes!r}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(f"timed out waiting for {prefixes!r}") from exc
            if line is None:
                raise RuntimeError(
                    f"worker exited before emitting {prefixes!r}; output={self.output_lines!r}"
                )
            self.output_lines.append(line)
            if line.startswith("ERROR"):
                raise RuntimeError(f"worker reported: {line}")
            if line.startswith(prefixes):
                return line


def run_sigint_worker(
    command: Sequence[str],
    *,
    native_marker: str,
    terminal_markers: tuple[str, ...],
    interrupted_marker: str,
    timeout_s: float,
    follow_up_marker: str | None = None,
    env: dict[str, str] | None = None,
) -> InterruptRunResult:
    """Interrupt a synchronized worker and record protocol timings and output."""
    proc = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    assert proc.stdout is not None
    output = _OutputReader(proc.stdout)
    try:
        output.wait_for(native_marker, timeout_s)
        sent_at = time.monotonic()
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            # The worker may exit after emitting the synchronization marker but
            # before signal delivery. Preserve its terminal protocol outcome.
            pass
        terminal_line = output.wait_for(terminal_markers, timeout_s)
        interrupt_latency_s = (
            time.monotonic() - sent_at
            if terminal_line.startswith(interrupted_marker)
            else None
        )

        follow_up_line = None
        if follow_up_marker is not None and interrupt_latency_s is not None:
            follow_up_line = output.wait_for(follow_up_marker, timeout_s)

        returncode = proc.wait(timeout=timeout_s)
        return InterruptRunResult(
            terminal_line=terminal_line,
            follow_up_line=follow_up_line,
            interrupt_latency_s=interrupt_latency_s,
            returncode=returncode,
            output_lines=tuple(output.output_lines),
        )
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                # The process group can disappear between poll and killpg.
                pass
            proc.wait(timeout=timeout_s)
