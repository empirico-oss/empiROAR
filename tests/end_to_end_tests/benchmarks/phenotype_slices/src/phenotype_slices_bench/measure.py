"""Measure one child through a ``python -I -S`` launcher so its ``wait4`` peak excludes ours."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

MIB = 1024 * 1024

LAUNCHER = """
import os, sys, time
started = time.perf_counter()
pid = os.fork()
if pid == 0:
    try:
        os.execvp(sys.argv[2], sys.argv[2:])
    finally:
        os._exit(127)
_, status, usage = os.wait4(pid, 0)
wall = time.perf_counter() - started
with open(sys.argv[1], "w") as out:
    out.write(f"{os.waitstatus_to_exitcode(status)} {usage.ru_maxrss} {wall!r}")
"""

Milestones = tuple[tuple[str, re.Pattern[str]], ...]
Event = tuple[int, str, str]


@dataclass(frozen=True)
class Measurement:
    wall_seconds: float
    kernel_peak_mib: float
    polled_peak_mib: float | None
    samples: tuple[tuple[int, float], ...]
    events: tuple[Event, ...]


def kernel_peak_mib(ru_maxrss: int, platform: str = sys.platform) -> float:
    return ru_maxrss / MIB if platform == "darwin" else ru_maxrss / 1024


def _unix_ms() -> int:
    return time.time_ns() // 1_000_000


class _Poller:
    """Samples the launcher's child RSS and tags log milestones as they appear."""

    def __init__(
        self, launcher_pid: int, log: Path, milestones: Milestones, interval: float
    ) -> None:
        self._launcher = psutil.Process(launcher_pid)
        self._log = log
        self._milestones = milestones
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples: list[tuple[int, float]] = []
        self.events: list[Event] = []
        self._error: BaseException | None = None

    def _run(self) -> None:
        try:
            self._poll()
        except BaseException as error:
            self._error = error

    def _poll(self) -> None:
        target: psutil.Process | None = None
        pending = ""
        with self._log.open(encoding="utf-8", errors="replace") as log:
            while True:
                stopping = self._stop.is_set()
                try:
                    target = target or next(iter(self._launcher.children()), None)
                    if target is not None:
                        self.samples.append(
                            (_unix_ms(), target.memory_info().rss / MIB)
                        )
                except psutil.Error:
                    pass
                pending += log.read()
                *lines, pending = pending.split("\n")
                self._tag(lines)
                if stopping:
                    return
                self._stop.wait(self._interval)

    def _tag(self, lines: list[str]) -> None:
        """``(unix ms, milestone, first capture group or "")`` per matching line."""
        now = _unix_ms()
        for line in lines:
            for name, pattern in self._milestones:
                match = pattern.search(line)
                if match:
                    self.events.append(
                        (now, name, match.group(1) if pattern.groups else "")
                    )

    def __enter__(self) -> _Poller:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise self._error


def run_measured(
    argv: list[str],
    log: Path,
    env: dict[str, str] | None = None,
    milestones: Milestones = (),
    interval: float = 0.1,
) -> Measurement:
    """Run ``argv`` to completion with stdout and stderr in ``log``."""
    with tempfile.TemporaryDirectory() as scratch:
        status_path = Path(scratch) / "status"
        with log.open("w", encoding="utf-8") as sink:
            launcher = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", LAUNCHER, str(status_path), *argv],
                stdout=sink,
                stderr=subprocess.STDOUT,
                env=env,
            )
            with _Poller(launcher.pid, log, milestones, interval) as poller:
                launcher.wait()
        if launcher.returncode != 0 or not status_path.exists():
            raise RuntimeError(
                f"launcher exit {launcher.returncode}: {' '.join(argv)}; see {log}"
            )
        exit_code, ru_maxrss, wall = status_path.read_text().split()
    if int(exit_code) != 0:
        raise RuntimeError(f"exit {exit_code}: {' '.join(argv)}; see {log}")
    return Measurement(
        wall_seconds=float(wall),
        kernel_peak_mib=kernel_peak_mib(int(ru_maxrss)),
        polled_peak_mib=max((rss for _, rss in poller.samples), default=None),
        samples=tuple(poller.samples),
        events=tuple(poller.events),
    )
