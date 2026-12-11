"""Console entrypoint for the empiroar CLI (clap-backed, via the native extension)."""

import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType

from empiroar.core import __version__
from empiroar.core._empiroar import run_cli


def _is_version_request(argv: list[str]) -> bool:
    """Whether this invocation asks for the version rather than a run.

    Mirrors clap's top-level `--version` / `-V`: scanned only before a `--`
    separator, where clap stops reading flags and the rest are values.
    """
    for arg in argv:
        if arg == "--":
            return False
        if arg in ("--version", "-V"):
            return True
    return False


def _exit_on_sigterm(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


@contextmanager
def _sigterm_exits_cooperatively() -> Iterator[None]:
    """Turn SIGTERM into `SystemExit(143)` for the duration of a CLI run.

    A batch preemption delivers SIGTERM, whose default disposition kills the
    process before any cancel checkpoint runs. `run_cli` polls pending Python
    signals while the native work runs, so an exception raised by this handler
    requests cooperative cancellation, the run unwinds and finalizes its
    metadata, and the exception then reaches the interpreter.

    Installed only from the console entry point so importing the library never
    touches process signal handlers.
    """
    previous = signal.signal(signal.SIGTERM, _exit_on_sigterm)
    try:
        yield
    finally:
        # None means the previous handler was not installed from Python and
        # cannot be restored through the signal module.
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def main() -> None:
    argv = sys.argv[1:]
    if _is_version_request(argv):
        print(f"empiroar {__version__}")
        raise SystemExit(0)
    with _sigterm_exits_cooperatively():
        exit_code = run_cli()
    raise SystemExit(exit_code)
