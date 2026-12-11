"""Subprocess worker for the run_gwas interrupt e2e.

Protocol (stdout, line-buffered):
- ``READY <path>``      once the fixture is built and just before the first run.
- ``NATIVE_WORK_STARTED`` after a staged parquet path appears, proving native
                          output writing has started.
- ``INTERRUPTED``       if the first run raised ``KeyboardInterrupt``.
- ``COMPLETED <seconds>`` if the first run finished without being interrupted.
- ``RECOVERED``         if a second ``run_gwas`` in the same interpreter then
                        completed cleanly (proves the flag resets between runs).
- ``ERROR <detail>``    on any unexpected failure.

Exit code 0 iff the sequence reached ``RECOVERED`` (or the acceptable
``COMPLETED`` race, which the parent handles by retrying with an earlier SIGINT).
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from empiroar.core import run_gwas  # noqa: E402
from fixture import build_gwas_config  # noqa: E402
from interrupt_helper import emit_when_path_exists  # noqa: E402


def _emit(line: str) -> None:
    print(line, flush=True)


def main() -> int:
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="interrupt_e2e_"))
    try:
        config = build_gwas_config(workdir)
    except Exception as exc:  # noqa: BLE001 - surface any setup failure to parent
        _emit(f"ERROR fixture build failed: {exc!r}")
        return 1

    _emit(f"READY {workdir}")

    interrupted = False
    native_probe_stop = threading.Event()
    native_probe = threading.Thread(
        target=emit_when_path_exists,
        args=(pathlib.Path(config.working_dir), "*.parquet", _emit, native_probe_stop),
        kwargs={"timeout_s": 180.0},
        daemon=True,
    )
    native_probe.start()
    run_started_at = time.monotonic()
    try:
        run_gwas(config)
        _emit(f"COMPLETED {time.monotonic() - run_started_at:.3f}")
    except KeyboardInterrupt:
        interrupted = True
        _emit("INTERRUPTED")
    except Exception as exc:  # noqa: BLE001
        _emit(f"ERROR first run raised {exc!r}")
        return 1
    finally:
        native_probe_stop.set()
        native_probe.join(timeout=1.0)

    if not interrupted:
        # SIGINT landed after the run already finished. Not a failure of the
        # feature; the parent decides whether to retry. Report success so the
        # process does not look crashed.
        return 0

    output = pathlib.Path(config.output)
    if list(output.rglob("*.parquet")) or list(output.rglob("*.json")):
        _emit("ERROR cancelled GWAS promoted output or success metadata")
        return 1
    _emit("OUTPUT_VALID")

    # Recovery: a fresh run in the same interpreter must complete cleanly,
    # proving the cancellation flag was reset and no state leaked.
    try:
        recovery_config = build_gwas_config(workdir / "recovery")
        run_gwas(recovery_config)
        _emit("RECOVERED")
    except Exception as exc:  # noqa: BLE001
        _emit(f"ERROR recovery run raised {exc!r}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
