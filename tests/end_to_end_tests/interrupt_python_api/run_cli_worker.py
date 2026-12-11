"""Subprocess worker that interrupts the exported native ``run_cli`` path."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from empiroar.core._empiroar import run_cli  # noqa: E402
from fixture import build_gwas_config  # noqa: E402
from interrupt_helper import emit_when_path_exists  # noqa: E402


def _emit(line: str) -> None:
    print(line, flush=True)


def _replace_option(tokens: list[str], option: str, value: pathlib.Path) -> None:
    tokens[tokens.index(option) + 1] = str(value)


def main() -> int:
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="interrupt_cli_e2e_"))
    try:
        config = build_gwas_config(workdir)
    except Exception as exc:  # noqa: BLE001
        _emit(f"ERROR fixture build failed: {exc!r}")
        return 1

    _emit(f"READY {workdir}")
    native_probe_stop = threading.Event()
    native_probe = threading.Thread(
        target=emit_when_path_exists,
        args=(pathlib.Path(config.working_dir), "*.parquet", _emit, native_probe_stop),
        kwargs={"timeout_s": 180.0},
        daemon=True,
    )
    native_probe.start()

    interrupted = False
    sys.argv = ["empiroar", *config.to_cli_tokens()]
    run_started_at = time.monotonic()
    try:
        exit_code = run_cli()
        _emit(f"COMPLETED {exit_code} {time.monotonic() - run_started_at:.3f}")
    except KeyboardInterrupt:
        interrupted = True
        _emit("INTERRUPTED")
    except Exception as exc:  # noqa: BLE001
        _emit(f"ERROR run_cli raised {exc!r}")
        return 1
    finally:
        native_probe_stop.set()
        native_probe.join(timeout=1.0)

    if not interrupted:
        return 0

    output = pathlib.Path(config.output)
    if list(output.rglob("*.parquet")) or list(output.rglob("*.json")):
        _emit("ERROR cancelled run_cli promoted output or success metadata")
        return 1
    _emit("OUTPUT_VALID")

    recovery_tokens = config.to_cli_tokens()
    _replace_option(recovery_tokens, "--output", workdir / "recovery_out")
    _replace_option(recovery_tokens, "--working-dir", workdir / "recovery_staging")
    sys.argv = ["empiroar", *recovery_tokens]
    try:
        exit_code = run_cli()
    except Exception as exc:  # noqa: BLE001
        _emit(f"ERROR recovery run_cli raised {exc!r}")
        return 1
    if exit_code != 0:
        _emit(f"ERROR recovery run_cli returned {exit_code}")
        return 1

    _emit("RECOVERED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
