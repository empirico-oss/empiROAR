"""Programmatic testkit run wrapper over Dagster materialization."""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Sequence, cast

import dagster as dg

from empiroar.testkit.dagster.capture import (
    _status_with_inferred_case_id,
    backfill_history_store,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from empiroar.testkit.dagster.runtime_config import TestkitRuntimeConfig
from empiroar.testkit.dagster.selection import (
    resolve_selection_tokens,
    select_nodes_to_materialize,
)

MaterializableAsset = dg.AssetsDefinition | dg.AssetSpec | dg.SourceAsset
MaterializableAssets = Sequence[MaterializableAsset]

_MAX_FAILURE_LINES = 40
_MAX_FAILURE_CHARS = 8000
_FAILURE_LINE_RE = re.compile(r"^[\w.]+(?:Error|Exception):\s*.+")


def materializable_assets(assets: Sequence[object]) -> MaterializableAssets:
    return cast(MaterializableAssets, assets)


@dataclass(frozen=True, slots=True)
class RunRequest:
    module: str
    select: str | None
    resources: dict[str, object] | None = None
    instance: dg.DagsterInstance | None = None
    runtime_config: TestkitRuntimeConfig | None = None
    dagster_home: str | None = None
    settings_env: dict[str, str] | None = None
    include_traceback: bool = False


@dataclass(frozen=True, slots=True)
class RunOutcome:
    success: bool
    run_id: str | None
    command: list[str]
    failure_message: str | None = None


def run_selected_assets(request: RunRequest) -> RunOutcome:
    if request.resources is not None:
        return _run_in_process(request)
    return _run_via_cli(request)


def _run_in_process(request: RunRequest) -> RunOutcome:
    module = importlib.import_module(request.module)
    definitions = getattr(module, "defs", None)
    if definitions is None:
        msg = f"module {request.module!r} has no defs export"
        raise ValueError(msg)

    assets = list(definitions.assets or [])
    checks = list(definitions.asset_checks or [])
    selection = resolve_selection_tokens(request.select)
    to_materialize = select_nodes_to_materialize(assets, checks, selection)
    if not to_materialize:
        msg = f"no assets matched selection {request.select!r}"
        raise ValueError(msg)

    # ``raise_on_error`` defaults to True, which turns a failed asset step or a
    # failed ``blocking=True`` check into an exception out of this call — losing
    # the run report the caller builds from the recorded run. Surfacing failure
    # through ``result.success`` is what makes a blocking check able to fail the
    # run rather than crash it.
    result = dg.materialize(
        materializable_assets(to_materialize),
        resources=request.resources,
        instance=request.instance,
        raise_on_error=False,
    )
    failure_message = None
    if not result.success:
        if request.instance is not None and result.run_id is not None:
            failure_message = extract_failure_from_run(
                request.instance,
                result.run_id,
                include_traceback=request.include_traceback,
            )
        if failure_message is None:
            failure_message = extract_failure_from_materialize_result(
                result,
                include_traceback=request.include_traceback,
            )
    return RunOutcome(
        success=result.success,
        run_id=result.run_id,
        command=["materialize"],
        failure_message=failure_message,
    )


def _run_via_cli(request: RunRequest) -> RunOutcome:
    command = [
        sys.executable,
        "-m",
        "dagster",
        "asset",
        "materialize",
        "-m",
        request.module,
    ]
    if request.select:
        command.extend(["--select", request.select])
    env = os.environ.copy()
    if request.runtime_config is not None:
        env.update(request.runtime_config.as_env())
    if request.settings_env is not None:
        env.update(request.settings_env)
    if request.dagster_home is not None:
        env["DAGSTER_HOME"] = request.dagster_home
    returncode, captured_output = _run_streaming(command, env=env)
    run_id = _extract_run_id(captured_output)
    failure_message = None
    if returncode != 0:
        if run_id is not None and request.dagster_home is not None:
            failure_message = extract_failure_from_run(
                dg.DagsterInstance.get(),
                run_id,
                include_traceback=request.include_traceback,
            )
        if failure_message is None:
            failure_message = extract_failure_from_dagster_output(
                captured_output,
                include_traceback=request.include_traceback,
            )
    return RunOutcome(
        success=returncode == 0,
        run_id=run_id,
        command=command,
        failure_message=failure_message,
    )


def _run_streaming(command: list[str], *, env: dict[str, str]) -> tuple[int, str]:
    """Run ``command``, echoing its output live while still returning all of it.

    Echoed rather than only captured because this is what a CI job shows an
    engineer: the run id, the tool's own progress, and the Dagster traceback all
    arrive here, and a captured-and-discarded stream leaves a failed job with
    nothing but the one-line failure message.

    The echo goes to stderr, not stdout: ``testkit run --json`` writes its report
    to stdout and callers parse it, so interleaving Dagster logs there would
    corrupt the machine-readable output.

    Args:
        command: Dagster CLI argv to execute.
        env: Full environment for the child process.

    Returns:
        The exit status and the combined stdout/stderr text.
    """
    lines: list[str] = []
    # Merged so the tool's stderr logging keeps its order relative to stdout.
    process = subprocess.Popen(  # noqa: S603 - argv is built above, not user input
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert process.stdout is not None  # noqa: S101 - guaranteed by stdout=PIPE
    with process.stdout as stream:
        for line in stream:
            lines.append(line)
            sys.stderr.write(line)
            sys.stderr.flush()
    return process.wait(), "".join(lines)


def reconcile_run(
    *,
    instance: dg.DagsterInstance,
    history_store: DeltaHistoryStore,
    run_id: str | None,
    since: str | None = None,
) -> int:
    """Ensures run status is recorded in history store."""
    if run_id is not None:
        record = instance.get_run_record_by_id(run_id)
        if record is not None:
            history_store.upsert_run_status(
                [_status_with_inferred_case_id(record, history_store)]
            )
            return 1
    return backfill_history_store(instance, history_store, since=since)


def extract_failure_from_run(
    instance: dg.DagsterInstance,
    run_id: str,
    *,
    include_traceback: bool = False,
) -> str | None:
    records = instance.get_records_for_run(run_id)
    root_error: str | None = None
    for record in records.records:
        entry = record.event_log_entry
        if entry is None or entry.dagster_event is None:
            continue
        if entry.dagster_event.event_type_value != "STEP_FAILURE":
            continue
        data = entry.dagster_event.event_specific_data
        error = getattr(data, "error", None)
        message = format_step_error(error, include_traceback=include_traceback)
        if message:
            root_error = message
    if root_error is not None:
        return root_error

    run_record = instance.get_run_record_by_id(run_id)
    if run_record is None:
        return None
    tags = dict(run_record.dagster_run.tags)
    tagged_reason = tags.get("failure_reason")
    if tagged_reason:
        return str(tagged_reason)
    return None


def extract_failure_from_materialize_result(
    result: dg.ExecuteInProcessResult,
    *,
    include_traceback: bool = False,
) -> str | None:
    for event in result.all_events:
        if event.event_type_value != "STEP_FAILURE":
            continue
        data = event.event_specific_data
        message = format_step_error(
            getattr(data, "error", None),
            include_traceback=include_traceback,
        )
        if message:
            return message
    return None


def extract_failure_from_dagster_output(
    output: str,
    *,
    include_traceback: bool = False,
) -> str | None:
    if not output.strip():
        return None

    if include_traceback:
        # Debug mode: keep the captured subprocess output verbatim so the
        # originating frames survive instead of being reduced to a one-line
        # `Error: ...` summary.
        return output.strip()

    errors: list[str] = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("Error: "):
            errors.append(stripped.removeprefix("Error: ").strip())
            continue
        if " - dagster - ERROR - " not in line:
            continue
        parts = [part.strip() for part in line.split(" - ")]
        try:
            error_index = parts.index("ERROR")
        except ValueError:
            continue
        if len(parts) <= error_index + 4:
            continue
        message = " - ".join(parts[error_index + 4 :]).strip()
        if "Dependencies for step" in message and "failed:" in message:
            continue
        if message.startswith("RUN_FAILURE - "):
            message = message.removeprefix("RUN_FAILURE - ").strip()
        errors.append(message)

    if errors:
        return errors[0] if len(errors) == 1 else "\n".join(errors)

    for line in output.splitlines():
        if "RUN_FAILURE - " in line:
            return line.split("RUN_FAILURE - ", 1)[1].strip()

    traceback_message = _extract_traceback(output)
    if traceback_message is not None:
        return traceback_message

    terminal_exception = _extract_terminal_exception_line(output)
    if terminal_exception is not None:
        return terminal_exception

    return _truncate_captured_output(output)


def _extract_traceback(output: str) -> str | None:
    marker = "Traceback (most recent call last):"
    index = output.rfind(marker)
    if index == -1:
        return None
    return _truncate_captured_output(output[index:])


def _extract_terminal_exception_line(output: str) -> str | None:
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if _FAILURE_LINE_RE.match(stripped):
            return stripped
        if stripped.startswith("Error: "):
            return stripped.removeprefix("Error: ").strip()
    return None


def _truncate_captured_output(output: str) -> str | None:
    text = output.strip()
    if not text:
        return None
    lines = text.splitlines()
    if len(lines) > _MAX_FAILURE_LINES:
        omitted = len(lines) - _MAX_FAILURE_LINES
        text = "\n".join(
            [f"... ({omitted} lines omitted) ...", *lines[-_MAX_FAILURE_LINES:]]
        )
    if len(text) > _MAX_FAILURE_CHARS:
        text = text[-_MAX_FAILURE_CHARS:]
        text = f"... (truncated) ...\n{text}"
    return text


def format_step_error(
    error: object | None,
    *,
    include_traceback: bool = False,
) -> str | None:
    """Renders a Dagster step error, optionally with its full stack chain.

    Dagster serializes step failures as `SerializableErrorInfo`, which carries
    the message, the formatted stack, and the `cause`/`context` chain. The
    default rendering keeps reports terse by returning only the deepest
    message; traceback mode returns `to_string()` so the originating frames
    are preserved.
    """
    if error is None:
        return None
    if not include_traceback:
        return _deepest_error_message(error)
    to_string = getattr(error, "to_string", None)
    text = str(to_string()) if callable(to_string) else str(error)
    return text.strip() or _deepest_error_message(error)


def _deepest_error_message(error: object | None) -> str | None:
    if error is None:
        return None
    cause = getattr(error, "cause", None)
    if cause is not None:
        nested = _deepest_error_message(cause)
        if nested:
            return nested
    message = getattr(error, "message", None)
    if isinstance(message, str) and message.strip():
        return message.strip()
    return None


def _extract_run_id(output: str) -> str | None:
    for line in output.splitlines():
        if "RUN_SUCCESS" not in line and "RUN_FAILURE" not in line:
            continue
        parts = [part.strip() for part in line.split(" - ")]
        try:
            event_index = next(
                index
                for index, part in enumerate(parts)
                if part in {"RUN_SUCCESS", "RUN_FAILURE"}
            )
        except StopIteration:
            continue
        if event_index >= 2:
            return parts[event_index - 2]
    return None
