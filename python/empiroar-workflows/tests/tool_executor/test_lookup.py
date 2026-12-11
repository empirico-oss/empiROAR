"""Typed session lookup through ``SessionContext.get_run``.

Malformed ids and foreign tool descriptors fail before backend access. A
matching tool reopens the published run; a name mismatch never constructs
results. An active submitted run stays observable without a completion
observer or a write surface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from empiroar.results.results import _TOOL_READERS

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import (
    CancellationRequest,
    InvocationStatus,
    ToolRunStatus,
)
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend
from .fakes import ConcurrentGatedInvoker
from .support import (
    SINGLE_STEP_KEY,
    FakeInvoker,
    RecordingResultsFactory,
    convert_config,
    patch_convert_reader,
    session_for,
    step_scripts,
)

# ---------------------------------------------------------------------------
# typed session lookup: SessionContext.get_run
# ---------------------------------------------------------------------------


class LookupRecordingBackend(InMemoryRunStateBackend):
    """In-memory backend recording every ``get_reader`` request.

    Recording the calls lets tests prove malformed identities and foreign
    tool descriptors fail before any backend access, using the same
    registration semantics as the production in-memory backend.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lookups: list[str] = []

    def get_reader(self, run_id: str) -> Any:
        self.lookups.append(run_id)
        return super().get_reader(run_id)


class _CorruptSnapshotReader:
    """A reader whose snapshot always raises, modelling published corruption."""

    def snapshot(self) -> Any:
        raise RuntimeError("published run state is corrupt")


class CorruptLookupBackend:
    """Backend whose reader snapshot raises, preserving RuntimeError on lookup."""

    def initialize(self, plan: Any) -> Any:
        raise AssertionError("corrupt lookup backend never initializes runs")

    def get_reader(self, run_id: str) -> Any:
        return _CorruptSnapshotReader()

    def list_run_ids(self) -> tuple[str, ...]:
        """The corrupt-lookup seam models readers, not a discovery registry."""
        return ()

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """The corrupt-lookup seam models readers, not a control registry."""
        raise FileNotFoundError(
            f"CorruptLookupBackend records no cancellation requests for {run_id!r}"
        )

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """No corrupt-lookup run is ever awaiting cancellation."""
        return None


@pytest.mark.parametrize(
    "run_id",
    [
        "ABCDEF0123456789abcdef0123456789",
        "abcd",
        "a" * 33,
        "a" * 32 + " ",
        "abcdef0123456789abcdef0123456789/../run",
        7,
        None,
    ],
    ids=["uppercase", "short", "long", "whitespace", "path-like", "int", "none"],
)
def test_get_run_rejects_malformed_ids_before_backend_access(run_id: Any) -> None:
    """Malformed IDs fail before the configured backend is ever consulted."""
    backend = LookupRecordingBackend()
    ctx = SessionContext(state_backend=backend)
    with pytest.raises(InvalidConfigurationError, match="32 lowercase hexadecimal"):
        ctx.get_run(run_id, tool=ctx.tools.convert)
    assert backend.lookups == []


def test_get_run_rejects_a_non_tool_descriptor_before_backend_access() -> None:
    """A handle-like selector whose tool is not a ``Tool`` fails first."""

    class _ForeignHandle:
        """A selector stub whose ``tool`` is not a generated descriptor."""

        tool = object()

    backend = LookupRecordingBackend()
    ctx = SessionContext(state_backend=backend)
    with pytest.raises(TypeError, match="Tool"):
        ctx.get_run("a" * 32, tool=_ForeignHandle())  # type: ignore[arg-type]
    assert backend.lookups == []


def test_get_run_missing_id_raises_file_not_found(tmp_path: Path) -> None:
    """A well-formed but absent run ID keeps the backend's FileNotFoundError."""
    backend = LookupRecordingBackend()
    ctx = SessionContext(state_backend=backend)
    with pytest.raises(FileNotFoundError):
        ctx.get_run("a" * 32, tool=ctx.tools.convert)
    assert backend.lookups == ["a" * 32]


def test_get_run_preserves_backend_runtime_error_for_corrupt_state() -> None:
    """Corrupt published state keeps the RuntimeError from the reader path."""
    ctx = SessionContext(state_backend=CorruptLookupBackend())
    with pytest.raises(RuntimeError, match="corrupt"):
        ctx.get_run("a" * 32, tool=ctx.tools.convert)


def test_get_run_returns_the_matching_tools_typed_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Typed lookup resolves the run's reader through the supplied tool's binding.

    A convert run published through the handle reopens through
    ``get_run(run_id, tool=ctx.tools.convert)`` with the recorded output
    path and the tool-bound reader -- no execution state is consulted and
    nothing is resubmitted.
    """
    recording = patch_convert_reader(monkeypatch)
    backend = InMemoryRunStateBackend()
    writer = session_for(FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True})), backend)
    config = convert_config()
    published = writer.tools.convert.run(config)

    lookup = SessionContext(state_backend=backend)
    run = lookup.get_run(published.run_id, tool=lookup.tools.convert)
    assert run.run_id == published.run_id
    assert run.tool_name == "convert"
    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.get_results() == recording.sentinel
    assert recording.calls == [config.output]


def test_get_run_rejects_tool_name_mismatch_before_results_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run persisted by another tool is rejected without results construction.

    The reader table's gwas binding is patched with a recorder so the test
    proves the ValueError fires before any reader is constructed through
    the requested tool's binding.
    """
    recording = RecordingResultsFactory("gwased")
    monkeypatch.setitem(_TOOL_READERS, "gwas", recording)
    backend = InMemoryRunStateBackend()
    writer = session_for(FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True})), backend)
    published = writer.tools.convert.run(convert_config())
    ctx = SessionContext(state_backend=backend)
    with pytest.raises(ValueError, match="tool_name"):
        ctx.get_run(published.run_id, tool=ctx.tools.gwas)
    assert recording.calls == []


def test_get_run_observes_an_active_submitted_run_without_completion_or_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Typed lookup returns a read-only run that observes live coordination.

    The looked-up run projects the queued run while ``submit`` is parked
    at the submit gate, carries no in-process completion observer (unlike
    the submitted run), exposes no repository mutation surface, resolves
    results through the tool-bound reader, and reaches the run's terminal
    state through durable-state-only polling once the writer is released.
    """
    recording = patch_convert_reader(monkeypatch)
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, JsonRunStateBackend(str(tmp_path)))
    config = convert_config()
    started = ctx.tools.convert.submit(config, max_concurrency=1)
    invoker.await_submit_entered(started.run_id)

    lookup = ctx.get_run(started.run_id, tool=ctx.tools.convert)
    assert lookup.run_id == started.run_id
    assert lookup.tool_name == "convert"
    assert lookup.status is ToolRunStatus.QUEUED
    assert started._completion is not None
    assert lookup._completion is None
    assert not hasattr(lookup, "initialize")
    assert not hasattr(lookup, "transition")
    assert lookup.get_results() == recording.sentinel
    assert recording.calls == [config.output]

    invoker.allow_submit(started.run_id)
    returned = started.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is started
    assert started.status is ToolRunStatus.SUCCEEDED
    completed = lookup.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert completed is lookup
    assert lookup.status is ToolRunStatus.SUCCEEDED
    assert lookup.steps[0].status is InvocationStatus.SUCCEEDED
