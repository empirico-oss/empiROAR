"""Concurrent and mixed-mode fakes for the tool-executor tests.

Pytest does not collect this module. Stage modules import it; they do not
import one another.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from typing import Any

from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    ToolCommand,
)
from empiroar.workflows.tools.registry import ToolHandle
from .support import ScriptedStep


class _RunGate:
    """One event pair parking one run's submit or poll site in the fake."""

    __slots__ = ("entered", "release")

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()


class _OwnedHandle:
    """Fake handle stamped with its submitting run and coordinator thread.

    ``touches`` records every backend interaction against this handle as
    ``(operation, thread_ident, thread_name)`` in call order under the
    invoker's lock, so tests can prove one coordinator thread owns the
    handle for its whole lifetime.
    """

    __slots__ = (
        "run_id",
        "key",
        "backend_id",
        "process_id",
        "script",
        "_poll_index",
        "touches",
    )

    def __init__(
        self, run_id: str, key: str, script: ScriptedStep, sequence: int
    ) -> None:
        self.run_id = run_id
        self.key = key
        self.script = script
        self.backend_id: str | None = None
        self.process_id: int | None = 20000 + sequence
        self._poll_index = 0
        self.touches: list[tuple[str, int, str]] = []

    def _next_poll(self) -> Any:
        if self._poll_index < len(self.script.poll_sequence):
            value = self.script.poll_sequence[self._poll_index]
            self._poll_index += 1
        else:
            value = self.script.poll_sequence[-1]
        return value


class ConcurrentGatedInvoker:
    """Thread-safe scripted invoker with per-run submission and poll gates.

    Two coordinator threads of concurrent runs may drive this fake at once:
    every mutable surface (submission log, per-run handle map, cancel
    history, liveness, sequence) is guarded by one lock, so scripted
    behavior stays deterministic under interleaving, and every backend
    interaction is recorded with the calling thread's identity and name on
    the handle it touches.

    ``hold_submits`` parks every coordinator at the submit site until the
    test allows that run (``allow_submit(run_id)``);
    ``hold_polls_for(run_id)`` parks every poll of that run until
    ``release_polls_for(run_id)``. Both gate kinds are pure events --
    ``await_submit_entered``/``await_poll_entered`` expose arrival -- so
    tests force deterministic submission/poll interleaving between two
    simultaneous coordinators with no clock or timing dependency. The
    start() backend names its coordinator thread
    ``empiroar-<tool>-<run_id>-coordinator``, so each touch's recorded
    thread name proves ownership by the run itself.
    """

    def __init__(
        self,
        scripts: Mapping[str, ScriptedStep],
        *,
        empiroar_binary: str = "fake-empiroar",
    ) -> None:
        self._binary = empiroar_binary
        self._scripts = dict(scripts)
        self._lock = threading.Lock()
        self.submissions: list[ToolCommand] = []
        self.invocation_contexts: list[InvocationContext] = []
        self.handles: dict[tuple[str, str], _OwnedHandle] = {}
        self.cancel_calls: dict[tuple[str, str], list[bool]] = {}
        self.max_active = 0
        self._sequence = 0
        self._live: set[int] = set()
        self.hold_submits = False
        self._submit_gates: dict[str, _RunGate] = {}
        self._held_polls: set[str] = set()
        self._poll_gates: dict[str, _RunGate] = {}
        self._owner_ids: set[int] = set()
        self.planning_reads: list[tuple[str, int]] = []

    def _script_for(
        self, command: ToolCommand, context: InvocationContext
    ) -> ScriptedStep:
        """The script governing one submission (per-step-key by default)."""
        return self._scripts[command.step_key]

    @property
    def executable(self) -> str:
        """The fake's configured executable, independent of ``to_config``."""
        with self._lock:
            self.planning_reads.append(("executable", threading.get_ident()))
        return self._binary

    def to_config(self) -> Mapping[str, Any]:
        with self._lock:
            self.planning_reads.append(("to_config", threading.get_ident()))
        return {"empiroar_binary": self._binary}

    def submit(self, command: ToolCommand, context: InvocationContext) -> _OwnedHandle:
        ident = threading.get_ident()
        name = threading.current_thread().name
        run_id = context.run_id
        with self._lock:
            script = self._script_for(command, context)
            if script.submit_error is not None:
                raise script.submit_error
            gate: _RunGate | None = None
            if self.hold_submits:
                gate = self._submit_gates.setdefault(run_id, _RunGate())
        if gate is not None:
            gate.entered.set()
            if not gate.release.wait(timeout=15):
                raise AssertionError(
                    f"test never released the submit gate for run {run_id!r}"
                )
        with self._lock:
            # the submission is recorded only once it has passed the gate, so
            # a still-parked coordinator is provably absent from the backend
            self.submissions.append(command)
            self.invocation_contexts.append(context)
            handle = _OwnedHandle(run_id, command.step_key, script, self._sequence)
            self._sequence += 1
            self.handles[(run_id, command.step_key)] = handle
            self._owner_ids.add(id(handle))
            self._live.add(id(handle))
            self.max_active = max(self.max_active, len(self._live))
            handle.touches.append(("submit", ident, name))
        return handle

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        ident = threading.get_ident()
        name = threading.current_thread().name
        owned = self._require_handle(handle)
        gate: _RunGate | None = None
        with self._lock:
            owned.touches.append(("poll", ident, name))
            if owned.run_id in self._held_polls:
                gate = self._poll_gates.setdefault(owned.run_id, _RunGate())
        if gate is not None:
            gate.entered.set()
            if not gate.release.wait(timeout=15):
                raise AssertionError(
                    f"test never released the poll gate for run {owned.run_id!r}"
                )
        with self._lock:
            answer = owned._next_poll()
            if isinstance(answer, BaseException):
                raise answer
            if answer in (
                InvocationStatus.SUCCEEDED,
                InvocationStatus.FAILED,
                InvocationStatus.CANCELLED,
                InvocationStatus.UNKNOWN,
            ):
                self._live.discard(id(owned))
            return answer

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        ident = threading.get_ident()
        name = threading.current_thread().name
        owned = self._require_handle(handle)
        with self._lock:
            owned.touches.append(("result", ident, name))
            result = owned.script.result
        if isinstance(result, BaseException):
            raise result
        return result

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        ident = threading.get_ident()
        name = threading.current_thread().name
        owned = self._require_handle(handle)
        with self._lock:
            owned.touches.append(("cancel", ident, name))
            self.cancel_calls.setdefault((owned.run_id, owned.key), []).append(force)
            if not force and owned.script.cancel_errors:
                raise owned.script.cancel_errors.pop(0)
            self._live.discard(id(owned))

    def await_submit_entered(self, run_id: str) -> None:
        """Block until the run's coordinator arrives at the submit gate."""
        with self._lock:
            gate = self._submit_gates.setdefault(run_id, _RunGate())
        if not gate.entered.wait(timeout=15):
            raise AssertionError(f"run {run_id!r} never arrived at the submit gate")

    def allow_submit(self, run_id: str) -> None:
        """Release the submit gate for one run."""
        with self._lock:
            gate = self._submit_gates.setdefault(run_id, _RunGate())
        gate.release.set()

    def hold_polls_for(self, run_id: str) -> None:
        """Park every poll of one run until ``release_polls_for``."""
        with self._lock:
            self._held_polls.add(run_id)
            self._poll_gates.setdefault(run_id, _RunGate())

    def await_poll_entered(self, run_id: str) -> None:
        """Block until the run's coordinator sits parked at a poll."""
        with self._lock:
            gate = self._poll_gates.setdefault(run_id, _RunGate())
        if not gate.entered.wait(timeout=15):
            raise AssertionError(f"run {run_id!r} never arrived at the poll gate")

    def release_polls_for(self, run_id: str) -> None:
        """Release the poll gate for one run."""
        with self._lock:
            gate = self._poll_gates.setdefault(run_id, _RunGate())
        gate.release.set()

    def handle_for(self, run_id: str, step_key: str) -> _OwnedHandle:
        """The owned fake handle accepted for one run's step."""
        with self._lock:
            return self.handles[(run_id, step_key)]

    def _require_handle(self, handle: InvocationHandle) -> _OwnedHandle:
        if not isinstance(handle, _OwnedHandle) or id(handle) not in self._owner_ids:
            raise ValueError("handle is not owned by this fake invoker")
        return handle


class FailureGatedInvoker(ConcurrentGatedInvoker):
    """Concurrent gated invoker whose per-run scripts are registered by run id.

    Callers cannot know a concurrent run's generated id before ``start()``
    returns, so the failing (or cancelled) script is attached after the run
    parks at its submit gate but before that gate releases: ``submit``
    resolves the script only after the gate wait, keeping the parked
    coordinator script-free until the test has both run ids. All gating,
    liveness, ownership accounting, and touch recording stay inherited;
    per-handle polls consult the same run-specific script the submission
    selected.
    """

    def __init__(
        self,
        scripts: Mapping[str, ScriptedStep],
        *,
        empiroar_binary: str = "fake-empiroar",
    ) -> None:
        super().__init__(scripts, empiroar_binary=empiroar_binary)
        self._run_scripts: dict[str, ScriptedStep] = {}

    def set_run_script(self, run_id: str, script: ScriptedStep) -> None:
        """Attach one run-specific script before its submit gate releases."""
        with self._lock:
            self._run_scripts[run_id] = script

    def _script_for(
        self, command: ToolCommand, context: InvocationContext
    ) -> ScriptedStep:
        override = self._run_scripts.get(context.run_id)
        if override is not None:
            return override
        return self._scripts[command.step_key]

    def submit(self, command: ToolCommand, context: InvocationContext) -> _OwnedHandle:
        ident = threading.get_ident()
        name = threading.current_thread().name
        run_id = context.run_id
        gate: _RunGate | None = None
        with self._lock:
            if self.hold_submits:
                gate = self._submit_gates.setdefault(run_id, _RunGate())
        if gate is not None:
            gate.entered.set()
            if not gate.release.wait(timeout=15):
                raise AssertionError(
                    f"test never released the submit gate for run {run_id!r}"
                )
        with self._lock:
            # the script resolves only after the gate: the test registers
            # per-run behavior between observing the parked coordinator and
            # releasing it, so generated run ids never race registration.
            script = self._script_for(command, context)
            if script.submit_error is not None:
                raise script.submit_error
            self.submissions.append(command)
            self.invocation_contexts.append(context)
            handle = _OwnedHandle(run_id, command.step_key, script, self._sequence)
            self._sequence += 1
            self.handles[(run_id, command.step_key)] = handle
            self._owner_ids.add(id(handle))
            self._live.add(id(handle))
            self.max_active = max(self.max_active, len(self._live))
            handle.touches.append(("submit", ident, name))
        return handle


class _NameSelectedStartFailure:
    """Thread stand-in that refuses to start, stamped with its chosen name."""

    __slots__ = ("name", "start_calls")

    def __init__(self, name: str) -> None:
        self.name = name
        self.start_calls = 0

    def start(self) -> None:
        self.start_calls += 1
        raise RuntimeError("thread start failed")


class MixedModeGatedInvoker:
    """Thread-safe scripted invoker for one session handle's mixed run/submit.

    Gates and scripts are keyed by run id -- an identity ``submit`` knows
    before any coordination begins and a ``run`` caller observes at the
    parked submit site. The script for each run governs every step
    that run submits.

    Every mutable surface (submission log, invocation contexts, per-run
    handles, cancel history) is guarded by one lock; a submission is
    recorded only after its gate releases, so a still-parked coordinator is
    provably absent from the backend. Every backend interaction is recorded
    as ``(operation, thread_ident, thread_name)`` on the handle it touches,
    and a ``poll`` whose script entry is a ``BaseException`` records a
    ``raise`` touch before raising it, so tests prove ``run`` coordinates
    -- and interrupts -- on its caller thread while ``submit`` coordinates
    on its dedicated ``empiroar-convert-<run_id>-coordinator`` thread.
    """

    def __init__(
        self,
        *,
        empiroar_binary: str = "fake-empiroar",
    ) -> None:
        self._binary = empiroar_binary
        self._run_scripts: dict[str, ScriptedStep] = {}
        self._lock = threading.Lock()
        self.submissions: list[ToolCommand] = []
        self.invocation_contexts: list[InvocationContext] = []
        self.handles: dict[tuple[str, str], _OwnedHandle] = {}
        self.cancel_calls: dict[tuple[str, str], list[bool]] = {}
        self._submit_holds = True
        self._submit_gates: dict[str, _RunGate] = {}
        self._sequence = 0
        self._owner_ids: set[int] = set()
        self._parked_run_ids: list[str] = []

    @property
    def executable(self) -> str:
        return self._binary

    def to_config(self) -> Mapping[str, Any]:
        return {"empiroar_binary": self._binary}

    def set_run_script(self, run_id: str, script: ScriptedStep) -> None:
        """Attach one run-specific script before its submit gate releases.

        ``execute()`` callers cannot learn the generated run id until the
        submission is observed, so scripts are registered between the
        parked-submit observation and the gate release.
        """
        with self._lock:
            self._run_scripts[run_id] = script

    def parked_run_ids(self) -> list[str]:
        """Run ids whose coordinators are currently parked at a submit gate."""
        with self._lock:
            return list(self._parked_run_ids)

    def await_submit_entered(self, run_id: str) -> None:
        """Block until the run's coordinator arrives at its submit gate."""
        end = time.monotonic() + 15.0
        while run_id not in self.parked_run_ids():
            if time.monotonic() >= end:
                raise AssertionError(f"run {run_id!r} never arrived at its submit gate")
            time.sleep(0.01)

    def allow_submit(self, run_id: str) -> None:
        """Release the submit gate for one run."""
        with self._lock:
            gate = self._submit_gates.setdefault(run_id, _RunGate())
        gate.release.set()

    def submit_park_active(self, run_id: str) -> bool:
        """Whether one run's coordinator is parked at its submit gate right now."""
        with self._lock:
            gate = self._submit_gates.get(run_id)
            return (
                gate is not None and gate.entered.is_set() and not gate.release.is_set()
            )

    def submit(self, command: ToolCommand, context: InvocationContext) -> _OwnedHandle:
        ident = threading.get_ident()
        name = threading.current_thread().name
        run_id = context.run_id
        gate: _RunGate | None = None
        with self._lock:
            if self._submit_holds:
                gate = self._submit_gates.setdefault(run_id, _RunGate())
        if gate is not None:
            gate.entered.set()
            with self._lock:
                self._parked_run_ids.append(run_id)
            if not gate.release.wait(timeout=15):
                raise AssertionError(
                    f"test never released the submit gate for run {run_id!r}"
                )
        with self._lock:
            # the script resolves only after the gate wait, so a test can
            # register per-run behavior from the parked run id.
            script = self._run_scripts.get(run_id)
            if script is None:
                raise AssertionError(
                    f"test never registered a script for run {run_id!r}"
                )
            if script.submit_error is not None:
                raise script.submit_error
            self.submissions.append(command)
            self.invocation_contexts.append(context)
            handle = _OwnedHandle(run_id, command.step_key, script, self._sequence)
            self._sequence += 1
            self.handles[(run_id, command.step_key)] = handle
            self._owner_ids.add(id(handle))
            handle.touches.append(("submit", ident, name))
        return handle

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        ident = threading.get_ident()
        name = threading.current_thread().name
        owned = self._require_handle(handle)
        with self._lock:
            owned.touches.append(("poll", ident, name))
            answer = owned._next_poll()
            if isinstance(answer, BaseException):
                # record the raising thread before it propagates, so the
                # test can prove a KeyboardInterrupt surfaced on the
                # execute caller thread and nowhere else
                owned.touches.append(("raise", ident, name))
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        ident = threading.get_ident()
        name = threading.current_thread().name
        owned = self._require_handle(handle)
        with self._lock:
            owned.touches.append(("result", ident, name))
            result = owned.script.result
        if isinstance(result, BaseException):
            raise result
        return result

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        ident = threading.get_ident()
        name = threading.current_thread().name
        owned = self._require_handle(handle)
        with self._lock:
            owned.touches.append(("cancel", ident, name))
            self.cancel_calls.setdefault((owned.run_id, owned.key), []).append(force)
            if not force and owned.script.cancel_errors:
                raise owned.script.cancel_errors.pop(0)

    def handle_for(self, run_id: str, step_key: str) -> _OwnedHandle:
        """The owned fake handle accepted for one run's step."""
        with self._lock:
            return self.handles[(run_id, step_key)]

    def _require_handle(self, handle: InvocationHandle) -> _OwnedHandle:
        if not isinstance(handle, _OwnedHandle) or id(handle) not in self._owner_ids:
            raise ValueError("handle is not owned by this fake invoker")
        return handle


class _PrintRecorder:
    """Locked collector standing in for ``builtins.print``.

    Two coordinators print concurrently during mixed-mode runs; each call is
    recorded whole with the printing thread's name under one lock, so tests
    prove every printed progress/failure line attributes exactly one run id
    and was written by that run's own coordination thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        text = " ".join(str(argument) for argument in args)
        with self._lock:
            self.calls.append((threading.current_thread().name, text))

    def snapshot(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.calls)


def _start_in_thread(
    handle: ToolHandle[Any, Any, Any],
    steps_input: Any,
    slot: str,
    runs: dict[str, Any],
    errors: list[BaseException],
) -> threading.Thread:
    """Launch one ``handle.submit`` on a named caller thread, capturing outcome."""

    def call() -> None:
        try:
            runs[slot] = handle.submit(steps_input, max_concurrency=1)
        except BaseException as error:  # make a thread failure visible to pytest
            errors.append(error)

    thread = threading.Thread(target=call, name=f"caller-{slot}")
    thread.start()
    return thread
