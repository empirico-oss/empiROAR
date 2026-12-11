"""Submit thread lifecycle, start failure, and wait timeout.

``submit`` and ``run`` share one synchronous preparation. The coordinator
is one non-daemon thread; a waiter timeout or interrupt does not cancel it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.executors import _MAX_CONCURRENCY_CEILING
from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.model import (
    CancellationRequest,
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    StepTransition,
    ToolCommand,
    ToolRunStatus,
)
from .support import (
    SINGLE_STEP_KEY,
    BackendProbe,
    FakeHandle,
    FakeInvoker,
    RecordingRepository,
    ScriptedStep,
    SUCCEEDED,
    _persisted_step_config,
    convert_config,
    gwas_config,
    keyed_steps,
    session_for,
    step_scripts,
    thaw,
)

# ---------------------------------------------------------------------------
# background submit(): shared preparation, single non-daemon thread, races
# ---------------------------------------------------------------------------


class GatedPollInvoker(FakeInvoker):
    """Scripted invoker whose polls can block until the test releases them.

    Every invoker call records the ``(ident, name)`` pair of the calling
    thread, so tests can prove one coordinator thread owns all post-start
    invoker work. When ``poll_blocking`` is set, every ``poll`` waits for the
    ``poll_released`` event before delegating to the scripted behavior.
    """

    def __init__(
        self,
        scripts: Mapping[str, ScriptedStep],
        *,
        empiroar_binary: str = "fake-empiroar",
        poll_blocking: bool = False,
    ) -> None:
        super().__init__(scripts, empiroar_binary=empiroar_binary)
        self.poll_blocking = poll_blocking
        self.call_threads: list[tuple[int, str]] = []
        self.submit_threads: list[tuple[int, str]] = []
        self.poll_threads: list[tuple[int, str]] = []
        self.result_threads: list[tuple[int, str]] = []
        self.cancel_threads: list[tuple[int, str]] = []
        self.poll_entered = threading.Event()
        self.poll_released = threading.Event()

    def _record(self, sink: list[tuple[int, str]]) -> None:
        current = threading.current_thread()
        pair = (threading.get_ident(), current.name)
        self.call_threads.append(pair)
        sink.append(pair)

    def submit(self, command: ToolCommand, context: InvocationContext) -> FakeHandle:
        self._record(self.submit_threads)
        return super().submit(command, context)

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        self._record(self.poll_threads)
        self.poll_entered.set()
        if self.poll_blocking:
            if not self.poll_released.wait(timeout=15):
                raise AssertionError("test never released the coordinator poll")
        return super().poll(handle)

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        self._record(self.result_threads)
        return super().result(handle)

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        self._record(self.cancel_threads)
        super().cancel(handle, force=force)


class GatedSubmitInvoker(FakeInvoker):
    """Scripted invoker whose submits can block until the test releases them.

    The submit barrier parks the coordinator *before* the first backend
    interaction is recorded, letting a test observe a genuinely queued
    background run while proving its waiter simply times out (nothing
    submitted, nothing cancelled) rather than cancelling the worker.
    """

    def __init__(self, scripts: Mapping[str, ScriptedStep], **kwargs: Any) -> None:
        super().__init__(scripts, **kwargs)
        self.submit_entered = threading.Event()
        self.submit_released = threading.Event()

    def submit(self, command: ToolCommand, context: InvocationContext) -> FakeHandle:
        self.submit_entered.set()
        if not self.submit_released.wait(timeout=15):
            raise AssertionError("test never released the coordinator submit")
        return super().submit(command, context)


class ExplodingThread(threading.Thread):
    """A Thread stand-in that records construction and refuses to start."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.construction = (args, kwargs)
        self.start_calls = 0

    def start(self) -> None:
        self.start_calls += 1
        raise RuntimeError("thread start failed")


class RenderingViaProbe:
    """Counting state backend recording every plan handed to repository init."""

    def __init__(self) -> None:
        self.calls = 0
        self.repositories: list[RecordingRepository] = []
        self.plans: list[Any] = []

    def initialize(self, plan: Any) -> RecordingRepository:
        self.calls += 1
        self.plans.append(plan)
        repository = RecordingRepository()
        repository.initialize(plan)
        self.repositories.append(repository)
        return repository

    def get_reader(self, run_id: str) -> None:
        raise FileNotFoundError(f"RenderingViaProbe exposes no registry for {run_id!r}")

    def list_run_ids(self) -> tuple[str, ...]:
        """The probe publishes through handed-out repositories only."""
        return ()

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """The probe keeps no registry to durably record requests into."""
        raise FileNotFoundError(
            f"RenderingViaProbe records no cancellation requests for {run_id!r}"
        )

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """No probe-coordinated run is ever awaiting cancellation."""
        return None


def _new_coordinator_threads(
    delta: Sequence[threading.Thread],
) -> list[threading.Thread]:
    """Live script-owned coordinator threads that did not exist before."""

    def live_threads() -> list[threading.Thread]:
        return [thread for thread in threading.enumerate() if thread.is_alive()]

    previous = {id(thread) for thread in delta}
    return [
        thread
        for thread in live_threads()
        if id(thread) not in previous and thread.name.startswith("empiroar-")
    ]


def _wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    """Block until the predicate holds, failing the test on the timeout."""
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= end:
            raise AssertionError("condition not reached before timeout")
        time.sleep(0.01)


# ---------------------------------------------------------------------------
# preparation boundary: submit() and run() share one synchronous preflight
# ---------------------------------------------------------------------------


def test_run_and_submit_run_the_same_preparation_once(
    tmp_path: Path,
) -> None:
    """Both entry points plan every step once through one repository init.

    ``submit`` must accept the ``run`` keyword surface, route through the
    identical complete planning and repository-initialization sequence
    exactly once per call, and then run the same coordinator that ``run``
    runs in the caller thread. The recording probe proves each branch
    initialized exactly one repository over one identical planned
    surface -- the same step keys, tool identity, and provenance.
    """
    keys = ("k0", "k1")
    scripts = step_scripts(**{key: True for key in keys})
    invoker = FakeInvoker(scripts)
    steps = keyed_steps(*keys)
    probe = RenderingViaProbe()
    ctx = session_for(invoker, probe)

    run = ctx.tools.convert.run(
        steps,
        max_concurrency=1,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [command.step_key for command in invoker.submissions] == list(keys)
    assert probe.calls == 1
    assert len(probe.plans) == 1
    assert [step.step_key for step in probe.plans[0].steps] == list(keys)

    run2 = ctx.tools.convert.submit(
        steps,
        max_concurrency=1,
    )
    returned = run2.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is run2
    assert run2.status is ToolRunStatus.SUCCEEDED
    assert probe.calls == 2
    assert len(probe.plans) == 2
    assert [step.step_key for step in probe.plans[0].steps] == [
        step.step_key for step in probe.plans[1].steps
    ]
    assert probe.plans[0].tool_name == probe.plans[1].tool_name


@pytest.mark.parametrize(
    "execution_args",
    [
        {"max_concurrency": -3},
        {"max_concurrency": _MAX_CONCURRENCY_CEILING + 1},
    ],
    ids=["invalid-max-concurrency", "ceiling-max-concurrency"],
)
def test_submit_rejects_the_same_bad_preflight_without_a_thread_or_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution_args: dict[str, Any],
) -> None:
    """Invalid preflight raises in the caller and starts nothing at all."""
    started = threading.Event()
    original_start = threading.Thread.start

    def recording_start(self: threading.Thread) -> None:
        started.set()
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", recording_start)
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    ctx = session_for(invoker, probe)

    with pytest.raises(InvalidConfigurationError, match="max_concurrency"):
        ctx.tools.convert.submit(convert_config(), **execution_args)
    assert invoker.submissions == []
    assert probe.calls == 0
    assert not started.is_set()


def test_bad_preflight_never_reaches_the_configured_backend(tmp_path: Path) -> None:
    """Invalid input of every class fails before backend initialization.

    The configured backend is the execution's single state seam: a
    non-config value, invalid concurrency, a non-boolean dry flag, and
    empty input all raise before ``initialize`` runs, and a mixed list is
    rejected at the handle boundary naming the foreign entry, while a
    valid call initializes exactly one fresh repository before any
    submission.
    """
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    ctx = session_for(invoker, probe)

    with pytest.raises(ValueError, match="'object' value"):
        ctx.tools.convert.run(object())  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigurationError, match="max_concurrency"):
        ctx.tools.convert.run(convert_config(), max_concurrency=0)
    with pytest.raises(InvalidConfigurationError, match="dry_run"):
        ctx.tools.convert.run(convert_config(), dry_run="yes")  # type: ignore[arg-type]
    with pytest.raises(InvalidConfigurationError, match="at least one"):
        ctx.tools.convert.run([])
    with pytest.raises(ValueError, match="'GwasConfig' value"):
        ctx.tools.convert.run(  # type: ignore[arg-type]
            [convert_config(), gwas_config()]
        )
    assert probe.calls == 0
    assert invoker.submissions == []

    run = ctx.tools.convert.run(convert_config())
    assert run.status is ToolRunStatus.SUCCEEDED
    assert probe.calls == 1
    assert len(invoker.submissions) == 1


# ---------------------------------------------------------------------------
# submit() lifecycle and thread ownership
# ---------------------------------------------------------------------------


def test_submit_runs_one_dedicated_non_daemon_thread(
    tmp_path: Path,
) -> None:
    """All post-submit invoker work happens on one named non-daemon thread."""
    main_ident = threading.get_ident()
    before = threading.enumerate()

    keys = ["k0", "k1"]
    scripts = step_scripts(**{key: True for key in keys})
    invoker = GatedPollInvoker(scripts, poll_blocking=True)
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.submit(
        keyed_steps(*keys),
        max_concurrency=1,
    )

    _wait_until(lambda: bool(invoker.submit_threads))
    _wait_until(lambda: invoker.poll_entered.is_set())
    # The caller never touched the invoker.
    assert all(ident != main_ident for ident, _name in invoker.call_threads)
    # Both submit and the active poll share the same single thread.
    assert {ident for ident, _name in invoker.call_threads} == {
        ident for ident, _name in invoker.poll_threads
    }

    _wait_until(lambda: bool(_new_coordinator_threads(before)))
    coordinator_threads = _new_coordinator_threads(before)
    assert len(coordinator_threads) == 1
    coordinator = coordinator_threads[0]
    assert coordinator.daemon is False
    assert coordinator.name.startswith("empiroar-convert-")
    assert run.run_id in coordinator.name

    invoker.poll_released.set()
    returned = run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is run
    assert run.status is ToolRunStatus.SUCCEEDED
    # Every submit, poll, and result plus the queue drain stayed on the one
    # coordinator thread: no caller involvement and no per-step threads.
    assert {ident for ident, _name in invoker.call_threads} == {
        ident for ident, _name in invoker.submit_threads
    }
    assert {ident for ident, _name in invoker.call_threads} == {
        ident for ident, _name in invoker.result_threads
    }
    assert main_ident not in {ident for ident, _name in invoker.call_threads}


def test_start_returns_an_inspectable_run_while_blocked(tmp_path: Path) -> None:
    """The coordinator can be parked mid-flight; the returned run stays readable."""
    keys = ["k0", "k1"]
    scripts = step_scripts(
        **{
            "k0": ScriptedStep(
                poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.SUCCEEDED),
                result=SUCCEEDED,
            ),
            "k1": True,
        }
    )
    invoker = GatedPollInvoker(scripts, poll_blocking=True)
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.submit(
        keyed_steps(*keys),
        max_concurrency=1,
        poll_interval_seconds=0.05,
    )

    _wait_until(lambda: invoker.poll_entered.is_set())
    assert [command.step_key for command in invoker.submissions] == ["k0"]
    status = run.get_status()
    step_counts = status["step_counts"]
    assert isinstance(step_counts, Mapping)
    assert status["status"] == "running"
    # k0 was accepted while its very first poll is still parked, so no
    # backend running evidence exists yet: it is recorded submitted, and the
    # running transition can only arrive once the gated poll returns.
    assert step_counts["queued"] == 1
    assert step_counts["submitted"] == 1
    assert step_counts["running"] == 0

    invoker.poll_released.set()
    returned = run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is run
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [command.step_key for command in invoker.submissions] == ["k0", "k1"]


def test_submit_finishes_before_return_and_poll_still_completes(
    tmp_path: Path,
) -> None:
    """A worker that completes immediately is never lost: polling still settles."""
    invoker = FakeInvoker({SINGLE_STEP_KEY: ScriptedStep()})
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.submit(
        convert_config(),
        max_concurrency=1,
    )
    returned = run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is run
    assert run.status is ToolRunStatus.SUCCEEDED


def test_thread_start_failure_raises_synchronously_after_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Thread.start() failure propagates immediately and leaves state queued."""
    thread_probe = ExplodingThread()
    constructions: list[tuple[Any, Any]] = []

    def build_thread(*args: Any, **kwargs: Any) -> ExplodingThread:
        constructions.append((args, kwargs))
        return thread_probe

    monkeypatch.setattr(threading, "Thread", build_thread)
    probe = BackendProbe()
    invoker = FakeInvoker({SINGLE_STEP_KEY: ScriptedStep()})
    ctx = session_for(invoker, probe)
    with pytest.raises(RuntimeError, match="thread start failed"):
        ctx.tools.convert.submit(
            convert_config(),
            max_concurrency=1,
        )
    assert thread_probe.start_calls == 1
    assert len(constructions) == 1
    assert invoker.submissions == []
    # The durable initialization already happened exactly once; it is not
    # retried or resumed, and no invocation was ever submitted.
    assert probe.calls == 1
    assert len(probe.repositories) == 1
    assert probe.repositories[0].initialize_calls == 1
    step = probe.repositories[0].snapshot().steps[0]
    assert step.status is InvocationStatus.QUEUED


def test_submit_coordinator_infrastructure_failure_is_reraised_identically(
    tmp_path: Path,
) -> None:
    """An escaped coordinator error is re-raised verbatim on every wait."""
    keys = ["k0", "k1"]
    scripts = step_scripts(
        **{
            "k0": ScriptedStep(poll_sequence=(OSError("polling broke"),), result=None),
            "k1": ScriptedStep(poll_sequence=(InvocationStatus.RUNNING,), result=None),
        }
    )
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.submit(
        keyed_steps(*keys),
        max_concurrency=2,
    )

    with pytest.raises(RuntimeError, match="polling infrastructure failed") as first:
        run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    with pytest.raises(RuntimeError, match="polling infrastructure failed") as second:
        run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert first.value is second.value
    assert isinstance(first.value.__cause__, OSError)
    assert set(invoker.cancel_calls) == {"k0", "k1"}


def test_submit_persistence_failure_is_reraised_with_queued_steps_kept(
    tmp_path: Path,
) -> None:
    """Persistence failures settle the future exceptionally; waiting re-raises."""

    def fail_succeeded(
        step_key: str, transition: StepTransition
    ) -> BaseException | None:
        if step_key == "k0" and transition.status is InvocationStatus.SUCCEEDED:
            return OSError("disk full")
        return None

    keys = ["k0", "k1"]
    scripts = step_scripts(**{key: True for key in keys})
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe(fail_on_transition=fail_succeeded))
    run = ctx.tools.convert.submit(
        keyed_steps(*keys),
        max_concurrency=1,
    )
    with pytest.raises(RuntimeError, match="cancelled and reaped"):
        run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert set(invoker.cancel_calls) == {"k0"}
    # The coordinator died before it could submit k1: durable state keeps the
    # queued step exposed while the retained failure is re-raised by polling.
    status = run.get_status()
    step_counts = status["step_counts"]
    assert isinstance(step_counts, Mapping)
    assert step_counts["queued"] == 1


def test_poll_interrupt_leaves_the_worker_alive_and_able_to_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupting a waiter never cancels the still-running coordinator."""
    invoker = GatedSubmitInvoker({SINGLE_STEP_KEY: ScriptedStep()})
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.submit(
        convert_config(),
        max_concurrency=1,
    )

    assert invoker.submit_entered.wait(timeout=15)
    wait_entered = threading.Event()
    completion = run._completion
    assert completion is not None
    original_result = completion.result
    interrupt_once = True

    def interrupting_result(timeout: float | None = None) -> Any:
        nonlocal interrupt_once
        wait_entered.set()
        if interrupt_once:
            interrupt_once = False
            raise KeyboardInterrupt
        return original_result(timeout=timeout)

    monkeypatch.setattr(completion, "result", interrupting_result)
    try:
        with pytest.raises(KeyboardInterrupt):
            run.poll_for_completion(timeout=10.0, poll_interval=0.02)
        assert wait_entered.is_set()
        assert invoker.submissions == []
        assert invoker.cancel_calls == {}
    finally:
        invoker.submit_released.set()

    returned = run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is run
    assert run.status is ToolRunStatus.SUCCEEDED
    assert invoker.cancel_calls == {}
    assert [command.step_key for command in invoker.submissions] == [SINGLE_STEP_KEY]


def test_submit_wait_timeout_does_not_cancel_the_active_worker(
    tmp_path: Path,
) -> None:
    """A timing-out waiter leaves both the worker and queued work untouched."""
    invoker = GatedSubmitInvoker({SINGLE_STEP_KEY: ScriptedStep()})
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.submit(
        convert_config(),
        max_concurrency=1,
    )
    _wait_until(lambda: invoker.submit_entered.is_set())
    with pytest.raises(TimeoutError):
        run.poll_for_completion(timeout=0.2, poll_interval=0.02)
    assert invoker.submissions == []
    assert invoker.cancel_calls == {}
    status = run.get_status()
    assert status["status"] == "queued"

    invoker.submit_released.set()
    returned = run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is run
    assert run.status is ToolRunStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# per-call config reuse: one stateless handle, many configs
# ---------------------------------------------------------------------------


def test_one_handle_sequentially_plans_and_persists_two_distinct_configs(
    tmp_path: Path,
) -> None:
    """One session handle runs two different per-call configs without stale state.

    The session stores no config: each call's plan, persisted config
    surface, and submitted argv derive from that call's own config, so the
    second run carries none of the first's values.
    """
    invoker = FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    probe = BackendProbe()
    ctx = session_for(invoker, probe)
    first_config = convert_config(output="/data/out/first")
    second_config = convert_config(output="/data/out/second")

    first = ctx.tools.convert.run(
        first_config,
    )
    second = ctx.tools.convert.run(
        second_config,
    )

    assert probe.calls == 2
    assert first.status is ToolRunStatus.SUCCEEDED
    assert second.status is ToolRunStatus.SUCCEEDED
    assert first.run_id != second.run_id
    # each run carries exactly its own call's config, never the other's
    assert first.output_path == first_config.output
    assert second.output_path == second_config.output
    assert thaw(first.steps[0].tool_config) == _persisted_step_config(
        first_config, first.run_id, SINGLE_STEP_KEY
    )
    assert thaw(second.steps[0].tool_config) == _persisted_step_config(
        second_config, second.run_id, SINGLE_STEP_KEY
    )
    assert thaw(second.steps[0].tool_config) != first_config.to_dict()
    # argv is derived from each call's own config, never a stale stored one
    assert [command.argv for command in invoker.submissions] == [
        (
            "fake-empiroar",
            *ConvertConfig(**thaw(run.steps[0].tool_config)).to_cli_tokens(),
        )
        for run in (first, second)
    ]
