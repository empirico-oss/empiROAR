"""Mixed ``run`` and ``submit`` on one session handle.

``run`` coordinates on its caller thread. ``submit`` uses its dedicated
coordinator thread. A caller-thread interrupt and printed progress lines
attribute exactly one run.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import empiroar.workflows.executors as executors_module
from empiroar.workflows.model import InvocationResult, InvocationStatus, ToolRunStatus
from empiroar.workflows.state import InMemoryRunStateBackend
from .fakes import MixedModeGatedInvoker, _PrintRecorder
from .support import (
    SINGLE_STEP_KEY,
    FAILED_EXIT_7,
    SUCCEEDED,
    ScriptedStep,
    convert_config,
    keyed_steps,
    session_for,
)


def test_run_coordinates_on_its_caller_while_submit_runs_threaded(
    tmp_path: Path,
) -> None:
    """One session handle mixes ``run`` (caller thread) and ``submit`` (thread).

    Both runs park at the same invoker's submit gates at once, proving the
    run caller's coordination and the submitted run's coordinator are in
    flight concurrently. The submitted run then completes its whole
    trajectory while the run caller is still parked, and after its release
    the synchronous run completes too. Handle touches prove every
    interaction of the synchronous run happened on its caller thread
    (never a coordinator thread) while the submitted run was touched only
    by its own ``empiroar-convert-<run_id>-coordinator`` thread, with no
    cross-run touch.
    """
    invoker = MixedModeGatedInvoker()
    ctx = session_for(invoker, InMemoryRunStateBackend())
    started = ctx.tools.convert.submit(
        convert_config(output="/data/out/mixed-start"),
        max_concurrency=1,
    )
    invoker.set_run_script(
        started.run_id,
        ScriptedStep(poll_sequence=(InvocationStatus.SUCCEEDED,), result=SUCCEEDED),
    )
    invoker.await_submit_entered(started.run_id)
    outcomes: dict[str, Any] = {}
    errors: list[BaseException] = []
    caller_ident: dict[str, int] = {}

    def call_run() -> None:
        caller_ident["ident"] = threading.get_ident()
        try:
            outcomes["run"] = ctx.tools.convert.run(
                convert_config(output="/data/out/mixed-exec"),
                max_concurrency=1,
            )
        except BaseException as error:  # make a caller-thread failure visible
            errors.append(error)

    caller = threading.Thread(target=call_run, name="caller-exec")
    caller.start()

    # both coordinators are provably parked at their own submit gates at the
    # same time: the run caller and the submit coordinator overlap
    sync_run_id = None
    end = time.monotonic() + 15.0
    while sync_run_id is None:
        parked = invoker.parked_run_ids()
        if started.run_id in parked:
            for run_id in parked:
                if run_id != started.run_id:
                    sync_run_id = run_id
        if time.monotonic() >= end:
            raise AssertionError("the run caller never reached its submit gate")
        time.sleep(0.01)
    invoker.set_run_script(
        sync_run_id,
        ScriptedStep(poll_sequence=(InvocationStatus.SUCCEEDED,), result=SUCCEEDED),
    )
    assert invoker.submit_park_active(started.run_id)
    assert invoker.submit_park_active(sync_run_id)

    # the submitted run completes its full trajectory while the run caller
    # is still parked at its own gate; nothing of the synchronous run has
    # reached the backend, and nothing anywhere is cancelled
    invoker.allow_submit(started.run_id)
    returned = started.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is started
    assert started.status is ToolRunStatus.SUCCEEDED
    assert [command.step_key for command in invoker.submissions] == [SINGLE_STEP_KEY]
    assert invoker.invocation_contexts[0].run_id == started.run_id
    assert invoker.cancel_calls == {}
    assert invoker.submit_park_active(sync_run_id)

    # releasing the run caller's gate lets its run finish on that same
    # caller thread (run returns the terminal run, raising nothing)
    invoker.allow_submit(sync_run_id)
    caller.join(timeout=15)
    assert not caller.is_alive()
    assert errors == []
    sync_run = outcomes["run"]
    assert sync_run.status is ToolRunStatus.SUCCEEDED
    assert sync_run.run_id != started.run_id
    assert [command.step_key for command in invoker.submissions] == [
        SINGLE_STEP_KEY,
        SINGLE_STEP_KEY,
    ]
    assert invoker.cancel_calls == {}

    exec_handle = invoker.handle_for(sync_run_id, SINGLE_STEP_KEY)
    start_handle = invoker.handle_for(started.run_id, SINGLE_STEP_KEY)
    # every touch of the synchronous run happened on the caller thread
    # itself: run spawned no coordinator and moved no work off-thread
    exec_touches = {(ident, name) for _op, ident, name in exec_handle.touches}
    assert exec_touches == {(caller_ident["ident"], "caller-exec")}
    assert not any(name.startswith("empiroar-") for _, name in exec_touches)
    # the submitted run was touched only by its own dedicated coordinator thread
    start_touches = {(ident, name) for _op, ident, name in start_handle.touches}
    assert len({ident for ident, _name in start_touches}) == 1
    for _ident, name in start_touches:
        assert name == f"empiroar-convert-{started.run_id}-coordinator"
    # no thread ever touched both runs
    assert not (exec_touches & start_touches)


def test_run_interrupt_cancels_own_run_while_submit_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller-thread interrupt cancels only the synchronously executing run.

    While the run caller coordinates a two-step run, the submitted run on
    the shared handle completes its whole successful trajectory (the run
    caller parked at its submit gate the whole time). Released, the
    synchronous run's second poll raises ``KeyboardInterrupt`` on the
    caller thread: the first-interrupt shutdown cancels its active step
    gracefully and its still-queued step in place, and the synchronous
    ``run`` returns the cancelled run. The submitted run stays succeeded
    with zero cancel calls, and the raise-touch proof pins the interrupt
    to the caller thread, never the background coordinator's.
    """
    monkeypatch.setattr(executors_module, "_sleep", lambda _seconds: None)
    invoker = MixedModeGatedInvoker()
    ctx = session_for(invoker, InMemoryRunStateBackend())
    keys = ("k0", "k1")
    background_steps = keyed_steps(
        *keys, base=convert_config(output="/data/out/mixed-interrupt-start")
    )
    background = ctx.tools.convert.submit(
        background_steps,
        max_concurrency=1,
    )
    invoker.set_run_script(
        background.run_id,
        ScriptedStep(poll_sequence=(InvocationStatus.SUCCEEDED,), result=SUCCEEDED),
    )
    invoker.await_submit_entered(background.run_id)
    outcomes: dict[str, Any] = {}
    errors: list[BaseException] = []
    caller_ident: dict[str, int] = {}

    def call_run() -> None:
        caller_ident["ident"] = threading.get_ident()
        try:
            outcomes["run"] = ctx.tools.convert.run(
                keyed_steps(
                    *keys, base=convert_config(output="/data/out/mixed-interrupt-exec")
                ),
                max_concurrency=1,
            )
        except BaseException as error:  # make a caller-thread failure visible
            errors.append(error)

    caller = threading.Thread(target=call_run, name="caller-interrupt")
    caller.start()

    sync_run_id = None
    end = time.monotonic() + 15.0
    while sync_run_id is None:
        parked = invoker.parked_run_ids()
        if background.run_id in parked:
            for run_id in parked:
                if run_id != background.run_id:
                    sync_run_id = run_id
        if time.monotonic() >= end:
            raise AssertionError("the run caller never reached its submit gate")
        time.sleep(0.01)
    invoker.set_run_script(
        sync_run_id,
        ScriptedStep(
            poll_sequence=(InvocationStatus.RUNNING, KeyboardInterrupt()),
            result=InvocationResult(
                status=InvocationStatus.CANCELLED, termination_signal=15
            ),
        ),
    )

    # the background run completes its whole trajectory (both steps) while
    # the run caller is parked and nothing is cancelled anywhere
    invoker.allow_submit(background.run_id)
    returned = background.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is background
    assert background.status is ToolRunStatus.SUCCEEDED
    assert all(step.status is InvocationStatus.SUCCEEDED for step in background.steps)
    assert invoker.cancel_calls == {}
    assert invoker.submit_park_active(sync_run_id)

    # release the run caller: its second poll raises KeyboardInterrupt in
    # the caller thread and the first-interrupt shutdown runs there
    invoker.allow_submit(sync_run_id)
    caller.join(timeout=15)
    assert not caller.is_alive()
    assert errors == []
    sync_run = outcomes["run"]
    assert sync_run.status is ToolRunStatus.CANCELLED
    assert sync_run.steps[0].status is InvocationStatus.CANCELLED
    assert sync_run.steps[0].termination_signal == 15
    assert sync_run.steps[1].status is InvocationStatus.CANCELLED
    assert sync_run.steps[1].submitted_at is None
    assert sync_run.steps[1].cancelled_at is not None

    # the interrupted run's graceful first-interrupt cancel is its own: one
    # cancel call, force=False, and the background run never saw a cancel
    assert list(invoker.cancel_calls) == [(sync_run.run_id, "k0")]
    assert invoker.cancel_calls[(sync_run.run_id, "k0")] == [False]
    for handle in (
        invoker.handle_for(background.run_id, "k0"),
        invoker.handle_for(background.run_id, "k1"),
    ):
        assert "cancel" not in [op for op, _ident, _name in handle.touches]
    assert background.status is ToolRunStatus.SUCCEEDED

    # only the interrupted run's first step ever reached the backend; the
    # background run's two submissions carry its own run id throughout
    exec_submissions = [
        command
        for command, context in zip(
            invoker.submissions, invoker.invocation_contexts, strict=True
        )
        if context.run_id == sync_run.run_id
    ]
    assert [command.step_key for command in exec_submissions] == ["k0"]
    assert [
        context.run_id
        for context in invoker.invocation_contexts
        if context.run_id == background.run_id
    ] == [background.run_id, background.run_id]

    # the KeyboardInterrupt was raised exactly once, on the caller thread,
    # and every touch of the interrupted run (submit, polls, raise, cancel,
    # result) happened on that same caller thread
    exec_k0 = invoker.handle_for(sync_run.run_id, "k0")
    assert [op for op, _ident, _name in exec_k0.touches] == [
        "submit",
        "poll",
        "poll",
        "raise",
        "cancel",
        "result",
    ]
    raise_touches = [touch for touch in exec_k0.touches if touch[0] == "raise"]
    assert len(raise_touches) == 1
    assert raise_touches[0][1] == caller_ident["ident"]
    assert raise_touches[0][2] == "caller-interrupt"
    assert {(ident, name) for _op, ident, name in exec_k0.touches} == {
        (caller_ident["ident"], "caller-interrupt")
    }


def test_concurrent_progress_and_failure_lines_attribute_the_right_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved printed progress/failure lines attribute one run only.

    With ``print_progress=True`` on both modes at once, a failing
    synchronous ``run`` and a succeeding ``submit`` run coordinate on the
    shared handle while every ``print`` is collected by a locked
    recorder. Mid-flight -- the winner finished, the loser still parked at
    its submit gate -- the three captured lines are the winner's own
    initial/final summaries plus the loser's initial summary under a
    distinct id that later proves to be the loser's published run id.
    Afterwards the full set is exactly the five expected lines: the winner
    never claims the loser's failure (and vice versa), each line carries
    exactly one run id, and each line was printed by its own run's
    coordination thread (the caller thread for run, the named
    coordinator for submit).
    """
    import builtins

    monkeypatch.setattr(executors_module, "_sleep", lambda _seconds: None)
    invoker = MixedModeGatedInvoker()
    ctx = session_for(invoker, InMemoryRunStateBackend())
    recorder = _PrintRecorder()
    monkeypatch.setattr(builtins, "print", recorder)
    winner = ctx.tools.convert.submit(
        convert_config(output="/data/out/mixed-observe-winner"),
        max_concurrency=1,
        print_progress=True,
    )
    invoker.set_run_script(
        winner.run_id,
        ScriptedStep(poll_sequence=(InvocationStatus.SUCCEEDED,), result=SUCCEEDED),
    )
    invoker.await_submit_entered(winner.run_id)
    outcomes: dict[str, Any] = {}
    errors: list[BaseException] = []

    def call_loser() -> None:
        try:
            outcomes["run"] = ctx.tools.convert.run(
                convert_config(output="/data/out/mixed-observe-loser"),
                max_concurrency=1,
                print_progress=True,
            )
        except BaseException as error:  # make a caller-thread failure visible
            errors.append(error)

    caller = threading.Thread(target=call_loser, name="caller-observe")
    caller.start()

    loser_run_id = None
    end = time.monotonic() + 15.0
    while loser_run_id is None:
        parked = invoker.parked_run_ids()
        if winner.run_id in parked:
            for run_id in parked:
                if run_id != winner.run_id:
                    loser_run_id = run_id
        if time.monotonic() >= end:
            raise AssertionError("the losing caller never reached its submit gate")
        time.sleep(0.01)
    invoker.set_run_script(
        loser_run_id,
        ScriptedStep(poll_sequence=(InvocationStatus.FAILED,), result=FAILED_EXIT_7),
    )
    assert invoker.submit_park_active(loser_run_id)

    # the winner completes while the loser is still parked: the captured
    # lines are the winner's two summaries plus one summary under a
    # distinct, not-yet-finished id -- the loser's own identity, stable
    # from its first printed line
    invoker.allow_submit(winner.run_id)
    returned = winner.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is winner
    assert winner.status is ToolRunStatus.SUCCEEDED
    assert invoker.submit_park_active(loser_run_id)
    mid_lines = [text for _name, text in recorder.snapshot()]
    assert len(mid_lines) == 3
    winner_initial = (
        f"[{winner.run_id}] CONVERT: 0/1 complete | 0 succeeded | 0 running | "
        "0 failed | 1 queued"
    )
    winner_final = (
        f"[{winner.run_id}] CONVERT: 1/1 complete | 1 succeeded | 0 running | "
        "0 failed | 0 queued"
    )
    mid_winner = [text for text in mid_lines if f"[{winner.run_id}]" in text]
    assert sorted(mid_winner) == sorted([winner_initial, winner_final])
    mid_other = [text for text in mid_lines if f"[{winner.run_id}]" not in text]
    assert len(mid_other) == 1
    pending_match = re.match(r"^\[([0-9a-f]{32})\] CONVERT: ", mid_other[0])
    assert pending_match is not None
    pending_id = pending_match.group(1)
    assert pending_id != winner.run_id
    assert pending_id == loser_run_id
    assert mid_other[0] == (
        f"[{pending_id}] CONVERT: 0/1 complete | 0 succeeded | 0 running | "
        "0 failed | 1 queued"
    )
    # no captured line mixes the two runs' identities
    for text in mid_lines:
        assert winner.run_id not in text or pending_id not in text

    # release the loser: its failing step prints one failure line and its
    # final summary before execute returns the failed run
    invoker.allow_submit(loser_run_id)
    caller.join(timeout=15)
    assert not caller.is_alive()
    assert errors == []
    loser = outcomes["run"]
    assert loser.status is ToolRunStatus.FAILED
    assert pending_id == loser.run_id

    loser_initial = (
        f"[{loser.run_id}] CONVERT: 0/1 complete | 0 succeeded | 0 running | "
        "0 failed | 1 queued"
    )
    loser_failure = (
        f"[{loser.run_id}] step {SINGLE_STEP_KEY} failed | exit code 7 | "
        "stderr: /data/logs/err.log"
    )
    loser_final = (
        f"[{loser.run_id}] CONVERT: 1/1 complete | 0 succeeded | 0 running | "
        "1 failed | 0 queued"
    )
    captured = [text for _name, text in recorder.snapshot()]
    assert set(captured) == {
        winner_initial,
        winner_final,
        loser_initial,
        loser_failure,
        loser_final,
    }
    # exactly one run id per line; the winner never claims the loser's
    # failure (or a failed count) and the loser never claims a success
    for text in captured:
        mentions_winner = f"[{winner.run_id}]" in text
        mentions_loser = f"[{loser.run_id}]" in text
        assert mentions_winner != mentions_loser
        assert winner.run_id not in text or loser.run_id not in text
        if "1 succeeded" in text:
            assert not mentions_loser
        if "1 failed" in text or "exit code 7" in text:
            assert not mentions_winner
    # each line was printed by its own run's coordination thread: the
    # execute caller printed every loser line, the started run's dedicated
    # coordinator printed every winner line
    for name, text in recorder.snapshot():
        if f"[{winner.run_id}]" in text:
            assert name == f"empiroar-convert-{winner.run_id}-coordinator"
        else:
            assert name == "caller-observe"
            assert f"[{loser.run_id}]" in text
    assert invoker.cancel_calls == {}
