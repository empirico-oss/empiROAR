"""Two caller threads starting independent runs on one session handle.

Planning reads and reopened views stay coherent while another run coordinates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from empiroar.workflows.model import InvocationStatus, ToolRunStatus
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend
from .fakes import ConcurrentGatedInvoker, _start_in_thread
from .support import (
    SINGLE_STEP_KEY,
    _persisted_step_config,
    convert_config,
    patch_convert_reader,
    session_for,
    step_scripts,
    thaw,
)


def test_two_caller_threads_start_independent_runs_that_both_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One session serves two simultaneous ``submit`` calls, fully isolated.

    Both calls run through the same session's convert handle and one
    shared invoker with distinct scientific output roots and distinct
    persistent state directories. The gated invoker interleaves them
    deliberately: alpha's coordinator parks mid-poll while beta's
    submits, polls, collects evidence, and finishes completely --
    proving one run's coordination never blocks the other's and each run
    finishes independently.

    Every handle is touched only by its own coordinator: beta completes
    while alpha's handle sits parked, each touch records the owning
    ``empiroar-convert-<run_id>-coordinator`` thread, the two handles never
    share a touching thread, and neither caller thread ever touches the
    invoker. The two runs persist distinct plans (run id, tool identity,
    output path, step documents) into their own state directories, load
    coherently through session run discovery, and resolve their typed
    readers through the recorded tool identity's reader binding.
    """
    recording = patch_convert_reader(monkeypatch)
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, JsonRunStateBackend(str(tmp_path)))
    first_config = convert_config(output="/data/out/concurrent-alpha")
    second_config = convert_config(output="/data/out/concurrent-beta")
    runs: dict[str, Any] = {}
    errors: list[BaseException] = []

    first_thread = _start_in_thread(
        ctx.tools.convert, first_config, "alpha", runs, errors
    )
    second_thread = _start_in_thread(
        ctx.tools.convert, second_config, "beta", runs, errors
    )
    first_thread.join(timeout=15)
    second_thread.join(timeout=15)
    assert errors == []
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()

    first = runs["alpha"]
    second = runs["beta"]
    assert first.run_id != second.run_id
    assert len(first.run_id) == 32 and len(second.run_id) == 32
    first_state = tmp_path / first.run_id
    second_state = tmp_path / second.run_id

    invoker.await_submit_entered(first.run_id)
    invoker.await_submit_entered(second.run_id)
    invoker.hold_polls_for(first.run_id)
    invoker.allow_submit(first.run_id)
    invoker.await_poll_entered(first.run_id)

    # alpha is parked at its first poll: accepted and recorded submitted with
    # no backend running evidence yet, while beta still sits at its submit
    # gate, so nothing else has reached the backend.
    mid = first.get_status()
    assert mid["status"] == "running"
    assert mid["step_counts"]["submitted"] == 1
    assert mid["step_counts"]["running"] == 0
    assert mid["step_counts"]["queued"] == 0
    assert len(invoker.submissions) == 1
    assert invoker.invocation_contexts[0].run_id == first.run_id

    # release only beta: it completes fully while alpha remains parked
    invoker.allow_submit(second.run_id)
    returned = second.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is second
    assert second.status is ToolRunStatus.SUCCEEDED
    assert first.get_status()["status"] == "running"

    alpha_handle = invoker.handle_for(first.run_id, SINGLE_STEP_KEY)
    beta_handle = invoker.handle_for(second.run_id, SINGLE_STEP_KEY)
    assert [op for op, _, _ in alpha_handle.touches] == ["submit", "poll"]
    assert [op for op, _, _ in beta_handle.touches] == ["submit", "poll", "result"]
    for handle, run_id in (
        (alpha_handle, first.run_id),
        (beta_handle, second.run_id),
    ):
        idents = {ident for _, ident, _ in handle.touches}
        assert len(idents) == 1  # one owning coordinator thread per handle
        for _op, _ident, name in handle.touches:
            assert name.startswith("empiroar-convert-")
            assert run_id in name
    alpha_idents = {ident for _, ident, _ in alpha_handle.touches}
    beta_idents = {ident for _, ident, _ in beta_handle.touches}
    assert not (alpha_idents & beta_idents)
    # no caller thread ever touches the invoker: every recorded touch carries
    # the run's own named coordinator thread (the caller threads are named
    # caller-alpha/caller-beta and are dead by now, so ident comparison alone
    # could alias a recycled pivoting thread id)
    coordinator_names = {
        name for _, _, name in alpha_handle.touches + beta_handle.touches
    }
    assert len(coordinator_names) == 2
    assert all(name.startswith("empiroar-convert-") for name in coordinator_names)
    assert invoker.cancel_calls == {}

    invoker.release_polls_for(first.run_id)
    returned_first = first.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_first is first
    assert first.status is ToolRunStatus.SUCCEEDED
    assert [op for op, _, _ in alpha_handle.touches] == ["submit", "poll", "result"]

    # each run persisted its own complete plan and step document
    first_record = json.loads((first_state / "run.json").read_text(encoding="utf-8"))
    second_record = json.loads((second_state / "run.json").read_text(encoding="utf-8"))
    assert (first_state / "steps" / f"{SINGLE_STEP_KEY}.json").is_file()
    assert (second_state / "steps" / f"{SINGLE_STEP_KEY}.json").is_file()
    for record, config, run in (
        (first_record, first_config, first),
        (second_record, second_config, second),
    ):
        assert record["run_id"] == run.run_id
        assert record["output_path"] == config.output
        assert record["tool_name"] == "convert"
        assert record["provenance"] == {}
        assert record["steps"][0]["step_key"] == SINGLE_STEP_KEY
        assert record["steps"][0]["tool_config"] == _persisted_step_config(
            config, run.run_id, SINGLE_STEP_KEY
        )
    assert (
        first_record["steps"][0]["tool_config"]["output"]
        != second_record["steps"][0]["tool_config"]["output"]
    )

    # both runs load coherently from their own published state
    session = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path)))
    opened_first = session.get_run(first.run_id)
    opened_second = session.get_run(second.run_id)
    for opened, config, run in (
        (opened_first, first_config, first),
        (opened_second, second_config, second),
    ):
        assert opened.run_id == run.run_id
        assert opened.tool_name == "convert"
        assert opened.output_path == config.output
        assert thaw(opened.steps[0].tool_config) == _persisted_step_config(
            config, run.run_id, SINGLE_STEP_KEY
        )
        assert opened.status is ToolRunStatus.SUCCEEDED
        assert opened.steps[0].status is InvocationStatus.SUCCEEDED
    assert opened_first.run_id != opened_second.run_id

    # each run retained its own results factory over its own output path
    assert first.get_results() == recording.sentinel
    assert second.get_results() == recording.sentinel
    assert recording.calls == [first_config.output, second_config.output]

    # the accepted invocation handles carry distinct backend process evidence
    assert first.steps[0].process_id == alpha_handle.process_id
    assert second.steps[0].process_id == beta_handle.process_id
    assert alpha_handle.process_id != beta_handle.process_id


def test_preparation_reads_invoker_while_another_run_is_submitting(
    tmp_path: Path,
) -> None:
    """Planning reads remain safe while a distinct run is inside submit.

    The session builds one coordinator per call, so the read window for
    the second run is that call's full invoker-read sequence: the
    coordinator composition's structural surface validation reads
    ``executable`` once, then planning reads ``executable`` and
    ``to_config`` -- all completing safely while the first run's
    coordinator sits parked inside its gated submit.
    """
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, InMemoryRunStateBackend())

    first = ctx.tools.convert.submit(
        convert_config(output="/data/out/planning-alpha"),
    )
    invoker.await_submit_entered(first.run_id)
    reads_before = len(invoker.planning_reads)

    second = ctx.tools.convert.submit(
        convert_config(output="/data/out/planning-beta"),
    )
    invoker.await_submit_entered(second.run_id)

    overlapping_reads = invoker.planning_reads[reads_before:]
    assert [kind for kind, _ident in overlapping_reads] == [
        "executable",
        "executable",
        "to_config",
    ]
    assert invoker.submissions == []

    invoker.allow_submit(first.run_id)
    invoker.allow_submit(second.run_id)
    assert first.poll_for_completion(timeout=10.0, poll_interval=0.02) is first
    assert second.poll_for_completion(timeout=10.0, poll_interval=0.02) is second
    assert first.status is ToolRunStatus.SUCCEEDED
    assert second.status is ToolRunStatus.SUCCEEDED


def test_reopened_run_stays_coherent_while_another_run_coordinates(
    tmp_path: Path,
) -> None:
    """Session run discovery observes one run coherently while another coordinates.

    Alpha is parked mid-coordination (accepted, recorded submitted, first
    poll held) and beta is parked pre-submission when session run
    discovery constructs read-only views of both published state roots.
    The loaded views validate the current backed plan and step evidence --
    distinct run ids, output roots, and exact persisted configs -- and stay
    coherent across every later transition: beta completes while alpha's
    loaded view still reports alpha in flight, and after alpha is released
    both loaded views settle on their own successful terminal state.
    """
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, JsonRunStateBackend(str(tmp_path)))
    config_alpha = convert_config(output="/data/out/coherent-alpha")
    config_beta = convert_config(output="/data/out/coherent-beta")

    alpha = ctx.tools.convert.submit(config_alpha, max_concurrency=1)
    beta = ctx.tools.convert.submit(config_beta, max_concurrency=1)

    invoker.await_submit_entered(alpha.run_id)
    invoker.await_submit_entered(beta.run_id)
    invoker.hold_polls_for(alpha.run_id)
    invoker.allow_submit(alpha.run_id)
    invoker.await_poll_entered(alpha.run_id)

    session = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path)))
    opened_alpha = session.get_run(alpha.run_id)
    opened_beta = session.get_run(beta.run_id)
    assert opened_alpha.run_id == alpha.run_id
    assert opened_beta.run_id == beta.run_id
    assert opened_alpha.run_id != opened_beta.run_id
    assert opened_alpha.tool_name == "convert"
    assert opened_beta.tool_name == "convert"
    assert thaw(opened_alpha.steps[0].tool_config) == _persisted_step_config(
        config_alpha, alpha.run_id, SINGLE_STEP_KEY
    )
    assert thaw(opened_beta.steps[0].tool_config) == _persisted_step_config(
        config_beta, beta.run_id, SINGLE_STEP_KEY
    )
    assert (
        thaw(opened_alpha.steps[0].tool_config)["output"]
        != thaw(opened_beta.steps[0].tool_config)["output"]
    )

    mid_alpha = opened_alpha.get_status()
    assert mid_alpha["status"] == "running"
    assert mid_alpha["step_counts"]["submitted"] == 1
    assert mid_alpha["step_counts"]["running"] == 0
    mid_beta = opened_beta.get_status()
    assert mid_beta["status"] == "queued"
    assert mid_beta["step_counts"]["queued"] == 1

    # beta coordinates to completion while alpha stays parked; alpha's opened
    # view keeps reporting alpha's own in-flight state untouched
    invoker.allow_submit(beta.run_id)
    completed_beta = beta.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert completed_beta is beta
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert opened_beta.get_status()["status"] == "succeeded"
    assert opened_alpha.get_status()["status"] == "running"
    assert opened_alpha.steps[0].status is InvocationStatus.SUBMITTED
    assert opened_alpha.steps[0].step_key == SINGLE_STEP_KEY

    invoker.release_polls_for(alpha.run_id)
    completed_alpha = alpha.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert completed_alpha is alpha
    assert alpha.status is ToolRunStatus.SUCCEEDED
    assert opened_alpha.get_status()["status"] == "succeeded"
    # an opened run polls durable state only, so it settles immediately
    reopened_completed = opened_alpha.poll_for_completion(
        timeout=5.0, poll_interval=0.02
    )
    assert reopened_completed is opened_alpha
    assert opened_alpha.steps[0].status is InvocationStatus.SUCCEEDED
    assert opened_alpha.steps[0].process_id is not None
