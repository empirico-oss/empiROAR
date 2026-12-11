"""Terminal backend timing before the running observation.

A backend finish timestamp that precedes the locally recorded running
observation is a clock disagreement, not broken workflow state.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import empiroar.workflows.state as workflows_state
from empiroar.workflows.context import ToolExecutionStateRecorder
from empiroar.workflows.model import InvocationResult, InvocationStatus, ToolRunStatus
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend
from .support import (
    SUCCEEDED,
    FakeInvoker,
    ScriptedStep,
    handle_for,
    keyed_steps,
    session_for,
    step_scripts,
)

# ---------------------------------------------------------------------------
# terminal backend timing before the running observation: regression
# ---------------------------------------------------------------------------


class TestTerminalBackendTimingBeforeRunningObservation:
    """Backend terminal timing preceding the recorded running observation.

    A backend may report terminal evidence whose own timestamp (for example
    GCP Batch's ``update_time``) precedes the workflow's locally recorded
    running observation. That ordering disagreement is evidence of two
    different clocks, not broken workflow state: the run must reach its
    actual terminal outcome, unrelated active work must not be cancelled,
    and (for the JSON backend) a fresh reader must reopen the terminal run.
    """

    @pytest.fixture(params=["memory", "json"], ids=["memory", "json"])
    def state_backend(self, request: pytest.FixtureRequest, tmp_path: Path) -> Any:
        if request.param == "memory":
            return InMemoryRunStateBackend()
        return JsonRunStateBackend(str(tmp_path / "state"))

    def test_terminal_result_with_backend_timing_before_running_completes(
        self,
        state_backend: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        queued_time = datetime(2026, 9, 16, 12, 0, 0, tzinfo=timezone.utc)
        running_time = queued_time + timedelta(seconds=10)
        backend_finish = queued_time + timedelta(seconds=5)
        monkeypatch.setattr(workflows_state, "_utc_now", lambda: queued_time)
        monkeypatch.setattr(
            ToolExecutionStateRecorder, "_now", lambda self: running_time
        )
        terminal_k0 = InvocationResult(
            status=InvocationStatus.SUCCEEDED,
            exit_code=0,
            finished_at=backend_finish,
        )
        scripts = step_scripts(
            **{
                "k0": ScriptedStep(
                    poll_sequence=(
                        InvocationStatus.RUNNING,
                        InvocationStatus.SUCCEEDED,
                    ),
                    result=terminal_k0,
                ),
                "k1": ScriptedStep(
                    poll_sequence=(
                        InvocationStatus.RUNNING,
                        InvocationStatus.RUNNING,
                        InvocationStatus.SUCCEEDED,
                    ),
                    result=SUCCEEDED,
                ),
            }
        )
        invoker = FakeInvoker(scripts)
        ctx = session_for(invoker, state_backend)
        run = handle_for(keyed_steps("k0", "k1"), ctx).run(
            keyed_steps("k0", "k1"),
            max_concurrency=2,
        )
        assert run.status is ToolRunStatus.SUCCEEDED
        # The unrelated active invocation was polled and completed, never
        # cancelled by an ordering error on the first terminal result.
        assert invoker.cancel_calls == {}
        assert [command.step_key for command in invoker.submissions] == ["k0", "k1"]

        run.refresh()
        k0 = next(step for step in run.steps if step.step_key == "k0")
        k1 = next(step for step in run.steps if step.step_key == "k1")
        assert k0.status is InvocationStatus.SUCCEEDED
        assert k1.status is InvocationStatus.SUCCEEDED
        assert k0.succeeded_at == running_time
        assert k0.backend_finished_at == backend_finish
        assert k0.backend_started_at is None
        assert k0.running_at == running_time

        if isinstance(state_backend, JsonRunStateBackend):
            fresh = JsonRunStateBackend(state_backend.state_dir)
            reopened = fresh.get_reader(run.run_id)
            persisted = reopened.get_step("k0")
            assert persisted.status is InvocationStatus.SUCCEEDED
            assert persisted.succeeded_at == running_time
            assert persisted.backend_finished_at == backend_finish
            assert persisted.running_at == running_time
