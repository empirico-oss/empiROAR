"""StepRun/ToolRun log-reading APIs: submitted and reopened equivalence.

The public run-handle surface over the shared reader: ``get_logs`` snapshots,
``follow_logs`` follows until terminal, ``get_log_status`` reports one
:class:`~empiroar.results.LogStatus`, and ``with_log_location`` overrides a
step's resolved identity. Submitted runs come through the real
executor path with a local succeeding fake invoker; reopened runs load
through a fresh
:class:`~empiroar.workflows.session.SessionContext` over the durable JSON
backend -- both views receive the same private per-view log capability, so
any step surface behaves identically on either path. Retrieval runs against
real ``LocalStore`` storage under ``tmp_path``, with local logs written by
the tests.
"""

from __future__ import annotations

import io
import sys
import time
import types
from concurrent.futures import Future
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pytest

from obstore.store import MemoryStore

from empiroar.core import ConvertConfig
from empiroar.core.warnings import EmpiroarWarning
from empiroar.results import (
    LogAvailability,
    LogRetrievalError,
    LogStatus,
    LogsUnavailableError,
    RunLogLocation,
    RunLogReader,
)

import empiroar.workflows.logs._logs as logs_module
from empiroar.workflows import runs as runs_module
from empiroar.workflows.model import (
    InvocationResult,
    InvocationStatus,
    PlannedStep,
    StepTransition,
    ToolCommand,
    ToolExecutionPlan,
)
from empiroar.workflows.runs import ToolRun
from empiroar.workflows.session import SessionContext


def _record_notebook(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture rendered HTML without a notebook runtime or background work."""
    rendered: list[str] = []

    class Handle:
        def update(self, obj: object) -> None:
            """Record an in-place display update.

            Args:
                obj: Rendered HTML from the real notebook viewer.
            """
            rendered.append(str(obj))

    def display(obj: object, **kwargs: Any) -> Handle:
        rendered.append(str(obj))
        return Handle()

    monkeypatch.setitem(
        sys.modules, "IPython.display", types.SimpleNamespace(HTML=str, display=display)
    )
    return rendered


def conversion_config(output: Path, *, run_id: str | None = None) -> ConvertConfig:
    """One complete ConvertConfig targeting a local output under ``tmp_path``."""
    return ConvertConfig(
        output=str(output),
        bed="cohort.bed",
        bim="cohort.bim",
        fam="cohort.fam",
        **({"run_id": run_id} if run_id is not None else {}),
    )


class _SucceedingInvoker:
    """Minimal invoker: every submission is accepted and succeeds immediately.

    Only the coordinator-facing surface exists: the fake never executes
    anything, so native validation never runs and only the accepted argv is
    recorded.
    """

    def __init__(self) -> None:
        self.submissions: list[ToolCommand] = []
        self.cancel_calls: list[bool] = []
        self.backend_id: str | None = "fake-backend"
        self.process_id: int | None = 20000

    def submit(self, command: ToolCommand, context: Any) -> "_SucceedingInvoker":
        self.submissions.append(command)
        return self

    def poll(self, handle: Any) -> InvocationStatus:
        return InvocationStatus.SUCCEEDED

    def result(self, handle: Any) -> InvocationResult:
        return InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)

    def cancel(self, handle: Any, *, force: bool = False) -> None:
        self.cancel_calls.append(force)

    def to_config(self) -> dict[str, Any]:
        return {"fake": True}

    @property
    def executable(self) -> str:
        return "fake-empiroar"


def execute_succeeded_convert(
    harness: Any, output: Path, *, run_id: str
) -> ToolRun[Any]:
    """Submit one convert run through the harness's backend and complete it.

    The session is built over the same JSON backend the harness reopens from,
    so the returned run and a later ``harness.open(...)`` view read the same
    durable publication.
    """
    invoker = _SucceedingInvoker()
    ctx = SessionContext(state_backend=harness.backend)
    ctx.set_default_invoker(invoker)
    run = ctx.tools.convert.run(conversion_config(output, run_id=run_id))
    assert run.status.value == "succeeded"
    return run


def write_local_log(
    output: Path, run_id: str, content: str = "line one\nline two\n"
) -> None:
    """Write the production-named local log for one convert step."""
    log_root = output / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"convert_run__{run_id}.log").write_text(content, encoding="utf-8")


def legacy_step_config(output: Path) -> dict[str, Any]:
    """A decodable step config without any ``run_id`` (a legacy plan)."""
    return {"output": str(output), "bed": "a", "bim": "b", "fam": "c"}


def make_plan(
    *,
    run_id: str,
    output: Path,
    tool_config: dict[str, Any],
    step_key: str = "step-a",
) -> ToolExecutionPlan:
    """One small convert plan over a step with the given owned config."""
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name="convert",
        output_path=str(output),
        provenance={},
        invoker_type="subprocess",
        invoker_config=cast(dict[str, Any], {"executable": "empiroar"}),
        steps=(
            PlannedStep(
                step_key=step_key,
                tool_config=cast(dict[str, Any], dict(tool_config)),
                command=ToolCommand(
                    step_key=step_key,
                    argv=("empiroar", "convert"),
                    env={},
                ),
            ),
        ),
    )


def test_submitted_and_reopened_steps_read_identical_logs(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """One log, one output: a submitted and a reopened view agree exactly."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run = execute_succeeded_convert(harness, output, run_id="wf-logs")
    write_local_log(output, "wf-logs")

    reopened = harness.open(run.run_id)
    assert list(run.steps[0].get_logs()) == ["line one", "line two"]
    assert list(reopened.steps[0].get_logs()) == ["line one", "line two"]


def test_submitted_run_with_nested_dict_config_resolves_its_log_identity(
    tmp_path: Path,
) -> None:
    """Frozen nested mappings thaw before the config is reconstructed.

    The executor deep-freezes the owned plan into ``MappingProxyType``, and
    the log capability rebuilds each step's config from that durable form,
    so a nested dict field (GWAS ``sample_set``) must reach the native
    constructor as a plain dict -- not as the frozen proxy, which the
    generated config rejects.
    """
    from empiroar.core import GwasConfig
    from empiroar.workflows import InMemoryRunStateBackend

    invoker = _SucceedingInvoker()
    ctx = SessionContext(state_backend=InMemoryRunStateBackend())
    ctx.set_default_invoker(invoker)
    config = GwasConfig(
        genetic_data="/data/genetic.roar",
        phenotype_data="/data/phenotypes.parquet",
        output=str(tmp_path / "gwas-out"),
        phenotypes=["height"],
        sample_set={"alpha": "/data/alpha.samples"},
        target_chromosomes=["chr1"],
        write_mode="error-if-exists",
    )
    run = ctx.tools.gwas.run(config)

    status = run.steps[0].get_log_status()
    assert status.availability is not LogAvailability.IDENTITY_UNAVAILABLE, (
        f"the step's log identity must resolve, got: {status.detail}"
    )


def test_each_get_logs_iterator_is_independent(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """Every ``get_logs`` call owns a fresh cursor; none shares read state."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run = execute_succeeded_convert(harness, output, run_id="wf-logs")
    write_local_log(output, "wf-logs")

    first = run.steps[0].get_logs()
    second = run.steps[0].get_logs()
    assert next(first) == "line one"
    # The second iterator starts from the beginning: independent cursors.
    assert list(second) == ["line one", "line two"]
    assert list(first) == ["line two"]


def test_follow_logs_timeout_on_a_nonterminal_reopened_run_never_mutates_state(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """A reopened nonterminal run times out cleanly; nothing is written."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run_id = "c" * 32
    harness.publish(
        make_plan(
            run_id=run_id,
            output=output,
            tool_config={
                **legacy_step_config(output),
                "run_id": "wf-logs",
            },
        )
    )
    run = harness.open(run_id)
    before = run.get_status()
    with pytest.raises(TimeoutError):
        list(run.steps[0].follow_logs(timeout=0.2, poll_interval=0.05))
    assert run.get_status() == before


def test_legacy_plan_without_run_id_reports_identity_unavailable_until_overridden(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """A legacy step needs an explicit override; the status says why."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run_id = "d" * 32
    harness.publish(
        make_plan(run_id=run_id, output=output, tool_config=legacy_step_config(output))
    )
    run = harness.open(run_id)
    step = run.steps[0]
    status = step.get_log_status()
    assert status.availability is LogAvailability.IDENTITY_UNAVAILABLE
    with pytest.raises(LogsUnavailableError) as raised:
        step.get_logs()
    assert raised.value.availability is LogAvailability.IDENTITY_UNAVAILABLE

    override = step.with_log_location(str(output / "override.log"))
    output.mkdir(parents=True, exist_ok=True)
    override_log = output / "override.log"
    override_log.write_text("overridden\n", encoding="utf-8")
    assert list(override.get_logs()) == ["overridden"]


def test_no_log_steps_report_disabled_and_refuse_direct_reads(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """``no_log`` steps report DISABLED and raise on explicit reads."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run_id = "e" * 32
    harness.publish(
        make_plan(
            run_id=run_id,
            output=output,
            tool_config={
                **legacy_step_config(output),
                "run_id": "wf-logs",
                "no_log": True,
            },
        )
    )
    run = harness.open(run_id)
    step = run.steps[0]
    assert step.get_log_status().availability is LogAvailability.DISABLED
    with pytest.raises(LogsUnavailableError) as raised:
        step.get_logs()
    assert raised.value.availability is LogAvailability.DISABLED


def test_waiting_and_not_produced_reads_succeed_with_empty_output(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """Absence is not an error: WAITING/NOT_PRODUCED yield empty reads."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run_id = "f" * 32
    repository = harness.publish(
        make_plan(
            run_id=run_id,
            output=output,
            tool_config={
                **legacy_step_config(output),
                "run_id": "wf-logs",
            },
        )
    )
    waiting = harness.open(run_id)
    step = waiting.steps[0]
    assert step.get_log_status().availability is LogAvailability.WAITING
    assert list(step.get_logs()) == []

    # A terminal step with no log at all reports NOT_PRODUCED.
    terminal_time = datetime.now(timezone.utc)
    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=terminal_time),
    )
    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUCCEEDED, timestamp=terminal_time),
    )
    terminal = harness.open(run_id)
    status = terminal.steps[0].get_log_status()
    assert status.availability is LogAvailability.NOT_PRODUCED
    assert list(terminal.steps[0].get_logs()) == []


def test_with_log_location_rejects_non_log_uris(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """The override names a final ``.log`` URI, never anything else."""
    harness = published_run_factory()
    output = tmp_path / "conv-out"
    run_id = "0" * 32
    harness.publish(
        make_plan(run_id=run_id, output=output, tool_config=legacy_step_config(output))
    )
    step = harness.open(run_id).steps[0]
    with pytest.raises(ValueError, match="\\.log"):
        step.with_log_location("x.txt")


# ---------------------------------------------------------------------------
# Console viewers and completion tailing
# ---------------------------------------------------------------------------
# These reopen-run cases use the harness's read-only views; the viewer loops
# replace the module-level clock and sleep seams with instantaneous fakes, so
# no test ever waits for real time.


class _FakeClock:
    """Instantaneous clock: each read advances by ``step`` seconds."""

    def __init__(self, step: float = 1.0, start: float = 0.0) -> None:
        self.current = start
        self.step = step

    def __call__(self) -> float:
        value = self.current
        self.current += self.step
        return value


def _publish_plan(
    harness: Any,
    output: Path,
    *,
    step_keys: tuple[str, ...] = ("step-a",),
    terminal: bool = True,
) -> dict[str, str]:
    """Publish one two-digit convert plan; returns the step-key → run-id map.

    ``terminal`` publishes the steps as SUCCEEDED (readers then treat their
    logs as complete); a non-terminal plan keeps every step QUEUED so the
    views stay non-terminal forever.
    """
    run_ids = {key: f"wf-{key.replace(chr(45), chr(95))}" for key in step_keys}
    steps = tuple(
        PlannedStep(
            step_key=key,
            tool_config=cast(
                dict[str, Any],
                {**legacy_step_config(output), "run_id": run_ids[key]},
            ),
            command=ToolCommand(step_key=key, argv=("empiroar", "convert"), env={}),
        )
        for key in step_keys
    )
    plan = ToolExecutionPlan(
        run_id="3" * 32,
        tool_name="convert",
        output_path=str(output),
        provenance={},
        invoker_type="subprocess",
        invoker_config=cast(dict[str, Any], {"executable": "empiroar"}),
        steps=steps,
    )
    repository = harness.publish(plan)
    if terminal:
        timestamp = datetime.now(timezone.utc)
        for key in step_keys:
            for status in (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED):
                repository.transition(
                    key, StepTransition(status=status, timestamp=timestamp)
                )
    return run_ids


def a_index(line: str) -> int:
    """The numeric index embedded in one ``[step-a] aNNNN`` line."""
    token = next(
        seg for seg in line.split() if seg.startswith("a") and seg[1:].isdigit()
    )
    return int(token[1:])


def _write_lines(output: Path, run_id: str, lines: list[str]) -> None:
    """Append lines to one production-named local log (owned by the test)."""
    log_root = output / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / f"convert_run__{run_id}.log").open("a", encoding="utf-8") as file:
        for line in lines:
            file.write(line + "\n")


def test_print_logs_live_tail_sees_appends_and_terminal_bytes(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave the initial tail without replaying it or losing the final bytes."""
    harness = published_run_factory()
    output = tmp_path / "out"
    log_run_id = "wf-live"
    repository = harness.publish(
        make_plan(
            run_id="3" * 32,
            output=output,
            tool_config={**legacy_step_config(output), "run_id": log_run_id},
        )
    )
    _write_lines(output, log_run_id, [f"old-{i}" for i in range(130)])
    run = harness.open("3" * 32)
    now = [0.0]
    naps = [0]

    def sleep(seconds: float) -> None:
        now[0] += seconds
        naps[0] += 1
        _write_lines(output, log_run_id, [f"new-{naps[0]}"])
        if naps[0] == 3:
            timestamp = datetime.now(timezone.utc)
            for status in (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED):
                repository.transition(
                    "step-a", StepTransition(status=status, timestamp=timestamp)
                )

    monkeypatch.setattr(runs_module, "_monotonic", lambda: now[0])
    monkeypatch.setattr(runs_module, "_sleep", sleep)
    sink = io.StringIO()
    run.print_logs(tail=2, follow=True, timeout=60, file=sink)
    text = sink.getvalue()
    assert "[step-a] old-128" in text
    assert "[step-a] old-127" not in text
    assert text.count("[step-a] old-129") == 1
    for i in range(1, 4):
        assert text.count(f"[step-a] new-{i}") == 1


def test_cloud_tail_follows_parts_then_final() -> None:
    """The live offset survives new parts and publication without replay."""
    store = MemoryStore()
    key = "logs/convert_run__x.log"
    store.put(key + ".d/part-000001.log", b"skip\nold\n")
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds
        if now[0] == 5:
            store.put(key + ".d/part-000002.log", b"new\n")
        else:
            store.put(key, b"skip\nold\nnew\nfinal\n")
            store.delete(key + ".d/part-000001.log")
            store.delete(key + ".d/part-000002.log")

    stream = logs_module.console_log_lines(
        [
            logs_module.ConsoleStep(
                "s", RunLogLocation.from_uri("gs://b/" + key), store=store
            )
        ],
        terminal=lambda: now[0] >= 10,
        final_reason=lambda _: "END",
        tail=1,
        follow=True,
        clock=lambda: now[0],
        sleep=sleep,
    )
    assert [line for key, lines in stream if key is not None for line in lines] == [
        "[s] old",
        "[s] new",
        "[s] final",
    ]


@pytest.mark.parametrize("config", [{"run_id": "disabled", "no_log": True}, {}])
@pytest.mark.parametrize("follow", [False, True])
def test_run_notebook_reports_unavailable_without_aborting(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any],
    follow: bool,
) -> None:
    """Run views retain unavailable headers; explicit step views still raise."""
    harness = published_run_factory()
    output = tmp_path / "out"
    repository = harness.publish(
        make_plan(
            run_id="6" * 32,
            output=output,
            tool_config={**legacy_step_config(output), **config},
        )
    )
    timestamp = datetime.now(timezone.utc)
    for status in (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED):
        repository.transition(
            "step-a", StepTransition(status=status, timestamp=timestamp)
        )
    run = harness.open("6" * 32)
    rendered = _record_notebook(monkeypatch)
    run.display_logs(follow=follow, timeout=1)
    availability = "disabled" if config else "identity_unavailable"
    assert availability in rendered[-1]
    with pytest.raises(LogsUnavailableError) as error:
        run.steps[0].display_logs()
    assert error.value.availability.value == availability


@pytest.mark.parametrize("viewer", ["console", "reader"])
def test_terminal_drain_uses_byte_progress_for_oversized_line(
    tmp_path: Path,
    viewer: str,
) -> None:
    """Several chunks with no newline are progress, not end-of-stream."""
    path = tmp_path / "long.log"
    line = "x" * (3 * (1 << 20) + 17)
    path.write_text(line, encoding="utf-8")
    location = RunLogLocation.from_uri(str(path))
    if viewer == "reader":
        got = list(
            RunLogReader(location, clock=lambda: 0).follow(is_terminal=lambda: True)
        )
        assert got == [line]
    else:
        stream = logs_module.console_log_lines(
            [logs_module.ConsoleStep("s", location)],
            terminal=lambda: True,
            final_reason=lambda _: "END",
            follow=True,
            clock=lambda: 0,
        )
        assert [text for key, lines in stream if key is not None for text in lines] == [
            "[s] " + line
        ]


@pytest.mark.parametrize("settled", ["durable", "success", "failure"])
def test_completion_outcome_wins_same_pass_deadline(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settled: str,
) -> None:
    """A storage read settling execution at the deadline cannot mask outcome."""
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = {"step-a": "wf-race"}
    repository = harness.publish(
        make_plan(
            run_id="3" * 32,
            output=output,
            tool_config={**legacy_step_config(output), "run_id": "wf-race"},
        )
    )
    _write_lines(output, ids["step-a"], ["last"])
    run = harness.open("3" * 32)
    now = [0.0]
    failure = RuntimeError("coordinator outcome")
    if settled != "durable":
        run._completion = Future()
    real_poll = logs_module._ConsoleCursor.poll_once

    def settle(self: Any, **kwargs: Any) -> list[str]:
        lines = real_poll(self, **kwargs)
        now[0] = 2.0
        if settled == "durable":
            timestamp = datetime.now(timezone.utc)
            for status in (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED):
                repository.transition(
                    "step-a", StepTransition(status=status, timestamp=timestamp)
                )
        elif not run._completion.done():
            if settled == "success":
                run._completion.set_result(None)
            else:
                run._completion.set_exception(failure)
        return lines

    monkeypatch.setattr(logs_module._ConsoleCursor, "poll_once", settle)
    monkeypatch.setattr(runs_module, "_monotonic", lambda: now[0])
    monkeypatch.setattr(runs_module, "_sleep", lambda _: None)
    sink = io.StringIO()
    if settled == "failure":
        with pytest.raises(RuntimeError) as error:
            run.poll_for_completion(tail=True, timeout=2, file=sink)
        assert error.value is failure
    else:
        assert run.poll_for_completion(tail=True, timeout=2, file=sink) is run
    assert "[step-a] last" in sink.getvalue()
    assert "timed out" not in sink.getvalue()


def test_cloud_notebook_header_probes_respect_refresh_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast progress renders must not perform a cloud status probe each second."""
    from empiroar.workflows.logs import _notebook

    store = MemoryStore()
    key = "logs/convert_run__wf.log"
    store.put(key, b"x\n" * (3 * (1 << 20)))
    location = RunLogLocation.from_uri("gs://b/" + key)
    now = [0.0]
    probes: list[float] = []

    class ProgressStore:
        def head(self, key: str) -> Any:
            """Delegate metadata lookup.

            Args:
                key: Object key requested by the production reader.
            """
            return store.head(key)

        def get_range(self, key: str, *, start: int, end: int) -> Any:
            """Advance simulated transfer time without sleeping.

            Args:
                key: Object key to read.
                start: Inclusive byte offset.
                end: Exclusive byte offset.
            """
            data = store.get_range(key, start=start, end=end)
            now[0] += 1
            return data

    class Step(_FakeNotebookStep):
        def _is_step_terminal(self) -> bool:
            return now[0] >= 6

        def get_log_status(self) -> LogStatus:
            """Record real header observation frequency (no network).

            Args:
                None. The surrounding fake clock timestamps this probe.
            """
            probes.append(now[0])
            return LogStatus(
                LogAvailability.STREAMING, location.final_uri, 6 << 20, "running", None
            )

    def reader(location: RunLogLocation, **kwargs: Any) -> RunLogReader:
        kwargs["store"] = ProgressStore()
        return RunLogReader(location, **kwargs)

    monkeypatch.setattr(logs_module, "RunLogReader", reader)
    monkeypatch.setattr(_notebook, "_monotonic", lambda: now[0])
    monkeypatch.setattr(_notebook, "_sleep", lambda _: None)
    rendered = _record_notebook(monkeypatch)
    _notebook.display_logs(
        [Step("s", location, [])], follow=True, tail=None, max_lines=10
    )
    assert probes[0] == 0
    assert not any(0 < t < 5 for t in probes), probes
    assert "[s] x" in rendered[-1]


def test_future_failure_during_wait_still_drains(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Future settling during its wait must not bypass the terminal drain."""
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output, terminal=False)
    last = "z" * (3 * (1 << 20) + 17)
    _write_lines(output, ids["step-a"], ["first", last])
    run = harness.open("3" * 32)
    failure = RuntimeError("settled while waiting")

    class SettlesOnWait(Future[None]):
        def result(self, timeout: float | None = None) -> None:
            """Simulate a coordinator failure arriving during a bounded wait.

            Args:
                timeout: The caller's bounded wait duration.
            """
            if not self.done():
                self.set_exception(failure)
            return super().result(timeout=timeout)

        def exception(self, timeout: float | None = None) -> BaseException | None:
            """Settle on the non-raising observation path as well.

            Args:
                timeout: The caller's bounded wait duration.
            """
            if not self.done():
                self.set_exception(failure)
            return super().exception(timeout=timeout)

    run._completion = SettlesOnWait()
    monkeypatch.setattr(runs_module, "_monotonic", lambda: 0)
    monkeypatch.setattr(runs_module, "_sleep", lambda _: None)
    sink = io.StringIO()
    with pytest.raises(RuntimeError) as error:
        run.poll_for_completion(tail=2, timeout=30, file=sink)
    assert error.value is failure
    assert sink.getvalue().splitlines()[:2] == ["[step-a] first", "[step-a] " + last]


def test_print_logs_run_level_prefixes_and_interleaves_fairly(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """Run-level output prefixes every line and never starves a quiet step."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, step_keys=("step-a", "step-b"))
    # Make step-a's log larger than one reader chunk (1 MiB) so the fair
    # round-robin must give step-b a turn between step-a's chunks: the
    # fairness bound under test is real, not trivially short.
    long_line = "A" * 4096
    _write_lines(
        output, run_ids["step-a"], [f"a{i:04d} {long_line}" for i in range(300)]
    )
    _write_lines(output, run_ids["step-b"], ["b1", "b2"])
    run = harness.open("3" * 32)

    sink = io.StringIO()
    run.print_logs(follow=False, file=sink)
    lines = [
        line
        for line in sink.getvalue().splitlines()
        if line.strip() and not line.startswith("[run]")
    ]
    assert lines, "run-level print_logs emitted nothing"
    for line in lines:
        assert line.startswith("[step-a] ") or line.startswith("[step-b] "), line[:60]
    # Per-step order is preserved: the a-index keeps increasing.
    a_indexes = [a_index(line) for line in lines if line.startswith("[step-a]")]
    assert a_indexes == sorted(a_indexes)
    # Fairness: one bounded chunk per step per turn. Step-a's log exceeds one
    # 1 MiB chunk, so if the loop tried to drain it first the quiet step would
    # only ever appear at the very end; b1 must appear between a's chunks.
    first_b = next(i for i, line in enumerate(lines) if line.startswith("[step-b]"))
    a_count = len(a_indexes)
    # 300 a-lines at ~4.1 KiB each are ~3 chunks; b must arrive before the
    # final a-chunk has drained (i.e. well before the last a line).
    assert 0 < first_b < a_count - 1, (
        first_b,
        len(lines),
        [line[:40] for line in lines[:6]],
    )


def test_follow_logs_yields_prefixed_lines_then_the_end_of_log_report(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """The run-level iterator mirrors ``print_logs``: prefixed lines, the
    requested tail window, and the final report line ends the iteration."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output)
    _write_lines(output, run_ids["step-a"], [f"line-{i:03d}" for i in range(20)])
    run = harness.open("3" * 32)

    lines = list(run.follow_logs(tail=3))
    assert lines[:3] == [
        "[step-a] line-017",
        "[step-a] line-018",
        "[step-a] line-019",
    ]
    assert lines[-1] == "[run] end of log (status succeeded)"
    assert len(lines) == 4


def test_follow_logs_follows_until_terminal_and_drains_the_gap(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bytes written between the last yielded line and the terminal
    observation are drained before the iterator ends."""
    harness = published_run_factory()
    output = tmp_path / "out"
    repository = harness.publish(
        make_plan(
            run_id="3" * 32,
            output=output,
            tool_config={**legacy_step_config(output), "run_id": "wf-step-a"},
        )
    )
    _write_lines(output, "wf-step-a", ["early-1", "early-2"])
    run = harness.open("3" * 32)

    def go_terminal_on_first_nap(seconds: float) -> None:
        """Append the must-not-be-lost bytes, then flip the run terminal."""
        _write_lines(output, "wf-step-a", ["late-1", "late-2"])
        timestamp = datetime.now(timezone.utc)
        for status in (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED):
            repository.transition(
                "step-a", StepTransition(status=status, timestamp=timestamp)
            )
        go_terminal_on_first_nap.done = True  # type: ignore[attr-defined]

    go_terminal_on_first_nap.done = False  # type: ignore[attr-defined]
    monkeypatch.setattr(
        runs_module,
        "_sleep",
        lambda seconds: (
            None
            if go_terminal_on_first_nap.done  # type: ignore[attr-defined]
            else go_terminal_on_first_nap(seconds)
        ),
        raising=False,
    )
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)

    lines = list(run.follow_logs())
    assert "[step-a] early-1" in lines
    assert "[step-a] early-2" in lines
    assert "[step-a] late-1" in lines, lines
    assert "[step-a] late-2" in lines
    assert lines[-1] == "[run] end of log (status succeeded)"


def test_follow_logs_timeout_raises_after_yielding_what_was_read(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout ends only the iteration; execution is never cancelled."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, terminal=False)
    _write_lines(output, run_ids["step-a"], ["only-line"])
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)
    run = harness.open("3" * 32)

    iterator = run.follow_logs(timeout=0.1, poll_interval=1.0)
    assert next(iterator) == "[step-a] only-line"
    with pytest.raises(TimeoutError):
        list(iterator)
    assert run._context.snapshot().status.value == "queued"


def test_poll_for_completion_tail_emits_the_last_100_lines_and_drains(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tail=True`` shows the last 100 lines per step, follows, drains and
    returns the run view; the tick clock stops the loop instantly."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output)
    _write_lines(output, run_ids["step-a"], [f"line-{i:03d}" for i in range(130)])
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)
    sink = io.StringIO()
    run = harness.open("3" * 32)
    returned = run.poll_for_completion(
        tail=True, timeout=5.0, poll_interval=1.0, file=sink
    )
    assert returned is run
    text = sink.getvalue()
    # Last 100 of the 130 lines are 030..129: 029 must vanish, 030 stays.
    assert "line-029" not in text, text
    assert "line-030" in text
    assert "line-129" in text
    # Completion viewing never mutates durable state.
    assert run._context.snapshot().status.value == "succeeded"


def test_poll_for_completion_tail_reraises_the_same_coordinator_exception_after_the_drain(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A coordinator exception survives the drain: the run view re-raises the
    exact exception object after the terminal log has been drained."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output)
    _write_lines(output, run_ids["step-a"], ["drained-a", "drained-b"])
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)
    sink = io.StringIO()
    run = harness.open("3" * 32)
    failure = RuntimeError("coordinator failed after submission")
    run._completion = Future()
    run._completion.set_exception(failure)
    with pytest.raises(RuntimeError) as raised:
        run.poll_for_completion(tail=True, timeout=5.0, file=sink)
    assert raised.value is failure
    text = sink.getvalue()
    assert "[step-a] drained-a" in text
    assert "[step-a] drained-b" in text


def test_poll_for_completion_tail_timeout_raises_without_cancelling(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout ends only the viewing wait; execution is never cancelled."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, terminal=False)
    _write_lines(output, run_ids["step-a"], ["only-line"])
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)
    sink = io.StringIO()
    run = harness.open("3" * 32)
    with pytest.raises(TimeoutError):
        run.poll_for_completion(tail=True, timeout=0.1, poll_interval=1.0, file=sink)
    assert "only-line" in sink.getvalue()
    # The run view never records a cancellation request for a timeout: the
    # read-only view has no cancellation capability at all.
    assert run._context.snapshot().status.value == "queued"


def test_poll_for_completion_tail_parts_only_terminal_drains_within_the_bound(
    tmp_path: Path,
) -> None:
    """A terminal cloud log whose segments never publish a final object ends
    the drain as ``PARTS_ONLY``: every part is emitted once (including the
    unterminated trailing fragment) and the viewer stops, without inventing
    a final publish and without touching the run."""
    store = MemoryStore()
    store.put("logs/convert_run__wf-parts.log.d/part-000001.log", b"part-one\nsecond\n")
    store.put(
        "logs/convert_run__wf-parts.log.d/part-000002.log",
        b"third\nunterminated",
    )
    location = RunLogLocation.from_uri(
        "gs://test-bucket/logs/convert_run__wf-parts.log"
    )
    sink = io.StringIO()
    stream = logs_module.console_log_lines(
        [
            logs_module.ConsoleStep(
                step_key="step-a",
                location=location,
                is_terminal=lambda: True,
                store=store,
            )
        ],
        terminal=lambda: True,
        final_reason=lambda last: "END",
        follow=True,
        timeout=5.0,
        poll_interval=1.0,
        file=sink,
        clock=lambda: 0.0,
        sleep=lambda seconds: None,
    )
    for _key, lines in stream:
        for line in lines:
            print(line, file=sink, flush=True)
    text = sink.getvalue()
    assert "[step-a] part-one" in text
    assert "[step-a] second" in text
    assert "[step-a] third" in text
    assert "unterminated" in text
    assert "END" in text


def test_step_print_logs_reports_one_retrieval_notice_and_returns(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retrieval failure prints one notice and never masks the print."""
    harness = published_run_factory()
    output = tmp_path / "out"
    harness.publish(
        make_plan(
            run_id="8" * 32,
            output=output,
            tool_config={**legacy_step_config(output), "run_id": "wf-fail"},
        )
    )
    run = harness.open("8" * 32)
    step = run.steps[0]

    class _Denied:
        def head(self, key: str) -> dict[str, object]:
            raise PermissionError(f"denied: {key}")

        def list(self, prefix: str) -> list[dict[str, object]]:
            raise PermissionError(f"denied: {prefix}")

        def get_range(self, key: str, *, start: int, end: int) -> bytes:
            raise PermissionError(f"denied: {key}")

    monkeypatch.setattr(
        "empiroar.workflows.runs.StepRun._open_reader",
        lambda self, location: RunLogReader(location, store=_Denied()),
    )
    sink = io.StringIO()
    step.print_logs(follow=False, file=sink)
    text = sink.getvalue()
    assert text.count("log retrieval failed") == 1, text


def test_viewers_never_cancel_on_interrupt_or_timeout(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupt/timeout stop viewing but never reach for cancellation."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, terminal=False)
    _write_lines(output, run_ids["step-a"], ["some-line"])
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    run = harness.open("3" * 32)

    def interrupt_after_two(seconds: float) -> None:
        interrupt_after_two.count += 1
        if interrupt_after_two.count >= 2:
            raise KeyboardInterrupt

    interrupt_after_two.count = 0
    monkeypatch.setattr(runs_module, "_sleep", interrupt_after_two, raising=False)
    sink = io.StringIO()
    with pytest.raises(KeyboardInterrupt):
        run.poll_for_completion(tail=True, timeout=5.0, file=sink)
    # A viewer interruption never cancels anything: the result view has no
    # cancellation capability and the state remains non-terminal/queued.
    assert run._context.snapshot().status.value == "queued"


# ---------------------------------------------------------------------------
# Local export with manifest
# ---------------------------------------------------------------------------


def _write_invalid_utf8(output: Path, run_id: str, payload: bytes) -> None:
    """Write raw (possibly invalid-UTF-8) bytes to one local log."""
    log_root = output / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"convert_run__{run_id}.log").write_bytes(payload)


def _terminal_repository(
    harness: Any, output: Path, *, step_key: str = "step-a"
) -> str:
    """A terminal single-step convert run whose log the caller can own."""
    run_ids = _publish_plan(harness, output, step_keys=(step_key,))
    return run_ids[step_key]


def test_step_download_logs_copies_raw_bytes_identically(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """The export is a byte-for-byte copy, invalid UTF-8 included."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    payload = b"line one\xff\xfe invalid utf8\nline two\n"
    _write_invalid_utf8(output, run_id, payload)
    run = harness.open("3" * 32)
    target = tmp_path / "copied.log"
    returned = run.steps[0].download_logs(str(target))
    assert returned == target
    assert target.read_bytes() == payload


def test_step_download_logs_no_clobber_existing_target_unchanged(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """``overwrite=False`` raises FileExistsError and never clobbers."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    _write_invalid_utf8(output, run_id, b"new content\n")
    run = harness.open("3" * 32)
    target = tmp_path / "kept.log"
    target.write_bytes(b"original bytes")
    with pytest.raises(FileExistsError):
        run.steps[0].download_logs(str(target))
    assert target.read_bytes() == b"original bytes"


def test_step_download_logs_hard_link_failure_certifies_like_the_design(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ``os.link`` EPERM raises LogExportError; nothing is published.

    The exported target and every temp file must be gone."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    _write_invalid_utf8(output, run_id, b"content\n")
    run = harness.open("3" * 32)
    from empiroar.results import LogExportError

    monkeypatch.setattr(
        "empiroar.workflows.logs._export.os.link",
        lambda a, b: (_ for _ in ()).throw(PermissionError()),
    )
    target = tmp_path / "hard-link-denied.log"
    with pytest.raises(LogExportError):
        run.steps[0].download_logs(str(target))
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_step_download_logs_overwrite_replaces_atomically(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """``overwrite=True`` swaps the old content in, atomically."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    _write_invalid_utf8(output, run_id, b"fresh\n")
    run = harness.open("3" * 32)
    target = tmp_path / "replace.log"
    target.write_bytes(b"stale content that must vanish")
    returned = run.steps[0].download_logs(str(target), overwrite=True)
    assert returned == target
    assert target.read_bytes() == b"fresh\n"


def test_run_download_logs_writes_steps_and_a_correct_manifest(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """Run export: ``{encoded}.log`` files plus a manifest-last SHA256-signed
    manifest; only COMPLETE steps are marked complete."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, step_keys=("step-a", "step-b"))
    _write_invalid_utf8(output, run_ids["step-a"], b"alpha\nbeta\n")
    _write_invalid_utf8(output, run_ids["step-b"], b"gamma\n")
    run = harness.open("3" * 32)
    directory = tmp_path / "export"
    returned = run.download_logs(str(directory))
    assert returned == directory
    manifest_path = directory / "manifest.json"
    assert manifest_path.is_file()
    step_a = directory / "step-a.log"
    step_b = directory / "step-b.log"
    assert step_a.read_bytes() == b"alpha\nbeta\n"
    assert step_b.read_bytes() == b"gamma\n"
    import hashlib
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 1
    assert manifest["tool_name"] == "convert"
    exported = {entry["step_key"]: entry for entry in manifest["steps"]}
    assert exported["step-a"]["file"] == "step-a.log"
    assert exported["step-a"]["complete"] is True
    assert exported["step-a"]["bytes"] == len(b"alpha\nbeta\n")
    assert exported["step-a"]["sha256"] == hashlib.sha256(b"alpha\nbeta\n").hexdigest()


def test_run_download_logs_overwrite_failure_leaves_no_manifest(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-export retrieval failure: step 1 stays whole, no manifest certifies
    the partial export."""
    from empiroar.results import LogRetrievalError

    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, step_keys=("step-a", "step-b"))
    _write_invalid_utf8(output, run_ids["step-a"], b"whole-step-one\n")
    _write_invalid_utf8(output, run_ids["step-b"], b"step-two\n")
    run = harness.open("3" * 32)
    directory = tmp_path / "export"
    step_a_target = directory / "step-a.log"
    step_a_target.parent.mkdir(parents=True)
    step_a_target.write_bytes(b"old-a")
    real_open_reader = run._logs.open_reader

    def fail_second_step(self: Any, location: Any, **kwargs: Any) -> Any:
        if "wf-step_b" in str(location.final_uri):
            raise LogRetrievalError(str(location), OSError("boom"))
        return real_open_reader(location, **kwargs)

    monkeypatch.setattr(
        "empiroar.workflows.logs._logs.RunLogAccess.open_reader", fail_second_step
    )
    with pytest.raises(Exception):
        run.download_logs(str(directory), overwrite=True)
    assert not (directory / "manifest.json").exists()
    assert (directory / "step-a.log").read_bytes() == b"whole-step-one\n"


def test_run_download_logs_preflight_conflict_raises_before_staging(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """With ``overwrite=False`` a pre-existing export is refused before any
    temp file is staged."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    _write_invalid_utf8(output, run_id, b"content\n")
    run = harness.open("3" * 32)
    directory = tmp_path / "export"
    directory.mkdir()
    (directory / "step-a.log").write_bytes(b"leftover")
    with pytest.raises(FileExistsError):
        run.download_logs(str(directory))
    assert list(directory.glob("*.*.tmp")) == []
    assert (directory / "step-a.log").read_bytes() == b"leftover"


def test_run_download_logs_never_deletes_remote_objects(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An export only reads; the store's remaining objects are unchanged."""
    from obstore.store import MemoryStore

    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    store = MemoryStore()
    store.put(f"convert_run__{run_id}.log", b"remote-ish content\n")
    store.put("a/remote-part.log", b"x")

    def memory_reader(self: Any, location: Any, **kwargs: Any) -> RunLogReader:
        return RunLogReader(location, store=store, **kwargs)

    monkeypatch.setattr(
        "empiroar.workflows.logs._logs.RunLogAccess.open_reader", memory_reader
    )
    run = harness.open("3" * 32)
    directory = tmp_path / "export"
    run.download_logs(str(directory))
    assert (directory / "step-a.log").read_bytes() == b"remote-ish content\n"
    assert store.head("a/remote-part.log")["size"] == 1
    assert store.head(f"convert_run__{run_id}.log")["size"] == len(
        b"remote-ish content\n"
    )


def test_step_download_logs_still_writes_an_empty_file_when_no_log_exists(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """NOT_PRODUCED/WIATING steps export an empty file, never an error."""
    harness = published_run_factory()
    output = tmp_path / "out"
    _publish_plan(harness, output)
    run = harness.open("3" * 32)
    target = tmp_path / "empty.log"
    returned = run.steps[0].download_logs(str(target))
    assert returned == target
    assert target.read_bytes() == b""


# ---------------------------------------------------------------------------
# Notebook display_logs
# ---------------------------------------------------------------------------


def test_display_logs_updates_at_most_once_per_second_with_escaping(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One display, throttled updates, and ``<script>`` content escaped."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output)
    _write_lines(output, run_ids["step-a"], ["ok <script>alert(1)</script> done"])
    run = harness.open("3" * 32)
    calls: list[tuple[str, str]] = []

    class FakeHandle:
        def update(self, obj: object, **kwargs: Any) -> None:
            calls.append(("update", str(obj)))

    def html_factory(obj: object) -> str:
        return str(obj)

    def fake_display(obj: object, **kwargs: Any) -> FakeHandle:
        calls.append(("display", html_factory(obj)))
        return FakeHandle()

    display_module = type(
        "Display",
        (),
        {"display": staticmethod(fake_display), "HTML": html_factory},
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    from empiroar.workflows.logs import _notebook

    monkeypatch.setattr(_notebook, "_sleep", lambda seconds: None)
    monkeypatch.setattr(_notebook, "_monotonic", lambda: 0.0)
    run.steps[0].display_logs(follow=False)
    assert [kind for kind, _ in calls if kind == "display"] == ["display"]
    # The first display is created empty; the final update carries the lines.
    final = calls[-1][1]
    assert "&lt;script&gt;" in final
    assert "alert(1)" in final
    assert "view stopped: complete" in final


def test_display_logs_drops_old_lines_with_a_banner(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1500 lines with max_lines=1000 keep 1000 and a 500-dropped banner."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output)
    _write_lines(output, run_ids["step-a"], [f"line-{i}" for i in range(1500)])
    run = harness.open("3" * 32)
    calls: list[str] = []

    def html_factory(obj: object) -> str:
        return str(obj)

    class FakeHandle:
        def update(self, obj: object, **kwargs: Any) -> None:
            calls.append(html_factory(obj))

    def fake_display(obj: object, **kwargs: Any) -> FakeHandle:
        calls.append(html_factory(obj))
        return FakeHandle()

    display_module = type(
        "Display",
        (),
        {"display": staticmethod(fake_display), "HTML": html_factory},
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    from empiroar.workflows.logs import _notebook

    monkeypatch.setattr(_notebook, "_sleep", lambda seconds: None)
    monkeypatch.setattr(_notebook, "_monotonic", lambda: 0.0)
    run.steps[0].display_logs(follow=False, max_lines=1000, tail=None)
    # Exactly one display and at most one throttled update + the final one;
    # the final rendered update carries the dropped-lines banner.
    final = calls[-1]
    assert "line-1499" in final
    assert "lines dropped" in final


def test_display_logs_falls_back_to_console_without_ipython(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without IPython the fallback prints and notes stderr once."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output)
    _write_lines(output, run_ids["step-a"], ["console-one", "console-two"])
    run = harness.open("3" * 32)
    monkeypatch.setitem(sys.modules, "IPython", None)
    monkeypatch.setitem(sys.modules, "IPython.display", None)
    run.steps[0].display_logs(follow=False)
    captured = capsys.readouterr()
    assert "console-one" in captured.out
    assert "IPython" in captured.err


def test_display_logs_interrupted_notes_final_update_and_propagates(
    published_run_factory: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A KeyboardInterrupt updates once more, records the reason, propagates."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, terminal=False)
    _write_lines(output, run_ids["step-a"], ["first"])
    run = harness.open("3" * 32)
    calls: list[str] = []

    class FakeHandle:
        def update(self, obj: object, **kwargs: Any) -> None:
            calls.append(str(obj))

    def html_factory(obj: object) -> str:
        return str(obj)

    def fake_display(obj: object, **kwargs: Any) -> FakeHandle:
        calls.append(html_factory(obj))
        return FakeHandle()

    display_module = type(
        "Display",
        (),
        {"display": staticmethod(fake_display), "HTML": html_factory},
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    from empiroar.workflows.logs import _notebook

    def interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_notebook, "_sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run.steps[0].display_logs(follow=True, timeout=None)
    assert any("interrupted" in call for call in calls)


def test_run_download_logs_manifest_streams_a_running_step_snapshot(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """A step not yet terminal is recorded STREAMING, not complete."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_ids = _publish_plan(harness, output, terminal=False)

    # The step has bytes available but is not terminal: STREAMING.
    _write_lines(output, run_ids["step-a"], ["streamed", "still going"])
    run = harness.open("3" * 32)
    directory = tmp_path / "export"
    run.download_logs(str(directory))
    import json

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["steps"][0]
    assert entry["availability"] == "streaming"
    assert entry["complete"] is False
    assert (directory / "step-a.log").read_bytes() == b"streamed\nstill going\n"


# ---------------------------------------------------------------------------
# Draining, pacing, tailed completion, and exports
# ---------------------------------------------------------------------------


def _big_log(output: Path, run_id: str, *, prefix: str, count: int) -> bytes:
    """Write ``count`` ~4 KiB lines to one production-named local log."""
    payload = b"".join(f"{prefix}{i:06d} {'X' * 4000}\n".encode() for i in range(count))
    log_root = output / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"convert_run__{run_id}.log").write_bytes(payload)
    return payload


def test_toolrun_print_logs_drains_a_full_terminal_log(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """A finished log larger than one chunk drains completely.

    A terminal drain of one poll plus one bounded final read would emit the
    mid-chunk cut as a line: ~2 MiB of a 4 MiB log with a corrupt trailing
    fragment.
    """
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output)
    payload = _big_log(output, ids["step-a"], prefix="a", count=1000)
    assert len(payload) > 3 * (1 << 20), "the log must span several chunks"
    run = harness.open("3" * 32)

    sink = io.StringIO()
    run.print_logs(follow=False, file=sink)
    got = [
        line for line in sink.getvalue().splitlines() if line.startswith("[step-a] a")
    ]
    assert len(got) == 1000, f"printed {len(got)} of 1000 lines"
    assert got[0].startswith("[step-a] a000000")
    assert got[-1].startswith("[step-a] a000999")
    # No mid-chunk cut masquerading as a line: every line is whole.
    assert all(len(line) == len("[step-a] ") + 4008 for line in got)


def test_step_print_logs_emits_the_unterminated_last_line(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """Retiring an exhausted step still emits its trailing fragment.

    Retiring a step without ``finish()`` would drop the unterminated last line
    of a finished log.
    """
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output)
    _write_lines(output, ids["step-a"], ["one", "two"])
    log_root = output / "logs"
    with (log_root / f"convert_run__{ids['step-a']}.log").open(
        "a", encoding="utf-8"
    ) as file:
        file.write("last-no-newline")
    run = harness.open("3" * 32)

    sink = io.StringIO()
    run.steps[0].print_logs(file=sink)
    text = sink.getvalue()
    assert "[step-a] one" in text
    assert "[step-a] two" in text
    assert "[step-a] last-no-newline" in text


def test_console_follow_drains_backlog_appended_after_an_idle_pass(
    tmp_path: Path,
) -> None:
    """Exhaustion is not sticky: a backlog arriving mid-follow drains.

    An idle pass must not latch ``exhausted`` permanently: a step that went
    terminal after an idle pass would be retired one chunk later and most of
    a 4 MiB backlog silently dropped.
    """
    log_path = tmp_path / "logs" / "convert_run__x.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_bytes(b"first\n")
    location = RunLogLocation.from_uri(str(log_path))
    state = {"terminal": False}
    stream = logs_module.console_log_lines(
        [logs_module.ConsoleStep("s", location, is_terminal=lambda: state["terminal"])],
        terminal=lambda: False,
        final_reason=lambda _last: "END",
        follow=True,
        file=io.StringIO(),
        clock=lambda: 0.0,
        sleep=lambda seconds: None,
    )
    out: list[str] = []
    for _ in range(4):  # the first line, then idle passes
        out += next(stream)[1]
    with log_path.open("ab") as file:
        file.write(b"".join(f"z{i:06d} {'Y' * 4000}\n".encode() for i in range(1000)))
    state["terminal"] = True
    for _key, lines in stream:
        out += lines
    z_lines = [line for line in out if line.startswith("[s] z")]
    assert len(z_lines) == 1000, f"emitted {len(z_lines)} of 1000 backlog lines"


class _StopPacing(Exception):
    """Sentinel that ends a pacing probe at the first paced sleep."""


def test_console_follow_paces_idle_refreshes(tmp_path: Path) -> None:
    """An idle follow sleeps for the configured interval.

    Yielding an empty batch per pass with no pacing makes
    ``StepRun.print_logs(follow=True)`` hammer storage: ~11k head calls in
    half a second with ``poll_interval=5``.
    """
    from obstore.store import LocalStore

    log_path = tmp_path / "logs" / "convert_run__x.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_bytes(b"first\n")
    location = RunLogLocation.from_uri(str(log_path))
    calls = {"head": 0}

    class Counting:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def head(self, key: str) -> Any:
            calls["head"] += 1
            return self.inner.head(key)

        def list(self, key: str) -> Any:
            return self.inner.list(key)

        def get_range(self, key: str, *, start: int, end: int) -> Any:
            return self.inner.get_range(key, start=start, end=end)

    sleeps: list[float] = []

    def pace(seconds: float) -> None:
        sleeps.append(seconds)
        raise _StopPacing()

    stream = logs_module.console_log_lines(
        [
            logs_module.ConsoleStep(
                "s",
                location,
                is_terminal=lambda: False,
                store=Counting(LocalStore(prefix=log_path.parent)),
            )
        ],
        terminal=lambda: False,
        final_reason=lambda _last: "END",
        follow=True,
        poll_interval=5.0,
        file=io.StringIO(),
        clock=time.monotonic,
        sleep=pace,
    )
    started = time.monotonic()
    try:
        while time.monotonic() - started < 0.5:
            next(stream)
    except _StopPacing:
        pass
    assert calls["head"] <= 2, f"{calls['head']} head calls before the first nap"
    assert sleeps and sleeps[0] >= 4.0, f"the idle nap was {sleeps}"


def test_console_callers_forward_their_pacing_seams(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every console viewer hands the generator its own clock/sleep seams.

    The generator owns the idle-pass nap; callers that do not forward their
    seams cannot be paced deterministically in tests or embeddings.
    """
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output)
    _write_lines(output, ids["step-a"], ["one"])
    run = harness.open("3" * 32)

    captured: list[dict[str, Any]] = []
    real = logs_module.console_log_lines

    def spy(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs)
        return real(*args, **kwargs)

    # The console callers import through the package surface, so the spy
    # must replace the re-exported name there, not on the submodule.
    import empiroar.workflows.logs as logs_package

    monkeypatch.setattr(logs_package, "console_log_lines", spy)
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)

    sink = io.StringIO()
    run.steps[0].print_logs(file=sink)
    run.print_logs(file=sink)
    run.poll_for_completion(tail=True, timeout=5.0, file=sink)
    assert len(captured) == 3
    for kwargs in captured:
        assert kwargs["clock"] is runs_module._monotonic
        assert kwargs["sleep"] is runs_module._sleep


def test_poll_once_budget_expiry_marks_exhausted_without_a_retrieval_error(
    tmp_path: Path,
) -> None:
    """A budget that expires with no failure is exhaustion, never an error.

    Each viewer poll carries its own attempt budget; when the budget alone
    runs out the reader's ``LogBudgetExpired`` signal means "no answer within
    the budget", so the step drains as exhausted and no retrieval notice
    retires it -- the execution outcome is never masked by a storage hiccup.
    """
    location = RunLogLocation.from_uri(str(tmp_path / "logs" / "convert_run__x.log"))
    source = logs_module._ConsoleCursor(
        logs_module.ConsoleStep("s", location),
        tail=None,
        follow=False,
        clock=lambda: 10.0,
        sleep=lambda _seconds: None,
    )
    assert source.poll_once(deadline=10.0) == []
    assert source.exhausted is True
    assert source.retrieval_error is None


def test_console_budget_expiry_retires_the_step_without_a_retrieval_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A budget-expired snapshot step retires silently and the stream ends.

    With the read budget reduced to zero the reader's ``LogBudgetExpired``
    fires before any transport call: the step must drop out of the pool like
    any exhausted snapshot step, print no ``log retrieval failed`` notice, and
    leave the caller's final reason as the last word.
    """
    location = RunLogLocation.from_uri(str(tmp_path / "logs" / "convert_run__x.log"))
    monkeypatch.setattr(logs_module, "REQUEST_BUDGET", 0.0)
    sink = io.StringIO()
    stream = logs_module.console_log_lines(
        [logs_module.ConsoleStep("s", location)],
        terminal=lambda: False,
        final_reason=lambda _last: "END",
        follow=False,
        clock=lambda: 10.0,
        sleep=lambda _seconds: None,
        file=sink,
    )
    assert list(stream) == [(None, ["END"])]
    assert "retrieval failed" not in sink.getvalue()


def test_tailed_poll_survives_a_failing_log_reader(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tailed wait prints one notice and still returns the run.

    The tail cursor must be created inside the guarded poll; created eagerly,
    a retrieval failure escapes ``poll_for_completion`` and masks the
    execution outcome.
    """
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output)
    _write_lines(output, ids["step-a"], ["drain-me"])
    run = harness.open("3" * 32)

    class _FailingReader:
        def __init__(self, location: Any, **kwargs: Any) -> None:
            self._uri = str(location.final_uri)

        def cursor(self, *, tail: int | None = None) -> Any:
            raise LogRetrievalError(self._uri, PermissionError("denied"))

    monkeypatch.setattr(logs_module, "RunLogReader", _FailingReader)
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)
    sink = io.StringIO()
    returned = run.poll_for_completion(tail=True, timeout=5.0, file=sink)
    assert returned is run
    assert sink.getvalue().count("log retrieval failed") == 1


def test_poll_for_completion_tail_skips_unavailable_steps(
    published_run_factory: Any, tmp_path: Path
) -> None:
    """A ``no_log`` step cannot make the tailed wait unusable.

    The tailed wait must not raise ``LogsUnavailableError`` before waiting;
    an unavailable step gets one notice and the wait proceeds.
    """
    harness = published_run_factory()
    output = tmp_path / "out"
    step = PlannedStep(
        step_key="s",
        tool_config=cast(
            dict[str, Any],
            {**legacy_step_config(output), "run_id": "wf-x", "no_log": True},
        ),
        command=ToolCommand(step_key="s", argv=("empiroar", "convert"), env={}),
    )
    plan = ToolExecutionPlan(
        run_id="4" * 32,
        tool_name="convert",
        output_path=str(output),
        provenance={},
        invoker_type="subprocess",
        invoker_config=cast(dict[str, Any], {"executable": "empiroar"}),
        steps=(step,),
    )
    repository = harness.publish(plan)
    timestamp = datetime.now(timezone.utc)
    for status in (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED):
        repository.transition("s", StepTransition(status=status, timestamp=timestamp))
    run = harness.open("4" * 32)

    sink = io.StringIO()
    returned = run.poll_for_completion(tail=True, timeout=5, file=sink)
    assert returned is run
    assert "log unavailable" in sink.getvalue()


def test_tailed_poll_waits_for_the_local_completion_future(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Durable terminal state is not enough for a locally started run.

    The tailed path must not return before the completion future settles: a
    coordinator failure raised after the terminal state was recorded would be
    silently lost when tailing, while ``tail=False`` correctly times out.
    """
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output)
    _write_lines(output, ids["step-a"], ["x"])
    monkeypatch.setattr(runs_module, "_monotonic", _FakeClock(step=0.05), raising=False)
    monkeypatch.setattr(runs_module, "_sleep", lambda seconds: None, raising=False)
    run = harness.open("3" * 32)
    run._completion = Future()  # the coordinator is still finalizing

    with pytest.raises(TimeoutError):
        run.poll_for_completion(timeout=0.3)
    with pytest.raises(TimeoutError):
        run.poll_for_completion(tail=True, timeout=0.3, file=io.StringIO())


def test_manifest_records_the_streamed_copy_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest certifies the CopyResult, never a partial copy.

    availability/bytes/sha256 must come from the copy result, not the pre-copy
    status and a second read of the published file; otherwise a
    deadline-truncated copy of a COMPLETE log is certified ``complete`` with
    the truncated size.
    """
    import hashlib
    import json
    import time as time_module

    from obstore.store import LocalStore

    from empiroar.results.run_logs import _reader as reader_module
    from empiroar.workflows.logs._export import export_run_logs

    log_path = tmp_path / "logs" / "convert_run__x.log"
    log_path.parent.mkdir(parents=True)
    payload = b"".join(f"a{i:06d} {'X' * 4000}\n".encode() for i in range(1000))
    log_path.write_bytes(payload)
    location = RunLogLocation.from_uri(str(log_path))

    class SlowStore:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def head(self, key: str) -> Any:
            return self.inner.head(key)

        def list(self, key: str) -> Any:
            return self.inner.list(key)

        def get_range(self, key: str, *, start: int, end: int) -> Any:
            time_module.sleep(0.3)
            return self.inner.get_range(key, start=start, end=end)

    class Step:
        step_key = "s"

        def get_log_status(self) -> LogStatus:
            return LogStatus(
                LogAvailability.COMPLETE,
                str(log_path),
                log_path.stat().st_size,
                "succeeded",
                None,
            )

        def _require_log_location(self) -> RunLogLocation:
            return location

        def _open_reader(self, location: RunLogLocation) -> RunLogReader:
            return RunLogReader(
                location, store=SlowStore(LocalStore(prefix=log_path.parent))
            )

    # The reduced budget stands in for a slow link against a 30 s budget:
    # the freeze and the first chunks fit, then the budget alone expires.
    monkeypatch.setattr(reader_module, "REQUEST_BUDGET", 1.5)
    out = tmp_path / "export"
    export_run_logs(
        out, overwrite=False, run_id="r", tool_name="convert", steps=[Step()]
    )  # type: ignore[list-item]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["steps"][0]
    copied = (out / "s.log").read_bytes()
    assert len(copied) < len(payload), "the copy must be deadline-truncated"
    assert entry["bytes"] == len(copied)
    assert entry["sha256"] == hashlib.sha256(copied).hexdigest()
    assert entry["availability"] == "incomplete"
    assert entry["complete"] is False
    assert entry["detail"]


def test_export_failure_leaves_no_staged_temp(tmp_path: Path) -> None:
    """A failing copy removes its staged temp."""
    from empiroar.workflows.logs._export import export_run_logs

    location = RunLogLocation.from_uri("gs://b/logs/convert_run__x.log")

    class Failing:
        def head(self, key: str) -> dict[str, object]:
            return {"size": 10}

        def list(self, key: str) -> list[dict[str, object]]:
            return []

        def get_range(self, key: str, *, start: int, end: int) -> bytes:
            raise PermissionError("denied")

    class Step:
        step_key = "s"

        def get_log_status(self) -> LogStatus:
            return LogStatus(
                LogAvailability.COMPLETE, location.final_uri, 10, "succeeded", None
            )

        def _require_log_location(self) -> RunLogLocation:
            return location

        def _open_reader(self, location: RunLogLocation) -> RunLogReader:
            return RunLogReader(location, store=Failing(), sleep=lambda seconds: None)

    out = tmp_path / "export"
    with pytest.raises(LogRetrievalError):
        export_run_logs(
            out, overwrite=False, run_id="r", tool_name="convert", steps=[Step()]
        )  # type: ignore[list-item]
    assert sorted(path.name for path in out.iterdir()) == []


def test_step_download_logs_failure_leaves_no_staged_temp(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing copy in ``download_logs`` removes its staged temp too."""
    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    _write_invalid_utf8(output, run_id, b"content\n")
    run = harness.open("3" * 32)

    class _Denied:
        def head(self, key: str) -> dict[str, object]:
            raise PermissionError(f"denied: {key}")

        def list(self, prefix: str) -> list[dict[str, object]]:
            raise PermissionError(f"denied: {prefix}")

        def get_range(self, key: str, *, start: int, end: int) -> bytes:
            raise PermissionError(f"denied: {key}")

    monkeypatch.setattr(
        "empiroar.workflows.runs.StepRun._open_reader",
        lambda self, location: RunLogReader(location, store=_Denied()),
    )
    target = tmp_path / "denied.log"
    with pytest.raises(LogRetrievalError):
        run.steps[0].download_logs(str(target))
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_step_download_logs_warns_for_an_incomplete_copy(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deadline-truncated download writes the received prefix and warns."""
    import time as time_module

    from obstore.store import LocalStore

    from empiroar.results.run_logs import _reader as reader_module

    harness = published_run_factory()
    output = tmp_path / "out"
    run_id = _terminal_repository(harness, output)
    payload = _big_log(output, run_id, prefix="a", count=1000)
    run = harness.open("3" * 32)

    class SlowStore:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def head(self, key: str) -> Any:
            return self.inner.head(key)

        def list(self, key: str) -> Any:
            return self.inner.list(key)

        def get_range(self, key: str, *, start: int, end: int) -> Any:
            time_module.sleep(0.3)
            return self.inner.get_range(key, start=start, end=end)

    def slow_reader(self: Any, location: Any) -> RunLogReader:
        return RunLogReader(
            location, store=SlowStore(LocalStore(prefix=(output / "logs")))
        )

    monkeypatch.setattr(runs_module.StepRun, "_open_reader", slow_reader)
    # The reduced budget stands in for a slow link against a 30 s budget.
    monkeypatch.setattr(reader_module, "REQUEST_BUDGET", 1.5)
    target = tmp_path / "partial.log"
    with pytest.warns(EmpiroarWarning):
        run.steps[0].download_logs(str(target))
    copied = target.read_bytes()
    assert len(copied) < len(payload)
    assert copied == payload[: len(copied)], "the received prefix stands"
    assert list(tmp_path.glob("*.tmp")) == []


def test_display_logs_does_not_render_the_stop_reason_as_a_log_line(
    published_run_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream's final item is the stop reason, never a log line."""
    harness = published_run_factory()
    output = tmp_path / "out"
    ids = _publish_plan(harness, output)
    _write_lines(output, ids["step-a"], ["hello"])
    rendered: list[str] = []

    class FakeHandle:
        def update(self, obj: object, **kwargs: Any) -> None:
            rendered.append(str(obj))

    def html_factory(obj: object) -> str:
        return str(obj)

    def fake_display(obj: object, **kwargs: Any) -> FakeHandle:
        rendered.append(str(obj))
        return FakeHandle()

    display_module = type(
        "Display",
        (),
        {"display": staticmethod(fake_display), "HTML": staticmethod(html_factory)},
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    from empiroar.workflows.logs import _notebook

    monkeypatch.setattr(_notebook, "_sleep", lambda seconds: None)
    monkeypatch.setattr(_notebook, "_monotonic", lambda: 0.0)
    run = harness.open("3" * 32)
    run.display_logs()
    final = rendered[-1]
    assert "stop reason" not in final
    assert "view stopped: complete" in final
    assert "[step-a] hello" in final


class _FakeNotebookStep:
    """Minimal StepRun stand-in with scripted ``get_log_status`` answers."""

    def __init__(
        self,
        key: str,
        location: RunLogLocation,
        statuses: list[LogStatus],
        *,
        terminal: bool = True,
    ) -> None:
        self.step_key = key
        self._location = location
        self._statuses = list(statuses)
        self._terminal = terminal

    def _require_log_location(self) -> RunLogLocation:
        return self._location

    def _is_step_terminal(self) -> bool:
        return self._terminal

    def _fresh_status(self) -> tuple[str, bool]:
        return "succeeded", self._terminal

    def get_log_status(self) -> LogStatus:
        if len(self._statuses) > 1:
            return self._statuses.pop(0)
        return self._statuses[0]


def _run_notebook_display(step: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Drive the notebook renderer with a fake IPython and return renders."""
    rendered: list[str] = []

    class FakeHandle:
        def update(self, obj: object, **kwargs: Any) -> None:
            rendered.append(str(obj))

    def html_factory(obj: object) -> str:
        return str(obj)

    def fake_display(obj: object, **kwargs: Any) -> FakeHandle:
        rendered.append(str(obj))
        return FakeHandle()

    display_module = type(
        "Display",
        (),
        {"display": staticmethod(fake_display), "HTML": staticmethod(html_factory)},
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    from empiroar.workflows.logs import _notebook

    monkeypatch.setattr(_notebook, "_sleep", lambda seconds: None)
    monkeypatch.setattr(_notebook, "_monotonic", lambda: 0.0)
    _notebook.display_logs([step], tail=200, follow=False)
    return rendered


def test_display_logs_refreshes_headers_from_one_status_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headers are rebuilt per update from one fresh probe, not frozen.

    Headers computed once at setup, with three probes per step, would report
    the stale pre-read availability in the final render.
    """
    location = RunLogLocation.from_uri("gs://b/logs/convert_run__wf.log")
    statuses = [
        LogStatus(LogAvailability.WAITING, location.final_uri, 0, "running", None),
        LogStatus(
            LogAvailability.COMPLETE, location.final_uri, 4096, "succeeded", None
        ),
    ]
    step = _FakeNotebookStep("step-a", location, statuses)

    # Keep the viewer offline: the stream's reads fail immediately, which
    # this test's header assertions do not depend on.
    class _DeniedReader:
        def __init__(self, location: Any, **kwargs: Any) -> None:
            self._uri = str(location.final_uri)

        def cursor(self, *, tail: int | None = None) -> Any:
            raise LogRetrievalError(self._uri, PermissionError("no"))

    monkeypatch.setattr(logs_module, "RunLogReader", _DeniedReader)
    rendered = _run_notebook_display(step, monkeypatch)
    final = rendered[-1]
    assert "complete 4096 bytes" in final, final[:400]
    assert "waiting 0 bytes" not in final


def test_display_logs_reports_the_true_terminal_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parts-only end renders ``parts only``, not ``complete``."""
    store = MemoryStore()
    store.put("logs/convert_run__wf-parts.log.d/part-000001.log", b"part-one\nmid\n")
    store.put("logs/convert_run__wf-parts.log.d/part-000002.log", b"unterminated")
    location = RunLogLocation.from_uri("gs://b/logs/convert_run__wf-parts.log")
    status = LogStatus(
        LogAvailability.PARTS_ONLY, location.final_uri, 21, "failed", None
    )
    step = _FakeNotebookStep("step-a", location, [status])

    # Keep the viewer offline: the parts read through the injected store
    # (the notebook builds its console steps without a store, so None is
    # overridden here rather than defaulted).
    def memory_reader(location: Any, **kwargs: Any) -> RunLogReader:
        kwargs["store"] = store
        return RunLogReader(location, **kwargs)

    monkeypatch.setattr(logs_module, "RunLogReader", memory_reader)
    rendered = _run_notebook_display(step, monkeypatch)
    final = rendered[-1]
    assert "view stopped: parts only" in final, final[-300:]
    assert "[step-a] part-one" in final
    assert "[step-a] unterminated" in final


def test_display_logs_reports_a_retrieval_error_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step whose status probe fails renders ``retrieval error``."""
    location = RunLogLocation.from_uri("gs://b/logs/convert_run__wf-denied.log")

    class DeniedStep(_FakeNotebookStep):
        def get_log_status(self) -> LogStatus:
            raise LogRetrievalError(str(location.final_uri), PermissionError("no"))

    step = DeniedStep("step-a", location, [])

    # Keep the viewer offline: the stream's reads fail immediately too.
    class _DeniedReader:
        def __init__(self, location: Any, **kwargs: Any) -> None:
            self._uri = str(location.final_uri)

        def cursor(self, *, tail: int | None = None) -> Any:
            raise LogRetrievalError(self._uri, PermissionError("no"))

    monkeypatch.setattr(logs_module, "RunLogReader", _DeniedReader)
    rendered = _run_notebook_display(step, monkeypatch)
    assert "view stopped: retrieval error" in rendered[-1]
