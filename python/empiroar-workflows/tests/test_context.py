"""Plan ownership and context/recorder capability-boundary tests.

The executing plan must be immutable and detached: renaming or mutating any
source collection a caller handed to planning cannot change the plan's
commands or persisted configuration, command tokens become tuples, and only
JSON-compatible values are admitted. ToolExecutionStateRecorder is the
executor's only mutable-state seam: the configured state backend
initializes exactly one fresh repository per run, the writable repository stays
private to the recorder, and every domain transition method forwards exactly
one typed StepTransition. The execution-state factory assembles it alongside
a read-only ToolRunContext backed only by the repository's independent
``RunStateReader`` facade; neither capability owns the other, and the context
exposes no transition methods or object-graph route back to the repository.
The context derives its plan and metadata from that single reader -- the
read boundary carries no separately supplied plan and no public reader
escape hatch -- and the read-only load helper assembles the same
capability for an existing published run without any initialization or
scheduling.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, cast

import pytest

from empiroar.workflows import state as workflows_state
from empiroar.workflows.context import (
    ToolRunContext,
    ToolExecutionStateRecorder,
    create_tool_execution_state,
    load_tool_execution_context,
)
from empiroar.workflows.exceptions import (
    InvalidConfigurationError,
    InvalidToolExecutionPlanError,
)
from empiroar.workflows.model import (
    CancellationRequest,
    InvocationError,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    StepTransition,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
    freeze_json,
    is_json,
    own_plan,
    validate_execution_plan,
    validate_tool_command,
)
from empiroar.workflows.state import (
    InMemoryRunStateBackend,
    InMemoryRunStateRepository,
    JsonRunStateBackend,
    JsonRunStateRepository,
    RunStateRepository,
    TransitionNormalization,
)

T0 = datetime(2026, 9, 16, 14, 0, 0, tzinfo=timezone.utc)

#: The complete domain transition surface that belongs to the recorder alone.
_TRANSITION_METHOD_NAMES = (
    "mark_submitted",
    "mark_running",
    "record_result",
    "mark_cancelled",
    "mark_unknown",
)


@pytest.fixture(autouse=True)
def pinned_initialization_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the repository clock just before T0.

    The recorder methods record transitions at T0 and later; pinning the
    initialization clock keeps every transition timestamp at or after the
    queued timestamp, which the shared monotone-transition validator and the
    JSON implementation's coherent-timeline validation both require.
    """
    monkeypatch.setattr(workflows_state, "_utc_now", lambda: T0 - timedelta(minutes=1))


#: One valid executor-shaped run identity shared by the local fixtures; the
#: backends this suite exercises require exactly 32 lowercase hex characters.
_RUN_ID = "0" * 32


def make_plan(
    steps: tuple[str, ...] = ("step-a", "step-b"),
    env: Mapping[str, Any] | None = None,
    suspended: Any = "ok",
    output_path: str = "/data/results",
    run_id: str = _RUN_ID,
) -> ToolExecutionPlan:
    """Build one plan whose nested containers are plain mutable values.

    The containers deliberately carry mutable dicts/lists (and argv a list)
    so the ownership tests can mutate the sources after planning.
    """
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name="gwas",
        output_path=output_path,
        provenance=cast(
            Mapping[str, JSONValue],
            {
                "strategy": "gwas",
                "options": {"chroms_per_batch": 1, "axes": ["sample_set"]},
            },
        ),
        invoker_type="subprocess",
        invoker_config=cast(
            Mapping[str, JSONValue],
            {"executable": "empiroar", "tuning": {"retries": [0, 1]}},
        ),
        steps=tuple(
            PlannedStep(
                step_key=key,
                tool_config=cast(
                    Mapping[str, JSONValue],
                    {
                        "input": f"/data/{key}",
                        "inner": {"items": [1, 2, 3]},
                        "suspended": suspended,
                    },
                ),
                command=ToolCommand(
                    step_key=key,
                    argv=cast(
                        tuple[str, ...], ["empiroar", "gwas", f"--input=/data/{key}"]
                    ),
                    env=cast(Mapping[str, str], env or {"EMPIROAR_LOG_LEVEL": "INFO"}),
                ),
            )
            for key in steps
        ),
    )


class RecordingFactory:
    """State backend that counts initializations and retains repositories.

    ``repository_type`` is either an in-memory repository class (built
    path-free) or the JSON repository class (bound to
    ``<state_root>/<run_id>``), so the same seam drives both storage kinds
    the production backends wrap. ``calls`` records each initialized
    run id; the object graph is retained for capability-boundary
    assertions.
    """

    def __init__(
        self,
        repository_type: Callable[[], RunStateRepository],
        state_root: str | None = None,
    ) -> None:
        self.repository_type = repository_type
        self._state_root = state_root
        self.calls: list[str] = []
        self.repositories: list[RunStateRepository] = []

    def _build(self, plan: object) -> RunStateRepository:
        run_id = getattr(plan, "run_id")
        if self._state_root is not None:
            return JsonRunStateRepository(f"{self._state_root}/{run_id}")
        return self.repository_type()

    def initialize(self, plan: object) -> RunStateRepository:
        self.calls.append(getattr(plan, "run_id"))
        repository = self._build(plan)
        repository.initialize(plan)  # type: ignore[arg-type]
        self.repositories.append(repository)
        return repository

    def get_reader(self, run_id: str) -> RunStateRepository:
        raise FileNotFoundError(f"RecordingFactory exposes no registry for {run_id!r}")

    def list_run_ids(self) -> tuple[str, ...]:
        """The factory publishes through handed-out repositories only."""
        return ()

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """The factory keeps no registry to durably record requests into."""
        raise FileNotFoundError(
            f"RecordingFactory records no cancellation requests for {run_id!r}"
        )

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """No factory-coordinated run is ever awaiting cancellation."""
        return None


class RecordingRepository(InMemoryRunStateRepository):
    """In-memory repository that also records every accepted transition call."""

    def __init__(self) -> None:
        super().__init__()
        self.transitions: list[tuple[str, StepTransition]] = []

    def transition(self, step_key: str, transition: StepTransition) -> None:
        self.transitions.append((step_key, transition))
        super().transition(step_key, transition)


class SilentRepository(InMemoryRunStateRepository):
    """In-memory repository whose snapshot blows up when consulted."""

    def __init__(self) -> None:
        super().__init__()

    def snapshot(self) -> Any:  # type: ignore[override]
        raise AssertionError("storage must not be consulted")


class SingletonFactory:
    """Backend returning one already-initialized repository on every call.

    Re-initializing one repository violates the one-run-per-repository
    rule the recorder relies on, so ``initialize`` surfaces the
    repository's own RuntimeError.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.repository = InMemoryRunStateRepository()

    def initialize(self, plan: object) -> RunStateRepository:
        self.calls += 1
        self.repository.initialize(plan)  # type: ignore[arg-type]
        return self.repository

    def get_reader(self, run_id: str) -> RunStateRepository:
        raise FileNotFoundError(f"SingletonFactory exposes no registry for {run_id!r}")

    def list_run_ids(self) -> tuple[str, ...]:
        """The factory publishes through handed-out repositories only."""
        return ()

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """The factory keeps no registry to durably record requests into."""
        raise FileNotFoundError(
            f"SingletonFactory records no cancellation requests for {run_id!r}"
        )

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """No factory-coordinated run is ever awaiting cancellation."""
        return None


@pytest.fixture(
    params=[InMemoryRunStateRepository, JsonRunStateRepository],
    ids=["memory", "json"],
)
def repository_type(
    request: pytest.FixtureRequest,
) -> Callable[[], RunStateRepository]:
    return request.param


@pytest.fixture()
def recording_factory(
    repository_type: Callable[[], RunStateRepository], tmp_path: Path
) -> RecordingFactory:
    return RecordingFactory(repository_type, state_root=str(tmp_path / "state"))


@pytest.fixture()
def execution_state(
    recording_factory: RecordingFactory, tmp_path: Path
) -> tuple[ToolRunContext, ToolExecutionStateRecorder]:
    """Peer read and write capabilities from the initialization seam."""
    return create_tool_execution_state(
        plan=make_plan(),
        state_backend=recording_factory,
    )


@pytest.fixture()
def context(
    execution_state: tuple[ToolRunContext, ToolExecutionStateRecorder],
) -> ToolRunContext:
    """The read-only capability assembled for one execution."""
    return execution_state[0]


@pytest.fixture()
def recorder(
    execution_state: tuple[ToolRunContext, ToolExecutionStateRecorder],
) -> ToolExecutionStateRecorder:
    """The write capability assembled independently of the context."""
    return execution_state[1]


class TestPlanOwnership:
    def test_freeze_json_rejects_mutation_of_returned_containers(self) -> None:
        frozen = cast(Mapping[str, Any], freeze_json({"nested": {"items": [1, 2]}}))
        nested = cast(Mapping[str, Any], frozen["nested"])
        with pytest.raises(TypeError):
            nested["items"] = [9]  # type: ignore[index]
        with pytest.raises(TypeError):
            frozen["new"] = True  # type: ignore[index]

    def test_freeze_json_is_not_an_alias_of_the_source(self) -> None:
        source = cast(JSONValue, {"list": [1, 2], "dict": {"x": 1}})
        frozen = freeze_json(source)
        cast(Any, source)["list"].append(3)
        cast(Any, source)["dict"]["x"] = 99
        assert cast(Mapping[str, Any], frozen) == {
            "list": (1, 2),
            "dict": {"x": 1},
        }

    def test_own_plan_freezes_nested_config_and_env(self) -> None:
        plan = make_plan()
        owned = own_plan(plan)
        cast(Any, plan.provenance)["options"]["axes"].append("/spy")
        cast(Any, plan.steps[0].command.env)["SPY"] = "leak"
        options = cast(Any, owned.provenance)["options"]
        assert "/spy" not in options["axes"]
        assert "SPY" not in owned.steps[0].command.env
        with pytest.raises(TypeError):
            options["axes"] = ()  # type: ignore[index]

    def test_own_plan_converts_argv_lists_to_tuples(self) -> None:
        plan = make_plan()
        assert isinstance(plan.steps[0].command.argv, list)
        owned = own_plan(plan)
        assert isinstance(owned.steps[0].command.argv, tuple)
        # The source list is a separate mutable object; appending cannot
        # reach the owned plan.
        source_argv = plan.steps[0].command.argv
        source_argv.append("--injected")
        assert "--injected" not in owned.steps[0].command.argv

    def test_context_plan_survives_mutation_of_all_sources(
        self, tmp_path: Path
    ) -> None:
        plan = make_plan()
        factory = RecordingFactory(InMemoryRunStateRepository)
        context, _recorder = create_tool_execution_state(
            plan=plan,
            state_backend=factory,
        )
        # Mutate every original container after planning.
        object.__setattr__(plan, "steps", plan.steps[:1])
        cast(Any, plan.provenance)["options"]["chroms_per_batch"] = 99
        cast(Any, plan.steps[0].tool_config)["inner"]["items"].append(77)
        cast(Any, plan.steps[0].command.argv).append("--late")
        cast(Any, plan.steps[0].command.env)["EXTRA"] = "1"
        assert len(context.plan.steps) == 2
        assert context.plan.provenance["options"]["chroms_per_batch"] == 1
        assert context.snapshot().steps[0].command.argv[-1] != "--late"
        assert "EXTRA" not in context.snapshot().steps[0].command.env
        assert len(context.snapshot().steps) == 2

    def test_context_isolates_every_config_container_through_plan_and_snapshot(
        self, tmp_path: Path
    ) -> None:
        plan = make_plan()
        factory = RecordingFactory(InMemoryRunStateRepository)
        context, _recorder = create_tool_execution_state(
            plan=plan,
            state_backend=factory,
        )
        # Mutate every nested source container after creation: provenance,
        # invoker, and per-step tool configs.
        cast(Any, plan.provenance)["options"]["axes"].append("bogus-axis")
        cast(Any, plan.invoker_config)["tuning"]["retries"].append(9)
        cast(Any, plan.steps[0].tool_config)["inner"]["items"].append(4)
        for view in (context.plan, context.snapshot().plan):
            assert "bogus-axis" not in cast(Any, view.provenance)["options"]["axes"]
            assert cast(Any, view.provenance)["options"]["axes"] == ("sample_set",)
            assert cast(Any, view.invoker_config)["tuning"]["retries"] == (0, 1)
            assert cast(Any, view.steps[0].tool_config)["inner"]["items"] == (1, 2, 3)
            with pytest.raises(TypeError):
                cast(Any, view.provenance)["options"]["axes"] = ()
            with pytest.raises(TypeError):
                cast(Any, view.invoker_config)["tuning"]["retries"] = ()

    def test_plan_is_frozen_on_context(self) -> None:
        owned = own_plan(make_plan())
        with pytest.raises(FrozenInstanceError):
            owned.tool_name = "wgr"  # type: ignore[misc]

    def test_is_json_accepts_only_json_values(self) -> None:
        assert is_json({"a": [1, 2.5, True, None, "x"], "b": {"c": 3}})
        assert is_json("string") and is_json(3) and is_json(True) and is_json(None)
        assert not is_json({1, 2})
        assert not is_json(object())
        assert not is_json({1: "integer key"})
        assert not is_json(bytes(b"bytes"))

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_is_json_rejects_nonfinite_floats(self, value: float) -> None:
        assert not is_json(value)
        assert not is_json({"ratio": value})
        assert not is_json([1, value, ["nested"]])

    def test_plan_validation_rejects_nonfinite_config_values(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            plan = make_plan(suspended=value)
            with pytest.raises(ValueError):
                validate_execution_plan(plan)
            with pytest.raises(ValueError):
                own_plan(plan)

    def test_is_json_and_plan_validation_reject_cyclic_containers(self) -> None:
        items: list[Any] = ["seed"]
        items.append(items)
        assert not is_json(items)
        assert not is_json({"items": items})
        cyclic_mapping: dict[str, Any] = {}
        cyclic_mapping["self"] = cyclic_mapping
        assert not is_json(cyclic_mapping)
        plan = make_plan()
        object.__setattr__(
            plan.steps[0],
            "tool_config",
            cast(Mapping[str, JSONValue], {"cycle": items}),
        )
        with pytest.raises(ValueError):
            validate_execution_plan(plan)
        with pytest.raises(ValueError):
            own_plan(plan)


class TestPlanValidation:
    def test_incomplete_structural_plan_raises_plan_error(self) -> None:
        with pytest.raises(InvalidToolExecutionPlanError, match="run_id"):
            validate_execution_plan(object())  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "suspended",
        [
            {"not": "json", "set": {1, 2}},
            ["list-with-set", {3}],
        ],
        ids=["nested-set", "list-of-set"],
    )
    def test_non_json_values_rejected(self, suspended: Any) -> None:
        plan = make_plan(suspended=suspended)
        with pytest.raises(ValueError):
            validate_execution_plan(plan)
        with pytest.raises(ValueError):
            own_plan(plan)

    def test_non_string_env_values_rejected(self) -> None:
        plan = make_plan(env={"FLAG": "x", "COUNT": 3})
        with pytest.raises(ValueError):
            own_plan(plan)

    def test_non_string_argv_tokens_rejected(self) -> None:
        plan = make_plan()
        cast(Any, plan.steps[0].command.argv).append(3)
        with pytest.raises(ValueError):
            own_plan(plan)

    def test_empty_argv_rejected(self) -> None:
        plan = make_plan()
        object.__setattr__(plan.steps[0].command, "argv", [])
        with pytest.raises(InvalidToolExecutionPlanError) as raised:
            own_plan(plan)
        assert isinstance(raised.value.__cause__, InvalidConfigurationError)

    @pytest.mark.parametrize(
        "location",
        ["argv", "env-name", "env-value"],
        ids=["argv", "env-name", "env-value"],
    )
    def test_embedded_nul_is_rejected_during_plan_validation(
        self, location: str
    ) -> None:
        plan = make_plan()
        command = plan.steps[0].command
        if location == "argv":
            object.__setattr__(command, "argv", ("empiroar", "bad\x00token"))
        elif location == "env-name":
            object.__setattr__(command, "env", {"BAD\x00NAME": "value"})
        else:
            object.__setattr__(command, "env", {"NAME": "bad\x00value"})
        with pytest.raises(ValueError, match="NUL"):
            own_plan(plan)

    @pytest.mark.parametrize(
        "steps",
        [("dup", "dup"), ("", "step-b"), ()],
        ids=["duplicate-key", "empty-key", "no-steps"],
    )
    def test_step_key_and_coverage_validation(self, steps: tuple[str, ...]) -> None:
        plan = make_plan(steps=steps)
        with pytest.raises(ValueError):
            own_plan(plan)

    def test_command_step_key_must_match_planned_step(self) -> None:
        plan = make_plan()
        object.__setattr__(plan.steps[0].command, "step_key", "other-step")
        with pytest.raises(ValueError):
            own_plan(plan)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("run_id", ""),
            ("tool_name", ""),
            ("output_path", ""),
            ("invoker_type", ""),
        ],
        ids=["run-id", "tool-name", "output-path", "invoker-type"],
    )
    def test_identity_and_output_fields_must_be_non_empty(
        self, field: str, value: str
    ) -> None:
        plan = make_plan()
        object.__setattr__(plan, field, value)
        with pytest.raises(ValueError):
            own_plan(plan)

    @pytest.mark.parametrize(
        "tags_token",
        [
            ("--tags", "<generated runtime tags for a run>"),
            ("--tags", "run-2026,tag with spaces,eur"),
            ("--tags=<generated runtime tags>",),
        ],
        ids=[
            "single-tag-spaces",
            "one-of-several-tags-has-spaces",
            "equals-form-spaces",
        ],
    )
    def test_tags_with_spaces_are_rejected_during_plan_validation(
        self, tags_token: tuple[str, ...]
    ) -> None:
        plan = make_plan()
        object.__setattr__(
            plan.steps[0].command,
            "argv",
            ["empiroar", "gwas", *tags_token, "--output", "/data/results"],
        )
        with pytest.raises(InvalidToolExecutionPlanError, match="tags") as raised:
            own_plan(plan)
        assert isinstance(raised.value.__cause__, InvalidConfigurationError)


class TestTagsValidation:
    """``--tags`` values must stay single words across every transport.

    The generated CLI renders a tag list as one comma-joined value token, so
    a space inside any tag becomes a word boundary that shell-based
    invocation backends re-split; command validation rejects it before any
    side effects instead of surfacing as a remote shell failure.
    """

    @pytest.mark.parametrize(
        "argv_suffix",
        [
            ("--tags", "run 2026"),
            ("--tags", "ok,tag with spaces"),
            ("--tags=has space",),
            ("--tags", "one ok,two bad tag"),
            ("--tags", "first bad one", "--tags", "second bad one"),
            ("--description", "free-form text is allowed", "--tags", "bad tag"),
        ],
        ids=[
            "single-tag",
            "joined-list-member",
            "equals-form",
            "second-member",
            "repeated-flag",
            "surrounding-values-untouched",
        ],
    )
    def test_tags_with_spaces_are_rejected(self, argv_suffix: tuple[str, ...]) -> None:
        command = ToolCommand(
            step_key="step-a",
            argv=("empiroar", "gwas", *argv_suffix),
            env={},
        )
        with pytest.raises(InvalidConfigurationError, match="tags.*spaces"):
            validate_tool_command(command)

    @pytest.mark.parametrize(
        "value",
        ["run-2026", "eur,afr,global", ""],
        ids=["single", "joined-list", "empty"],
    )
    def test_tags_without_spaces_are_accepted(self, value: str) -> None:
        command = ToolCommand(
            step_key="step-a",
            argv=("empiroar", "gwas", "--tags", value),
            env={},
        )
        validate_tool_command(command)

    def test_dangling_tags_flag_without_value_is_skipped(self) -> None:
        command = ToolCommand(
            step_key="step-a",
            argv=("empiroar", "gwas", "--output", "/data/results", "--tags"),
            env={},
        )
        validate_tool_command(command)


class TestCapabilityBoundary:
    """The recorder mutates while its peer context only reads.

    The context is the user-facing read-only capability handed to scheduling
    surfaces. It must expose none of the domain transition methods, no path
    back to the writable repository through its object graph, and no creation
    path of its own; the recorder alone carries transition authority.
    """

    def test_context_exposes_no_domain_transition_methods(
        self, context: ToolRunContext
    ) -> None:
        exposed = {name for name in dir(context) if not name.startswith("__")}
        for name in _TRANSITION_METHOD_NAMES:
            assert not callable(getattr(context, name, None))
            assert name not in exposed

    def test_recorder_exposes_all_five_domain_transition_methods(
        self, recorder: ToolExecutionStateRecorder
    ) -> None:
        for name in _TRANSITION_METHOD_NAMES:
            assert callable(getattr(recorder, name))

    def test_capabilities_have_no_creation_path(
        self,
    ) -> None:
        assert not hasattr(ToolRunContext, "create")
        assert not hasattr(ToolExecutionStateRecorder, "create")
        assert callable(create_tool_execution_state)

    def test_factory_returns_peer_capabilities(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        assert isinstance(context, ToolRunContext)
        assert not isinstance(recorder, ToolRunContext)
        assert not hasattr(recorder, "context")

    def test_writable_repository_retained_only_by_the_recorder(
        self,
        recording_factory: RecordingFactory,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        repository = recording_factory.repositories[0]
        # Neither capability exposes the repository publicly.
        recorder_exposed = {name for name in dir(recorder) if not name.startswith("__")}
        context_exposed = {name for name in dir(context) if not name.startswith("__")}
        assert "repository" not in recorder_exposed
        assert "repository" not in context_exposed
        # The recorder alone retains it, privately.
        private = getattr(recorder, "_ToolExecutionStateRecorder__repository")
        assert private is repository
        # The context has no repository binding of any kind.
        for name in dir(context):
            if name.startswith("__") and not name.startswith("_"):
                continue
            value = getattr(context, name)
            if callable(value):
                continue
            assert value is not repository

    def test_context_object_graph_never_reaches_the_writable_repository(
        self,
        recording_factory: RecordingFactory,
        context: ToolRunContext,
    ) -> None:
        repository = recording_factory.repositories[0]
        # Walk the context's non-callable attribute bindings a few levels
        # deep: no binding may reach the writable repository or expose a
        # mutator surface.
        visited: list[object] = [context]
        for depth in range(4):
            for current in list(visited):
                for name in dir(current):
                    if not name.startswith("_") or name.startswith("__"):
                        continue
                    value = getattr(current, name)
                    if callable(value):
                        continue
                    assert value is not repository
                    assert not callable(getattr(value, "initialize", None))
                    assert not callable(getattr(value, "transition", None))
                    if depth < 3 and (
                        type(value).__module__.startswith("empiroar")
                        or isinstance(value, (dict, list, tuple))
                    ):
                        visited.append(value)


class TestExecutionStateCreation:
    def test_backend_initialized_once_with_the_owned_plan(
        self, recording_factory: RecordingFactory, tmp_path: Path
    ) -> None:
        create_tool_execution_state(
            plan=make_plan(),
            state_backend=recording_factory,
        )
        assert len(recording_factory.calls) == 1
        assert recording_factory.calls[0] == _RUN_ID
        repository = recording_factory.repositories[0]
        assert repository.snapshot().status is ToolRunStatus.QUEUED
        assert repository.snapshot().plan.run_id == _RUN_ID

    def test_persisted_plans_are_detached_from_their_sources(
        self, recording_factory: RecordingFactory, tmp_path: Path
    ) -> None:
        source = make_plan()
        create_tool_execution_state(
            plan=source,
            state_backend=recording_factory,
        )
        repository = recording_factory.repositories[0]
        cast(Any, source.provenance)["options"]["chroms_per_batch"] = 99
        assert (
            cast(Any, repository.snapshot().plan.provenance)["options"][
                "chroms_per_batch"
            ]
            == 1
        )

    def test_repository_initialized_exactly_once(
        self, recording_factory: RecordingFactory, tmp_path: Path
    ) -> None:
        create_tool_execution_state(
            plan=make_plan(),
            state_backend=recording_factory,
        )
        repository = recording_factory.repositories[0]
        assert repository.snapshot().status is ToolRunStatus.QUEUED
        create_tool_execution_state(
            plan=make_plan(run_id="1" * 32),
            state_backend=recording_factory,
        )
        assert len(recording_factory.repositories) == 2
        assert len(recording_factory.calls) == 2
        assert recording_factory.calls[1] == "1" * 32

    @pytest.mark.parametrize(
        "field,replacement",
        [
            ("plan", make_plan(steps=("other",))),
            ("run_id", "other-run"),
            ("tool_name", "wgr"),
        ],
        ids=["plan", "run-id", "tool-name"],
    )
    def test_context_metadata_is_read_only_and_repository_consistent(
        self,
        context: ToolRunContext,
        field: str,
        replacement: object,
    ) -> None:
        before = context.snapshot()
        with pytest.raises(AttributeError):
            setattr(context, field, replacement)
        assert context.snapshot() == before
        assert context.plan == before.plan
        assert context.run_id == before.plan.run_id
        assert context.tool_name == before.plan.tool_name

    def test_context_metadata_is_sourced_exclusively_from_the_reader_plan(
        self, recording_factory: RecordingFactory, context: ToolRunContext
    ) -> None:
        repository = recording_factory.repositories[0]
        # The context takes no separate plan: every piece of cached metadata
        # is the reader's initialized plan, the single authoritative source.
        assert context.plan == repository.snapshot().plan
        assert context.run_id == repository.snapshot().plan.run_id
        assert context.tool_name == repository.snapshot().plan.tool_name
        assert context.provenance is context.plan.provenance
        assert context.invoker_config is context.plan.invoker_config

    def test_context_exposes_no_reader_escape_hatch(
        self, context: ToolRunContext
    ) -> None:
        # The backing reader is a private composition detail: the context
        # offers no public reader accessor, only plan metadata and the
        # read surface (snapshot/step).
        assert not hasattr(ToolRunContext, "reader")
        exposed = {name for name in dir(context) if not name.startswith("__")}
        assert "reader" not in exposed
        for name in _TRANSITION_METHOD_NAMES:
            assert name not in exposed

    def test_constructor_captures_the_current_snapshot_without_refreshing(
        self,
    ) -> None:
        """Construction uses the reader's current snapshot; snapshot() refreshes.

        The two read semantics stay distinct: building a context over an
        already initialized reader performs exactly one snapshot read and no
        refresh, while every :meth:`ToolRunContext.snapshot` call is a
        fresh refresh-then-snapshot read.
        """

        class CountingFacade:
            def __init__(self, delegate: workflows_state.RunStateReader) -> None:
                self._delegate = delegate
                self.refresh_calls = 0
                self.snapshot_calls = 0

            def refresh(self) -> None:
                self.refresh_calls += 1
                self._delegate.refresh()

            def snapshot(self):
                self.snapshot_calls += 1
                return self._delegate.snapshot()

            def get_step(self, step_key: str):
                return self._delegate.get_step(step_key)

        repository = InMemoryRunStateRepository()
        repository.initialize(make_plan())
        facade = CountingFacade(repository.reader())
        context = ToolRunContext(reader=facade)
        assert context.plan == repository.snapshot().plan
        assert facade.refresh_calls == 0
        assert facade.snapshot_calls == 1
        context.snapshot()
        assert facade.refresh_calls == 1
        assert facade.snapshot_calls == 2

    def test_factory_retaining_initialized_singleton_rejected(
        self, tmp_path: Path
    ) -> None:
        factory = SingletonFactory()
        factory.repository.initialize(make_plan())
        with pytest.raises(RuntimeError):
            create_tool_execution_state(
                plan=make_plan(),
                state_backend=factory,
            )
        assert factory.calls == 1

    def test_invalid_plan_fails_before_factory_call(
        self, recording_factory: RecordingFactory
    ) -> None:
        plan = make_plan(suspended={"bad": {1, 2}})
        assert not recording_factory.calls
        with pytest.raises(ValueError):
            create_tool_execution_state(
                plan=plan,
                state_backend=recording_factory,
            )
        assert not recording_factory.calls


class TestReadOnlyReopening:
    """Read-only loading reassembles one context, never execution machinery.

    ``load_tool_execution_context`` wraps an existing published run in
    exactly the same read-only capability the creation seam assembles: no
    repository is initialized, no run ID reserved, no recorder created, no
    work submitted, and no in-process completion observer exists. Missing
    state keeps its established fail-closed error.
    """

    def _assert_read_only_surface(self, context: ToolRunContext) -> None:
        assert isinstance(context, ToolRunContext)
        exposed = {name for name in dir(context) if not name.startswith("__")}
        for name in _TRANSITION_METHOD_NAMES:
            assert name not in exposed
            assert not callable(getattr(context, name, None))
        assert "reader" not in exposed

    def test_load_reads_one_published_in_memory_run_read_only(self) -> None:
        backend = InMemoryRunStateBackend()
        repository = backend.initialize(make_plan())
        context = load_tool_execution_context(state_backend=backend, run_id=_RUN_ID)
        self._assert_read_only_surface(context)
        assert context.plan == repository.snapshot().plan
        repository.transition(
            "step-a",
            StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
        )
        assert context.step("step-a").status is InvocationStatus.SUBMITTED

    def test_load_reads_one_published_json_run_read_only(self, tmp_path: Path) -> None:
        backend = JsonRunStateBackend(str(tmp_path / "state"))
        repository = backend.initialize(make_plan())
        context = load_tool_execution_context(state_backend=backend, run_id=_RUN_ID)
        self._assert_read_only_surface(context)
        assert context.tool_name == "gwas"
        assert context.plan == repository.snapshot().plan
        repository.transition(
            "step-a",
            StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
        )
        assert context.snapshot().steps[0].status is InvocationStatus.SUBMITTED

    def test_load_absent_run_reserves_nothing_and_fails_closed(self) -> None:
        backend = InMemoryRunStateBackend()
        with pytest.raises(FileNotFoundError):
            load_tool_execution_context(state_backend=backend, run_id="f" * 32)
        # Nothing was unexpectedly published by the failed lookup.
        with pytest.raises(FileNotFoundError):
            backend.get_reader("f" * 32)


class TestContextReads:
    def test_properties_expose_configs_without_storage_calls(self) -> None:
        factory = RecordingFactory(SilentRepository)
        context, _recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        # The cached plan metadata is the exact owned plan value, served
        # without touching the (storage-raising) repository.
        assert context.provenance is context.plan.provenance
        assert context.invoker_config is context.plan.invoker_config
        assert context.provenance["strategy"] == "gwas"
        assert context.provenance["options"]["axes"] == ("sample_set",)
        assert context.invoker_config["executable"] == "empiroar"
        assert context.run_id == _RUN_ID
        assert context.tool_name == "gwas"

    def test_snapshot_and_step_delegate_to_repository(
        self, context: ToolRunContext
    ) -> None:
        assert context.snapshot().status is ToolRunStatus.QUEUED
        step = context.step("step-a")
        assert step.step_key == "step-a"
        assert step.status is InvocationStatus.QUEUED
        with pytest.raises(KeyError):
            context.step("unknown")

    def test_plan_metadata_matches_repository(self, context: ToolRunContext) -> None:
        snapshot = context.snapshot()
        assert snapshot.plan.run_id == context.plan.run_id
        assert snapshot.plan.tool_name == context.plan.tool_name


class TestRecorderTransitions:
    def test_mark_submitted_builds_exact_transition(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted(
            "step-a", backend_id="backend-1", process_id=42, timestamp=T0
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUBMITTED
        assert step.submitted_at == T0
        assert step.backend_id == "backend-1"
        assert step.process_id == 42
        assert step.running_at is None

    def test_mark_running_builds_exact_transition(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted(
            "step-a", backend_id="backend-1", process_id=42, timestamp=T0
        )
        recorder.mark_running(
            "step-a",
            backend_id="backend-1",
            process_id=42,
            timestamp=T0 + timedelta(seconds=1),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.RUNNING
        assert step.running_at == T0 + timedelta(seconds=1)

    def test_record_result_maps_invocation_evidence_to_transition(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted("step-a", backend_id="b1", process_id=7, timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.FAILED,
                backend_id="b1",
                exit_code=3,
                started_at=T0,
                finished_at=T0 + timedelta(seconds=2, milliseconds=500),
                stdout_location="/logs/out.log",
                stderr_location="/logs/err.log",
                error=InvocationError("NativeError", "bad input", errno=2),
            ),
            timestamp=T0 + timedelta(seconds=3),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.failed_at == T0 + timedelta(seconds=3)
        assert step.exit_code == 3
        assert step.termination_signal is None
        assert step.duration_seconds == pytest.approx(2.5)
        assert step.stdout_location == "/logs/out.log"
        assert step.stderr_location == "/logs/err.log"
        assert step.error == InvocationError("NativeError", "bad input", errno=2)
        assert step.process_id == 7

    def test_record_result_success_carries_exit_code(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted("step-a", backend_id="b1", process_id=7, timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                backend_id="b1",
                exit_code=0,
                finished_at=T0 + timedelta(seconds=1),
            ),
            timestamp=T0 + timedelta(seconds=2),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.exit_code == 0
        assert step.succeeded_at == T0 + timedelta(seconds=2)
        assert step.duration_seconds is None  # no started_at to pair

    def test_mark_cancelled_builds_exact_transition(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted("step-a", backend_id="b1", timestamp=T0)
        recorder.mark_cancelled(
            "step-a",
            backend_id="b1",
            termination_signal=15,
            timestamp=T0 + timedelta(seconds=4),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.CANCELLED
        assert step.cancelled_at == T0 + timedelta(seconds=4)
        assert step.termination_signal == 15

    def test_mark_unknown_builds_exact_transition(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        error = InvocationError("BackendLost", "cannot determine outcome")
        recorder.mark_unknown("step-a", backend_id="b1", error=error, timestamp=T0)
        step = context.step("step-a")
        assert step.status is InvocationStatus.UNKNOWN
        assert step.unknown_at == T0
        assert step.error == error

    def test_default_timestamps_are_current_timezone_aware_utc(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        before = datetime.now(timezone.utc)
        recorder.mark_unknown("step-a", timestamp=None)
        recorded = context.step("step-a").unknown_at
        after = datetime.now(timezone.utc)
        assert recorded is not None
        assert recorded.tzinfo is not None
        assert recorded.utcoffset() == timedelta(0)
        assert before <= recorded <= after

    def test_every_write_is_one_repository_transition(self, tmp_path: Path) -> None:
        factory = RecordingFactory(RecordingRepository)
        _context, recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        repository = cast(RecordingRepository, factory.repositories[0])
        recorder.mark_submitted("step-a", backend_id="b", timestamp=T0)
        recorder.mark_running("step-a", backend_id="b", process_id=9, timestamp=T0)
        recorder.mark_cancelled("step-a", timestamp=T0)
        assert len(repository.transitions) == 3
        first_key, first = repository.transitions[0]
        assert first_key == "step-a"
        assert first == StepTransition(
            status=InvocationStatus.SUBMITTED, timestamp=T0, backend_id="b"
        )
        second_key, second = repository.transitions[1]
        assert second_key == "step-a"
        assert second == StepTransition(
            status=InvocationStatus.RUNNING,
            timestamp=T0,
            backend_id="b",
            process_id=9,
        )
        assert repository.transitions[2][1] == StepTransition(
            status=InvocationStatus.CANCELLED, timestamp=T0
        )

    def test_repository_rejects_illegal_recorder_sequence(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        # queued -> running is not an allowed edge; the ValueError bubbles up.
        with pytest.raises(ValueError):
            recorder.mark_running("step-a", process_id=1, timestamp=T0)
        assert context.step("step-a").status is InvocationStatus.QUEUED

    def test_record_result_builds_exactly_one_full_transition(
        self, tmp_path: Path
    ) -> None:
        factory = RecordingFactory(RecordingRepository)
        _context, recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        recorder.mark_submitted("step-a", backend_id="b1", process_id=7, timestamp=T0)
        error = InvocationError("NativeError", "bad input", errno=2)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.FAILED,
                backend_id="b1",
                exit_code=3,
                started_at=T0,
                finished_at=T0 + timedelta(seconds=2, milliseconds=500),
                stdout_location="/logs/out.log",
                stderr_location="/logs/err.log",
                error=error,
            ),
            timestamp=T0 + timedelta(seconds=3),
        )
        repository = cast(RecordingRepository, factory.repositories[0])
        assert len(repository.transitions) == 2
        step_key, transition = repository.transitions[-1]
        assert step_key == "step-a"
        assert transition == StepTransition(
            status=InvocationStatus.FAILED,
            timestamp=T0 + timedelta(seconds=3),
            backend_id="b1",
            exit_code=3,
            duration_seconds=2.5,
            stdout_location="/logs/out.log",
            stderr_location="/logs/err.log",
            error=error,
            backend_started_at=T0,
            backend_finished_at=T0 + timedelta(seconds=2, milliseconds=500),
            backend_updated_at=None,
        )

    def test_mark_unknown_builds_exactly_one_full_transition(
        self, tmp_path: Path
    ) -> None:
        factory = RecordingFactory(RecordingRepository)
        _context, recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        error = InvocationError("BackendLost", "cannot determine outcome")
        recorder.mark_unknown("step-a", backend_id="b1", error=error, timestamp=T0)
        repository = cast(RecordingRepository, factory.repositories[0])
        assert len(repository.transitions) == 1
        step_key, transition = repository.transitions[0]
        assert step_key == "step-a"
        assert transition == StepTransition(
            status=InvocationStatus.UNKNOWN,
            timestamp=T0,
            backend_id="b1",
            error=error,
        )

    @pytest.mark.parametrize(
        "status",
        [InvocationStatus.QUEUED, InvocationStatus.SUBMITTED, InvocationStatus.RUNNING],
        ids=["queued", "submitted", "running"],
    )
    def test_record_result_rejects_non_terminal_result_before_mutation(
        self, tmp_path: Path, status: InvocationStatus
    ) -> None:
        factory = RecordingFactory(RecordingRepository)
        context, recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        with pytest.raises(ValueError):
            recorder.record_result(
                "step-a",
                InvocationResult(status=status, backend_id="backend"),
                timestamp=T0,
            )
        repository = cast(RecordingRepository, factory.repositories[0])
        assert repository.transitions == []
        assert context.step("step-a").status is InvocationStatus.QUEUED

    def test_record_result_rejects_non_invocation_result(
        self, recorder: ToolExecutionStateRecorder
    ) -> None:
        with pytest.raises(ValueError):
            recorder.record_result(
                "step-a",
                cast(Any, {"status": InvocationStatus.FAILED}),
            )

    def test_create_normalizes_output_path_through_upath(self, tmp_path: Path) -> None:
        context, _recorder = create_tool_execution_state(
            plan=make_plan(output_path="/data//results"),
            state_backend=RecordingFactory(InMemoryRunStateRepository),
        )
        assert context.plan.output_path == "/data/results"
        assert context.snapshot().plan.output_path == "/data/results"

    def test_uri_output_path_passes_through_protocol_aware(
        self, tmp_path: Path
    ) -> None:
        context, _recorder = create_tool_execution_state(
            plan=make_plan(output_path="s3://bucket/results"),
            state_backend=RecordingFactory(InMemoryRunStateRepository),
        )
        assert context.plan.output_path == "s3://bucket/results"

    def test_transition_log_locations_are_normalized(self, tmp_path: Path) -> None:
        factory = RecordingFactory(RecordingRepository)
        context, recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        recorder.mark_submitted("step-a", backend_id="b", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.FAILED,
                exit_code=1,
                stdout_location="/logs//out.log",
                stderr_location="s3://bucket/logs/err.log",
            ),
            timestamp=T0 + timedelta(seconds=1),
        )
        step = context.step("step-a")
        assert step.stdout_location == "/logs/out.log"
        assert step.stderr_location == "s3://bucket/logs/err.log"
        cancelled_context, cancelled_recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=RecordingFactory(RecordingRepository),
        )
        cancelled_recorder.mark_cancelled(
            "step-a",
            stdout_location="/logs//cancel-out.log",
            stderr_location="gs://bucket/logs/err.log",
            timestamp=T0 + timedelta(seconds=2),
        )
        cancelled = cancelled_context.step("step-a")
        assert cancelled.stdout_location == "/logs/cancel-out.log"
        assert cancelled.stderr_location == "gs://bucket/logs/err.log"
        unknown_context, unknown_recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=RecordingFactory(RecordingRepository),
        )
        unknown_recorder.mark_unknown(
            "step-a",
            error=InvocationError("Lost", "ambiguous"),
            stderr_location="/logs//unknown-err.log",
            timestamp=T0 + timedelta(seconds=3),
        )
        assert unknown_context.step("step-a").stderr_location == "/logs/unknown-err.log"

    def test_unsupported_location_scheme_rejected_before_mutation(
        self, tmp_path: Path
    ) -> None:
        factory = RecordingFactory(RecordingRepository)
        context, recorder = create_tool_execution_state(
            plan=make_plan(),
            state_backend=factory,
        )
        recorder.mark_submitted("step-a", backend_id="b", timestamp=T0)
        repository = cast(RecordingRepository, factory.repositories[0])
        baseline = list(repository.transitions)
        with pytest.raises(ValueError):
            recorder.record_result(
                "step-a",
                InvocationResult(
                    status=InvocationStatus.FAILED,
                    exit_code=1,
                    stdout_location="S3://bucket/logs/out.log",
                ),
                timestamp=T0 + timedelta(seconds=1),
            )
        assert list(repository.transitions) == baseline
        assert context.step("step-a").status is InvocationStatus.SUBMITTED


class TestTerminalTimestampSelection:
    """``record_result`` persists one observation timestamp (explicit ``timestamp``
    argument or recorder clock) plus independent backend timing evidence;
    duration derives only from a usable backend pair.
    """

    def test_explicit_timestamp_overrides_the_recorder_clock(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        backend_finished = T0 + timedelta(seconds=30)
        monkeypatch.setattr(
            ToolExecutionStateRecorder,
            "_now",
            lambda self: T0 + timedelta(seconds=120),
        )
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                finished_at=backend_finished,
            ),
            timestamp=T0 + timedelta(seconds=1),
        )
        step = context.step("step-a")
        assert step.succeeded_at == T0 + timedelta(seconds=1)
        assert step.backend_finished_at == backend_finished

    def test_recorder_clock_is_the_observation_when_backend_timing_exists(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        clock_time = T0 + timedelta(seconds=120)
        monkeypatch.setattr(ToolExecutionStateRecorder, "_now", lambda self: clock_time)
        backend_finished = T0 + timedelta(seconds=60)
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                finished_at=backend_finished,
            ),
        )
        step = context.step("step-a")
        # The backend time never becomes the observation time.
        assert step.succeeded_at == clock_time
        assert step.backend_finished_at == backend_finished

    def test_backend_updated_at_is_preserved_separately(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        updated = T0 - timedelta(seconds=300)
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                updated_at=updated,
            ),
            timestamp=T0,
        )
        step = context.step("step-a")
        assert step.backend_updated_at == updated
        assert step.backend_finished_at is None
        assert step.succeeded_at == T0

    def test_duration_derives_from_usable_backend_execution_pair(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                started_at=T0 + timedelta(seconds=30),
                finished_at=T0 + timedelta(seconds=90),
            ),
        )
        step = context.step("step-a")
        assert step.duration_seconds == 60.0

    def test_reversed_backend_pair_persists_both_and_leaves_duration_unavailable(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        start = T0 + timedelta(seconds=30)
        finish = T0 + timedelta(seconds=10)
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                started_at=start,
                finished_at=finish,
            ),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.backend_started_at == start
        assert step.backend_finished_at == finish
        assert step.duration_seconds is None

    def test_naive_backend_timestamps_are_dropped_without_failing_the_outcome(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(
            ToolExecutionStateRecorder,
            "_now",
            lambda self: T0 + timedelta(seconds=10),
        )
        recorder.mark_submitted("step-a", timestamp=T0)
        caplog.set_level("WARNING")
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                started_at=T0 + timedelta(seconds=1),
                finished_at=datetime(2026, 9, 16, 14, 0, 5),
                updated_at=datetime(2026, 9, 16, 14, 0, 6),
            ),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.backend_started_at == T0 + timedelta(seconds=1)
        assert step.backend_finished_at is None  # naive: unusable, omitted
        assert step.backend_updated_at is None  # naive: unusable, omitted
        warnings = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "backend_timing_invalid"
        ]
        assert len(warnings) == 2
        assert {record.field for record in warnings} == {
            "backend_finished_at",
            "backend_updated_at",
        }

    def test_non_utc_aware_backend_timestamps_are_normalized_to_utc(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
    ) -> None:
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                started_at=T0 + timedelta(seconds=30),
                finished_at=datetime(
                    2026, 9, 16, 16, 0, 40, tzinfo=timezone(timedelta(hours=2))
                ),
            ),
        )
        step = context.step("step-a")
        assert step.backend_finished_at == T0 + timedelta(seconds=40)
        assert step.backend_finished_at.tzinfo is not None
        assert step.backend_finished_at.utcoffset() == timedelta(0)
        assert step.duration_seconds == 10.0

    def test_backward_observation_proposal_is_normalized_by_the_repository(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.mark_running("step-a", timestamp=T0 + timedelta(seconds=10))
        caplog.set_level("WARNING")
        recorder.record_result(
            "step-a",
            InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0),
            timestamp=T0 + timedelta(seconds=5),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.running_at == T0 + timedelta(seconds=10)
        assert step.succeeded_at == step.running_at
        normalized = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "observation_timestamp_normalized"
        ]
        assert len(normalized) == 1
        assert normalized[0].field == "succeeded_at"
        assert normalized[0].proposed == (T0 + timedelta(seconds=5)).isoformat()
        assert normalized[0].effective == (T0 + timedelta(seconds=10)).isoformat()
        assert normalized[0].discrepancy_seconds == pytest.approx(5.0)

    def test_queued_step_cancellation_before_queued_at_is_normalized(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A queued step cancelled through ``mark_cancelled`` before its
        queued timestamp (an early shutdown after a backward clock
        adjustment) is normalized onto the queued floor."""
        caplog.set_level("WARNING")
        recorder.mark_cancelled(
            "step-a", termination_signal=15, timestamp=T0 - timedelta(minutes=5)
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.CANCELLED
        assert step.submitted_at is None
        assert step.cancelled_at == step.queued_at == T0 - timedelta(minutes=1)
        normalized = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "observation_timestamp_normalized"
        ]
        assert len(normalized) == 1
        assert normalized[0].field == "cancelled_at"

    def test_backward_backend_timing_never_triggers_observation_normalization(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Earlier backend evidence is just evidence: no warning beyond the
        step_transition itself, and the observation stays the recorder clock."""
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.mark_running("step-a", timestamp=T0 + timedelta(seconds=10))
        caplog.set_level("WARNING")
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                finished_at=T0 - timedelta(seconds=600),
            ),
            timestamp=T0 + timedelta(seconds=20),
        )
        step = context.step("step-a")
        assert step.succeeded_at == T0 + timedelta(seconds=20)
        assert step.backend_finished_at == T0 - timedelta(seconds=600)
        assert [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "observation_timestamp_normalized"
        ] == []
        assert [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "backend_timing_invalid"
        ] == []

    def test_offsetless_tzinfo_backend_timestamp_is_dropped_with_diagnostic(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A tzinfo whose ``utcoffset()`` returns ``None`` is naive by
        Python's own definition: the instant is unknowable, so the evidence
        is omitted with a diagnostic rather than guessed as host-local time.
        """

        class Offsetless(tzinfo):
            """A tzinfo that exposes no offset, like a placeholder zone."""

            def utcoffset(self, dt: datetime | None) -> timedelta | None:
                return None

            def dst(self, dt: datetime | None) -> timedelta | None:
                return None

            def tzname(self, dt: datetime | None) -> str | None:
                return None

        recorder.mark_submitted("step-a", timestamp=T0)
        caplog.set_level("WARNING")
        recorder.record_result(
            "step-a",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                finished_at=datetime(2026, 9, 16, 14, 0, 5, tzinfo=Offsetless()),
            ),
            timestamp=T0 + timedelta(seconds=1),
        )
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.backend_finished_at is None
        warnings = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "backend_timing_invalid"
        ]
        assert len(warnings) == 1
        assert warnings[0].field == "backend_finished_at"
        assert warnings[0].reason == "unusable backend timing omitted"
        assert warnings[0].proposed == "2026-09-16T14:00:05"


class _FailOnceTerminalRepository(InMemoryRunStateRepository):
    """In-memory repository failing the first terminal transition once.

    Models a JSON pre-replace write failure: one terminal write is refused
    and later writes behave normally, so a recorder retry after the failed
    write pins that the recorder's replay mirror did not advance past a
    transition the repository never accepted.
    """

    def __init__(self) -> None:
        super().__init__()
        self._armed = True

    def transition(
        self, step_key: str, transition: StepTransition
    ) -> TransitionNormalization | None:
        if self._armed and transition.status is InvocationStatus.SUCCEEDED:
            self._armed = False
            raise OSError("simulated pre-replace write failure")
        return super().transition(step_key, transition)


class TestRecorderReplayWithoutExplicitTimestamp:
    """A repeated no-timestamp recorder call is an exact replay.

    Executor call sites (including the interrupt-shutdown retry) repeat
    ``record_result``/``mark_*`` with no timestamp; the recorder resolves it through
    its applied-transition mirror, so an identical repeat re-passes the same raw
    transition and changed evidence stays a rejected changed repeat.
    """

    @staticmethod
    def _advancing_clock(
        monkeypatch: pytest.MonkeyPatch, base: datetime
    ) -> dict[str, int]:
        """Patch the recorder clock to advance 100s per read, counting reads."""
        reads = {"count": 0}

        def advancing(self: ToolExecutionStateRecorder) -> datetime:
            reads["count"] += 1
            # The first read returns base exactly; every later read advances,
            # so a repeat that wrongly consulted the clock would both observe
            # a new timestamp (a changed repeat the repository rejects) and
            # leave the read count above one.
            return base + timedelta(seconds=100 * (reads["count"] - 1))

        monkeypatch.setattr(ToolExecutionStateRecorder, "_now", advancing)
        return reads

    def test_record_result_repeat_without_timestamp_is_an_exact_replay(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        base = T0 + timedelta(seconds=30)
        reads = self._advancing_clock(monkeypatch, base)
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.mark_running("step-a", timestamp=T0 + timedelta(seconds=10))
        result = InvocationResult(
            status=InvocationStatus.SUCCEEDED,
            exit_code=0,
            started_at=T0 + timedelta(seconds=20),
            finished_at=T0 + timedelta(seconds=25),
        )
        recorder.record_result("step-a", result)
        recorder.record_result("step-a", result)
        step = context.step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.succeeded_at == base
        assert reads["count"] == 1

    @pytest.mark.parametrize(
        ("method", "evidence", "pre_submitted"),
        [
            pytest.param(
                "mark_submitted",
                {"backend_id": "backend-7", "process_id": 5500},
                False,
                id="submitted",
            ),
            pytest.param(
                "mark_running",
                {"backend_id": "backend-7", "process_id": 5500},
                True,
                id="running",
            ),
            pytest.param(
                "mark_cancelled", {"termination_signal": 15}, False, id="cancelled"
            ),
            pytest.param("mark_unknown", {}, False, id="unknown"),
        ],
    )
    def test_mark_repeats_without_timestamp_are_exact_replays(
        self,
        recorder: ToolExecutionStateRecorder,
        context: ToolRunContext,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        evidence: dict[str, Any],
        pre_submitted: bool,
    ) -> None:
        """Every recorder path shares the mirror probe: an identical
        no-timestamp repeat of any transition is its own exact replay."""
        reads = self._advancing_clock(monkeypatch, T0)
        if pre_submitted:
            recorder.mark_submitted("step-a", timestamp=T0)
        call = getattr(recorder, method)
        call("step-a", **evidence)
        call("step-a", **evidence)
        step = context.step("step-a")
        assert reads["count"] == 1
        assert step.status.value == method.removeprefix("mark_")

    def test_repeat_without_timestamp_with_changed_evidence_stays_rejected(
        self,
        recorder: ToolExecutionStateRecorder,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The mirror probe compares the whole transition: changed evidence
        is a changed repeat, not a replay, and remains an error."""
        self._advancing_clock(monkeypatch, T0)
        recorder.mark_cancelled("step-a", termination_signal=15)
        with pytest.raises(ValueError, match="repeating a transition requires"):
            recorder.mark_cancelled("step-a", termination_signal=9)

    def test_failed_terminal_write_leaves_the_recorder_mirror_unadvanced(
        self,
    ) -> None:
        """A repository write failure must not advance the recorder mirror.

        The retry of the very same (normalized) proposal is therefore
        applied as a fresh transition, never mistaken for an exact replay
        no-op, and the persisted observation keeps its normalized value.
        """
        repository = _FailOnceTerminalRepository()
        repository.initialize(make_plan())
        recorder = ToolExecutionStateRecorder(
            repository=repository, run_id=make_plan().run_id
        )
        recorder.mark_submitted("step-a", timestamp=T0)
        recorder.mark_running("step-a", timestamp=T0 + timedelta(seconds=10))
        result = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)
        proposal = T0 - timedelta(seconds=30)  # backward: normalized onto running
        with pytest.raises(OSError, match="simulated pre-replace write failure"):
            recorder.record_result("step-a", result, timestamp=proposal)
        recorder.record_result("step-a", result, timestamp=proposal)
        step = repository.get_step("step-a")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.succeeded_at == T0 + timedelta(seconds=10)
        # The retry is applied, so a later identical call is the exact replay
        # no-op, and it changes nothing.
        recorder.record_result("step-a", result, timestamp=proposal)
        assert repository.get_step("step-a") == step
