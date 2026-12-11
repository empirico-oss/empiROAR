"""Session-scoped tool surface contracts for the workflows package.

These tests define the contract the session surface must satisfy:

- the required public-root imports and the session-context cache: equal
  durable backends share one factory-cached context, while direct
  ``SessionContext`` construction always creates an isolated one;
- the closed tool registry: one plain handle per generated tool identity,
  keyed by the same identities the closed results-reader table knows;
- invoker resolution precedence (explicit argument, then the spec's own
  invoker, then the tool default, then the session default, then the lazy
  local-subprocess fallback) and the spec's creation-time snapshot of the
  resolved default and state backend;
- the two PATH-controlled lazy-fallback behaviors: a session is fully
  usable on a machine without the ``empiroar`` binary, and the missing
  binary surfaces only when a run actually falls back to local execution;
- typed run discovery: ``list_runs`` lists the runs published on the
  session's backend in backend order and skips one published-but-corrupt
  run with a ``RuntimeWarning`` naming it, a typed ``get_run`` selector
  rejects a recorded identity mismatch, a run recording an unknown tool
  name stays inspectable and raises only from ``get_results``, and a known
  reader-less tool keeps returning ``None`` results;
- call-first GWAS batching: a batched spec executes only alone --
  directly it becomes one multi-step ``ToolRun`` carrying the split's
  steps, and every mixture (a batched spec plus any other entry, or two
  batched specs) is rejected before any state reservation or submission.

The fake invoker here is deliberately small and local to this module
(test modules must not import one another): it records submissions so each
test can observe *which* invoker resolved, without patching or counting
``SubprocessInvoker`` constructions. Scheduler behavior itself stays
pinned in ``tests/tool_executor/``.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from empiroar.core import ConvertConfig, GwasConfig
from empiroar.results.results import _TOOL_READERS

import empiroar.workflows.executors as executors_module
from empiroar.workflows import (
    InMemoryRunStateBackend,
    JsonRunStateBackend,
    SessionContext,
    get_session_context,
)
from empiroar.workflows.batching import Steps
import empiroar.workflows.session as session_module
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.placement import DefaultPoolStrategy
from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
)

#: Complete settings for one PLINK-to-ROAR convert, the smallest complete
#: generated config (the same shape the scheduler suite drives).
CONVERT_SETTINGS: dict[str, Any] = {
    "output": "/data/out/roar",
    "bed": "/data/cohort.bed",
    "bim": "/data/cohort.bim",
    "fam": "/data/cohort.fam",
    "threads": 1,
}

#: The bare-config step key every unbatched convert input normalizes to.
SINGLE_STEP_KEY = "convert-00000"

_SUCCEEDED = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)


@pytest.fixture(autouse=True)
def _instant_between_pass_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapse the coordinator's between-pass poll waits to zero time.

    The recording invoker answers every poll terminally, but a multi-step
    run at the default concurrency still pays the module's five-second
    between-pass interval once per step: the waits exercise no session
    contract under test, so the module ``_sleep`` seam is neutralized.
    """
    monkeypatch.setattr(executors_module, "_sleep", lambda seconds: None)


def convert_config(**overrides: Any) -> ConvertConfig:
    """One complete generated ``ConvertConfig`` for a PLINK-to-ROAR convert."""
    settings = dict(CONVERT_SETTINGS)
    settings.update(overrides)
    return ConvertConfig(**settings)


def session_plan(
    *,
    run_id: str,
    tool_name: str = "gwas",
    output_path: str = "/data/results",
) -> ToolExecutionPlan:
    """One minimal valid v2 plan for direct backend publication.

    The discovery tests need runs whose recorded identity is not what a
    session would execute (a reader-less tool, an unknown tool name), so
    the run is published straight through the backend instead of executing
    a generated config.
    """
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name=tool_name,
        output_path=output_path,
        provenance=cast(Mapping[str, JSONValue], {}),
        invoker_type="subprocess",
        invoker_config=cast(Mapping[str, JSONValue], {"executable": "empiroar"}),
        steps=(
            PlannedStep(
                step_key="step-a",
                tool_config=cast(Mapping[str, JSONValue], {"input": "/data/step-a"}),
                command=ToolCommand(
                    step_key="step-a",
                    argv=("empiroar", tool_name, "--input=/data/step-a"),
                    env=cast(Mapping[str, str], {"EMPIROAR_LOG_LEVEL": "INFO"}),
                ),
            ),
        ),
    )


class _FakeHandle:
    """Fake-invoker handle exposing only the executor-facing identity."""

    __slots__ = ("key",)

    def __init__(self, key: str) -> None:
        self.key = key

    @property
    def backend_id(self) -> str | None:
        return None

    @property
    def process_id(self) -> int | None:
        return None


class RecordingInvoker:
    """Minimal recording invoker whose every submitted step succeeds.

    A session-specific counterpart of the scripted ``FakeInvoker`` in
    ``tests/tool_executor/``: every submitted step reports ``SUCCEEDED``
    on its first poll and returns terminal evidence, which is all the
    session contracts need. Distinct instances carry distinct labels so a
    test can observe *which* invoker a call resolved -- only the resolved
    invoker ever records a submission.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self.submissions: list[ToolCommand] = []

    @property
    def executable(self) -> str:
        """One distinct executable string per label, for command building."""
        return f"fake-empiroar-{self._label}"

    def submit(self, command: ToolCommand, context: InvocationContext) -> _FakeHandle:
        self.submissions.append(command)
        return _FakeHandle(command.step_key)

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        return InvocationStatus.SUCCEEDED

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        return _SUCCEEDED

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        raise AssertionError("the session suite never drives cancellation")

    def to_config(self) -> Mapping[str, JSONValue]:
        return {"empiroar_binary": self.executable}


def _registry_handles(registry: Any) -> dict[str, Any]:
    """The registry's public attributes, by name.

    ``dir`` reaches class attributes, instance attributes, and slotted
    attributes alike, so the enumeration does not depend on how the closed
    registry stores its handles; every public entry must be a tool handle
    (itself callable), which is exactly the closed-surface contract under
    test.
    """
    handles: dict[str, Any] = {}
    for name in dir(registry):
        if name.startswith("_"):
            continue
        handles[name] = getattr(registry, name)
    return handles


# ---------------------------------------------------------------------------
# closed registry completeness
# ---------------------------------------------------------------------------


def test_registry_exposes_one_handle_per_generated_tool_identity() -> None:
    """The registry's handles cover exactly the results-reader tool identities.

    The closed name-to-reader table in ``empiroar.results.results`` is the
    non-codegen oracle for the generated tool set (the ast alignment test
    keeps it in lockstep with ``_empiroar.pyi``), so comparing the registry
    against it catches both a missing and an extra handle without any
    code generation. Each attribute name must be its tool's clap token with
    hyphens mapped to underscores -- the required Python spelling
    (``pca-project`` -> ``pca_project``), which together with the identity
    set makes the attribute-to-tool mapping a bijection.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    handles = _registry_handles(context.tools)

    tool_names = {handle.tool.name for handle in handles.values()}
    assert tool_names == set(_TOOL_READERS)
    for attribute, handle in handles.items():
        assert attribute == handle.tool.name.replace("-", "_"), (
            f"registry attribute {attribute!r} must be the Python spelling "
            f"of its tool {handle.tool.name!r}"
        )


def test_handle_call_creates_the_same_spec_the_deprecated_config_did(
    tmp_path: Path,
) -> None:
    """Calling a handle creates the spec ``.config(...)`` created, minus the warning.

    The callable handle is the supported spelling: the plain and batchable
    handles both construct specs identical (by their persisted
    ``to_dict()`` form) to the deprecated ``.config(...)`` path -- the
    batchable handle's spec still carries the batching model -- while
    ``.config(...)`` emits a ``DeprecationWarning`` naming the callable
    replacement before delegating to the same construction.
    """
    context = SessionContext(state_backend=JsonRunStateBackend(tmp_path))

    plain = context.tools.convert(**CONVERT_SETTINGS)
    batchable = context.tools.gwas(**GWAS_BATCHING_SETTINGS)

    with pytest.warns(DeprecationWarning, match="call the handle directly"):
        deprecated_plain = context.tools.convert.config(**CONVERT_SETTINGS)
    with pytest.warns(DeprecationWarning, match="call the handle directly"):
        deprecated_batchable = context.tools.gwas.config(**GWAS_BATCHING_SETTINGS)

    assert plain.to_dict() == deprecated_plain.to_dict()
    assert batchable.to_dict() == deprecated_batchable.to_dict()
    assert plain.tool.name == "convert"
    assert batchable.tool.name == "gwas"
    # The batchable callable keeps its fluent ``.batched(...)`` surface.
    assert hasattr(batchable, "batched")


# ---------------------------------------------------------------------------
# invoker resolution: precedence, snapshots, and mismatches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "winner",
    ["explicit", "spec", "tool", "session", "fallback"],
)
def test_invoker_resolution_follows_the_documented_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winner: str
) -> None:
    """One invoker resolves per execution, in the documented order.

    Explicit argument, then the spec's own invoker, then the tool default,
    then the session default, then the lazily constructed local
    ``SubprocessInvoker``. Every case populates the levels below its
    winner (so the winner has something to beat) and clears the levels
    above it with ``None``. The fallback case observes the bottom level
    through its only user-facing behavior: with no invoker anywhere and no
    ``empiroar`` binary on PATH, the deferred local construction raises
    the PATH error from the execution call itself.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    handle = context.tools.convert
    config = convert_config()
    invokers = {
        "explicit": RecordingInvoker("explicit"),
        "spec": RecordingInvoker("spec"),
        "tool": RecordingInvoker("tool"),
        "session": RecordingInvoker("session"),
    }

    # The spec input carries the level-2 invoker explicitly through
    # ``with_invoker`` and is created before any default is set, so only
    # the levels under test contribute.
    spec = handle(**CONVERT_SETTINGS).with_invoker(invokers["spec"])

    # Clear the levels above the winner with None; populate the ones below.
    if winner == "fallback":
        context.set_default_invoker(None)
    else:
        context.set_default_invoker(invokers["session"])
    if winner in ("explicit", "spec", "tool"):
        handle.set_default_invoker(invokers["tool"])
    else:
        handle.set_default_invoker(None)

    if winner == "fallback":
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(InvalidConfigurationError, match="PATH"):
            handle.run(config)
        return

    if winner == "explicit":
        run = handle.run(spec, invoker=invokers["explicit"])
    elif winner == "spec":
        run = handle.run(spec)
    else:
        run = handle.run(config)

    assert run.status is ToolRunStatus.SUCCEEDED
    for label, invoker in invokers.items():
        if label == winner:
            assert len(invoker.submissions) == 1, (
                f"the {label} invoker must have executed the run"
            )
        else:
            assert invoker.submissions == [], (
                f"the {label} invoker must not have executed the run"
            )


def test_spec_keeps_its_captured_tool_invoker_after_defaults_change() -> None:
    """A spec snapshots the tool-over-session default at creation, exactly once.

    Both levels are populated so this test catches a regression in the
    creation-time precedence itself: the tool default wins and stays captured
    after both defaults change.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    handle = context.tools.convert
    first_session = RecordingInvoker("first-session")
    first_tool = RecordingInvoker("first-tool")
    second_session = RecordingInvoker("second-session")
    second_tool = RecordingInvoker("second-tool")

    context.set_default_invoker(first_session)
    handle.set_default_invoker(first_tool)
    spec = handle(**CONVERT_SETTINGS)
    context.set_default_invoker(second_session)
    handle.set_default_invoker(second_tool)

    run = spec.run()
    assert run.status is ToolRunStatus.SUCCEEDED
    assert len(first_tool.submissions) == 1
    assert first_session.submissions == []
    assert second_tool.submissions == []
    assert second_session.submissions == []


def test_none_invoker_spec_and_handle_execution_deliberately_resolve_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``None`` snapshot is frozen for direct execution but empty to a handle.

    This distinction is authoritative for mixed handle input: after a spec is
    created with no default, direct ``spec.run()`` has no session reference and
    reaches the local fallback, while ``handle.run(spec)`` treats its ``None``
    as no contributed invoker and resolves the handle's current defaults.
    """
    monkeypatch.setenv("PATH", str(tmp_path))
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    handle = context.tools.convert
    spec = handle(**CONVERT_SETTINGS)
    later = RecordingInvoker("later")
    context.set_default_invoker(later)

    with pytest.raises(InvalidConfigurationError, match="PATH"):
        spec.run()

    run = handle.run(spec)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert len(later.submissions) == 1


def test_raw_handle_call_resolves_current_defaults_at_call_time() -> None:
    """A raw handle execution reads the defaults when it runs.

    The mirror of the spec snapshot: the handle itself stores no invoker,
    so two raw calls see whichever default is current when each executes.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    handle = context.tools.convert
    first = RecordingInvoker("first")
    second = RecordingInvoker("second")

    context.set_default_invoker(first)
    first_run = handle.run(convert_config())
    context.set_default_invoker(second)
    second_run = handle.run(convert_config())

    assert first_run.status is ToolRunStatus.SUCCEEDED
    assert second_run.status is ToolRunStatus.SUCCEEDED
    assert len(first.submissions) == 1
    assert len(second.submissions) == 1


def test_mixed_specs_with_distinct_invokers_require_an_explicit_invoker() -> None:
    """Two specs carrying different invokers are rejected unless overridden.

    One execution runs through exactly one invoker: distinct spec invokers
    with no explicit ``invoker=`` fail before any state or submission,
    while an explicit invoker always wins and skips the conflict check.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    handle = context.tools.convert
    left = RecordingInvoker("left")
    right = RecordingInvoker("right")

    first = handle(**CONVERT_SETTINGS).with_invoker(left)
    second = handle(**CONVERT_SETTINGS).with_invoker(right)

    with pytest.raises(ValueError, match="invoker"):
        handle.run([first, second])

    explicit = RecordingInvoker("explicit")
    run = handle.run([first, second], invoker=explicit)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [command.step_key for command in explicit.submissions] == [
        "convert-00000",
        "convert-00001",
    ]
    assert left.submissions == []
    assert right.submissions == []


def test_spec_from_a_different_state_backend_is_rejected() -> None:
    """A handle executes only specs snapshotted on its session's backend.

    Each direct ``SessionContext`` owns an isolated in-memory backend, so
    a spec created through another context carries a backend the handle's
    session cannot open; the mismatch fails before any state or
    submission.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    other = SessionContext(state_backend=InMemoryRunStateBackend())
    handle = context.tools.convert

    foreign = other.tools.convert(**CONVERT_SETTINGS)

    with pytest.raises(ValueError, match="backend"):
        handle.run(foreign)


@pytest.mark.parametrize("input_kind", ["raw-config", "spec"])
def test_handle_rejects_wrong_tool_input_before_submission(input_kind: str) -> None:
    """A wrong-tool raw config or spec cannot create mistyped run results."""
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    invoker = RecordingInvoker("unused")
    gwas_settings: dict[str, Any] = {
        "genetic_data": "/data/genetic.roar",
        "phenotype_data": "/data/phenotypes.parquet",
        "output": "/data/out/gwas",
        "phenotypes": ["height"],
        "sample_set": {"alpha": "/data/alpha.samples"},
        "target_chromosomes": ["chr1"],
        "write_mode": "error-if-exists",
    }
    wrong_input: object = GwasConfig(**gwas_settings)
    if input_kind == "spec":
        wrong_input = context.tools.gwas(**gwas_settings)

    with pytest.raises(ValueError, match="gwas|GwasConfig"):
        context.tools.convert.run(wrong_input, invoker=invoker)  # type: ignore[arg-type]

    assert invoker.submissions == []


def test_handle_preserves_caller_supplied_steps_keys_and_provenance() -> None:
    """The handle passes a facade-shaped ``Steps`` value through unchanged."""
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    invoker = RecordingInvoker("steps")
    steps = Steps(
        configs=(
            convert_config(bed="/data/chr1.bed"),
            convert_config(bed="/data/chr2.bed"),
        ),
        step_keys=("chromosome-1", "chromosome-2"),
        provenance={"strategy": "test-facade"},
    )

    run = context.tools.convert.run(steps, invoker=invoker)

    assert run.status is ToolRunStatus.SUCCEEDED
    assert tuple(step.step_key for step in run.steps) == steps.step_keys
    assert [command.step_key for command in invoker.submissions] == list(
        steps.step_keys
    )


# ---------------------------------------------------------------------------
# session cache: one factory context per backend value, none for direct ones
# ---------------------------------------------------------------------------


def test_get_session_context_shares_one_context_per_backend_value(
    tmp_path: Path,
) -> None:
    """Equal normalized JSON backends resolve to one cached context.

    Durable backend equality means "same storage location": two separately
    constructed ``JsonRunStateBackend`` values over one root share the
    factory-cached context, and therefore its default invoker.
    """
    state_dir = str(tmp_path / "state")
    first = get_session_context(state_backend=JsonRunStateBackend(state_dir=state_dir))
    second = get_session_context(state_backend=JsonRunStateBackend(state_dir=state_dir))

    assert first is second

    invoker = RecordingInvoker("shared")
    first.set_default_invoker(invoker)
    assert second.get_default_invoker() is invoker


def test_get_session_context_installs_the_invoker_as_the_session_default(
    tmp_path: Path,
) -> None:
    """``invoker`` goes through ``set_default_invoker`` on the cached context.

    A later call without an invoker returns the same context and must not
    clear the default; a later call with another invoker replaces it.
    """
    backend = JsonRunStateBackend(state_dir=str(tmp_path / "state"))
    first_invoker = RecordingInvoker("first")

    ctx = get_session_context(state_backend=backend, invoker=first_invoker)
    assert ctx.get_default_invoker() is first_invoker

    assert get_session_context(state_backend=backend) is ctx
    assert ctx.get_default_invoker() is first_invoker

    second_invoker = RecordingInvoker("second")
    assert get_session_context(state_backend=backend, invoker=second_invoker) is ctx
    assert ctx.get_default_invoker() is second_invoker


def test_get_session_context_invoker_executes_without_the_local_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run on a session built with ``invoker`` never falls back to ``PATH``."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    invoker = RecordingInvoker("factory")
    ctx = get_session_context(
        state_backend=JsonRunStateBackend(state_dir=str(tmp_path / "state")),
        invoker=invoker,
    )

    run = ctx.tools.convert.run(convert_config())

    assert run.status is ToolRunStatus.SUCCEEDED
    assert len(invoker.submissions) == 1


def test_get_session_context_rejects_in_memory_backend() -> None:
    with pytest.raises(TypeError, match="in-memory state_backend cannot be cached"):
        get_session_context(state_backend=InMemoryRunStateBackend())


def test_direct_session_context_bypasses_the_factory_cache(tmp_path: Path) -> None:
    """Direct construction always creates one isolated context.

    Only the factory caches: constructing ``SessionContext`` directly over
    the same backend value yields a different, independent context -- the
    isolation in-memory users rely on, because each in-memory backend is
    its own isolated store and a factory cache would keep its run state
    alive for the process lifetime.
    """
    backend = JsonRunStateBackend(state_dir=str(tmp_path / "state"))
    cached = get_session_context(state_backend=backend)
    direct = SessionContext(state_backend=backend)

    assert direct is not cached
    assert direct is not SessionContext(state_backend=backend)

    direct_default = RecordingInvoker("direct")
    cached_default = RecordingInvoker("cached")
    direct.set_default_invoker(direct_default)
    cached.set_default_invoker(cached_default)
    assert direct.get_default_invoker() is direct_default
    assert cached.get_default_invoker() is cached_default


# ---------------------------------------------------------------------------
# lazy local fallback: observable through PATH only
# ---------------------------------------------------------------------------


def test_session_surface_is_usable_without_a_local_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composition, planning, and fake-invoker execution need no binary.

    The user-facing lazy-fallback guarantee: creating a session, accessing
    handles, creating specs, and planning never resolve the local
    executable; a missing binary matters only when a run actually falls
    back to local execution (the next test). PATH points at an empty
    directory so ``shutil.which("empiroar")`` finds nothing, without
    patching or counting ``SubprocessInvoker`` constructions.
    """
    monkeypatch.setenv("PATH", str(tmp_path))
    context = SessionContext(state_backend=InMemoryRunStateBackend())

    handle = context.tools.convert
    spec = handle(**CONVERT_SETTINGS)
    planned = spec.planned_steps()
    assert planned.step_keys == (SINGLE_STEP_KEY,)

    explicit = RecordingInvoker("explicit")
    run = spec.run(invoker=explicit)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert len(explicit.submissions) == 1

    asynchronous = RecordingInvoker("asynchronous")
    submitted = spec.submit(invoker=asynchronous)
    assert submitted.poll_for_completion(poll_interval=0.01) is submitted
    assert submitted.status is ToolRunStatus.SUCCEEDED
    assert len(asynchronous.submissions) == 1

    default = RecordingInvoker("default")
    context.set_default_invoker(default)
    default_run = handle.run(convert_config())
    assert default_run.status is ToolRunStatus.SUCCEEDED
    assert len(default.submissions) == 1


def test_invoker_less_execution_falls_back_to_the_local_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no invoker anywhere, execution defers to the local fallback.

    The deferred ``SubprocessInvoker`` construction is what finally
    notices the missing binary, so the PATH error surfaces from the
    execution call itself -- the only place the fallback exists.
    """
    monkeypatch.setenv("PATH", str(tmp_path))
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    spec = context.tools.convert(**CONVERT_SETTINGS)

    with pytest.raises(InvalidConfigurationError, match="PATH"):
        spec.run()


# ---------------------------------------------------------------------------
# typed run discovery: get_run / list_runs over the session's backend
# ---------------------------------------------------------------------------


def test_list_runs_returns_the_runs_executed_in_the_session_in_backend_order() -> None:
    """Discovery lists exactly the runs published on this backend, in order.

    The backend is the sole discovery source (no session-local tracking
    list): ``list_runs`` observes the same runs the invocations published,
    in the backend's own order, a fresh discovery call finds runs executed
    later, and handle/string selectors filter that same snapshot.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    invoker = RecordingInvoker("listing")
    first = context.tools.convert.run(convert_config(), invoker=invoker)
    second = context.tools.convert.run(
        convert_config(output="/data/out/second"), invoker=invoker
    )

    group = context.list_runs()
    assert [run.run_id for run in group] == [first.run_id, second.run_id]
    assert group.get(first.run_id).status is ToolRunStatus.SUCCEEDED

    typed = context.list_runs(tool=context.tools.convert)
    assert [run.run_id for run in typed] == [first.run_id, second.run_id]
    with pytest.raises(KeyError):
        context.list_runs(tool="gwas").get(first.run_id)

    # A fresh discovery call observes runs executed after the first
    # snapshot; the earlier group's refresh never discovers them.
    third = context.tools.convert.run(
        convert_config(output="/data/out/third"), invoker=invoker
    )
    refreshed = context.list_runs()
    assert [run.run_id for run in refreshed] == [
        first.run_id,
        second.run_id,
        third.run_id,
    ]
    with pytest.raises(KeyError):
        group.refresh().get(third.run_id)


def test_typed_get_run_resolves_the_handle_and_rejects_identity_mismatches() -> None:
    """A handle selector supplies the tool identity and must match the record.

    The happy path loads the published run through the supplied handle's
    tool descriptor; a handle whose tool identity differs from the
    recorded ``tool_name`` fails with the established mismatch error
    before any results construction.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    executed = context.tools.convert.run(
        convert_config(), invoker=RecordingInvoker("typed")
    )

    typed = context.get_run(executed.run_id, tool=context.tools.convert)
    assert typed.run_id == executed.run_id
    assert typed.tool_name == "convert"
    assert typed.status is ToolRunStatus.SUCCEEDED

    with pytest.raises(ValueError, match="tool_name"):
        context.get_run(executed.run_id, tool=context.tools.gwas)


def test_list_runs_skips_a_corrupt_published_run_with_one_warning(
    tmp_path: Path,
) -> None:
    """A published-but-corrupt run is skipped, not fatal, and named in the warn.

    The run's ``run.json`` marker keeps it listed, but its state cannot be
    opened coherently, so discovery emits one ``RuntimeWarning`` carrying
    the run ID (asserted by category and ID, not full wording) and returns
    the remaining healthy runs.
    """
    root = tmp_path / "state"
    context = SessionContext(state_backend=JsonRunStateBackend(str(root)))
    invoker = RecordingInvoker("durable")
    healthy = context.tools.convert.run(convert_config(), invoker=invoker)
    broken = context.tools.convert.run(
        convert_config(output="/data/out/broken"), invoker=invoker
    )
    (root / broken.run_id / "steps" / f"{SINGLE_STEP_KEY}.json").write_text(
        "{corrupt", encoding="utf-8"
    )

    with pytest.warns(RuntimeWarning, match=broken.run_id):
        group = context.list_runs()

    assert [run.run_id for run in group] == [healthy.run_id]
    assert group.get(healthy.run_id).tool_name == "convert"
    # The corrupt run stays addressable and fail-closed through get_run.
    with pytest.raises(RuntimeError):
        context.get_run(broken.run_id)


def test_list_runs_lists_an_unknown_tool_run_that_fails_only_on_get_results(
    tmp_path: Path,
) -> None:
    """An unknown recorded tool name stays inspectable; results raise.

    Discovery must not hide a run whose ``tool_name`` is not a generated
    tool: the view projects status, steps, and plan metadata normally, no
    dynamic import is ever attempted, and only ``get_results`` raises,
    naming the recorded identity.
    """
    recorded = "empiroar.workflows.gcp_batch"
    run_id = "c" * 32
    backend = JsonRunStateBackend(str(tmp_path / "state"))
    backend.initialize(session_plan(run_id=run_id, tool_name=recorded))
    context = SessionContext(state_backend=backend)

    group = context.list_runs()
    assert [run.run_id for run in group] == [run_id]
    listed = group.get(run_id)
    assert listed.tool_name == recorded
    assert listed.status is ToolRunStatus.QUEUED
    assert [step.step_key for step in listed.steps] == ["step-a"]

    with pytest.raises(
        ValueError, match="no generated tool is registered for recorded tool_name"
    ):
        listed.get_results()
    assert recorded not in sys.modules


def test_get_run_reopens_a_reader_less_tool_with_none_results(
    tmp_path: Path,
) -> None:
    """A known reader-less identity reopens normally with ``None`` results.

    ``pca`` is one of the generated tools whose binding is ``R = None``:
    the loaded view projects the plan like any other run and
    ``get_results`` yields ``None`` -- the tool's own binding -- rather
    than a reader that does not exist, and it is never classified as an
    unknown tool.
    """
    run_id = "d" * 32
    backend = JsonRunStateBackend(str(tmp_path / "state"))
    backend.initialize(session_plan(run_id=run_id, tool_name="pca"))
    context = SessionContext(state_backend=backend)

    run = context.get_run(run_id)
    assert run.tool_name == "pca"
    assert run.status is ToolRunStatus.QUEUED
    assert run.output_path == "/data/results"
    assert run.get_results() is None
    assert run.get_results() is None  # stable across repeated opens


# ---------------------------------------------------------------------------
# call-first GWAS batching: one batched spec per execution
# ---------------------------------------------------------------------------

#: Complete settings for one batchable GWAS config: two explicit sample
#: sets, phenotypes, and chromosomes -- the three split axes, sized so the
#: ``chroms_per_batch=1`` split below yields four steps.
GWAS_BATCHING_SETTINGS: dict[str, Any] = {
    "genetic_data": "/data/genetic.roar",
    "phenotype_data": "/data/phenotypes.parquet",
    "output": "/data/out/gwas",
    "phenotypes": ["height", "bmi"],
    "sample_set": {
        "alpha": "/data/alpha.samples",
        "beta": "/data/beta.samples",
    },
    "target_chromosomes": ["1", "2"],
    "write_mode": "error-if-exists",
}


def test_a_batched_spec_executes_as_one_multi_step_run() -> None:
    """Executing one batched spec produces one multi-step ``ToolRun``.

    The sole-batched-spec execution path hands the spec's planned split to
    the coordinator unchanged: the returned run carries the split's four
    steps under the batcher's human-readable keys -- never the raw
    positional ``gwas-00000``-style index keys an unbatched spec schedules
    under -- and the resolved invoker sees exactly one submission per
    step. ``handle.run([spec])`` shares this code path, so it needs no
    separate test.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    invoker = RecordingInvoker("batched")
    spec = context.tools.gwas(**GWAS_BATCHING_SETTINGS).batched(chroms_per_batch=1)

    run = spec.run(invoker=invoker)

    assert run.status is ToolRunStatus.SUCCEEDED
    step_keys = [step.step_key for step in run.steps]
    # Two sample sets x one phenotype chunk x two single-chromosome steps.
    assert len(step_keys) == 4
    assert len(set(step_keys)) == 4
    assert all(key.startswith("gwas-sample-sets-") for key in step_keys)
    assert [command.step_key for command in invoker.submissions] == step_keys


def test_a_variant_qc_config_list_executes_as_one_multi_step_run() -> None:
    """A per-chromosome list of variant-qc specs is one run, one step each.

    variant-qc has no batching facade: the scatter is a caller-built list of
    configs sharing one output and ``append-skip-existing``, and each step's
    argv carries its own chromosome and every named sample set.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    invoker = RecordingInvoker("variant-qc")
    sample_sets = {"EUR": "/data/eur.samples", "AFR": "/data/afr.samples"}
    steps = [
        context.tools.variant_qc(
            "/data/genetic.roar",
            "/data/out/variant_qc",
            sample_set=sample_sets,
            chromosomes=[chrom],
            write_mode="append-skip-existing",
        )
        for chrom in ("chr21", "chr22")
    ]

    run = context.tools.variant_qc.run(steps, invoker=invoker)

    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.tool_name == "variant-qc"
    assert run.output_path == "/data/out/variant_qc"
    assert len(run.steps) == 2
    for command, chrom in zip(invoker.submissions, ("chr21", "chr22"), strict=True):
        argv = list(command.argv)
        assert argv[argv.index("--chromosomes") + 1] == chrom
        assert [
            argv[i + 1] for i, token in enumerate(argv) if token == "--sample-set"
        ] == [
            "AFR=/data/afr.samples",
            "EUR=/data/eur.samples",
        ]


@pytest.mark.parametrize("mixture", ["batched-plus-other", "two-batched"])
def test_a_batched_spec_rejects_every_mixture(mixture: str) -> None:
    """A batched spec executes only alone: every mixture is rejected.

    Pairing a batched spec with any other entry -- one unbatched spec of
    the same tool, or a second batched spec -- fails before any state
    reservation or submission, exactly like the other mixed-input rules of
    the session normalizer. A batched spec cannot be embedded in a
    caller-built ``Steps`` value (``Steps`` holds configs, not specs), so
    no third mixture exists to test.
    """
    state_backend = InMemoryRunStateBackend()
    context = SessionContext(state_backend=state_backend)
    handle = context.tools.gwas
    invoker = RecordingInvoker("unused")
    batched = handle(**GWAS_BATCHING_SETTINGS).batched(chroms_per_batch=1)

    if mixture == "batched-plus-other":
        entries: list[Any] = [batched, handle(**GWAS_BATCHING_SETTINGS)]
    else:
        entries = [
            batched,
            handle(**GWAS_BATCHING_SETTINGS).batched(chroms_per_batch=2),
        ]

    with pytest.raises(ValueError, match="batched"):
        handle.run(entries, invoker=invoker)

    assert state_backend.list_run_ids() == ()
    assert invoker.submissions == []


class TestPlacementStrategyOverride:
    """``run``/``submit`` accept an explicit placement strategy."""

    @staticmethod
    def _capture(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        captured: list[Any] = []

        def fake_execute(*_args: Any, **kwargs: Any) -> Any:
            captured.append(kwargs["placement_strategy"])
            return object()

        monkeypatch.setattr(session_module, "_execute_tool", fake_execute)
        return captured

    @pytest.mark.parametrize("method", ["run", "submit"])
    def test_explicit_strategy_reaches_the_executor(
        self, monkeypatch: pytest.MonkeyPatch, method: str
    ) -> None:
        captured = self._capture(monkeypatch)
        context = SessionContext(state_backend=InMemoryRunStateBackend())
        strategy = DefaultPoolStrategy()
        getattr(context.tools.gwas, method)(
            GwasConfig(**GWAS_BATCHING_SETTINGS), placement_strategy=strategy
        )
        assert captured == [strategy]

    @pytest.mark.parametrize("method", ["run", "submit"])
    def test_unset_strategy_keeps_the_handles_own_choice(
        self, monkeypatch: pytest.MonkeyPatch, method: str
    ) -> None:
        captured = self._capture(monkeypatch)
        context = SessionContext(state_backend=InMemoryRunStateBackend())
        getattr(context.tools.gwas, method)(GwasConfig(**GWAS_BATCHING_SETTINGS))
        assert len(captured) == 1
        assert isinstance(captured[0], DefaultPoolStrategy)

    def test_explicit_strategy_beats_the_batching_strategy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = self._capture(monkeypatch)
        context = SessionContext(state_backend=InMemoryRunStateBackend())
        handle = context.tools.gwas
        batched = handle(**GWAS_BATCHING_SETTINGS).batched(
            chroms_per_batch=1, fit_batch_to_instance=True
        )
        strategy = DefaultPoolStrategy()
        handle.run(batched, placement_strategy=strategy)
        assert captured == [strategy]
