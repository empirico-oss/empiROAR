"""Shared immutable invocation, plan, transition, and snapshot values.

``empiroar.workflows.model`` is the domain layer of the workflows prototype.
It holds backend-neutral, immutable data plus the construction-time ownership
and validation of execution plans: the execution subpackage and state.py
import from here, and this module depends only on the shared exception type.
JSON codecs live in the state layer and explicitly thaw the read-only
in-memory form back to plain JSON objects and arrays.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from math import isfinite
from types import MappingProxyType
from typing import Any, Final, TypeAlias, cast

from empiroar.workflows.exceptions import (
    InvalidConfigurationError,
    InvalidToolExecutionPlanError,
)

# Recursive JSON-compatible value used by plan and snapshot containers. The
# alias stays quoted: a recursive old-style `TypeAlias` cannot be evaluated
# eagerly (the name does not exist yet on the right-hand side), and the lazy
# PEP 695 `type` statement would require the floor to reach 3.12.
JSONValue: TypeAlias = (
    "str | float | int | bool | None | list[JSONValue] | dict[str, JSONValue]"
)


class InvocationStatus(str, Enum):
    """Single-invocation status vocabulary"""

    QUEUED = "queued"
    SUBMITTED = "submitted"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


# Defined once so every consumer agrees on which statuses end a step. A step
# must not transition out of any of these.
TERMINAL_INVOCATION_STATUSES: frozenset[InvocationStatus] = frozenset(
    {
        InvocationStatus.SUCCEEDED,
        InvocationStatus.FAILED,
        InvocationStatus.CANCELLED,
        InvocationStatus.UNKNOWN,
    }
)


class ToolRunStatus(str, Enum):
    """Aggregate run status derived from step snapshots."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


TERMINAL_TOOL_RUN_STATUSES: frozenset[ToolRunStatus] = frozenset(
    {
        ToolRunStatus.SUCCEEDED,
        ToolRunStatus.FAILED,
        ToolRunStatus.CANCELLED,
        ToolRunStatus.UNKNOWN,
    }
)

#: Timestamp semantics of snapshots written by the current schema: every
#: status timestamp records when the workflow observed the status on its own
#: clock. Backend timing, when a backend supplies any, lives in the separate
#: ``backend_*_at`` evidence fields.
TIMESTAMP_SEMANTICS_OBSERVATION: Final[str] = "observation"

#: Timestamp semantics of legacy v2 snapshots: terminal timestamps may be
#: backend-supplied times (for example GCP Batch's ``update_time``) rather
#: than workflow observations, so the recorded timeline mixes the two clocks
#: and there is no reliable retrospective separation.
TIMESTAMP_SEMANTICS_LEGACY_MIXED: Final[str] = "legacy_mixed"


@dataclass(frozen=True, slots=True)
class CancellationRequest:
    """Durable record of one cooperative run-cancellation request.

    The value is control metadata, never terminal evidence: it records
    that cancellation was requested for a run at ``requested_at`` and
    whether the requester asked for forced cancellation. Only a
    coordinator that observes the request may translate it into step
    transitions, so a request on its own never mutates step status, the
    persisted plan, or aggregate status. Storage keeps the first
    request's timestamp and escalates ``force`` monotonically: repeats
    cannot rewrite the request time, and a recorded ``True`` is never
    weakened by a later ``False``.

    Args:
        requested_at: Timezone-aware UTC instant of the first request.
        force: Whether the requester asked for forced cancellation.
    """

    requested_at: datetime
    force: bool


@dataclass(frozen=True, slots=True)
class InvocationError:
    """Backend-neutral description of an ordinary invocation failure.

    ``type_name`` records the exception class so a non-Python backend can
    still report a familiar kind; ``errno`` is only set for OS-level errors.
    """

    type_name: str
    message: str
    errno: int | None = None


@dataclass(frozen=True, slots=True)
class ToolCommand:
    """Execution content derived from one tool config.

    ``argv`` is an owned immutable token tuple, never a shell command string;
    ``env`` holds explicit non-secret overrides, never an ambient snapshot.
    Both are persisted in run state by design, so they must never contain
    secrets; secret material belongs in the backend's identity (for example a
    GCP Batch service account) until a secret-reference API exists.
    """

    step_key: str
    argv: tuple[str, ...]
    env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class InvocationContext:
    """Coordinator-owned run identity handed to an invoker.

    ``run_id`` is the owning run's identity and the only value shared with
    invocation backends. Each backend derives its own locations from it: the
    GCP Cloud Batch backend derives GCP-safe job names and correlation
    labels, while ``SubprocessInvoker`` pairs it with its independently
    configured workspace root. The context deliberately carries no local
    state or workspace path, so it says nothing about where any backend
    executes or writes logs, and no backend can couple state storage to
    process workspaces.
    """

    run_id: str


@dataclass(frozen=True, slots=True)
class InvocationResult:
    """Terminal evidence reported by one backend.

    ``started_at``/``finished_at`` are backend execution timing where the
    backend can measure it; ``updated_at`` is the backend's own resource
    update time (for example GCP Batch's ``job.update_time``), not an execution
    finish measurement. All three are optional because not every backend
    knows each boundary. Log locations are strings the backend interprets:
    local file paths for ``SubprocessInvoker``, and GCP Cloud Logging
    console URLs or one ``gs://`` prefix for ``GcpBatchInvoker``.
    Unsupported evidence is ``None``.
    """

    status: InvocationStatus
    backend_id: str | None = None
    exit_code: int | None = None
    termination_signal: int | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    updated_at: datetime | None = None
    stdout_location: str | None = None
    stderr_location: str | None = None
    error: InvocationError | None = None


@dataclass(frozen=True, slots=True)
class PlannedStep:
    """One immutable, JSON-compatible execution fact for a single step."""

    step_key: str
    tool_config: Mapping[str, JSONValue]
    command: ToolCommand


@dataclass(frozen=True, slots=True)
class ToolExecutionPlan:
    """The complete batch plan, resolved before any state is initialized.

    The v2 schema drops the v1 plan-level ``base_tool_config`` and
    ``results_kind`` fields: each step's owned ``tool_config`` already
    carries its complete config, and tool identity (``tool_name``) is what
    readers dispatch on. ``provenance`` replaces the historical
    ``batcher_config`` and records how the steps were derived. It is
    logically optional, but persisted as a *required* mapping so the
    exact-key manifest contract stays unambiguous: ``{}`` for raw
    caller-supplied configs and ``{"strategy": ..., "options": ...}`` when a
    batching facade (the GWAS facade) produced the steps.
    """

    run_id: str
    tool_name: str
    output_path: str
    provenance: Mapping[str, JSONValue]
    invoker_type: str
    invoker_config: Mapping[str, JSONValue]
    steps: tuple[PlannedStep, ...]


@dataclass(frozen=True, slots=True)
class StepTransition:
    """One typed status destination with a stable timestamp and matching evidence.

    ``timestamp`` is the proposed workflow observation time (UTC). The
    ``backend_*_at`` fields carry backend-supplied timing evidence
    independently of that observation: they never determine transition
    ordering, so a backend timestamp that precedes the workflow timeline is
    recorded verbatim as evidence rather than rejected. Repository
    implementations accept only this domain operation; unrestricted status
    updates or storage-row writes are not part of the contract.
    """

    status: InvocationStatus
    timestamp: datetime
    backend_started_at: datetime | None = None
    backend_finished_at: datetime | None = None
    backend_updated_at: datetime | None = None
    backend_id: str | None = None
    process_id: int | None = None
    exit_code: int | None = None
    termination_signal: int | None = None
    duration_seconds: float | None = None
    stdout_location: str | None = None
    stderr_location: str | None = None
    error: InvocationError | None = None


@dataclass(frozen=True, slots=True)
class StepSnapshot:
    """Immutable current state of one planned step.

    Status timestamps replace an event sequence: a transition sets exactly its
    own timestamp and no other, and terminal timestamps are mutually
    exclusive. ``backend_*_at`` fields hold backend-supplied timing evidence,
    normalized to UTC at ingestion, alongside those workflow observation
    timestamps. ``timestamp_semantics`` describes what the status timestamps mean
    (``"observation"``, or ``"legacy_mixed"`` for historical v2 state whose terminal
    timestamps may be backend times); it is derived from the schema version at
    read time and never persisted.
    """

    run_id: str
    step_key: str
    tool_name: str
    status: InvocationStatus
    tool_config: Mapping[str, JSONValue]
    command: ToolCommand
    output_path: str
    queued_at: datetime
    backend_id: str | None = None
    process_id: int | None = None
    exit_code: int | None = None
    termination_signal: int | None = None
    duration_seconds: float | None = None
    stdout_location: str | None = None
    stderr_location: str | None = None
    error: InvocationError | None = None
    submitted_at: datetime | None = None
    running_at: datetime | None = None
    succeeded_at: datetime | None = None
    failed_at: datetime | None = None
    cancelled_at: datetime | None = None
    unknown_at: datetime | None = None
    backend_started_at: datetime | None = None
    backend_finished_at: datetime | None = None
    backend_updated_at: datetime | None = None
    timestamp_semantics: str = TIMESTAMP_SEMANTICS_OBSERVATION


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """Immutable aggregate view of one run: its plan plus current step states."""

    plan: ToolExecutionPlan
    status: ToolRunStatus
    steps: tuple[StepSnapshot, ...]


# ---------------------------------------------------------------------------
# Plan ownership and validation
# ---------------------------------------------------------------------------


def is_json(value: object) -> bool:
    """Return whether one value is canonical, nested JSON-compatible data.

    JSON objects require string keys; mappings, lists, and tuples are walked
    recursively. Non-finite floats (NaN and infinities), which strict JSON
    cannot represent, and cyclic containers, which no serialization can
    traverse, are rejected. This gates plan construction so persisted
    configuration can never contain a non-serializable alias, set,
    arbitrary object, non-finite number, or reference cycle.
    """
    return _is_json_value(value, set())


def _is_json_value(value: object, active: set[int]) -> bool:
    if isinstance(value, float) and not isfinite(value):
        return False
    if value is None or isinstance(value, (str, bool, int, float)):
        return True
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in active:
            return False  # cyclic container
        active.add(identity)
        try:
            return all(
                isinstance(key, str) and _is_json_value(item, active)
                for key, item in value.items()
            )
        finally:
            active.discard(identity)
    if isinstance(value, (list, tuple)):
        identity = id(value)
        if identity in active:
            return False  # cyclic container
        active.add(identity)
        try:
            return all(_is_json_value(item, active) for item in value)
        finally:
            active.discard(identity)
    return False


def freeze_json(value: object) -> Any:
    """Deep-copy one JSON-compatible value into its owned, read-only form.

    Dicts become MappingProxyType objects and lists/tuples become tuples, so
    frozen dataclass wrappers are the whole, not the only, immutability
    guarantee. The returned containers are JSON-equivalent but widen
    ``JSONValue``, hence the ``Any`` return; callers cast back to the
    ``Mapping[str, JSONValue]`` fields they target.
    """
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item) for item in value)
    return value


#: Coordinator-generated run identities are ``uuid.uuid4().hex`` values:
#: exactly 32 lowercase hexadecimal characters, nothing else.
_RUN_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def validate_run_id(run_id: object) -> str:
    """Return one validated 32-character lowercase hexadecimal run ID.

    This is the single identity rule shared by every coordinator-generated,
    ID-addressed surface: backend reservation, lookup, and listing,
    subprocess workspace derivation, and
    ``SessionContext.get_run``. Validating
    strictly here means a malformed identity can neither escape a
    configured storage root through an ID-derived path nor reach an
    invoker. Generic persisted-plan decoding deliberately does not use
    this rule; it validates each document's own shape instead.

    Args:
        run_id: The candidate run identifier. It must already be a string
            matching ``^[0-9a-f]{32}$``; no trimming, case folding, or
            coercion is applied to a provided value.

    Returns:
        The original string, unchanged, when it matches the executor shape.

    Raises:
        InvalidConfigurationError: If ``run_id`` is not a string of exactly
            32 lowercase hexadecimal characters.
    """
    if not isinstance(run_id, str) or _RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise InvalidConfigurationError(
            "run_id must be exactly 32 lowercase hexadecimal characters"
        )
    return run_id


def validate_execution_plan(plan: ToolExecutionPlan) -> None:
    """Validate one execution plan before it is owned or persisted.

    Every identity/output field is a non-empty string, every config is a
    string-keyed JSON object, steps are non-empty with unique non-empty
    keys, commands agree with their planned step on step_key, argv is a
    non-empty sequence of strings, and env maps strings to strings. Raises
    :class:`InvalidToolExecutionPlanError` for any violation.
    """
    for field in ("run_id", "tool_name", "output_path", "invoker_type"):
        value = getattr(plan, field, None)
        if not isinstance(value, str) or not value:
            raise InvalidToolExecutionPlanError(
                f"plan {field} must be a non-empty string"
            )
    for field in ("provenance", "invoker_config"):
        value = getattr(plan, field, None)
        if not isinstance(value, Mapping) or not is_json(value):
            raise InvalidToolExecutionPlanError(
                f"plan {field} must be a JSON object with string keys"
            )
    steps = getattr(plan, "steps", None)
    if not isinstance(steps, tuple) or not steps:
        raise InvalidToolExecutionPlanError("plan must contain at least one step")
    seen: set[str] = set()
    for step in steps:
        if not isinstance(step, PlannedStep):
            raise InvalidToolExecutionPlanError("every plan step must be a PlannedStep")
        key = step.step_key
        if not isinstance(key, str) or not key:
            raise InvalidToolExecutionPlanError(
                "plan step keys must be non-empty strings"
            )
        if key in seen:
            raise InvalidToolExecutionPlanError(f"duplicate plan step key {key!r}")
        seen.add(key)
        if not isinstance(step.tool_config, Mapping) or not is_json(step.tool_config):
            raise InvalidToolExecutionPlanError(
                f"step {key!r} tool_config must be a JSON object with string keys"
            )
        command = step.command
        if not isinstance(command, ToolCommand):
            raise InvalidToolExecutionPlanError(
                f"step {key!r} command must be a ToolCommand"
            )
        if command.step_key != key:
            raise InvalidToolExecutionPlanError(
                f"step {key!r} command records step key {command.step_key!r}"
            )
        try:
            validate_tool_command(command)
        except InvalidConfigurationError as error:
            raise InvalidToolExecutionPlanError(str(error)) from error


#: The flag token the generated CLI renders before a comma-joined tag list.
_TAGS_FLAG = "--tags"

#: The fused ``--tags=<value>`` form the renderer emits for hyphen-led values.
_TAGS_EQUALS_PREFIX = "--tags="


def _reject_tags_with_spaces(argv: Sequence[str]) -> None:
    """Reject ``--tags`` values containing spaces.

    The generated CLI renders every tag list as one comma-joined value
    token following ``--tags`` (or fused as ``--tags=<value>`` when the
    value starts with a hyphen), so a space inside any tag becomes a word
    boundary that shell-based invocation backends re-split; rejecting the
    value here surfaces the offending tag before any side effects instead
    of as a remote shell failure.
    """
    offenders: list[str] = []
    for index, token in enumerate(argv):
        if token == _TAGS_FLAG:
            if index + 1 == len(argv):
                continue
            value = argv[index + 1]
        elif token.startswith(_TAGS_EQUALS_PREFIX):
            value = token[len(_TAGS_EQUALS_PREFIX) :]
        else:
            continue
        offenders.extend(tag for tag in value.split(",") if " " in tag)
    if offenders:
        raise InvalidConfigurationError(
            "tags must not contain spaces: " + ", ".join(repr(tag) for tag in offenders)
        )


def validate_tool_command(command: ToolCommand) -> None:
    """Validate command content before filesystem or process side effects."""
    step_key = getattr(command, "step_key", None)
    if not isinstance(step_key, str) or not step_key:
        raise InvalidConfigurationError("command step_key must be a non-empty string")
    argv = getattr(command, "argv", None)
    if (
        not isinstance(argv, (tuple, list))
        or not argv
        or not all(isinstance(token, str) for token in argv)
    ):
        raise InvalidConfigurationError(
            "command argv must be a non-empty sequence of strings"
        )
    if any("\x00" in token for token in argv):
        raise InvalidConfigurationError(
            "command argv must not contain embedded NUL characters"
        )
    _reject_tags_with_spaces(argv)
    env = getattr(command, "env", None)
    if not isinstance(env, Mapping) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in env.items()
    ):
        raise InvalidConfigurationError("command env must map strings to strings")
    if any("\x00" in name or "\x00" in value for name, value in env.items()):
        raise InvalidConfigurationError(
            "command env names and values must not contain embedded NUL characters"
        )


def own_plan(plan: ToolExecutionPlan) -> ToolExecutionPlan:
    """Validate and return a detached, recursively frozen copy of one plan.

    Command tokens become tuples and every config/env container is deep
    copied into read-only form, so mutating any source collection after
    planning cannot change the owned plan's commands or persisted
    configuration.
    """
    validate_execution_plan(plan)
    return replace(
        plan,
        provenance=cast(Mapping[str, JSONValue], freeze_json(plan.provenance)),
        invoker_config=cast(Mapping[str, JSONValue], freeze_json(plan.invoker_config)),
        steps=tuple(
            replace(
                step,
                tool_config=cast(
                    Mapping[str, JSONValue], freeze_json(step.tool_config)
                ),
                command=ToolCommand(
                    step_key=step.command.step_key,
                    argv=tuple(step.command.argv),
                    env=cast(Mapping[str, str], freeze_json(step.command.env)),
                ),
            )
            for step in plan.steps
        ),
    )
