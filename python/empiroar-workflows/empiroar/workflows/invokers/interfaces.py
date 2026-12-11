"""Backend-neutral invocation protocols.

The workflows prototype talks to computation backends only through the
:class:`Invoker` protocol. This module imports nothing beyond standard-library
typing, pydantic, the shared exception type, and :mod:`empiroar.workflows.model`;
subprocess request types, remote-backend request types, and any other backend
machinery are private implementation details of whoever implements the
protocol, and the coordinator never constructs or dispatches on them. Importing
the shared protocols (or the local subprocess backend) therefore never
imports or initializes the ``gc_batch`` package or GCP SDK modules: those
stay confined to the planned GCP Batch backend in ``execution/batch.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    ToolCommand,
)

if TYPE_CHECKING:
    from typing import Self


class FrozenModel(BaseModel):
    """A Pydantic model that is immutable and hashable."""

    # ``model_config`` is the pydantic v2 config attribute; a plain
    # ``config = ConfigDict(...)`` class attribute is rejected outright by
    # pydantic >= 2.13's namespace inspection.
    model_config = ConfigDict(frozen=True, extra="forbid")


def _strict_invoker_config(
    config: Mapping[str, JSONValue],
    *,
    invoker_type: str,
    fields: frozenset[str],
    optional_fields: frozenset[str] = frozenset(),
) -> dict[str, JSONValue]:
    """Validate and copy one config mapping for strict reconstruction.

    This is the shared half of every concrete ``from_config`` contract: the
    input must be a mapping, carry the invoker's exact ``type``
    discriminator, and contain exactly the fields its ``to_config`` emits
    plus that discriminator. Unknown and missing fields are both rejected
    so a persisted config can never be silently reinterpreted with fields
    dropped or invented; the discriminator check keeps a config recorded
    by one built-in invoker from being decoded by another. Returns a
    detached copy the caller consumes, so the caller's mapping is never
    mutated and later caller mutations cannot race the reconstruction.

    Args:
        config: The persisted mapping to validate; any mapping of
            JSON-compatible values.
        invoker_type: The exact discriminator the concrete invoker emits
            (its class name); the config's ``"type"`` entry must equal it.
        fields: The exact non-discriminator field names the invoker's
            ``to_config`` always emits.
        optional_fields: Field names ``to_config`` emits only when the
            matching option is set; they may be absent but are never
            unknown.

    Returns:
        A detached ``dict`` copy of ``config``, validated against the
        expected shape.

    Raises:
        InvalidConfigurationError: If ``config`` is not a mapping, its
            ``"type"`` entry is missing or names another invoker, or its
            field set is missing expected fields or carries unknown ones.
    """
    if not isinstance(config, Mapping):
        raise InvalidConfigurationError(
            f"{invoker_type} config must be a mapping of JSON-compatible "
            f"values, got {type(config).__name__}"
        )
    stored: dict[str, JSONValue] = dict(config)
    recorded_type = stored.get("type")
    if recorded_type != invoker_type:
        raise InvalidConfigurationError(
            f"{invoker_type} config requires a 'type' discriminator of "
            f"{invoker_type!r}, got {recorded_type!r}"
        )
    expected = fields | {"type"}
    missing = sorted(expected - stored.keys())
    if missing:
        raise InvalidConfigurationError(
            f"{invoker_type} config is missing required fields: {missing}"
        )
    unknown = sorted(stored.keys() - expected - optional_fields)
    if unknown:
        raise InvalidConfigurationError(
            f"{invoker_type} config contains unknown fields: {unknown}"
        )
    return stored


@runtime_checkable
class InvocationHandle(Protocol):
    """Identify one invocation submitted through an invoker.

    Keep a handle with the invoker instance that returned it; pass it back to
    that same instance to check status, read its result, or cancel it.

    Usage:
        ``handle = invoker.submit(command, context)``

    Args:
        None. Backends create handles when ``submit`` is called.
    """

    @property
    def backend_id(self) -> str | None:
        """Return the backend's identifier for this invocation, when available.

        Returns:
            A backend job ID or ``None`` for local backends.
        """
        ...

    @property
    def process_id(self) -> int | None:
        """Return the local process ID, when the backend has one.

        Returns:
            The operating-system process ID or ``None`` for remote backends.
        """
        ...


@runtime_checkable
class Invoker(Protocol):
    """Define the operations a workflow backend must provide.

    Set an invoker as a session or tool default invoker (or pass one
    explicitly to a spec or handle execution call) to choose where its
    commands run. Each handle belongs to the instance that
    returned it; use that same instance for later status, result, and
    cancellation calls. Calls for different handles may occur concurrently,
    so implementations must support concurrent use across separate
    invocations.

    Usage:
        Built-in backends can be supplied directly as a session default::

            from empiroar.workflows import get_session_context
            from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker

            ctx = get_session_context()
            ctx.set_default_invoker(SubprocessInvoker())

        Implement this protocol to connect a custom execution backend.

    Args:
        None. Invokers are configured by their concrete constructors.
    """

    @property
    def executable(self) -> str:
        """Return the executable name or path used to build tool commands.

        Returns:
            A non-empty executable string.
        """
        ...

    def submit(
        self,
        command: ToolCommand,
        context: InvocationContext,
    ) -> InvocationHandle:
        """Start one command on this backend.

        Usage:
            ``handle = invoker.submit(command, context)``

        Args:
            command: Executable, arguments, environment, and step identity.
            context: The owning run's identity only — an
                :class:`~empiroar.workflows.model.InvocationContext` carries
                just ``run_id`` and no state or workspace paths; every
                location is derived and owned by this backend.

        Returns:
            A handle owned by this invoker instance.

        Raises:
            InvalidConfigurationError: If the command or context is invalid.
            Exception: If the backend cannot accept the invocation.
        """
        ...

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        """Check an invocation's current status.

        Usage:
            ``status = invoker.poll(handle)``

        Args:
            handle: A handle previously returned by this invoker.

        Returns:
            The latest known invocation status.

        Raises:
            ValueError: If the handle does not belong to this invoker.
            Exception: If the backend status cannot be read.
        """
        ...

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        """Read terminal details when an invocation has finished.

        Usage:
            ``result = invoker.result(handle)``

        Args:
            handle: A handle previously returned by this invoker.

        Returns:
            Terminal invocation details, or ``None`` while it is not terminal.

        Raises:
            ValueError: If the handle does not belong to this invoker.
            Exception: If terminal details cannot be read.
        """
        ...

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        """Request that an invocation stop.

        Usage:
            ``invoker.cancel(handle)``

        Args:
            handle: A handle previously returned by this invoker.
            force: Whether to use the backend's forceful cancellation behavior.

        Returns:
            None. Read terminal details with ``result`` after cancellation.

        Raises:
            ValueError: If the handle does not belong to this invoker.
            Exception: If the backend cannot complete the cancellation request.
        """
        ...

    def to_config(self) -> Mapping[str, JSONValue]:
        """Describe the non-secret settings for this backend.

        Returns:
            JSON-compatible settings suitable for recording with the run.
        """
        ...

    @classmethod
    def from_config(cls, config: Mapping[str, JSONValue]) -> Self:
        """Reconstruct one invoker from its persisted ``to_config()`` mapping.

        The strict inverse of ``to_config``: a config mapping is
        self-describing through a stable ``"type"`` discriminator -- the
        exact class name, e.g. ``"SubprocessInvoker"`` or
        ``"GcpBatchInvoker"`` -- because a standalone persisted config
        must name its own decoder even when no execution plan records the
        invoker type alongside it. Implementations verify that
        discriminator, accept exactly the fields their own ``to_config``
        emits (rejecting both missing and unknown fields), consume a
        *copied* mapping, and reconstruct through their public constructor
        so ordinary construction validation -- including any eager
        machine-local checks -- runs again on the recorded values.

        Usage:
            ``invoker = SubprocessInvoker.from_config(recorded_config)``

        Args:
            config: The mapping a previous ``to_config()`` call recorded;
                copied, never mutated.

        Returns:
            A newly constructed invoker of ``cls`` whose own
            ``to_config()`` reproduces the input mapping exactly.

        Raises:
            InvalidConfigurationError: If the ``"type"`` discriminator is
                missing or names another invoker, a field is missing or
                unknown, or a recorded value fails construction
                validation.
        """
        ...
