"""Structural checks shared by specs, sessions, and execution coordination."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from empiroar.workflows.invokers.interfaces import Invoker
    from empiroar.workflows.state import RunStateBackend


def _require_state_backend_surface(state_backend: RunStateBackend) -> None:
    """Validate one state backend's structural surface without nominal inheritance.

    ``list_run_ids`` is required alongside reservation and lookup because
    run discovery is a core session operation (``SessionContext.list_runs``)
    rather than an optional backend extra: a backend that cannot list its
    published runs would silently degrade the session surface built on it.
    The cancellation-request controls are required for the same reason:
    cooperative cancellation is a core run operation, and a backend that
    cannot record or expose requests would strand ``ToolRun.cancel`` and
    the coordinator's control poll with late partial failures, so it is
    rejected where the session and the coordinator are composed.
    """
    for name in (
        "initialize",
        "get_reader",
        "list_run_ids",
        "request_cancel",
        "get_cancel_request",
    ):
        if not callable(getattr(state_backend, name, None)):
            raise TypeError(f"state_backend must provide a callable {name} method")


def _require_invoker_surface(invoker: Invoker) -> None:
    """Validate one invoker's structural surface without nominal inheritance."""
    for name in ("submit", "poll", "result", "cancel", "to_config"):
        if not callable(getattr(invoker, name, None)):
            raise TypeError(f"invoker must provide a callable {name} method")
    executable = getattr(invoker, "executable", None)
    if not isinstance(executable, str) or not executable:
        raise TypeError(
            "invoker must provide a non-empty executable string "
            "property so commands can be built without consulting to_config()"
        )
