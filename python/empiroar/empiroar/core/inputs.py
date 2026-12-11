"""Input references: how a results reader stands in for a path on a tool config.

Chaining one run into the next tool needs an upstream run's output to appear
on a downstream config's input field. Rather than teaching every generated
config about the reader classes, the whole interchange is duck-typed through
one method — ``__empiroar_input__`` — returning the :class:`InputRef` record.
The native extension enforces the contract without importing anything: it
detects the method by ``getattr`` and reads the returned dict by key.

The contract, per annotated config field:

- a ``str`` argument is stored as the field value, exactly as before;
- any other argument must expose ``__empiroar_input__``; the method is called
  and must return a mapping carrying the five :class:`InputRef` keys with the
  types below — a missing key or a wrong-typed value is an invalid reference,
  a ``TypeError`` from the constructor (unknown extra keys are ignored, so
  the record can grow without breaking older extensions);
- the returned ``kind`` must name one of the field's accepted reader kinds;
  the wrong reader is a ``TypeError`` naming the field and the accepted set.

:class:`InputRef` is deliberately a plain ``TypedDict`` rather than a frozen
dataclass: the same record is what every generated config persists per field
as ``input_provenance``, so it must stay JSON-safe as returned, with no
object-to-dict conversion step on the way to ``to_dict()`` or run-state
persistence.

Forward compatibility — a run object as an input. A later change can give a
workflow run this protocol too: ``__empiroar_input__`` would raise
``ValueError`` unless the run succeeded and otherwise return
``self.get_results().__empiroar_input__()``, which already carries the
run's identity. Nothing on the extension side changes, because the
constructor's check is keyed on the returned ``kind`` rather than the
argument's type, and the record is a dict the delegate can return as-is.
The natural companion protocol — ``ProducesResults``, declaring
``get_results()`` and ``__empiroar_input__()`` — belongs in this module, kept
generic-only so it never needs to import a reader class or the workflows
executor. v1 keeps the path open: the stub unions are rendered by a single
generator function, so admitting a run type alongside the readers is a
one-function widening.
"""

from __future__ import annotations

from typing import Protocol, TypedDict, runtime_checkable


class InputRef(TypedDict):
    """What ``__empiroar_input__`` returns, and what a config records per field.

    Every key is required. ``None`` marks an identity the reader was not opened
    with: a bare-path open carries no run identity at all, which is the
    truthful record, not a missing one.

    Example:
        >>> ref: InputRef = {
        ...     "kind": "RoarDataset",
        ...     "path": "runs/convert-42/mini.roar",
        ...     "tool": "convert",
        ...     "run_id": "3f9c2a",
        ...     "workflow_run_id": None,
        ... }
    """

    kind: str  # reader class name, e.g. "RoarDataset"
    path: str  # path the downstream config stores (reader.output_path in v1)
    tool: str | None  # producing tool name (Tool.name), None from a bare path
    run_id: str | None  # native run id (RunHandle.run_id / step tool_config["run_id"])
    workflow_run_id: str | None  # workflows ToolRun.run_id, None outside workflows


@runtime_checkable
class SupportsEmpiroarInput(Protocol):
    """An object that can stand in for a path string on a config input field.

    ``isinstance`` against this protocol checks only that the method exists;
    whether its return is a valid reference with an accepted ``kind`` is the
    config constructor's runtime check (see the module docstring). The check
    staying duck-typed is what lets implementers outside the reader classes —
    a workflow run handle delegating to its reader, say — pass without any
    change on the extension side.

    Example:
        >>> def accepts(tool_input: str | SupportsEmpiroarInput) -> None: ...
        >>> accepts("/data/mini.roar")  # a plain path, as before
    """

    def __empiroar_input__(self) -> InputRef:
        """Report the input reference this object stands for.

        Returns:
            InputRef: the record whose ``path`` the calling config stores as
                its field value and whose keys it persists under
                ``input_provenance`` for the same field.
        """
        ...
