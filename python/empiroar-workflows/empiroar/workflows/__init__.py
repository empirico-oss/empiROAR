"""Session-scoped workflow surface for the ``empiroar.workflows`` package.

This initializer publishes the public session surface as the documented
entry point: :func:`~empiroar.workflows.session.get_session_context` and
:class:`~empiroar.workflows.session.SessionContext` for creating sessions,
the two built-in run-state backends a session persists through
(:class:`~empiroar.workflows.state.JsonRunStateBackend` and
:class:`~empiroar.workflows.state.InMemoryRunStateBackend`), and the
handle/spec values callers compose runs from
(:class:`~empiroar.workflows.tools.registry.ToolHandle` and
:class:`~empiroar.workflows.tools.registry.ToolRegistry`,
:class:`~empiroar.workflows.specs.ToolRunSpec`).

The log-observation errors and values share the flow: the workflow step
surfaces raise and report :class:`~empiroar.results.LogAvailability`,
:class:`~empiroar.results.LogStatus`,
:class:`~empiroar.results.exceptions.LogsUnavailableError`,
:class:`~empiroar.results.exceptions.LogRetrievalError` and
:class:`~empiroar.results.exceptions.LogExportError`, re-exported here from
``empiroar.results`` so callers import one package for run log handling.

This root surface is an explicit product requirement and therefore the
sanctioned exception to the package's ordinary no-re-export rule; every
other symbol is still imported from its concrete module.
``GcpBatchInvoker`` is re-exported lazily -- ``TYPE_CHECKING`` plus
module ``__getattr__``/``__dir__``, the proven pattern of
:mod:`empiroar.workflows.invokers` -- so ``import empiroar.workflows``
never imports the ``gc_batch`` package or any GCP SDK module; the
GCP client and its slow import chain load only when the invoker is
actually requested. No ``__all__`` is defined, per the repository
convention.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

from typing import TYPE_CHECKING, Any

# Assigned before the subpackage imports below: those imports reach
# ``empiroar.workflows.invokers.gcp.constants``, which reads this value during
# the package's own (still partial) initialization.
try:
    __version__ = _dist_version("empiroar-workflows")
except PackageNotFoundError:  # pragma: no cover - dev tree before install
    __version__ = "0.0.0"

from empiroar.results import LogAvailability as LogAvailability
from empiroar.results import LogExportError as LogExportError
from empiroar.results import LogRetrievalError as LogRetrievalError
from empiroar.results import LogStatus as LogStatus
from empiroar.results import LogsUnavailableError as LogsUnavailableError
from empiroar.workflows.session import SessionContext as SessionContext
from empiroar.workflows.session import get_session_context as get_session_context
from empiroar.workflows.specs import ToolRunSpec as ToolRunSpec
from empiroar.workflows.state import InMemoryRunStateBackend as InMemoryRunStateBackend
from empiroar.workflows.state import JsonRunStateBackend as JsonRunStateBackend
from empiroar.workflows.tools.registry import ToolHandle as ToolHandle
from empiroar.workflows.tools.registry import ToolRegistry as ToolRegistry

if TYPE_CHECKING:
    # Read by pyright/Pylance/mypy/jedi; never executed.
    # The redundant "as" alias marks this as an intentional re-export,
    # so pyright doesn't flag it with reportPrivateImportUsage.
    from empiroar.workflows.invokers.gcp.batch import (
        GcpBatchInvoker as GcpBatchInvoker,
    )

#: Lazy re-exports resolved by module ``__getattr__`` on first access: the
#: GCP backend pulls in the slow ``gc_batch``/GCP SDK import chain, so
#: it loads only when a caller actually requests the invoker (laziness here
#: is an import-cost optimization, not a dependency boundary -- the boundary
#: itself is enforced in ``invokers/gcp/batch.py``).
_LAZY = {
    "GcpBatchInvoker": "empiroar.workflows.invokers.gcp.batch",
}


def __getattr__(name: str) -> Any:
    """Lazily re-export ``GcpBatchInvoker`` on first attribute access.

    Follows the pattern proven in ``empiroar.workflows.invokers``: an
    unknown name raises ``AttributeError``; a lazy name imports its owning
    module, caches the value in this module's globals so ``__getattr__``
    runs once per name, and returns it.

    Args:
        name: The attribute being requested from this module.

    Returns:
        The lazily imported value for names in ``_LAZY``.

    Raises:
        AttributeError: For any name that is neither a module global nor a
            lazy re-export.
    """
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache so __getattr__ isn't called again for this name
    return value


def __dir__() -> list[str]:
    """Include the lazy re-export names in ``dir(empiroar.workflows)``."""
    return sorted([*globals(), *_LAZY])
