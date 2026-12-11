"""Warning categories empiroar raises, and the base every one of them shares.

Mirrors ``pydantic/warnings.py``: one module owning the categories, so a caller has
a single place to look and a single name to filter on.
"""

__all__ = ["EmpiroarWarning", "LogExportIncompleteWarning"]


class EmpiroarWarning(Warning):
    """Base class for every warning empiroar raises from Python.

    Exists so "quiet empiroar" is one expressible instruction rather than a list
    that goes stale as categories are added::

        warnings.filterwarnings("ignore", category=EmpiroarWarning)

    Subclasses :class:`Warning` **directly**, not :class:`UserWarning`: a blanket
    ``simplefilter("ignore", UserWarning)`` is routine in notebooks and chatty
    pipelines, and sweeping up empiroar's warnings as collateral is exactly what a
    dedicated base is meant to prevent. Python's default filters match no direct
    `Warning` subclass, so anything derived from this still shows once per call site.

    Not the home for the ``DeprecationWarning`` raised by the generated config-alias
    shims in ``pyo3-empiroar``: deprecation has standard, widely-filtered semantics
    that callers already reason about, and re-basing it would break those filters for
    no gain. This base is for categories empiroar invents.
    """


class LogExportIncompleteWarning(EmpiroarWarning):
    """A log export copied only a prefix of the log.

    Raised by :meth:`~empiroar.workflows.runs.StepRun.download_logs` when the
    read budget expired before the frozen end was reached: the written file
    holds the bytes received so far, and the log may have more. Design 5.4
    keeps the received prefix for a deadline (a failure would raise
    ``LogRetrievalError`` instead); the warning is the INCOMPLETE surface a
    plain file cannot carry. Silenced together with every empiroar warning
    by filtering on :class:`EmpiroarWarning`.
    """
