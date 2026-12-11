"""Failures the simulation wrapper can raise.

Three distinct failures, because a caller reacts differently to each: the
extension rejected the configuration, the run itself failed, or the run succeeded
and returned something this package could not read. Collapsing them into one
exception would force every caller to string-match a message to tell "your
package and your extension are from different commits" apart from "your tree
sequence is not diploid".

The native module raises its own three types. They are translated here rather
than exported directly so that the exception a caller catches is defined in the
package they imported, and so the configuration document can travel on it.
"""

from __future__ import annotations


class SimulationError(Exception):
    """Base for every failure raised by ``empiroar.simulation``."""


class SimulationConfigError(SimulationError):
    """The extension rejected the configuration document.

    Almost always a version skew. The Rust config structs carry
    ``deny_unknown_fields``, so a key this package renamed, invented or dropped is
    refused by name rather than silently ignored -- which is the whole reason the
    boundary carries a document instead of positional arguments.

    ``config_json`` is the exact document that was rejected.
    """

    def __init__(self, message: str, *, config_json: str) -> None:
        super().__init__(message)
        self.config_json = config_json


class SimulationRunError(SimulationError):
    """The operation could not finish.

    Carries the Rust error verbatim: it is the only description of what went
    wrong that exists anywhere, and a wrapper that replaced it with a generic
    message would turn every failure into "the simulation failed".

    An operation that stops partway leaves a partial dataset that looks exactly
    like a complete one, so this is never raised for a run that also produced
    usable output.

    ``config_json`` is the exact document the operation was given, which is what
    makes a failure reproducible by hand.
    """

    def __init__(self, message: str, *, config_json: str) -> None:
        super().__init__(message)
        self.config_json = config_json


class SimulationResultError(SimulationError):
    """The operation succeeded but its result document was not the expected shape.

    Like :class:`SimulationConfigError` this is a version skew, caught in the
    other direction: a package parsing one shape of result struct against an
    extension built from a different commit. ``document`` keeps the raw text so
    the mismatch can be read rather than guessed at.

    It defaults to empty because the field-level checks that raise this are given
    one field, not the whole document; the invocation layer re-raises with the
    buffer attached once it knows the failure came from a run it made.
    """

    def __init__(self, message: str, *, document: str = "") -> None:
        super().__init__(message)
        self.document = document
