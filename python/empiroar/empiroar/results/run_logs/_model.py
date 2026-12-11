"""Run-log location, availability and status value types.

The reader-facing values for workflow log observation:

- :class:`RunLogLocation` — the frozen location value, resolved by the native
  writer rules (:func:`_ext.resolve_run_log_location`, so Python never
  re-derives naming) or built from an explicit override URI.
- :class:`LogAvailability` — the distinct states a log stream can report.
- :class:`LogStatus` — the per-step status ``get_log_status`` returns.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

import empiroar.core._empiroar as _ext


class LogAvailability(str, enum.Enum):
    """How far a step's run log can be read right now.

    The values are the lowercase members, so a member serializes directly
    into the export manifest and formatter strings without conversion.
    """

    WAITING = "waiting"
    STREAMING = "streaming"
    COMPLETE = "complete"
    PARTS_ONLY = "parts_only"
    NOT_PRODUCED = "not_produced"
    INCOMPLETE = "incomplete"
    DISABLED = "disabled"
    IDENTITY_UNAVAILABLE = "identity_unavailable"


@dataclass(frozen=True, slots=True)
class RunLogLocation:
    """Frozen run-log location for one tool run.

    Built from a generated config via :meth:`from_config` (the native
    resolver's dict — fields and semantics match the Rust writer rules), or
    from an explicit final-log URI via :meth:`from_uri` (the legacy override
    path). The URI fields are ``None`` when no ``run_id`` was recorded.

    Attributes:
        run_id: the canonical id naming the log; ``None`` when unset.
        disabled: the config's ``no_log`` flag.
        output_root: the directory that owns ``logs/``.
        final_uri: ``{output_root}/logs/{command}_run__{id}.log``.
        parts_prefix: ``{final_uri}.d/``, the segmented-upload prefix.
        is_cloud: whether ``final_uri`` lives in object storage.
    """

    run_id: str | None
    disabled: bool
    output_root: str
    final_uri: str | None
    parts_prefix: str | None
    is_cloud: bool

    @classmethod
    def from_config(cls, config: Any) -> RunLogLocation:
        """Resolve the location of a generated config through the native rules.

        Args:
            config: a generated config object (``GwasConfig``, ...). Its tool
                identity, ``run_id`` and ``no_log`` are read by the extension.

        Raises:
            ValueError: if the config's explicit ``run_id`` is invalid.
        """
        return cls(**_ext.resolve_run_log_location(config))  # type: ignore[arg-type]

    @classmethod
    def from_uri(cls, uri: str) -> RunLogLocation:
        """Build a location from an explicit final-log URI (override path).

        Only the final object's URI is known, so ``run_id`` is left ``None``
        and ``output_root`` is empty: readers use :attr:`logs_dir`. The parts
        prefix is the URI's ``.d/`` sibling, and ``is_cloud`` comes from the
        native scheme classification.

        Args:
            uri: a final-log URI (local path or ``gs://``/``s3://``).

        Raises:
            ValueError: if ``uri`` does not end in ``.log``.
        """
        if not uri.endswith(".log"):
            raise ValueError(f"run-log override must name a .log file: {uri!r}")
        spec = _ext.extract_filesystem_spec(uri)
        return cls(
            run_id=None,
            disabled=False,
            output_root="",
            final_uri=uri,
            parts_prefix=f"{uri}.d/",
            is_cloud=spec.scheme != _ext.Scheme.Local,
        )

    @property
    def logs_dir(self) -> str:
        """The directory that holds the log (``final_uri`` minus its last segment).

        The store root the reader builds on. Only valid when ``final_uri`` is
        set; a bare relative file name resolves to ``"."``.
        """
        assert self.final_uri is not None, "no log URI resolved"
        directory, _, _ = self.final_uri.rpartition("/")
        return directory or "."

    @property
    def object_name(self) -> str:
        """The final segment of ``final_uri`` (``{command}_run__{id}.log``)."""
        assert self.final_uri is not None, "no log URI resolved"
        return self.final_uri.rsplit("/", 1)[-1]


@dataclass(frozen=True, slots=True)
class LogStatus:
    """One step's run-log state at a point in time.

    Attributes:
        availability: the :class:`LogAvailability` state (which doubles as the
            export-manifest value).
        uri: the final-log URI, when an identity was resolved.
        bytes_available: bytes read so far (or readable, for a fresh status).
        step_status: the step's durable invocation status.
        detail: an extra note (a missing part number, a decode error, ...).
    """

    availability: LogAvailability
    uri: str | None
    bytes_available: int
    step_status: str | None
    detail: str | None
