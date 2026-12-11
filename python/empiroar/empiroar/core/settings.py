"""Typed process settings: the inspectable snapshot and explicit selection.

This module is the Python wrapper around the hand-written PyO3
settings surface in ``empiroar.core._empiroar`` — outside the generated
``*Config`` projections. All resolution happens in the Rust resolver reached
through these bindings; there is deliberately no Python reimplementation of
the layering to drift from the CLI.

- :func:`inspect_process_settings` resolves one request (a selected
  ``settings_file`` path plus typed explicit fields, layered
  ``explicit > env > YAML > default`` against the captured environment) and
  returns the immutable :class:`ProcessSettings` view: every effective value
  and its source, including the ``"auto"`` BLAS policy and an unset log file.
  It is a pure query — no logger, Rayon pool, storage runtime, or BLAS policy
  is initialized, and it does not read the selection recorded by
  :func:`configure_process_settings` (the CLI
  ``empiroar --show-effective-settings`` flag is the same pure query from
  argv; :meth:`ProcessSettings.to_dict` renders its exact JSON).
- :func:`configure_process_settings` records the explicit process selection
  for the typed runs (``config.run()``, plus the two conditional-GWAS
  wrappers; validating the request first, so a bad input raises
  :class:`ProcessSettingsError` immediately) and returns the resolved view
  of what was recorded. The environment is captured once here, so a later
  ``os.environ`` change cannot leak into the recorded selection.
- Every typed run preflights the settings before launching cancellable
  work: the recorded selection when present, otherwise a lazily captured
  environment. Equivalent effective requests from different sources are
  idempotent; a request conflicting with the configuration already applied to
  the process fails there, by name, before any work — never a process exit.
- :func:`effective_python_log_level` is the query behind Python's
  ``get_logger``: the translated ``logging.level`` of the
  same request the preflight would resolve, as a pure per-call query with no
  resource initialization. ``empiroar.core.logs`` consumes it directly;
  module-level loggers created before a ``configure_process_settings`` call
  are updated immediately, except explicit per-logger overrides.

Usage::

    from empiroar.core.settings import configure_process_settings, inspect_process_settings

    snapshot = inspect_process_settings(threads=8)
    assert snapshot.runtime.threads.source == "explicit"

    configure_process_settings(settings_file="settings.yaml", log_level="debug")
    # the next typed run applies the recorded selection
"""

import os

# Explicit re-export aliases (`X as X`): this module's whole purpose is to be
# the typed public surface, so the names are imports-without-local-use by
# design. The redundant-alias form is the convention ruff and type checkers
# recognize as an intentional re-export (rather than an unused import).
from empiroar.core._empiroar import BlasSettings as BlasSettings
from empiroar.core._empiroar import LoggingSettings as LoggingSettings
from empiroar.core._empiroar import ProcessSettings as ProcessSettings
from empiroar.core._empiroar import ProcessSettingsError as ProcessSettingsError
from empiroar.core._empiroar import RuntimeSettings as RuntimeSettings
from empiroar.core._empiroar import SourcedValue as SourcedValue
from empiroar.core._empiroar import (
    configure_process_settings as configure_process_settings,
)
from empiroar.core._empiroar import (
    effective_python_log_level as effective_python_log_level,
)
from empiroar.core._empiroar import (
    inspect_process_settings as inspect_process_settings,
)


class Settings:
    """Legacy import-time convenience settings for the results accessors.

    Only the fields with an existing consumer live here. The process Python
    log level deliberately does not: the historical ``log_level`` attribute
    froze ``EMPIROAR_LOG_LEVEL`` at import time, which would disagree with
    the per-call resolution ``get_logger`` performs through the Rust resolver
    — the level lives only in the process snapshot (see
    :func:`effective_python_log_level`).

    ``EMPIROAR_VERBOSE`` and ``EMPIROAR_WARN_ON_SORTED_STREAMING`` keep their
    import-time read, with ``EMPIROAR_VERBOSE`` implying the streaming
    warning; their consumer is the results accessor's sorted-streaming
    warning (``empiroar.results.accessors.results``).
    """

    def __init__(self):
        self.verbose = os.getenv("EMPIROAR_VERBOSE", "false").lower() == "true"
        self.warn_on_sorted_streaming = (
            os.getenv("EMPIROAR_WARN_ON_SORTED_STREAMING", "false").lower() == "true"
            or self.verbose
        )


SETTINGS = Settings()
