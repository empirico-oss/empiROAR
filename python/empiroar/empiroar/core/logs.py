"""Structured logging helpers for empiroar Python code.

The process-wide Python level is resolved per call from the process settings
snapshot: explicit process selection
(:func:`empiroar.core.settings.configure_process_settings`)
> ``EMPIROAR_LOG_LEVEL`` > the selected YAML document's
``logging.level`` > ``INFO``. Resolution happens in the Rust resolver
(the single owner of the layering, shared with the CLI and the typed runs'
preflight — ``config.run()``) and initializes no native resource, so
module-level ``get_logger`` calls at import time configure nothing but the
logger itself. The per-call ``log_level`` argument of :func:`get_logger`
stays an override that skips the snapshot entirely. Both languages consume the
same process level; removed logging environment aliases are ignored.
"""

from __future__ import annotations

import logging
import sys
from typing import Final
from weakref import WeakKeyDictionary

import empiroar.core._empiroar as _ext

_EMPIROAR_LOG_LEVEL_ENV: Final[str] = "EMPIROAR_LOG_LEVEL"
_DEFAULT_LOGGER_NAME: Final[str] = "empiroar"

# OFF disables only the managed logger, never Python's global logging state.
_OFF: Final[int] = logging.CRITICAL + 1
_LEVELS_BY_SPELLING: Final[dict[str, int]] = {
    "OFF": _OFF,
    "TRACE": logging.DEBUG,
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARN,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.FATAL,
    "NOTSET": logging.NOTSET,
}

# Remember the last applied level so direct logger.setLevel overrides are
# respected too. Explicit per-logger choices must survive process refreshes.
_PROCESS_LOGGERS: WeakKeyDictionary[logging.Logger, int] = WeakKeyDictionary()

_STANDARD_LOG_RECORD_ATTRS: Final[frozenset[str]] = frozenset(
    logging.makeLogRecord({}).__dict__
) | {
    "message",
    "asctime",
}


def _render_extra_value(value: object) -> str:
    """Render an extra log attribute so dumps stay stable and readable."""
    if isinstance(value, str):
        return value
    return repr(value)


class _ExtraFormatter(logging.Formatter):
    """A formatter that adds extra attributes to the log record."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        extras = " ".join(
            f"{key}={_render_extra_value(record.__dict__[key])}"
            for key in sorted(record.__dict__)
            if key not in _STANDARD_LOG_RECORD_ATTRS
        )
        if not extras:
            return rendered
        return f"{rendered} | {extras}"


def _parse_log_level(raw: str) -> int:
    normalized = raw.strip().upper()
    if normalized in _LEVELS_BY_SPELLING:
        return _LEVELS_BY_SPELLING[normalized]
    msg = (
        f"Invalid {_EMPIROAR_LOG_LEVEL_ENV}={raw!r}; "
        f"expected a logging level name such as DEBUG, INFO, WARNING, ERROR, or CRITICAL"
    )
    raise ValueError(msg)


def _snapshot_python_level() -> int:
    """Resolve the process snapshot's ``logging.level`` for Python.

    Queries the Rust resolver with the recorded process selection when one
    exists, otherwise the environment captured at this call (so later calls
    see configuration changes; nothing is frozen at import). Initializes no
    native resource, so this is safe to call at import time.

    An invalid ``EMPIROAR_LOG_LEVEL`` surfaces as the ``ValueError``
    ``get_logger`` has always raised; other resolution failures raise the
    settings surface's named ``ProcessSettingsError``.
    """
    spelling = _ext.effective_python_log_level()
    try:
        return _LEVELS_BY_SPELLING[spelling]
    except KeyError:
        # Unreachable while the mirror above matches the resolver's closed
        # set; guarded so a resolver change surfaces as a clear level error
        # instead of a silently wrong logger level.
        msg = (
            f"Invalid process logging.level={spelling!r}; "
            f"expected a logging level name such as DEBUG, INFO, WARNING, ERROR, or CRITICAL"
        )
        raise ValueError(msg) from None


def _configure_logger(logger: logging.Logger, level: int) -> None:
    if level == _OFF or logger.level == _OFF:
        logger.disabled = level == _OFF
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            _ExtraFormatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    for handler in logger.handlers:
        handler.setLevel(level)
    logger.propagate = False


def _refresh_process_loggers(spelling: str) -> None:
    """Apply a recorded level without changing per-logger overrides."""
    level = _LEVELS_BY_SPELLING[spelling]
    for logger, previous in list(_PROCESS_LOGGERS.items()):
        if logger.level != previous:
            del _PROCESS_LOGGERS[logger]
            continue
        _configure_logger(logger, level)
        _PROCESS_LOGGERS[logger] = level


def get_logger(name: str | None = None, log_level: str | None = None) -> logging.Logger:
    """Return a logger driven by `log_level` or the process Python level.

    Args:
        name: The name of the logger. Defaults to "empiroar" if not provided.
        log_level: Per-logger override (an invalid name raises ``ValueError``).
            When not provided (or empty), the level resolves per call from the process settings
            snapshot: the explicit process selection recorded by
            ``configure_process_settings`` > ``EMPIROAR_LOG_LEVEL`` > the
            selected YAML document's ``logging.level`` > ``INFO``.
            ``NOTSET`` is accepted only here, not as a process level.

    Returns:
        A logger with the given name and level.

    The returned logger writes to stderr and does not propagate to the root
    logger, so library logging stays isolated from application configuration.
    A logger created before an explicit process configuration keeps its
    identity and is updated immediately by ``configure_process_settings``.
    Explicit per-logger overrides survive a process configuration update.
    Calling this function without an override puts the logger back under
    process settings.
    """
    name = name or _DEFAULT_LOGGER_NAME
    logger = logging.getLogger(name)
    if log_level:
        level = _parse_log_level(log_level)
        _PROCESS_LOGGERS.pop(logger, None)
    else:
        level = _snapshot_python_level()
        _PROCESS_LOGGERS[logger] = level
    _configure_logger(logger, level)
    return logger
