import logging
from empiroar.core.logs import get_logger as get_empiroar_logger

_OVERRIDE_LOGGER = None


def get_logger(name: str | None = None) -> logging.Logger:
    global _OVERRIDE_LOGGER
    if _OVERRIDE_LOGGER is not None:
        logger = _OVERRIDE_LOGGER
    else:
        logger = get_empiroar_logger(name)
    return logger


def set_override_logger(logger: logging.Logger) -> logging.Logger:
    """Used to override the global logger with a specific logger created at runtime.
    This is specifically used to enable the Dagster logger to be used by testkit internals,
    so that testkit can log messages to the Dagster UI.
    """
    global _OVERRIDE_LOGGER
    _OVERRIDE_LOGGER = logger
    return _OVERRIDE_LOGGER


def clear_override_logger() -> None:
    global _OVERRIDE_LOGGER
    _OVERRIDE_LOGGER = None
