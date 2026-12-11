"""Empiroar results-layer exceptions."""


class EmpiroarSchemaMismatchError(Exception):
    """On-disk parquet schema does not match the expected results schema."""


class LogsUnavailableError(Exception):
    """The step's run log cannot be read with the recorded plan.

    Raised by explicit reads when the recorded state is ``DISABLED`` (``no_log``)
    or ``IDENTITY_UNAVAILABLE`` (a legacy plan without a run id, or a config
    this package cannot decode). ``WAITING`` and ``NOT_PRODUCED`` are *not*
    raised: those reads succeed with an empty result, and the status says why.

    Args:
        availability: the ``LogAvailability`` member (a ``str``) that blocked the read.
        reason: human-readable why.
    """

    def __init__(self, availability: str, reason: str) -> None:
        self.availability = availability
        self.reason = reason
        # A LogAvailability member is a str enum: format its plain value so
        # the message reads "disabled", not "LogAvailability.DISABLED" (the
        # str(enum) rendering changed across Python versions).
        name = getattr(availability, "value", availability)
        super().__init__(f"logs unavailable ({name}): {reason}")


class LogRetrievalError(Exception):
    """Authentication, permission, or transport failure while reading a log.

    A 403 (or any failure that is not a plain absence) is never treated as
    "empty": it surfaces here so a caller can tell "no bytes yet" from "you
    cannot fetch this". Raise sites chain the underlying cause with
    ``raise ... from cause``.

    Args:
        uri: the object or path the read failed on.
        cause: the underlying exception (kept as the attribute, and chained).
    """

    def __init__(self, uri: str, cause: BaseException) -> None:
        self.uri = uri
        self.cause = cause
        super().__init__(f"failed to retrieve {uri}: {cause}")


class LogExportError(Exception):
    """Local export publication failure that is not a no-clobber conflict.

    The case defined so far: the destination cannot publish atomically without
    overwriting (no hard-link support) under ``overwrite=False``. A plain
    ``FileExistsError`` conflict is *not* this error.

    Args:
        path: the target path that could not be published.
        reason: human-readable why.
    """

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"failed to export logs to {path}: {reason}")
