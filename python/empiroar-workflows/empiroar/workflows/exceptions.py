class InvalidConfigurationError(Exception):
    """Raised when a configuration is invalid or unsupported.

    The base is deliberately plain ``Exception``, not ``ValueError``:
    Pydantic wraps any ``ValueError`` raised inside a model validator in
    ``pydantic_core.ValidationError``, so a ``ValueError`` base would hide
    this exception behind a ``ValidationError`` when raised from a model
    validator (for example ``GcpBatchNetworkConfig(use_private_address=
    True)``). Callers should catch this type explicitly.
    """


class InvalidToolExecutionPlanError(ValueError):
    """Raised when an internally constructed tool execution plan is invalid."""


class InternalError(RuntimeError):
    """Raised when an internal workflow invariant fails."""
