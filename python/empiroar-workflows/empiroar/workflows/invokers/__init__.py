"""Backend-neutral invocation layer.

GCP invoker re-exports are done lazily as the third-party GCP SDK is
slow to load. The closed ``invoker_from_config`` decoder routes a persisted
config's ``type`` discriminator to one of the two built-in invokers;
nothing outside that static table is ever consulted, and no recorded class
name is ever imported.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.local.subprocess import (
    SubprocessInvoker as SubprocessInvoker,
)

if TYPE_CHECKING:
    # Read by pyright/Pylance/mypy/jedi; never executed.
    # The redundant "as" alias marks this as an intentional re-export,
    # so pyright doesn't flag it with reportPrivateImportUsage.
    from empiroar.workflows.invokers.gcp.batch import (
        GcpBatchInvoker as GcpBatchInvoker,
        GcpBatchOverrides as GcpBatchOverrides,
        GcpBatchExecutionConfig as GcpBatchExecutionConfig,
        GcpBatchNetworkConfig as GcpBatchNetworkConfig,
    )
    from empiroar.workflows.invokers.interfaces import Invoker
    from empiroar.workflows.model import JSONValue

_LAZY = {
    "GcpBatchInvoker": "empiroar.workflows.invokers.gcp.batch",
    "GcpBatchOverrides": "empiroar.workflows.invokers.gcp.batch",
    "GcpBatchExecutionConfig": "empiroar.workflows.invokers.gcp.batch",
    "GcpBatchNetworkConfig": "empiroar.workflows.invokers.gcp.batch",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache so __getattr__ isn't called again for this name
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_LAZY])


def _decode_subprocess_config(
    config: Mapping[str, JSONValue],
) -> SubprocessInvoker:
    """Decode through the local invoker this module already loads eagerly."""
    return SubprocessInvoker.from_config(config)


def _decode_gcp_batch_config(
    config: Mapping[str, JSONValue],
) -> GcpBatchInvoker:
    """Decode through the GCP invoker, imported only on this path.

    The import lives inside the function so that decoding a local
    (subprocess) config -- or merely importing this package -- never loads
    the ``gc_batch``/GCP SDK chain; only a config that actually names
    the GCP backend pays that cost. The module path is a static
    literal, never derived from the recorded discriminator.
    """
    from empiroar.workflows.invokers.gcp.batch import GcpBatchInvoker

    return GcpBatchInvoker.from_config(config)


#: The closed registry of built-in invoker ``type`` discriminators. The
#: keys mirror ``SUBPROCESS_INVOKER_TYPE`` / ``GCP_BATCH_INVOKER_TYPE``
#: but are deliberately spelled as literals here: importing the GCP
#: constant would eagerly load the GCP SDK chain this package keeps
#: lazy. Only these two names dispatch, and a recorded name that is not
#: one of them is rejected without being imported or otherwise consulted.
_INVOKER_DECODERS: Mapping[str, Callable[[Mapping[str, JSONValue]], Invoker]] = {
    "SubprocessInvoker": _decode_subprocess_config,
    "GcpBatchInvoker": _decode_gcp_batch_config,
}


def invoker_from_config(config: Mapping[str, JSONValue]) -> Invoker:
    """Reconstruct one built-in invoker from its persisted config mapping.

    The closed decoder behind the ``type`` discriminator: a config whose
    ``"type"`` names one of the two built-in invokers is routed to that
    invoker's own strict ``from_config``, and every other name is rejected
    without importing anything. This is the supported way to decode a
    standalone persisted invoker config when the caller does not already
    know which concrete backend recorded it.

    Usage:
        ``invoker = invoker_from_config(run.invoker_config)``

    Args:
        config: The JSON-compatible mapping a built-in invoker's
            ``to_config()`` recorded; it must carry a ``"type"`` string
            discriminator. Copied, never mutated.

    Returns:
        The reconstructed built-in invoker.

    Raises:
        InvalidConfigurationError: If the config is not a mapping, its
            ``type`` discriminator is missing or unknown, or the routed
            invoker rejects the config's fields or values.
    """
    if not isinstance(config, Mapping):
        raise InvalidConfigurationError(
            "invoker config must be a mapping of JSON-compatible values, "
            f"got {type(config).__name__}"
        )
    type_name = config.get("type")
    if not isinstance(type_name, str) or not type_name:
        raise InvalidConfigurationError(
            "invoker config requires a 'type' discriminator string naming "
            "a built-in invoker"
        )
    decoder = _INVOKER_DECODERS.get(type_name)
    if decoder is None:
        raise InvalidConfigurationError(
            f"unknown invoker type {type_name!r}; built-in invoker types: "
            f"{sorted(_INVOKER_DECODERS)}"
        )
    return decoder(config)
