"""Shared constants for the built-in invoker backends.

Values here are the single definitions referenced by more than one
module -- the GCP Batch defaults and stable persisted discriminator /
error-type strings, and the ``gc_batch/machine_type`` argv-tag / env-key
contract shared by the placement walk and the phenotype-batch sizing
strategy. Single-module constants live beside the code that owns them.
"""

from __future__ import annotations

import re
from typing import Final

from empiroar.workflows import __version__
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.instance_selector import BootDiskType

# A Docker tag must start with an ASCII letter, digit, or underscore and may
# then contain letters, digits, periods, underscores, and dashes, capped at
# 128 characters total.
_DOCKER_TAG_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[a-zA-Z0-9_][a-zA-Z0-9._-]{0,127}"
)


def _docker_tag_from_version(version: str) -> str:
    """Translate a PEP 440 package version into a valid Docker image tag.

    ``+`` — the local-version separator dunamai appends to development
    versions such as ``0.2.2.dev8+g89ec6bcc`` — is illegal in a Docker tag and
    becomes ``_``. An underscore never appears in a PEP 440 version, so the
    substitution is unambiguous in both directions, and CI pushes the same
    translated tag (``0.2.2.dev8_g89ec6bcc``) alongside every main build and
    release so the :data:`DEFAULT_EMPIROAR_DOCKER_IMAGE` computed from an
    installed package always names a pushed image.

    Args:
        version: The PEP 440 version of the ``empiroar-workflows`` package.

    Returns:
        The equivalent Docker image tag.

    Raises:
        InvalidConfigurationError: If the translated version is not a valid
            Docker tag.
    """
    tag = version.replace("+", "_")
    if _DOCKER_TAG_PATTERN.fullmatch(tag) is None:
        raise InvalidConfigurationError(
            f"package version {version!r} cannot be translated into a valid "
            f"Docker image tag (got {tag!r})"
        )
    return tag


# The in-container Empiroar executable used when none is configured.
DEFAULT_EMPIROAR_EXECUTABLE: Final[str] = "/usr/local/bin/empiroar"
DEFAULT_EMPIROAR_DOCKER_IMAGE: Final[str] = (
    f"empirico/empiroar:{_docker_tag_from_version(__version__)}"
)

DEFAULT_GCP_MACHINE_TYPE: Final[str] = "c4-highcpu-16"
DEFAULT_BOOT_DISK_TYPE: Final[BootDiskType] = "pd-balanced"
DEFAULT_BOOT_DISK_SIZE_GB: Final[int] = 30

#: The stable ``type`` discriminator every persisted config carries: the
#: exact class name, so a standalone invoker config names its own decoder
#: and the closed registry in ``invokers/__init__.py`` can route it without
#: importing anything recorded by the user.
GCP_BATCH_INVOKER_TYPE: Final[str] = "GcpBatchInvoker"

# Stable ``InvocationError.type_name`` values persisted for different ways a GCP Batch job can fail.
GCP_BATCH_JOB_FAILED_ERROR_TYPE: Final[str] = "GcpBatchJobFailed"
GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE: Final[str] = "GcpBatchJobNotFound"
GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE: Final[str] = (
    "GcpBatchAnomalousCancellation"
)
GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE: Final[str] = "GcpBatchCancellationTimeout"

# Upper bound for any GCP-derived failure/diagnostic text persisted in an
# ``InvocationError.message``; longer text is truncated in place of proto
# dumps or unbounded API error bodies.
GCP_BATCH_MAX_ERROR_MESSAGE_CHARS: Final[int] = 2000

# Default maximum wait for terminal evidence after a cancellation request,
# and the cadence that wait loop uses.
DEFAULT_CANCELLATION_TIMEOUT_SECONDS: Final[float] = 300.0
DEFAULT_POLL_INTERVAL_SECONDS: Final[float] = 10.0
DEFAULT_PLACEMENT_GRACE_SECONDS: Final[int] = 600
GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE: Final[str] = "GCPBatchPlacementExhausted"

# The ``gc_batch/machine_type`` argv-tag / env-key contract: tools encode a
# per-step machine type in the command, and the placement walk rewrites the
# tag or env key in place for each candidate machine.
MACHINE_TYPE_TAG_PREFIX: Final[str] = "gc_batch/machine_type="
MACHINE_TYPE_ENV_KEY: Final[str] = "gc_batch/machine_type"
