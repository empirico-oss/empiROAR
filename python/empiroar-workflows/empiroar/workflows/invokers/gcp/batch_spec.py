"""Frozen GCP Batch config models and the decoders that only they use.

These models are the persisted shape of one :class:`GcpBatchInvoker`:
network placement, project and runtime overrides, the GCS input mount,
preemption restart, cancellation timing, and the machine pool. Validators
and decoders here reject any shape other than the one ``to_config`` emits.
Job submission, polling, and the client stay in the invoker module.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

from pydantic import (
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import JSONValue
from empiroar.workflows.invokers.gcp.constants import (
    DEFAULT_CANCELLATION_TIMEOUT_SECONDS,
    DEFAULT_EMPIROAR_DOCKER_IMAGE,
    DEFAULT_EMPIROAR_EXECUTABLE,
    DEFAULT_POLL_INTERVAL_SECONDS,
)
from empiroar.workflows.invokers.gcp.instance_selector import (
    BootDiskType,
    InstanceChoice,
    PoolRanker,
    ProvisioningModel,
    SpotPlacementAlgorithm,
)
from gc_batch.constants import EnvironmentVariables
from empiroar.workflows.invokers.gcp.placement import (
    PlacementCandidate,
)
from empiroar.workflows.invokers.interfaces import FrozenModel

#: The exact network resource-path prefix :meth:`to_config` flattens the
#: configured VPC network into; ``from_config`` strips it back verbatim.
_NETWORK_PATH_PREFIX: Final[str] = "global/networks/"

# GCP job names take the first 12 run-id characters and the first 10
# characters of the step-key SHA-256 digest. Submit stamps both; the label
# validators reserve the same keys.
_RUN_ID_NAME_CHARS: Final[int] = 12
_STEP_DIGEST_NAME_CHARS: Final[int] = 10

# Label keys written on every submitted job.
_RUN_ID_LABEL_KEY: Final[str] = "empiroar-run-id"
_STEP_DIGEST_LABEL_KEY: Final[str] = "empiroar-step-sha256"

# GCP caps a job at 64 labels. gc-batch always writes these four itself (a
# caller label of the same key replaces its value rather than adding one),
# and the invoker writes the two run labels.
_MAX_JOB_LABELS: Final[int] = 64
_GC_BATCH_DEFAULT_LABEL_KEYS: Final[frozenset[str]] = frozenset(
    {"job-name", "created-using", "created-by", "created-at"}
)
_OWN_LABEL_KEYS: Final[frozenset[str]] = frozenset(
    {_RUN_ID_LABEL_KEY, _STEP_DIGEST_LABEL_KEY}
)
# Keys callers may not set: the invoker's correlation labels and the label
# ``_stable_settings`` pins to identify the library.
_RESERVED_LABEL_KEYS: Final[frozenset[str]] = frozenset(
    {_RUN_ID_LABEL_KEY, _STEP_DIGEST_LABEL_KEY, "created-using"}
)
_LABEL_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
_LABEL_VALUE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9_-]{0,63}$")

# The client names a job ``empiroar-<base>-<10-digit timestamp>`` and GCP
# caps job names at 63 characters, so ``<prefix>-<step digest>`` leaves
# 63 - 9 - 11 - (1 + 10) = 32 characters for a caller prefix.
_MAX_JOB_NAME_PREFIX_CHARS: Final[int] = 32
_JOB_NAME_PREFIX_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[a-z](?:[a-z0-9-]*[a-z0-9])?$"
)

# Environment keys the client always injects into every container;
# caller overrides are rejected because gc-batch offers no safe override
# contract for them.
_RESERVED_ENVIRONMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        EnvironmentVariables.INPUT_DIR.value,
        EnvironmentVariables.OUTPUT_DIR.value,
    }
)


class GcpBatchNetworkConfig(FrozenModel):
    """Validated, immutable network placement settings for Batch jobs.

    The GCP region is not part of this model: it is a dedicated
    :class:`GcpBatchInvoker` ``region`` parameter, because region
    resolution (explicit value, job profile, gcloud) is invoker behavior and
    the region is needed to build subnetwork paths independently of the
    network options.
    """

    network: StrictStr | None = Field(
        default=None,
        description=(
            "VPC network name for the job's VM, e.g. ``my-network``; "
            "required together with "
            "``subnetwork`` when ``use_private_address`` is True."
        ),
    )
    subnetwork: StrictStr | None = Field(
        default=None,
        description=(
            "Subnetwork name for the job's VM, e.g. ``my-subnetwork``; see ``network``."
        ),
    )
    use_private_address: StrictBool = Field(
        default=False,
        description=(
            "Whether the job's VM uses a private IP with no external "
            "address; requires ``network`` and ``subnetwork``."
        ),
    )
    zones: tuple[StrictStr, ...] | None = Field(
        default=None,
        description=(
            "Optional unqualified allowed zones, e.g. ``us-central1-a``; "
            "qualified fragments are rejected because the client adds the "
            "``zones/`` prefix."
        ),
    )

    @model_validator(mode="after")
    def _validate(self) -> GcpBatchNetworkConfig:
        """Validation rules:
        - network and subnetwork must be non-empty when provided
        - If either network or subnetwork is provided, both must be provided
        - use_private_address=True requires network and subnetwork and vice versa
        - zones must contain only non-empty strings if provided
        - zones must contain unqualified names
        """
        for name in ("network", "subnetwork"):
            value = getattr(self, name)
            if value is not None and not value:
                raise InvalidConfigurationError(
                    f"{name} must be a non-empty string or None"
                )
        if self.use_private_address:
            if self.network is None or self.subnetwork is None:
                raise InvalidConfigurationError(
                    "use_private_address=True requires network and subnetwork; "
                    "all three network settings must be supplied together"
                )
        elif self.network is not None or self.subnetwork is not None:
            raise InvalidConfigurationError(
                "network and subnetwork require use_private_address=True; "
                "all three network settings must be supplied together"
            )
        tokens = self.zones
        if tokens is not None:
            if not all(tokens):
                raise InvalidConfigurationError(
                    "zones must contain only non-empty strings"
                )
            if any(token.startswith("zones/") for token in tokens):
                raise InvalidConfigurationError(
                    "zones must contain unqualified names because the "
                    "client adds the 'zones/' prefix"
                )
        return self

    def get_network_path(self) -> str | None:
        """Return the partial resource path for the configured VPC network."""
        if self.network is None:
            return None
        return f"global/networks/{self.network}"

    def get_subnetwork_path(self, region: str) -> str | None:
        """Return the partial resource path for the configured subnetwork.

        Args:
            region: The GCP region jobs are submitted to, e.g.
                ``us-central1``; supplied by the invoker's resolved
                ``region`` because the subnetwork path is region-qualified.

        Returns:
            The partial subnetwork resource path, or ``None`` when no
            subnetwork is configured.

        Raises:
            InvalidConfigurationError: If ``region`` is empty.
        """
        if self.subnetwork is None:
            return None
        if not region:
            raise InvalidConfigurationError(
                "region is required to construct the subnetwork path"
            )
        return f"regions/{region}/subnetworks/{self.subnetwork}"


def _decode_input_mount(value: object) -> GcpBatchInputMount | None:
    """Reconstruct the input mount from the exact ``to_config`` shape."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {
        "bucket",
        "mount_path",
        "billing_project",
    }:
        raise InvalidConfigurationError(
            "input_mount must be null or a {bucket, mount_path, billing_project} object"
        )
    return GcpBatchInputMount(
        bucket=cast(str, value["bucket"]),
        mount_path=cast(str, value["mount_path"]),
        billing_project=cast("str | None", value["billing_project"]),
    )


def _decode_preemption_restart(value: object) -> GcpBatchPreemptionRestart | None:
    """Reconstruct the restart policy from the exact ``to_config`` shape."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"limit", "provisioning_model"}:
        raise InvalidConfigurationError(
            "preemption_restart must be null or a {limit, provisioning_model} object"
        )
    return GcpBatchPreemptionRestart(
        limit=cast(int, value["limit"]),
        provisioning_model=cast(ProvisioningModel, value["provisioning_model"]),
    )


def _decode_network_path(value: object) -> str | None:
    """Reverse :meth:`GcpBatchNetworkConfig.get_network_path` exactly.

    ``to_config`` persists the flattened ``global/networks/<name>``
    resource path, so the strict inverse accepts only that exact shape
    (or ``None``) and returns the bare network name the constructor models
    expect; a bare name or a differently qualified path is rejected rather
    than guessed at.

    Args:
        value: The persisted ``network`` config value.

    Returns:
        The bare network name, or ``None`` when no network is recorded.

    Raises:
        InvalidConfigurationError: If the value is neither ``None`` nor
            the exact ``_NETWORK_PATH_PREFIX`` resource path.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not value.startswith(_NETWORK_PATH_PREFIX):
        raise InvalidConfigurationError(
            "network must be None or the exact resource path "
            f"'{_NETWORK_PATH_PREFIX}<name>' to_config emits, got {value!r}"
        )
    return value[len(_NETWORK_PATH_PREFIX) :]


def _decode_subnetwork_path(value: object, location: str) -> str | None:
    """Reverse the region-qualified subnetwork path exactly.

    ``to_config`` persists ``regions/<location>/subnetworks/<name>`` using
    the invoker's own resolved location, so the strict inverse rejects a
    subnetwork recorded for any other region: a job resubmitted into
    ``location`` could never attach to another region's subnetwork, and
    silently requalifying it would submit a different network placement
    than the one that was recorded.

    Args:
        value: The persisted ``subnetwork`` config value.
        location: The recorded ``location`` the config's subnetwork path
            must be qualified with.

    Returns:
        The bare subnetwork name, or ``None`` when none is recorded.

    Raises:
        InvalidConfigurationError: If the value is neither ``None`` nor
            the exact ``regions/<location>/subnetworks/`` resource path
            for the recorded location.
    """
    if value is None:
        return None
    prefix = f"regions/{location}/subnetworks/"
    if not isinstance(value, str) or not value.startswith(prefix):
        if isinstance(value, str) and value.startswith("regions/"):
            raise InvalidConfigurationError(
                f"subnetwork {value!r} does not belong to the recorded "
                f"location {location!r}"
            )
        raise InvalidConfigurationError(
            "subnetwork must be None or the exact resource path "
            f"'regions/{location}/subnetworks/<name>' to_config emits, "
            f"got {value!r}"
        )
    return value[len(prefix) :]


class GcpBatchOverrides(FrozenModel):
    """Validated, immutable project and runtime overrides for Batch jobs."""

    project_id: StrictStr | None = Field(
        default=None,
        description=(
            "The GCP project id that owns every submitted job; when omitted "
            "it is resolved from the ambient GCP Cloud configuration "
            "during invoker construction."
        ),
    )
    docker_image: StrictStr = Field(
        default=DEFAULT_EMPIROAR_DOCKER_IMAGE,
        description=(
            "The container image every job runs; when omitted it defaults "
            "to ``empirico/empiroar:<package version>`` with each ``+`` in "
            "the version translated to ``_`` (Docker tags reject ``+``)."
        ),
    )
    executable: StrictStr = Field(
        default=DEFAULT_EMPIROAR_EXECUTABLE,
        description=(
            "The empiroar executable path inside the container image; when "
            "omitted it defaults to ``/usr/local/bin/empiroar``."
        ),
    )
    service_account: StrictStr | None = Field(
        default=None,
        description=(
            "Explicit service account email for the job; when set it wins "
            "over any profile-selected account."
        ),
    )
    logs_billing_project: StrictStr | None = Field(
        default=None,
        description="Optional billing project for requester-pays logs buckets.",
    )

    @model_validator(mode="after")
    def _validate(self) -> GcpBatchOverrides:
        for name in (
            "project_id",
            "docker_image",
            "executable",
            "service_account",
            "logs_billing_project",
        ):
            value = getattr(self, name)
            if value is not None and not value:
                raise InvalidConfigurationError(
                    f"{name} must be a non-empty string or None"
                )
        return self


class GcpBatchInputMount(FrozenModel):
    """A GCS bucket path mounted read-only into every job container.

    The mount is applied after the job profile, so a profile can never
    replace it.
    """

    bucket: StrictStr = Field(
        description=(
            "GCS bucket path without the ``gs://`` scheme, optionally with "
            "an object prefix, e.g. ``my-bucket/data``."
        ),
    )
    mount_path: StrictStr = Field(
        default="/work",
        description="Absolute path inside the container the bucket is mounted at.",
    )
    billing_project: StrictStr | None = Field(
        default=None,
        description="Optional billing project for requester-pays buckets.",
    )

    @model_validator(mode="after")
    def _validate(self) -> GcpBatchInputMount:
        if not self.bucket or self.bucket.startswith("gs://"):
            raise InvalidConfigurationError(
                "input_mount bucket must be a non-empty bucket path without "
                f"the 'gs://' scheme, got {self.bucket!r}"
            )
        if not self.mount_path.startswith("/"):
            raise InvalidConfigurationError(
                f"input_mount mount_path must be absolute, got {self.mount_path!r}"
            )
        if self.billing_project is not None and not self.billing_project:
            raise InvalidConfigurationError(
                "input_mount billing_project must be a non-empty string or None"
            )
        return self


class GcpBatchPreemptionRestart(FrozenModel):
    """Resubmit a step whose Spot VM was preempted mid-run.

    Batch fails a job when its Spot VM is reclaimed after the task started.
    With this policy the invoker answers that failure by submitting the same
    command again, by default on demand, so a long step is not lost to the
    reclaim. Only a failure whose Batch status events report a Spot
    preemption restarts: out-of-memory kills, user errors and cancellations
    fail as usual, as does a job already running with the on-demand model.
    The step must be safe to run again from the start.
    """

    limit: StrictInt = Field(
        default=1,
        description="Maximum restarts per step; must be at least 1.",
    )
    provisioning_model: ProvisioningModel = Field(
        default="STANDARD",
        description="Provisioning model the restarted job uses.",
    )

    @model_validator(mode="after")
    def _validate(self) -> GcpBatchPreemptionRestart:
        if self.limit < 1:
            raise InvalidConfigurationError(
                f"preemption_restart limit must be at least 1, got {self.limit}"
            )
        return self


@dataclass(frozen=True, slots=True)
class LandedPlacement:
    """Where a step's job ended up, as reported by the invoker.

    Attributes:
        candidate: The last candidate whose job the walk stopped on. Its
            ``instance`` is the machine, ``command.argv`` the argv that was
            submitted (a strategy may rewrite coverage-neutral parts such
            as ``--threads`` and the machine-type tag; GWAS keeps the
            step's complete ``--phenotypes``), and ``metadata`` the
            strategy's opaque notes, empty for the GWAS strategy.
        provisioning_model: The provisioning model that job used,
            ``STANDARD`` after an on-demand fallback or restart.
        restart_count: How many preemption restarts the step has had.
        job_name: The full resource name of the live job.
    """

    candidate: PlacementCandidate
    provisioning_model: ProvisioningModel | None
    restart_count: int
    job_name: str


class GcpBatchExecutionConfig(FrozenModel):
    """Validated, immutable timing settings for cancellation waiting."""

    cancellation_timeout_seconds: StrictFloat = Field(
        default=DEFAULT_CANCELLATION_TIMEOUT_SECONDS,
        description=(
            "Maximum wait for terminal evidence after a cancellation "
            "request; must be a finite positive number of seconds."
        ),
    )
    poll_interval_seconds: StrictFloat = Field(
        default=DEFAULT_POLL_INTERVAL_SECONDS,
        description=(
            "The cadence of the cancellation wait loop; must be a finite "
            "positive number of seconds."
        ),
    )

    @model_validator(mode="after")
    def _validate(self) -> GcpBatchExecutionConfig:
        for name in ("cancellation_timeout_seconds", "poll_interval_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise InvalidConfigurationError(
                    f"{name} must be a finite positive number of seconds, got {value!r}"
                )
        return self


class GcpBatchPlacement(FrozenModel):
    """Weighted machine pool and optional SPOT ranking for one invoker.

    ``None`` on :class:`GcpBatchInvoker` is the single configured machine.
    An empty ``instance_selector`` is invalid. SPOT ranking also requires ``provisioning_model`` ``SPOT`` or ``PREEMPTIBLE``, checked
    when the invoker is constructed because that field lives on the invoker.
    """

    instance_selector: tuple[InstanceChoice, ...]
    use_spot_placement_score: StrictBool = False
    spot_placement_algorithm: SpotPlacementAlgorithm = "max"
    ranker: PoolRanker = "weighted"

    @model_validator(mode="after")
    def _validate(self) -> GcpBatchPlacement:
        if not self.instance_selector:
            raise InvalidConfigurationError(
                "instance_selector must contain at least one choice"
            )
        if self.use_spot_placement_score and self.ranker == "ordered":
            raise InvalidConfigurationError(
                "use_spot_placement_score cannot be combined with the "
                "'ordered' ranker: obtainability scores decide the order"
            )
        if self.use_spot_placement_score:
            pool_size = len(self.instance_selector)
            if pool_size < 2 or pool_size > 5:
                raise InvalidConfigurationError(
                    "use_spot_placement_score requires instance_selector "
                    "with 2 to 5 choices"
                )
        return self


def _require_non_empty_string(value: object, label: str) -> str:
    """Require a non-empty ``str`` and return it unchanged."""
    if not isinstance(value, str) or not value:
        raise InvalidConfigurationError(f"{label} must be a non-empty string")
    return value


def _require_optional_string(value: object, label: str) -> str | None:
    """Require ``None`` or a non-empty ``str``."""
    if value is None:
        return None
    return _require_non_empty_string(value, label)


def _require_positive_int(value: object, label: str) -> int:
    """Require a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InvalidConfigurationError(
            f"{label} must be a positive integer, got {value!r}"
        )
    return value


def _require_bool(value: object, label: str) -> bool:
    """Require a JSON boolean."""
    if not isinstance(value, bool):
        raise InvalidConfigurationError(f"{label} must be a boolean, got {value!r}")
    return value


def _require_spot_algorithm(value: object) -> SpotPlacementAlgorithm:
    """Require ``max`` or ``spread``."""
    if value not in ("max", "spread"):
        raise InvalidConfigurationError(
            f"spot_placement_algorithm must be 'max' or 'spread', got {value!r}"
        )
    return cast(SpotPlacementAlgorithm, value)


def _encode_instance_selector(
    choices: tuple[InstanceChoice, ...] | None,
) -> list[dict[str, JSONValue]] | None:
    """Persist the pool as a list of plain dicts, or ``null``."""
    if choices is None:
        return None
    encoded: list[dict[str, JSONValue]] = []
    for choice in choices:
        encoded.append(
            {
                "machine_type": choice.machine_type,
                "disk_type": choice.disk_type,
                "weight": choice.weight,
            }
        )
    return encoded


def _resolve_instance_choices(
    instance_selector: Sequence[InstanceChoice] | None,
    *,
    default_disk: BootDiskType,
) -> tuple[InstanceChoice, ...] | None:
    """Copy the pool, filling disk defaults and checking each machine/disk pair."""
    if instance_selector is None:
        return None
    resolved: list[InstanceChoice] = []
    for choice in instance_selector:
        disk = choice.disk_type if choice.disk_type is not None else default_disk
        from empiroar.workflows.invokers.gcp.batch_submit import (
            _require_supported_disk_type,
        )

        checked = _require_supported_disk_type(disk, choice.machine_type)
        try:
            resolved.append(
                InstanceChoice(
                    machine_type=choice.machine_type,
                    disk_type=checked,
                    weight=choice.weight,
                )
            )
        except ValidationError as error:
            raise InvalidConfigurationError(
                f"invalid instance_selector: {error}"
            ) from error
    return tuple(resolved)


def _decode_instance_selector(value: object) -> tuple[InstanceChoice, ...] | None:
    """Reconstruct the pool from the exact ``to_config`` shape."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise InvalidConfigurationError(
            "instance_selector must be null or a list of "
            "{machine_type, disk_type, weight} objects"
        )
    choices: list[InstanceChoice] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise InvalidConfigurationError(
                "instance_selector entries must be mappings of machine_type, "
                "disk_type, and weight"
            )
        missing = {"machine_type", "disk_type", "weight"} - set(item)
        if missing:
            raise InvalidConfigurationError(
                "instance_selector entries are missing required fields: "
                f"{sorted(missing)}"
            )
        extra = set(item) - {"machine_type", "disk_type", "weight"}
        if extra:
            raise InvalidConfigurationError(
                f"instance_selector entries contain unknown fields: {sorted(extra)}"
            )
        weight = item["weight"]
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise InvalidConfigurationError(
                f"instance_selector weight must be an integer >= 1, got {weight!r}"
            )
        disk = item["disk_type"]
        if disk is not None and not isinstance(disk, str):
            raise InvalidConfigurationError(
                "instance_selector disk_type must be a string or null"
            )
        try:
            choices.append(
                InstanceChoice(
                    machine_type=_require_non_empty_string(
                        item["machine_type"], "instance_selector machine_type"
                    ),
                    disk_type=cast("BootDiskType | None", disk),
                    weight=weight,
                )
            )
        except ValidationError as error:
            raise InvalidConfigurationError(
                f"invalid instance_selector: {error}"
            ) from error
    return tuple(choices)


def _require_number(value: object, label: str) -> float:
    """Require a plain JSON number (never a bool or string) as a float.

    Used by ``from_config`` for the execution-config seconds, whose
    :class:`GcpBatchExecutionConfig` models accept any strict float but
    cannot distinguish a JSON ``true`` from a number, so the strict inverse
    checks the shape itself before the model revalidates range and
    finiteness.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidConfigurationError(
            f"{label} must be a JSON number of seconds, got {value!r}"
        )
    return float(value)


def _validate_labels(value: object) -> dict[str, str]:
    """Validate caller job labels against the GCP label rules and copy them.

    Keys start with a lowercase letter; keys and values are lowercase
    letters, digits, ``_`` and ``-`` up to 63 characters. The keys the
    invoker or gc-batch write themselves are reserved.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise InvalidConfigurationError(
            "labels must map string keys to string values, or be None"
        )
    frozen: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise InvalidConfigurationError(
                "labels must map string keys to string values"
            )
        if key in _RESERVED_LABEL_KEYS:
            raise InvalidConfigurationError(
                f"label key {key!r} is reserved: the invoker or gc-batch "
                "writes it on every job"
            )
        if _LABEL_KEY_PATTERN.fullmatch(key) is None:
            raise InvalidConfigurationError(
                f"label key {key!r} is invalid: it must start with a "
                "lowercase letter and contain only lowercase letters, "
                "digits, '_' and '-' (63 characters at most)"
            )
        if _LABEL_VALUE_PATTERN.fullmatch(item) is None:
            raise InvalidConfigurationError(
                f"label value {item!r} for key {key!r} is invalid: it must "
                "contain only lowercase letters, digits, '_' and '-' "
                "(63 characters at most)"
            )
        frozen[key] = item
    written = frozen.keys() | _GC_BATCH_DEFAULT_LABEL_KEYS | _OWN_LABEL_KEYS
    if len(written) > _MAX_JOB_LABELS:
        raise InvalidConfigurationError(
            f"labels would put {len(written)} labels on each job, over the "
            f"GCP cap of {_MAX_JOB_LABELS} (the invoker and gc-batch already "
            f"write {len(_GC_BATCH_DEFAULT_LABEL_KEYS | _OWN_LABEL_KEYS)})"
        )
    return frozen


def _validate_max_walk_passes(value: object) -> int | None:
    """Require ``None`` (unbounded) or a positive integer pass count."""
    if value is None:
        return None
    return _require_positive_int(value, "max_walk_passes")


def _validate_job_name_prefix(value: object) -> str | None:
    """Require ``None`` or a DNS-label prefix short enough for the final name."""
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) > _MAX_JOB_NAME_PREFIX_CHARS
        or _JOB_NAME_PREFIX_PATTERN.fullmatch(value) is None
    ):
        raise InvalidConfigurationError(
            "job_name_prefix must start with a lowercase letter, end with a "
            "letter or digit, contain only lowercase letters, digits and '-', "
            f"and be at most {_MAX_JOB_NAME_PREFIX_CHARS} characters, "
            f"got {value!r}"
        )
    return value


def _validate_environment(value: object, label: str) -> dict[str, str]:
    """Validate one non-secret container environment mapping and copy it.

    Rejects non-string keys or values, embedded NULs, and the ``INPUT_DIR`` /
    ``OUTPUT_DIR`` keys the client always injects itself.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise InvalidConfigurationError(
            f"{label} must map string keys to string values, or be None"
        )
    frozen: dict[str, str] = {}
    for name, item in value.items():
        if not isinstance(name, str) or not isinstance(item, str):
            raise InvalidConfigurationError(
                f"{label} must map string keys to string values"
            )
        if "\x00" in name or "\x00" in item:
            raise InvalidConfigurationError(
                f"{label} names and values must not contain embedded NUL characters"
            )
        if name in _RESERVED_ENVIRONMENT_KEYS:
            raise InvalidConfigurationError(
                f"{label} must not set {name!r}: GCP Batch injects it into "
                "every container and gc-batch provides no safe override contract"
            )
        frozen[name] = item
    return frozen
