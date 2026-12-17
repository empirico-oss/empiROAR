"""GCP Batch client construction, job submission, and the poll loop.

This module owns the one client factory, the job-name and environment
assembly used at submit, and the state mapping the poll and cancellation
wait loops consume. It does not own the public invoker class: that stays
in :mod:`empiroar.workflows.invokers.gcp.batch`. Tests patch the functions
defined here. Polling intervals, API field names, and the no-retry submit
path are unchanged.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Final

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.instance_selector import (
    BootDiskType,
    ProvisioningModel,
    capacity_advice_request_fields,
)
from empiroar.workflows.invokers.gcp.placement import (
    PlacementObservation,
)
from empiroar.workflows.invokers.gcp.batch_spec import (
    _RESERVED_ENVIRONMENT_KEYS,
    _RUN_ID_LABEL_KEY,
    _RUN_ID_NAME_CHARS,
    _STEP_DIGEST_LABEL_KEY,
    _STEP_DIGEST_NAME_CHARS,
    _require_non_empty_string,
)
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_MAX_ERROR_MESSAGE_CHARS,
)
from gc_batch import utils as gc_batch_utils
from gc_batch.client import GCBatchClient
from gc_batch.constants import BatchProvisioningModel
from gc_batch.models.batch_config import BatchClientConfig
from gc_batch.models.job_request import (
    BatchBootDiskType,
    MachineTypeHelper,
)
from gc_batch.settings import (
    GCBatchSettings,
    JobProfile,
    _built_in_job_profiles,
)
from gc_batch.utils import get_current_account
import google.auth
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.batch_v1.types import Job as GcpBatchJob
from google.cloud.batch_v1.types import JobStatus

if TYPE_CHECKING:
    from empiroar.workflows.invokers.gcp.batch_spec import GcpBatchOverrides

# Job name prefix installed in the explicit stable ``GCBatchSettings``; it
# starts every final GCP job name with a lowercase letter.
_JOB_NAME_PREFIX: Final[str] = "empiroar-"

# GCP label value installed as the ``created-using`` label.
_CREATED_USING_LABEL_VALUE: Final[str] = "empiroar-workflows"

_LEGACY_CUSTOM_MACHINE_TYPE: Final[re.Pattern[str]] = re.compile(
    r"^custom-[1-9][0-9]*-[1-9][0-9]*(?:-ext)?$"
)


class _PollAction(Enum):
    """The one action each observed GCP Batch state maps to."""

    # Not execution evidence; the step stays ``SUBMITTED`` silently.
    REMAIN_SUBMITTED = "remain_submitted"
    # Real running evidence; report ``RUNNING`` and never cache.
    OBSERVE_RUNNING = "observe_running"
    # Cache one immutable terminal success.
    SUCCEED = "succeed"
    # Cache one immutable terminal failure with bounded failure text.
    FAIL = "fail"
    # ``CANCELLED`` becomes workflow ``CANCELLED`` only with accepted
    # attribution from this handle; otherwise anomalous ``UNKNOWN``.
    CANCEL_OR_ANOMALY = "cancel_or_anomaly"
    # Unrecognized evidence; one bounded diagnostic, then keep polling.
    DIAGNOSE = "diagnose"


# The explicit GCP Batch state mapping consumed by :meth:`poll`. Every
# known ``JobStatus.State`` member appears exactly once; state values not in
# the table (synthetic future enums, unreadable status surfaces) fall into
# the ``DIAGNOSE`` behavior so polling is never blocked by unknown evidence.
# The ``gc_batch.utils.is_job_finished`` helper is deliberately not
# used: it treats cancellation/deletion progress as terminal in ways that do
# not satisfy the workflow evidence contract.
_POLL_ACTIONS: Final[dict[int, _PollAction]] = {
    JobStatus.State.QUEUED: _PollAction.REMAIN_SUBMITTED,
    JobStatus.State.SCHEDULED: _PollAction.REMAIN_SUBMITTED,
    JobStatus.State.RUNNING: _PollAction.OBSERVE_RUNNING,
    JobStatus.State.SUCCEEDED: _PollAction.SUCCEED,
    JobStatus.State.FAILED: _PollAction.FAIL,
    JobStatus.State.DELETION_IN_PROGRESS: _PollAction.REMAIN_SUBMITTED,
    JobStatus.State.CANCELLATION_IN_PROGRESS: _PollAction.REMAIN_SUBMITTED,
    JobStatus.State.CANCELLED: _PollAction.CANCEL_OR_ANOMALY,
    JobStatus.State.STATE_UNSPECIFIED: _PollAction.DIAGNOSE,
}


def _default_client_factory(config: BatchClientConfig) -> GCBatchClient:
    """Construct the real ADC-resolving client; only called on first submit."""
    return GCBatchClient(config)


def _gcloud_project() -> str | None:
    """The ambient GCP Cloud project, ``None`` when unresolvable."""
    try:
        _, project = google.auth.default()
    except (DefaultCredentialsError, OSError):
        return None
    return project or None


def _current_account() -> str | None:
    """The authenticated gcloud account email, ``None`` when unavailable."""
    return get_current_account()


def _monotonic() -> float:
    """The monotonic clock for submission times and cancellation deadlines."""
    return time.monotonic()


def _sleep(seconds: float) -> None:
    """Pause the cancellation wait loop between polls."""
    time.sleep(seconds)


def _stable_settings() -> GCBatchSettings:
    """Explicit gc-batch settings immune to ambient ``GC_BATCH_*`` values.

    Every naming/labeling field is passed explicitly so environment variables
    (or a stray TOML file) can never alter job prefixes or label keys between
    planning and submission: a persisted plan must describe the same request
    that is eventually submitted.
    """
    return GCBatchSettings(
        job_name_prefix=_JOB_NAME_PREFIX,
        created_using_label=_CREATED_USING_LABEL_VALUE,
        owner_email_env_vars=[],
    )


def _stable_job_profiles() -> Mapping[str, JobProfile]:
    """Return built-in profiles without ambient environment overrides."""
    return _built_in_job_profiles()


def _require_supported_disk_type(
    value: BootDiskType, machine_type: str
) -> BootDiskType:
    """Require a supported boot disk type for the given machine type."""
    try:
        supported = MachineTypeHelper.supported_disk_types(machine_type)
    except ValueError as error:
        if _LEGACY_CUSTOM_MACHINE_TYPE.fullmatch(machine_type):
            supported = ["pd-standard", "pd-balanced", "pd-ssd"]
        else:
            raise InvalidConfigurationError(
                f"machine_type {machine_type!r} is invalid: {error}"
            ) from error
    if value not in supported:
        raise InvalidConfigurationError(
            f"disk_type {value!r} is not supported for machine_type "
            f"{machine_type!r}; supported boot disk types: {supported}"
        )
    return value


def _to_batch_disk_type(value: BootDiskType) -> BatchBootDiskType:
    """Convert one workflow ``BootDiskType`` value to the gc-batch enum.

    The gc-batch enum constructor is the single runtime source of truth for
    the accepted values, so building the member here validates eagerly at
    construction and yields the exact instance every ``BatchBootDiskType``
    field of ``BatchJobConfig`` expects. The upstream ``ValueError`` names the
    enum class rather than the constructor option, so it is re-raised with the
    option name callers actually see.

    Args:
        value: The configured boot disk type.

    Returns:
        The matching gc-batch boot disk type member.

    Raises:
        InvalidConfigurationError: If ``value`` does not name an allowed boot disk type.
    """
    try:
        return BatchBootDiskType(value)
    except ValueError:
        allowed = [member.value for member in BatchBootDiskType]
        raise InvalidConfigurationError(
            f"disk_type must be one of {allowed}, got {value!r}"
        ) from None


def _to_batch_provisioning_model(
    value: ProvisioningModel | None,
) -> BatchProvisioningModel | None:
    """Convert one optional workflow ``ProvisioningModel`` to the gc-batch enum.

    ``None`` stays ``None`` so the model field keeps its unset default. As
    with the boot disk type, the upstream enum ``ValueError`` names the enum
    class rather than the constructor option, so it is re-raised with the
    option name.

    Args:
        value: The configured provisioning model, or ``None``.

    Returns:
        The matching gc-batch provisioning model member, or ``None``.

    Raises:
        InvalidConfigurationError: If ``value`` is neither ``None`` nor an allowed model.
    """
    if value is None:
        return None
    try:
        return BatchProvisioningModel(value)
    except ValueError:
        allowed = [member.value for member in BatchProvisioningModel]
        raise InvalidConfigurationError(
            f"provisioning_model must be one of {allowed}, got {value!r}"
        ) from None


def _observation_for_state(state: int | None) -> PlacementObservation:
    """Map one GCP Batch state onto the walk's observation."""
    if state == JobStatus.State.RUNNING:
        return PlacementObservation.RUNNING
    if state == JobStatus.State.SUCCEEDED:
        return PlacementObservation.SUCCEEDED
    if state in (
        JobStatus.State.FAILED,
        JobStatus.State.CANCELLED,
    ):
        return PlacementObservation.TERMINAL_FAILURE
    if state == JobStatus.State.SCHEDULED:
        return PlacementObservation.SCHEDULED
    return PlacementObservation.OTHER


def _default_advice_client_factory(
    project_id: str, location: str
) -> Callable[[Sequence[str], str], Mapping[str, float]]:
    """Construct the Compute Engine advice client on first SPOT-ranked submit.

    ``google.cloud.compute`` is imported here, never at module top, so
    importing and constructing :class:`GcpBatchInvoker` does not resolve
    Application Default Credentials for Compute Engine.
    """
    from google.cloud import compute_v1

    client = compute_v1.AdviceClient()

    def obtainability(
        machine_types: Sequence[str], provisioning_model: str
    ) -> Mapping[str, float]:
        fields = capacity_advice_request_fields(machine_types, provisioning_model)
        selections = fields["instance_selections"]
        request_body = compute_v1.CapacityAdviceRequest(
            size=fields["size"],
            distribution_policy=compute_v1.CapacityAdviceRequestDistributionPolicy(
                target_shape=fields["target_shape"]
            ),
            instance_flexibility_policy=compute_v1.CapacityAdviceRequestInstanceFlexibilityPolicy(
                instance_selections={
                    name: compute_v1.CapacityAdviceRequestInstanceFlexibilityPolicyInstanceSelection(
                        machine_types=list(selection["machine_types"]),
                    )
                    for name, selection in selections.items()
                }
            ),
            instance_properties=compute_v1.CapacityAdviceRequestInstanceProperties(
                scheduling=compute_v1.CapacityAdviceRequestInstancePropertiesScheduling(
                    provisioning_model=fields["provisioning_model"]
                )
            ),
        )
        response = client.capacity(
            project=project_id,
            region=location,
            capacity_advice_request_resource=request_body,
        )
        scores: dict[str, float] = {}
        for recommendation in response.recommendations:
            value = float(recommendation.scores.obtainability)
            shards = list(recommendation.shards)
            if shards:
                for shard in shards:
                    if shard.machine_type:
                        scores[shard.machine_type] = value
            elif len(machine_types) == 1:
                scores[machine_types[0]] = value
        return scores

    return obtainability


def _step_digest(step_key: str) -> str:
    """The stable SHA-256 hex digest identifying one workflow step."""
    return hashlib.sha256(step_key.encode("utf-8")).hexdigest()


def _run_id_name_prefix(run_id: str) -> str:
    """A GCP-safe first :data:`_RUN_ID_NAME_CHARS` characters of ``run_id``.

    Characters outside ``[a-zA-Z0-9]`` become ``-``; the result is lowercased,
    so job names never carry characters GCP rejects.
    """
    safe = "".join(
        char if char.isalnum() and char.isascii() else "-" for char in run_id.lower()
    )
    return safe[:_RUN_ID_NAME_CHARS]


def _base_job_name(
    run_id: str, step_key: str, job_name_prefix: str | None = None
) -> str:
    """Collision-resistant, GCP-safe base job name for one step.

    The final GCP name is ``empiroar-<run id prefix>-<step digest>-<ts>``
    (the client appends its own timestamp), which stays unique when
    several submissions land in the same second. A ``job_name_prefix``
    replaces the run id portion so operators can recognize the job.
    """
    head = job_name_prefix or _run_id_name_prefix(run_id)
    return f"{head}-{_step_digest(step_key)[:_STEP_DIGEST_NAME_CHARS]}"


def _job_labels(
    run_id: str, step_key: str, extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Caller labels plus stable run/step correlation labels.

    The correlation labels never carry the raw step key value and cannot be
    overridden: caller keys are validated against them at construction.
    """
    return {
        **(extra or {}),
        _RUN_ID_LABEL_KEY: run_id,
        _STEP_DIGEST_LABEL_KEY: _step_digest(step_key)[:_STEP_DIGEST_NAME_CHARS],
    }


def _merge_environments(
    static: Mapping[str, str], command: Mapping[str, str]
) -> dict[str, str]:
    """Merge static and command environments deterministically.

    Identical duplicate values pass through; conflicting values and reserved
    ``INPUT_DIR``/``OUTPUT_DIR`` keys raise before any API call so a planned
    command can never describe different container behavior than submission.
    """
    merged = dict(static)
    for name, value in command.items():
        if name in _RESERVED_ENVIRONMENT_KEYS:
            raise InvalidConfigurationError(
                f"command env must not set {name!r}: GCP Batch injects it "
                "into every container and gc-batch provides no safe override "
                "contract"
            )
        existing = merged.get(name)
        if existing is not None and existing != value:
            raise InvalidConfigurationError(
                f"conflicting environment value for {name!r}: static config "
                f"specifies {existing!r} but the command specifies {value!r}"
            )
        merged[name] = value
    return merged


#: Sentinel so ``_status_from_job`` can reuse a state the caller already read.
_UNREAD_STATE: Final[object] = object()


def _read_job_state(job: GcpBatchJob) -> int | None:
    """Read one GCP Batch job's raw state value, ``None`` when unreadable.

    Real protos expose ``job.status.state`` as a ``JobStatus.State`` enum
    member (an ``int`` subclass); synthetic future values surface as plain
    ints, which this still returns for the mapping lookup. A non-integer
    state reads as ``None`` and is handled as unrecognized status.
    ``AttributeError`` is the narrow fallback for partial test doubles that
    omit ``status`` or ``state``.
    """
    try:
        state = job.status.state
    except AttributeError:
        return None
    if state is None:
        return None
    try:
        return int(state)
    except (TypeError, ValueError):
        return None


def _state_label(state: int | None) -> str:
    """A bounded human-readable label for one observed state value."""
    if state is None:
        return "<unreadable>"
    try:
        return JobStatus.State(state).name
    except ValueError:
        return f"<unknown:{state}>"


def _bounded_error_message(raw: str | None) -> str:
    """One bounded, sanitized failure message from GCP-derived text.

    ``get_failure_message`` output and GCP API exception text become
    persisted ``InvocationError.message`` values; this removes NULs, replaces
    the remaining C0 control characters with spaces, collapses to a non-empty
    string, and truncates past ``GCP_BATCH_MAX_ERROR_MESSAGE_CHARS`` so no
    proto dump or unbounded transport text is ever persisted.
    """
    text = raw or ""
    cleaned = "".join(
        (
            character
            if character == "\t" or character in "\n\r" or character >= " "
            else " "
        )
        for character in text.replace("\x00", "")
    ).strip()
    if not cleaned:
        cleaned = "(no failure details)"
    if len(cleaned) <= GCP_BATCH_MAX_ERROR_MESSAGE_CHARS:
        return cleaned
    suffix = "…(truncated)"
    available = GCP_BATCH_MAX_ERROR_MESSAGE_CHARS - len(suffix)
    return f"{cleaned[:available].rstrip()}{suffix}"


def _warn_unrecognized_state(short_name: str, state: int | None) -> None:
    """Emit one bounded diagnostic for unrecognized polling evidence.

    The logger is the invoker module's, not this module's: tests capture
    ``empiroar.workflows.invokers.gcp.batch``.
    """
    from empiroar.workflows.invokers.gcp.batch import _logger

    _logger.warning(
        "GCP Batch job %s reported unrecognized state %s; continuing to poll",
        short_name,
        _state_label(state),
    )


def _get_job_profile(job_profile: str) -> JobProfile:
    """Get the JobProfile object for the given job profile name."""
    profiles = _stable_job_profiles()
    job_profile_obj = profiles.get(job_profile)
    if job_profile_obj is None:
        available = ", ".join(sorted(profiles)) or "(none configured)"
        raise InvalidConfigurationError(
            f"unknown job_profile {job_profile!r}; available profiles: {available}"
        )
    return job_profile_obj


def _resolve_region(
    region: str | None,
    job_profile_obj: JobProfile | None,
) -> str:
    """Resolve one region for both the Batch resource and job allocation.

    An explicit ``region`` wins. For profiles that opt in, gc-batch detects
    the workspace region before using the profile's configured region.
    The active gcloud configuration is the fallback when no profile
    provides a region.
    """
    if region is not None:
        return region
    if job_profile_obj is not None and job_profile_obj.region_from_environment:
        if (workspace_region := gc_batch_utils.get_current_region()) is not None:
            return workspace_region
    if job_profile_obj is not None and job_profile_obj.regions:
        if len(job_profile_obj.regions) > 1:
            raise InvalidConfigurationError(
                "JobProfile has multiple `regions` values; expected at most one"
            )
        return _require_non_empty_string(job_profile_obj.regions[0], "region")
    if (gcloud_region := _get_gcloud_region()) is not None:
        return gcloud_region
    raise InvalidConfigurationError(
        "region is required unless the configured job_profile provides allowed regions"
    )


def _get_gcloud_region() -> str | None:
    """Return the region from the active gcloud configuration, ``None`` when unavailable."""
    try:
        result = subprocess.run(
            ["gcloud", "config", "get-value", "compute/region"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    region = result.stdout.strip()
    if not region or region == "(unset)":
        return None
    return region


def _resolve_project_id(project_id: str | None) -> str:
    """Resolve the owning project, falling back to ambient GCP auth.

    Raises:
        RuntimeError: When no project is configured or discoverable.
    """
    if project_id is None:
        project_id = _gcloud_project()
    if not isinstance(project_id, str) or not project_id:
        raise RuntimeError(
            "project_id was not provided and no GCP Cloud project "
            "could be resolved from the ambient gcloud configuration; "
            "pass project_id explicitly or configure the gcloud project"
        )
    return project_id


def _resolve_service_account(
    overrides: GcpBatchOverrides,
    job_profile_obj: JobProfile | None,
    job_profile_name: str | None,
) -> str | None:
    """Resolve the job's service account, ``None`` when none is needed.

    An explicit override always wins. Otherwise, when the selected job
    profile derives its account from the ambient gcloud account, that
    account is resolved here -- once, at construction.
    """
    if overrides.service_account is not None:
        return overrides.service_account
    if job_profile_obj is not None and job_profile_obj.service_account_from_gcloud:
        account = _current_account()
        if not isinstance(account, str) or not account:
            raise RuntimeError(
                f"job profile {job_profile_name!r} requires an authenticated "
                "GCP Cloud account"
            )
        return account
    return None
