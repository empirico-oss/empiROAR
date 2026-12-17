"""The GCP Cloud Batch execution backend.

:class:`GcpBatchInvoker` submits exactly one one-task GCP Cloud Batch job
per workflow step through the ``gc-batch`` client, then
translates the observed GCP lifecycle into stable workflow results. This
module is the only workflow-owned module allowed to import
``gc_batch`` or the GCP SDK (see
``tests/test_import_architecture.py``); importing the shared interfaces or the
subprocess backend never imports the ``gc_batch`` package or GCP SDK
modules.
"""

from __future__ import annotations

import json
import shlex
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

from empiroar.core import get_logger
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp import batch_submit
from empiroar.workflows.invokers.gcp.batch_config import (
    decode_invoker_config as decode_invoker_config,
    encode_invoker_config as encode_invoker_config,
)
from empiroar.workflows.invokers.gcp.batch_poll import (
    abandon_attempt as abandon_attempt,
    advance_walk as advance_walk,
    cancel_job as cancel_job,
    cancellation_timeout_result as cancellation_timeout_result,
    log_locations as log_locations,
    not_found_result as not_found_result,
    poll_job as poll_job,
    restart_preempted as restart_preempted,
    status_from_job as status_from_job,
    terminal_result as terminal_result,
)
from empiroar.workflows.invokers.gcp.batch_handle import (
    GcpBatchHandle as GcpBatchHandle,
)
from empiroar.workflows.invokers.gcp.batch_spec import (
    GcpBatchExecutionConfig as GcpBatchExecutionConfig,
    GcpBatchInputMount as GcpBatchInputMount,
    GcpBatchNetworkConfig as GcpBatchNetworkConfig,
    GcpBatchOverrides as GcpBatchOverrides,
    GcpBatchPlacement as GcpBatchPlacement,
    GcpBatchPreemptionRestart as GcpBatchPreemptionRestart,
    LandedPlacement as LandedPlacement,
    _require_bool as _require_bool,
    _require_number as _require_number,
    _require_optional_string as _require_optional_string,
    _require_positive_int as _require_positive_int,
    _resolve_instance_choices as _resolve_instance_choices,
    _validate_environment as _validate_environment,
    _validate_job_name_prefix as _validate_job_name_prefix,
    _validate_labels as _validate_labels,
    _validate_max_walk_passes as _validate_max_walk_passes,
    _require_non_empty_string,
)
from empiroar.workflows.invokers.gcp.batch_submit import (
    _base_job_name,
    _get_job_profile,
    _job_labels,
    _merge_environments,
    _require_supported_disk_type,
    _resolve_project_id,
    _resolve_region,
    _resolve_service_account,
    _stable_settings,
    _to_batch_disk_type,
    _to_batch_provisioning_model,
)
from empiroar.workflows.invokers.gcp.constants import (
    DEFAULT_BOOT_DISK_SIZE_GB,
    DEFAULT_BOOT_DISK_TYPE,
    DEFAULT_GCP_MACHINE_TYPE,
    DEFAULT_PLACEMENT_GRACE_SECONDS,
)
from empiroar.workflows.invokers.gcp.instance_selector import (
    BootDiskType,
    InstanceChoice,
    ProvisioningModel,
    ResolvedInstance,
    OrderedRanker,
    SpotObtainabilityRanker,
    WeightedRanker,
)
from empiroar.workflows.invokers.gcp.placement import (
    DefaultPoolStrategy,
    PlacementCandidate,
    PlacementWalk,
    log_pool_ranked,
)
from empiroar.workflows.invokers.interfaces import (
    InvocationHandle,
    Invoker,
)
from empiroar.workflows.logs import emit_debug
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    ToolCommand,
    validate_run_id,
    validate_tool_command,
)
from gc_batch.client import GCBatchClient
from gc_batch.models.batch_config import BatchClientConfig
from gc_batch.models.job_request import (
    BatchJobConfig,
    JobRequest,
)

if TYPE_CHECKING:
    from typing import Self

# Logger for bounded polling diagnostics and submit traces. Tests capture
# ``empiroar.workflows.invokers.gcp.batch``; helpers call this same logger.
_logger = get_logger(__name__)


class GcpBatchInvoker(Invoker):
    """Run each workflow step as a GCP Cloud Batch job.

    Configure the project, region, machine type, and container image for your
    Batch environment. The ambient project and profile-selected account are
    resolved during construction; the GCP client is created on first submit.
    For a built-in networking profile, provide a `job_profile` key
    (e.g. `all-of-us`) instead of
    specifying network options individually.

    Usage:
        >>> from empiroar.workflows import get_session_context
        >>> from empiroar.workflows.invokers.gcp.batch import (
        ...     GcpBatchInvoker,
        ...     GcpBatchOverrides,
        ... )
        >>> invoker = GcpBatchInvoker(
        ...     overrides=GcpBatchOverrides(
        ...         project_id="analysis-project",
        ...         docker_image=(
        ...             "us-central1-docker.pkg.dev/example/empiroar@sha256:..."
        ...         ),
        ...     ),
        ...     region="us-central1",
        ...     machine_type="n2-standard-8",
        ... )
        >>> ctx = get_session_context()
        >>> ctx.set_default_invoker(invoker)
    Args:
        machine_type: The GCP machine type for each job's VM, e.g.
            ``n2-standard-8``, or a :class:`GcpBatchPlacement` pool the
            walk tries. A string names a single configured machine.
        disk_type: The boot disk type, e.g. ``pd-balanced``; one of
            the :data:`BootDiskType` values, validated eagerly.
        disk_size_gb: The boot disk size in GB; must be a positive
            integer.
        provisioning_model: Optional VM provisioning model (``STANDARD``,
            ``SPOT``, or ``PREEMPTIBLE``); one of the
            :data:`ProvisioningModel` values, validated eagerly.
        environment: Optional static container environment merged into
            every command's environment; the reserved
            ``INPUT_DIR``/``OUTPUT_DIR`` keys are rejected.
        logs_bucket: Optional GCS bucket path (without ``gs://``) where
            job logs are written instead of Cloud Logging.
        job_profile: Optional name of a built-in job profile (currently
            ``all-of-us``) whose networking/VM settings are applied to
            every submitted job request. Resolved from the stable built-in
            profiles, so ambient ``GC_BATCH_*`` variables can never alter
            it.
        region: Optional GCP region jobs are submitted to, e.g.
            ``us-central1``. An explicit ``region`` takes precedence. If
            the job profile opts in, gc-batch detects the region from VM
            metadata or the active gcloud configuration before falling
            back to the profile's region. A profile used as a fallback
            must specify at most one region. If the profile provides no
            region, the invoker tries gcloud's ``compute/region`` and
            raises :class:`InvalidConfigurationError` if it is unset.
        network_config: Optional settings controlling the Batch job's
            network configuration. A `job_profile` can be provided to
            apply pre-set network configurations.
        overrides: Optional :class:`GcpBatchOverrides` for overriding default
            settings. For advanced debugging and testing purposes primarily.
        execution_config: Optional settings controlling how the invoker manages the Batch
            job execution lifecycle.
        placement_grace_seconds: Seconds a ``RESOURCE_POOL_EXHAUSTED`` job
            may stay scheduled before the walk abandons it; default 600,
            zero rejected.
        labels: Optional extra labels written on every job, e.g. to find
            and clean up a caller's jobs. Keys and values follow the GCP
            label rules (lowercase letters, digits, ``_``, ``-``; keys start
            with a letter; 63 characters at most); the keys
            ``empiroar-run-id``, ``empiroar-step-sha256`` and
            ``created-using`` are reserved, and the job's total including the
            labels the invoker and gc-batch write may not exceed GCP's 64.
        job_name_prefix: Optional human-readable prefix that replaces the
            run id portion of the job name, giving
            ``empiroar-<prefix>-<step digest>-<timestamp>``. Lowercase
            letters, digits and ``-``, starting with a letter, at most 32
            characters. The run id is not part of the name, so the
            caller owns uniqueness across runs.
        input_mount: Optional :class:`GcpBatchInputMount` mounting a GCS
            bucket path into every container; it is applied after the job
            profile.
        fallback_to_on_demand: When True and ``provisioning_model`` is
            ``SPOT`` or ``PREEMPTIBLE``, a walk that exhausts every
            candidate makes one last attempt on demand (``STANDARD``) with
            the first candidate. It is tried once, after the final pass, so
            it cannot be combined with ``max_walk_passes=None``.
        max_walk_passes: How many times the walk tries the whole candidate
            list before giving up; after the last candidate of a pass is
            abandoned it starts again from the first. ``None`` repeats until
            the caller's own timeout. Default 1, a single pass.
        preemption_restart: Optional :class:`GcpBatchPreemptionRestart`
            resubmitting a step whose Spot VM was preempted; requires a
            ``SPOT`` or ``PREEMPTIBLE`` ``provisioning_model``.
    Returns:
        A configured invoker to set as a session or tool default (or pass
        explicitly to an execution call).

    Raises:
        InvalidConfigurationError: If a constructor option is invalid or required region
            information is missing.
        RuntimeError: If an omitted project or profile account cannot be
            resolved during construction.
    """

    def __init__(
        self,
        machine_type: str | GcpBatchPlacement = DEFAULT_GCP_MACHINE_TYPE,
        *,
        disk_type: BootDiskType = DEFAULT_BOOT_DISK_TYPE,
        disk_size_gb: int = DEFAULT_BOOT_DISK_SIZE_GB,
        provisioning_model: ProvisioningModel | None = None,
        environment: Mapping[str, str] | None = None,
        logs_bucket: str | None = None,
        job_profile: str | None = None,
        region: str | None = None,
        network_config: GcpBatchNetworkConfig | None = None,
        overrides: GcpBatchOverrides | None = None,
        execution_config: GcpBatchExecutionConfig | None = None,
        placement_grace_seconds: int = DEFAULT_PLACEMENT_GRACE_SECONDS,
        labels: Mapping[str, str] | None = None,
        job_name_prefix: str | None = None,
        input_mount: GcpBatchInputMount | None = None,
        fallback_to_on_demand: bool = False,
        max_walk_passes: int | None = 1,
        preemption_restart: GcpBatchPreemptionRestart | None = None,
    ) -> None:
        """Configure a GCP Batch backend without submitting a job.

        Usage:
            >>> from empiroar.workflows.invokers.gcp.batch import GcpBatchOverrides
            >>> invoker = GcpBatchInvoker(
            ...     overrides=GcpBatchOverrides(
            ...         project_id="analysis-project",
            ...     ),
            ...     region="us-central1",
            ...     machine_type="n2-standard-8",
            ... )

        Args:
            See :class:`GcpBatchInvoker` for the description of every
            constructor option.

        Returns:
            None. The invoker is initialized in place.

        Raises:
            InvalidConfigurationError: If a configuration option is invalid or the region
                cannot be selected.
            RuntimeError: If an omitted project or profile-selected account
                cannot be resolved.
        """
        placement: GcpBatchPlacement | None
        if isinstance(machine_type, GcpBatchPlacement):
            placement = machine_type
            configured_machine = placement.instance_selector[0].machine_type
            batch_disk_type = _to_batch_disk_type(disk_type)
        else:
            configured_machine = _require_non_empty_string(machine_type, "machine_type")
            disk_type = _require_supported_disk_type(disk_type, configured_machine)
            batch_disk_type = _to_batch_disk_type(disk_type)
            placement = None
        overrides = overrides if overrides is not None else GcpBatchOverrides()
        disk_size_gb = _require_positive_int(disk_size_gb, "disk_size_gb")
        batch_provisioning_model = _to_batch_provisioning_model(provisioning_model)
        job_profile = _require_optional_string(job_profile, "job_profile")
        logs_bucket = _require_optional_string(logs_bucket, "logs_bucket")
        if logs_bucket is not None:
            logs_bucket = logs_bucket.rstrip("/")
        execution_config = (
            execution_config
            if execution_config is not None
            else GcpBatchExecutionConfig()
        )
        settings = _stable_settings()
        job_profile_obj = (
            _get_job_profile(job_profile) if job_profile is not None else None
        )
        network_config = network_config or GcpBatchNetworkConfig()
        region = _require_optional_string(region, "region")
        location = _resolve_region(region, job_profile_obj)
        frozen_environment = _validate_environment(environment, "environment")
        frozen_labels = _validate_labels(labels)
        job_name_prefix = _validate_job_name_prefix(job_name_prefix)
        max_walk_passes = _validate_max_walk_passes(max_walk_passes)
        fallback_to_on_demand = _require_bool(
            fallback_to_on_demand, "fallback_to_on_demand"
        )
        if input_mount is not None and not isinstance(input_mount, GcpBatchInputMount):
            raise InvalidConfigurationError(
                "input_mount must be a GcpBatchInputMount or None, "
                f"got {type(input_mount).__name__}"
            )
        if preemption_restart is not None and not isinstance(
            preemption_restart, GcpBatchPreemptionRestart
        ):
            raise InvalidConfigurationError(
                "preemption_restart must be a GcpBatchPreemptionRestart or "
                f"None, got {type(preemption_restart).__name__}"
            )
        if fallback_to_on_demand and max_walk_passes is None:
            raise InvalidConfigurationError(
                "fallback_to_on_demand cannot be combined with "
                "max_walk_passes=None: an unbounded walk never reaches the "
                "on-demand attempt"
            )
        if provisioning_model not in ("SPOT", "PREEMPTIBLE"):
            if fallback_to_on_demand:
                raise InvalidConfigurationError(
                    "fallback_to_on_demand requires provisioning_model SPOT "
                    "or PREEMPTIBLE"
                )
            if preemption_restart is not None:
                raise InvalidConfigurationError(
                    "preemption_restart requires provisioning_model SPOT or PREEMPTIBLE"
                )
        placement_grace_seconds = _require_positive_int(
            placement_grace_seconds, "placement_grace_seconds"
        )
        if placement is not None:
            resolved_selector = _resolve_instance_choices(
                placement.instance_selector,
                default_disk=disk_type,
            )
            if resolved_selector is None:
                raise InvalidConfigurationError(
                    "instance_selector must contain at least one choice"
                )
            placement = GcpBatchPlacement(
                instance_selector=resolved_selector,
                use_spot_placement_score=placement.use_spot_placement_score,
                spot_placement_algorithm=placement.spot_placement_algorithm,
                ranker=placement.ranker,
            )
            if placement.use_spot_placement_score and provisioning_model not in (
                "SPOT",
                "PREEMPTIBLE",
            ):
                raise InvalidConfigurationError(
                    "use_spot_placement_score requires provisioning_model "
                    "SPOT or PREEMPTIBLE"
                )
        # Fail-fast validation before sending to gc-batch
        BatchJobConfig(
            machine_type=configured_machine,
            boot_disk_size=disk_size_gb,
            boot_disk_type=batch_disk_type,
            provisioning_model=batch_provisioning_model,
        )
        project_id = _resolve_project_id(
            overrides.project_id or settings.default_project_id
        )
        service_account = _resolve_service_account(
            overrides, job_profile_obj, job_profile
        )

        self._settings = settings
        self._project_id = project_id
        self._location = location
        self._machine_type = configured_machine
        self._docker_image = overrides.docker_image
        self._executable = overrides.executable
        self._disk_type = batch_disk_type
        self._disk_size_gb = disk_size_gb
        self._provisioning_model = batch_provisioning_model
        self._job_profile_key = job_profile
        self._service_account = service_account
        # The resolved account is passed to each request. Disable the
        # profile's own ambient gcloud lookup in apply_profile.
        self._job_profile = (
            job_profile_obj.model_copy(update={"service_account_from_gcloud": False})
            if job_profile_obj is not None
            else None
        )
        self._network_config = network_config
        self._logs_bucket = logs_bucket
        self._logs_billing_project = overrides.logs_billing_project
        self._environment = frozen_environment
        self._labels = frozen_labels
        self._job_name_prefix = job_name_prefix
        self._input_mount = input_mount
        self._fallback_to_on_demand = fallback_to_on_demand
        self._max_walk_passes = max_walk_passes
        self._preemption_restart = preemption_restart
        # Handles by (run id, step key) so callers can ask where a step
        # landed. Entries are never evicted: the invoker is assumed to be
        # built per request, not shared for the life of a process.
        self._handles: dict[tuple[str, str], GcpBatchHandle] = {}
        self._handles_lock = threading.Lock()
        self._cancellation_timeout_seconds = (
            execution_config.cancellation_timeout_seconds
        )
        self._poll_interval_seconds = execution_config.poll_interval_seconds
        self._client: GCBatchClient | None = None
        self._client_lock = threading.Lock()
        # For serializing access to the Batch API
        self._api_lock = threading.Lock()
        self._placement = placement
        self._placement_grace_seconds = placement_grace_seconds
        self._advice_obtainability: (
            Callable[[Sequence[str], str], Mapping[str, float]] | None
        ) = None

    @property
    def executable(self) -> str:
        """Return the executable path used inside each container.

        Returns:
            The configured ``empiroar`` executable path.
        """
        return self._executable

    def _configured_instance(self) -> ResolvedInstance:
        return ResolvedInstance(
            machine_type=self._machine_type,
            disk_type=self._disk_type.value,
            weight=1,
        )

    def _pool(self) -> tuple[InstanceChoice, ...]:
        if self._placement is not None:
            return self._placement.instance_selector
        configured = self._configured_instance()
        return (
            InstanceChoice(
                machine_type=configured.machine_type,
                disk_type=configured.disk_type,
                weight=configured.weight,
            ),
        )

    def _spot_obtainability(self, machine_types: Sequence[str]) -> Mapping[str, float]:
        factory = self._get_advice_obtainability()
        model = (
            self._provisioning_model.value
            if self._provisioning_model is not None
            else "SPOT"
        )
        return factory(machine_types, model)

    def _get_advice_obtainability(
        self,
    ) -> Callable[[Sequence[str], str], Mapping[str, float]]:
        with self._client_lock:
            obtainability = self._advice_obtainability
            if obtainability is None:
                obtainability = batch_submit._default_advice_client_factory(
                    self._project_id, self._location
                )
                self._advice_obtainability = obtainability
        return obtainability

    def rank_pool(
        self, command: ToolCommand, context: InvocationContext
    ) -> tuple[ResolvedInstance, ...]:
        """Rank the configured pool once per submit, before any Batch job."""
        validate_tool_command(command)
        run_id = validate_run_id(getattr(context, "run_id", None))
        if self._placement is not None and self._placement.use_spot_placement_score:
            ranker: WeightedRanker | OrderedRanker | SpotObtainabilityRanker = (
                SpotObtainabilityRanker(
                    obtainability=self._spot_obtainability,
                    algorithm=self._placement.spot_placement_algorithm,
                )
            )
        elif self._placement is not None and self._placement.ranker == "ordered":
            ranker = OrderedRanker(configured=self._configured_instance())
        else:
            ranker = WeightedRanker(configured=self._configured_instance())
        ranked = ranker.rank(self._pool())
        log_pool_ranked(
            run_id=run_id,
            step_key=command.step_key,
            ranker_name=ranker.name,
            ranked=ranked,
        )
        return ranked

    def _ranker_name(self) -> str:
        """The configured ranker's log name."""
        if self._placement is None:
            return "weighted"
        if self._placement.use_spot_placement_score:
            return f"spot_{self._placement.spot_placement_algorithm}"
        return self._placement.ranker

    def submit_placement(
        self,
        candidates: Sequence[PlacementCandidate],
        context: InvocationContext,
    ) -> GcpBatchHandle:
        """Submit the first placement candidate and return immediately.

        ``poll`` advances the walk. Ranking has already happened.
        """
        if not candidates:
            raise InvalidConfigurationError(
                "placement walk requires at least one candidate"
            )
        run_id = validate_run_id(context.run_id)
        first = candidates[0]
        validate_tool_command(first.command)
        full_name, short_name = self._create_job(
            first.command, context, first.instance, first.provisioning_model
        )
        handle = GcpBatchHandle(
            invoker=self,
            full_name=full_name,
            short_name=short_name,
            submitted_at=batch_submit._monotonic(),
        )
        walk = PlacementWalk(
            candidates,
            grace_seconds=self._placement_grace_seconds,
            run_id=run_id,
            step_key=first.command.step_key,
            ranker_name=self._ranker_name(),
            max_passes=self._max_walk_passes,
            on_demand=self._on_demand_candidate(first),
            may_restart=self._preemption_restart is not None,
        )
        # A walk that can never replace the job keeps the view ``submit``
        # returned current. Otherwise the next view is published through the
        # cell when the job is replaced.
        if walk.may_replace_job:
            handle = handle.attach_walk(walk)
        else:
            handle.install_walk(walk)
        walk.record_attempt_job(full_name)
        with self._handles_lock:
            self._handles[(run_id, first.command.step_key)] = handle
        return handle

    def _on_demand_candidate(
        self, first: PlacementCandidate
    ) -> PlacementCandidate | None:
        """The one last-resort on-demand retry of ``first``, when enabled."""
        if not self._fallback_to_on_demand:
            return None
        return PlacementCandidate(
            command=first.command,
            instance=first.instance,
            metadata=first.metadata,
            provisioning_model="STANDARD",
        )

    def landed_placement(self, run_id: str, step_key: str) -> LandedPlacement | None:
        """Report where one submitted step's job ended up.

        Read this after the step is running or finished; the answer is the
        last landing, so it reflects replaced jobs, on-demand fallbacks,
        preemption restarts and pass resets. The record lives in this
        invoker instance only and is not persisted with the run.

        Args:
            run_id: The owning run's id, as ``ToolRun.run_id``.
            step_key: The step's key, as ``StepRun.step_key``.

        Returns:
            The landed placement, or ``None`` for an unknown step or one
            whose walk has not landed or settled on a job yet (including a
            walk that gave up).
        """
        # Read under the lock a restart holds while it swaps the job, so the
        # candidate, restart count and job name always belong together.
        with self._handles_lock:
            handle = self._handles.get((run_id, step_key))
            walk = handle.placement_walk() if handle is not None else None
            candidate = walk.landed_candidate if walk is not None else None
            if handle is None or walk is None or candidate is None:
                return None
            return LandedPlacement(
                candidate=candidate,
                provisioning_model=self._effective_model(candidate),
                restart_count=walk.restart_count,
                job_name=handle.current().full_resource_name,
            )

    def _effective_model(
        self, candidate: PlacementCandidate
    ) -> ProvisioningModel | None:
        """The provisioning model a candidate's job actually uses."""
        if candidate.provisioning_model is not None:
            return candidate.provisioning_model
        if self._provisioning_model is None:
            return None
        return cast(ProvisioningModel, self._provisioning_model.value)

    def submit(
        self, command: ToolCommand, context: InvocationContext
    ) -> GcpBatchHandle:
        """Submit one workflow step to GCP Cloud Batch.

        Intended primarily for internal use with the session's per-call
        coordinator; users generally should not call this method directly.

        Usage:
            The coordinator calls this once per planned step. Application
            code usually installs this invoker as a session or tool
            default (``ctx.set_default_invoker(invoker)``) or passes it
            explicitly to an execution call.

        Args:
            command: Executable, arguments, environment, and step identity
                prepared by the workflow coordinator.
            context: The owning run's identity prepared by the workflow
                coordinator.

        Returns:
            A handle for the accepted job. Its ``backend_id`` identifies the
            GCP Cloud Batch job.

        Raises:
            InvalidConfigurationError: If the command or context fails
                validation.
            RuntimeError: If the accepted job has no usable identity.
        """
        ranked = self.rank_pool(command, context)
        candidates = DefaultPoolStrategy().candidates(command, ranked)
        return self.submit_placement(candidates, context)

    def _create_job(
        self,
        command: ToolCommand,
        context: InvocationContext,
        instance: ResolvedInstance,
        provisioning_model: ProvisioningModel | None = None,
    ) -> tuple[str, str]:
        """Create one Batch job for ``instance`` and return full and short names.

        ``provisioning_model`` overrides the invoker's for this job only.
        """
        validate_tool_command(command)
        run_id = validate_run_id(context.run_id)
        merged_environment = _merge_environments(self._environment, command.env)
        job_config = BatchJobConfig(
            default_task_count=1,
            default_parallelism=1,
            machine_type=instance.machine_type,
            boot_disk_size=self._disk_size_gb,
            boot_disk_type=_to_batch_disk_type(instance.disk_type),
            user_env_dict=merged_environment,
            network=self._network_config.get_network_path(),
            subnetwork=self._network_config.get_subnetwork_path(self._location),
            service_account=self._service_account,
            use_private_address=self._network_config.use_private_address,
            zones=(
                list(self._network_config.zones)
                if self._network_config.zones is not None
                else None
            ),
            provisioning_model=(
                _to_batch_provisioning_model(provisioning_model)
                if provisioning_model is not None
                else self._provisioning_model
            ),
            logs_bucket=self._logs_bucket,
            logs_billing_project=self._logs_billing_project,
        )

        if self._job_profile is not None:
            job_config = job_config.apply_profile(
                self._job_profile, region=self._location
            )
            job_config = job_config.model_copy(
                update={
                    "machine_type": instance.machine_type,
                    "boot_disk_type": _to_batch_disk_type(instance.disk_type),
                }
            )
        if self._input_mount is not None:
            job_config = job_config.model_copy(
                update={
                    "input_bucket": self._input_mount.bucket,
                    "input_dir": self._input_mount.mount_path,
                    "input_billing_project": self._input_mount.billing_project,
                }
            )

        request = JobRequest(
            job_name=_base_job_name(run_id, command.step_key, self._job_name_prefix),
            docker_image=self._docker_image,
            # The gc-batch client space-joins command and args into one
            # ``bash -c`` string, so every token boundary must survive a
            # POSIX shell round trip; shlex quoting keeps safe tokens
            # verbatim and single-quotes the rest.
            command=shlex.quote(command.argv[0]),
            args=shlex.join(command.argv[1:]),
            config=job_config,
            labels=_job_labels(run_id, command.step_key, self._labels),
        )
        client = self._get_client()
        # Exactly one creation attempt and no retry: the timestamp
        # naming has no idempotency key yet, so a retry could duplicate work.
        emit_debug(
            _logger,
            "Submitting GCP Batch job request",
            extra={
                "event": "batch_job_submission",
                "request": request.model_dump(mode="json"),
                "run_id": run_id,
                "step_key": command.step_key,
            },
        )

        with self._api_lock:
            created = client.create_job(request)

        emit_debug(
            _logger,
            "GCP Batch job submission response",
            extra={
                "event": "batch_job_submission_response",
                "response": json.loads(type(created).to_json(created)),
                "run_id": run_id,
                "step_key": command.step_key,
            },
        )

        full_name = getattr(created, "name", None)
        if not isinstance(full_name, str) or not full_name:
            raise RuntimeError(
                "GCP Batch create_job returned a job without a name; "
                "cannot persist backend identity"
            )

        short_name = full_name.split("/")[-1]
        if not short_name:
            raise RuntimeError(
                "GCP Batch create_job returned an unusable job name; "
                "cannot persist backend identity"
            )
        return full_name, short_name

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        """Check the current workflow status of a submitted Batch job.

        The state mapping lives in :func:`poll_job`. This method stays the
        public contract the coordinator calls.
        """
        return poll_job(self, handle)

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        """Get terminal details for a submitted Batch job, if available.

        Usage:
            ``result = invoker.result(handle)``

        Args:
            handle: The handle returned by this invoker's ``submit`` method.

        Returns:
            The exact cached terminal object once it exists, otherwise
            ``None``.

        Raises:
            ValueError: If the handle is not owned by this invoker.
        """
        owned = self._require_handle(handle)
        return owned.current().cached_result()

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        """Request cancellation and wait up to the configured timeout.

        The wait loop lives in :func:`cancel_job`. This method stays the
        public contract.
        """
        cancel_job(self, handle, force=force)

    def to_config(self) -> Mapping[str, JSONValue]:
        """Return the invoker settings recorded with a run.

        The field mapping lives in :func:`encode_invoker_config`. This
        method stays the public contract callers and run metadata use.
        """
        return encode_invoker_config(self)

    @classmethod
    def from_config(cls, config: Mapping[str, JSONValue]) -> Self:
        """Reconstruct this invoker from its persisted ``to_config()`` mapping.

        The strict inverse of :meth:`to_config`. Field decoding and
        construction live in :func:`decode_invoker_config`, which still
        constructs through the public constructor and normalizes constructor
        failures to :class:`InvalidConfigurationError`.
        """
        return decode_invoker_config(config, cls)

    def _get_client(self) -> GCBatchClient:
        """Create the ADC-resolving client once, on first submission."""
        with self._client_lock:
            client = self._client
            if client is None:
                client = batch_submit._default_client_factory(
                    BatchClientConfig(
                        project_id=self._project_id,
                        location=self._location,
                        settings=self._settings,
                    )
                )
                self._client = client
        return client

    def _require_handle(self, handle: InvocationHandle) -> GcpBatchHandle:
        """Reject foreign handles and handles from another invoker instance."""
        if not isinstance(handle, GcpBatchHandle) or not handle.is_owned_by(self):
            raise ValueError(
                "handle is not a private GCP Batch handle owned by this "
                "GcpBatchInvoker instance"
            )
        return handle
