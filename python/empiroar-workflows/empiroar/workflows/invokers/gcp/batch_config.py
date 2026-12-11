"""Persisted GCP Batch invoker config, the strict inverse of construction.

``to_config`` / ``from_config`` stay methods on :class:`GcpBatchInvoker`.
These functions hold the field mapping so the invoker module keeps the
class. Field names, optional-key rules, and the exception boundary are
unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, TypeVar, cast

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.batch_spec import (
    GcpBatchExecutionConfig,
    GcpBatchNetworkConfig,
    GcpBatchOverrides,
    GcpBatchPlacement,
    _decode_input_mount,
    _decode_instance_selector,
    _decode_network_path,
    _decode_preemption_restart,
    _decode_subnetwork_path,
    _encode_instance_selector,
    _require_bool,
    _require_non_empty_string,
    _require_number,
    _require_optional_string,
    _require_positive_int,
    _require_spot_algorithm,
)
from empiroar.workflows.invokers.gcp.constants import GCP_BATCH_INVOKER_TYPE
from empiroar.workflows.invokers.gcp.instance_selector import (
    BootDiskType,
    PoolRanker,
    ProvisioningModel,
)
from empiroar.workflows.invokers.interfaces import _strict_invoker_config
from empiroar.workflows.model import JSONValue

if TYPE_CHECKING:
    from empiroar.workflows.invokers.gcp.batch import GcpBatchInvoker

_InvokerT = TypeVar("_InvokerT", bound="GcpBatchInvoker")

#: The exact non-discriminator fields :meth:`GcpBatchInvoker.to_config`
#: emits; ``from_config`` accepts this set and nothing else.
_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "project_id",
        "location",
        "machine_type",
        "docker_image",
        "executable",
        "disk_type",
        "disk_size_gb",
        "provisioning_model",
        "job_profile",
        "service_account",
        "network",
        "subnetwork",
        "use_private_address",
        "zones",
        "logs_bucket",
        "logs_billing_project",
        "environment",
        "cancellation_timeout_seconds",
        "poll_interval_seconds",
        "instance_selector",
        "placement_grace_seconds",
        "use_spot_placement_score",
        "spot_placement_algorithm",
    }
)

#: Fields :meth:`GcpBatchInvoker.to_config` emits only when the matching
#: option is set, so a config recorded without them stays byte-identical to
#: what earlier releases wrote; ``from_config`` accepts them as absent.
_OPTIONAL_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "labels",
        "job_name_prefix",
        "input_mount",
        "ranker",
        "fallback_to_on_demand",
        "max_walk_passes",
        "preemption_restart",
    }
)


def encode_invoker_config(invoker: GcpBatchInvoker) -> Mapping[str, JSONValue]:
    """Return the invoker settings recorded with a run.

    Returns:
        A fresh mapping carrying the stable
        ``"GcpBatchInvoker"`` type discriminator followed by the
        configured project, machine, image, networking, environment,
        and timeout settings in the flat stable shape run metadata
        has always persisted.
    """
    config: dict[str, JSONValue] = {
        "type": GCP_BATCH_INVOKER_TYPE,
        "project_id": invoker._project_id,
        "location": invoker._location,
        "machine_type": invoker._machine_type,
        "docker_image": invoker._docker_image,
        "executable": invoker._executable,
        # The private state holds gc-batch enum members; only their plain
        # string values are ever persisted.
        "disk_type": invoker._disk_type.value,
        "disk_size_gb": invoker._disk_size_gb,
        "provisioning_model": (
            invoker._provisioning_model.value
            if invoker._provisioning_model is not None
            else None
        ),
        "job_profile": invoker._job_profile_key,
        "service_account": invoker._service_account,
        "network": invoker._network_config.get_network_path(),
        "subnetwork": invoker._network_config.get_subnetwork_path(invoker._location),
        "use_private_address": invoker._network_config.use_private_address,
        "zones": (
            list(invoker._network_config.zones)
            if invoker._network_config.zones is not None
            else None
        ),
        "logs_bucket": invoker._logs_bucket,
        "logs_billing_project": invoker._logs_billing_project,
        "environment": dict(invoker._environment),
        "cancellation_timeout_seconds": invoker._cancellation_timeout_seconds,
        "poll_interval_seconds": invoker._poll_interval_seconds,
        "instance_selector": cast(
            "JSONValue",
            _encode_instance_selector(
                None
                if invoker._placement is None
                else invoker._placement.instance_selector
            ),
        ),
        "placement_grace_seconds": invoker._placement_grace_seconds,
        "use_spot_placement_score": (
            False
            if invoker._placement is None
            else invoker._placement.use_spot_placement_score
        ),
        "spot_placement_algorithm": (
            "max"
            if invoker._placement is None
            else invoker._placement.spot_placement_algorithm
        ),
    }
    # Optional keys appear only when set, keeping configs recorded
    # without them identical to earlier releases.
    if invoker._labels:
        config["labels"] = dict(sorted(invoker._labels.items()))
    if invoker._placement is not None and invoker._placement.ranker != "weighted":
        config["ranker"] = invoker._placement.ranker
    if invoker._job_name_prefix is not None:
        config["job_name_prefix"] = invoker._job_name_prefix
    if invoker._fallback_to_on_demand:
        config["fallback_to_on_demand"] = True
    if invoker._max_walk_passes != 1:
        config["max_walk_passes"] = invoker._max_walk_passes
    if invoker._preemption_restart is not None:
        config["preemption_restart"] = {
            "limit": invoker._preemption_restart.limit,
            "provisioning_model": invoker._preemption_restart.provisioning_model,
        }
    if invoker._input_mount is not None:
        config["input_mount"] = {
            "bucket": invoker._input_mount.bucket,
            "mount_path": invoker._input_mount.mount_path,
            "billing_project": invoker._input_mount.billing_project,
        }
    return config


def decode_invoker_config(
    config: Mapping[str, JSONValue], cls: type[_InvokerT]
) -> _InvokerT:
    """Reconstruct this invoker from its persisted ``to_config()`` mapping.

    The strict inverse of :meth:`to_config`: the mapping must carry the
    ``"GcpBatchInvoker"`` discriminator and exactly the emitted
    fields, and every value is rebuilt through the public constructor
    -- so the flat ``network``/``subnetwork`` resource paths are
    stripped back to bare names (a cross-region subnetwork or a path
    of any other shape is rejected), the recorded ``location`` becomes
    the constructor ``region`` (gcloud region discovery is never
    consulted). The stored project and service account are used directly;
    the GCP client stays lazy exactly as at ordinary construction.

    Usage:
        ``invoker = GcpBatchInvoker.from_config(recorded_config)``

    Args:
        config: The mapping a previous ``to_config()`` call recorded;
            copied, never mutated.
        cls: The public invoker class. Construction stays on that
            constructor so a subclass ``from_config`` rebuilds itself.

    Returns:
        One newly constructed invoker whose own ``to_config()`` emits
        the input mapping exactly.

    Raises:
        InvalidConfigurationError: If the discriminator names another
            invoker, a field is missing or unknown, a flattened
            network path does not match the exact emitted resource
            shape, the private-network triple is inconsistent, or the
            constructor rejects a reconstructed option.
    """
    stored = _strict_invoker_config(
        config,
        invoker_type=GCP_BATCH_INVOKER_TYPE,
        fields=_CONFIG_FIELDS,
        optional_fields=_OPTIONAL_CONFIG_FIELDS,
    )
    location = _require_non_empty_string(stored["location"], "location")
    machine_type = _require_non_empty_string(stored["machine_type"], "machine_type")
    docker_image = _require_non_empty_string(stored["docker_image"], "docker_image")
    executable = _require_non_empty_string(stored["executable"], "executable")
    disk_type = cast(
        BootDiskType,
        _require_non_empty_string(stored["disk_type"], "disk_type"),
    )
    disk_size_gb = cast(int, stored["disk_size_gb"])
    provisioning_model = cast(
        "ProvisioningModel | None",
        _require_optional_string(stored["provisioning_model"], "provisioning_model"),
    )
    job_profile = _require_optional_string(stored["job_profile"], "job_profile")
    service_account = _require_optional_string(
        stored["service_account"], "service_account"
    )
    logs_bucket = _require_optional_string(stored["logs_bucket"], "logs_bucket")
    try:
        network_config = GcpBatchNetworkConfig(
            network=_decode_network_path(stored["network"]),
            subnetwork=_decode_subnetwork_path(stored["subnetwork"], location),
            # StrictBool on the frozen model rejects every non-bool value,
            # and the model coerces the persisted list back to its tuple.
            use_private_address=cast(bool, stored["use_private_address"]),
            zones=cast("tuple[str, ...] | None", stored["zones"]),
        )
        overrides = GcpBatchOverrides(
            project_id=_require_optional_string(stored["project_id"], "project_id"),
            docker_image=docker_image,
            executable=executable,
            service_account=service_account,
            logs_billing_project=_require_optional_string(
                stored["logs_billing_project"], "logs_billing_project"
            ),
        )
        execution_config = GcpBatchExecutionConfig(
            cancellation_timeout_seconds=_require_number(
                stored["cancellation_timeout_seconds"],
                "cancellation_timeout_seconds",
            ),
            poll_interval_seconds=_require_number(
                stored["poll_interval_seconds"], "poll_interval_seconds"
            ),
        )
        decoded_selector = _decode_instance_selector(stored["instance_selector"])
        use_spot_placement_score = _require_bool(
            stored["use_spot_placement_score"], "use_spot_placement_score"
        )
        spot_placement_algorithm = _require_spot_algorithm(
            stored["spot_placement_algorithm"]
        )
        if decoded_selector is None:
            if "ranker" in stored:
                raise InvalidConfigurationError(
                    "ranker requires an instance_selector pool"
                )
            if use_spot_placement_score:
                raise InvalidConfigurationError(
                    "use_spot_placement_score requires instance_selector "
                    "with 2 to 5 choices"
                )
            reconstructed_machine = machine_type
        else:
            reconstructed_machine = GcpBatchPlacement(
                instance_selector=decoded_selector,
                use_spot_placement_score=use_spot_placement_score,
                spot_placement_algorithm=spot_placement_algorithm,
                ranker=cast("PoolRanker", stored.get("ranker", "weighted")),
            )
        return cls(
            machine_type=reconstructed_machine,
            disk_type=disk_type,
            disk_size_gb=disk_size_gb,
            provisioning_model=provisioning_model,
            environment=cast("Mapping[str, str] | None", stored["environment"]),
            logs_bucket=logs_bucket,
            job_profile=job_profile,
            region=location,
            network_config=network_config,
            overrides=overrides,
            execution_config=execution_config,
            placement_grace_seconds=_require_positive_int(
                stored["placement_grace_seconds"], "placement_grace_seconds"
            ),
            labels=cast("Mapping[str, str] | None", stored.get("labels")),
            job_name_prefix=cast("str | None", stored.get("job_name_prefix")),
            input_mount=_decode_input_mount(stored.get("input_mount")),
            fallback_to_on_demand=_require_bool(
                stored.get("fallback_to_on_demand", False),
                "fallback_to_on_demand",
            ),
            max_walk_passes=cast("int | None", stored.get("max_walk_passes", 1)),
            preemption_restart=_decode_preemption_restart(
                stored.get("preemption_restart")
            ),
        )
    except (TypeError, ValueError) as error:
        # Model construction raises its own exception classes. Persisted
        # configs have one stable decode contract, so normalize those
        # details while retaining the field-level validation evidence.
        raise InvalidConfigurationError(
            f"invalid GcpBatchInvoker config: {error}"
        ) from error
