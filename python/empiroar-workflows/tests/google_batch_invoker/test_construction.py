"""GcpBatchInvoker construction and config-shape tests.

Constructor validation without client construction, the strict config
inverse, and credential-free serialization. Every test patches the
module-level client factory seam (usually via ``_make_invoker``), so no
test resolves Application Default Credentials or reaches the network.
"""

from __future__ import annotations

from typing import Any, get_args

import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
import pytest
from pydantic import ValidationError
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchExecutionConfig,
    GcpBatchInvoker,
    GcpBatchNetworkConfig,
    GcpBatchOverrides,
    ProvisioningModel,
)
from gc_batch.models.job_request import BatchBootDiskType
from gc_batch.constants import BatchProvisioningModel

from .support import (
    BASIC_KWARGS,
    RecordingFactory,
    _make_invoker,
)


class TestConstructionValidation:
    def test_construction_does_not_instantiate_the_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        _make_invoker(monkeypatch, factory)
        assert factory.calls == 0, "constructing the invoker must not create a client"

    def test_construction_without_a_factory_seam_needs_no_credentials(self) -> None:
        """Default seams still defer ADC resolution until first submit."""
        GcpBatchInvoker(**BASIC_KWARGS)

    def test_omitted_project_is_resolved_at_construction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def resolve_project() -> str:
            nonlocal calls
            calls += 1
            return "resolved-project"

        monkeypatch.setattr(
            batch_submit_module, "_default_client_factory", RecordingFactory()
        )
        monkeypatch.setattr(batch_submit_module, "_gcloud_project", resolve_project)
        invoker = GcpBatchInvoker(
            region="us-central1",
            machine_type="n2-standard-8",
        )
        assert calls == 1
        assert invoker.to_config()["project_id"] == "resolved-project"

    def test_region_defaults_to_the_profile_first_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            overrides=GcpBatchOverrides(),
            job_profile="all-of-us",
            project_resolver=lambda: "resolved-project",
            account_resolver=lambda: "tester@example.com",
        )
        assert invoker.to_config()["location"] == "us-central1"

    def test_explicit_region_beats_profile_derivation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            region="us-east1",
            job_profile="all-of-us",
            account_resolver=lambda: "tester@example.com",
        )
        assert invoker.to_config()["location"] == "us-east1"

    def test_region_is_required_without_a_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            batch_submit_module, "_default_client_factory", RecordingFactory()
        )
        monkeypatch.setattr(batch_submit_module, "_get_gcloud_region", lambda: None)
        with pytest.raises(InvalidConfigurationError, match="region"):
            GcpBatchInvoker(machine_type="n2-standard-8")

    def test_region_falls_back_to_the_gcloud_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            batch_submit_module, "_default_client_factory", RecordingFactory()
        )
        monkeypatch.setattr(
            batch_submit_module, "_get_gcloud_region", lambda: "us-west1"
        )
        monkeypatch.setattr(
            batch_submit_module, "_gcloud_project", lambda: "resolved-project"
        )
        invoker = GcpBatchInvoker(machine_type="n2-standard-8")
        assert invoker.to_config()["location"] == "us-west1"

    def test_explicit_region_beats_the_gcloud_region(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def resolve_region() -> str:
            nonlocal calls
            calls += 1
            return "us-west1"

        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            region="us-east1",
            region_resolver=resolve_region,
        )
        assert invoker.to_config()["location"] == "us-east1"
        assert calls == 0

    def test_unknown_job_profile_is_rejected_with_available_names(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="all-of-us"):
            _make_invoker(monkeypatch, RecordingFactory(), job_profile="missing")

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("machine_type", ""),
            ("disk_type", ""),
            ("provisioning_model", ""),
            ("logs_bucket", ""),
        ],
    )
    def test_string_fields_must_be_non_empty(
        self, monkeypatch: pytest.MonkeyPatch, field: str, value: Any
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match=field):
            _make_invoker(monkeypatch, RecordingFactory(), **{field: value})

    @pytest.mark.parametrize("field", ["network", "subnetwork"])
    def test_network_strings_must_be_non_empty(self, field: str) -> None:
        with pytest.raises(InvalidConfigurationError, match=field):
            GcpBatchNetworkConfig(**{field: ""})

    @pytest.mark.parametrize(
        "field",
        [
            "project_id",
            "docker_image",
            "executable",
            "service_account",
            "logs_billing_project",
        ],
    )
    def test_override_strings_must_be_non_empty(self, field: str) -> None:
        with pytest.raises(InvalidConfigurationError, match=field):
            GcpBatchOverrides(**{field: ""})

    @pytest.mark.parametrize("field", ["machine_type"])
    def test_required_strings_reject_non_strings(
        self, monkeypatch: pytest.MonkeyPatch, field: str
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match=field):
            _make_invoker(monkeypatch, RecordingFactory(), **{field: 42})

    def test_region_rejects_non_strings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(InvalidConfigurationError, match="region"):
            _make_invoker(monkeypatch, RecordingFactory(), region=42)  # type: ignore[arg-type]

    def test_region_rejects_empty_strings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="region"):
            _make_invoker(monkeypatch, RecordingFactory(), region="")

    def test_region_on_a_model_validator_raised_error_surfaces_unwrapped(self) -> None:
        """Validator-raised ``InvalidConfigurationError`` is not wrapped.

        Pydantic wraps ``ValueError`` raised inside a model validator in
        ``pydantic_core.ValidationError``; because
        :class:`InvalidConfigurationError` is not a ``ValueError``, the
        documented exception type propagates unwrapped from
        ``GcpBatchNetworkConfig(use_private_address=True)``.
        """
        with pytest.raises(InvalidConfigurationError):
            GcpBatchNetworkConfig(use_private_address=True)

    def test_poll_interval_validator_error_surfaces_unwrapped(self) -> None:
        """``GcpBatchExecutionConfig`` validator errors propagate unwrapped."""
        with pytest.raises(InvalidConfigurationError):
            GcpBatchExecutionConfig(poll_interval_seconds=0.0)

    def test_location_is_rejected_as_an_override(self) -> None:
        with pytest.raises(ValidationError, match="location"):
            GcpBatchOverrides(location="us-central1")  # type: ignore[call-arg]

    def test_override_strings_reject_non_strings(self) -> None:
        with pytest.raises(ValidationError, match="service_account"):
            GcpBatchOverrides(service_account=42)  # type: ignore[arg-type]

    def test_missing_region_is_rejected_without_a_job_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="region"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                overrides=GcpBatchOverrides(),
                region=None,
            )

    def test_provisioning_model_is_validated_eagerly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="provisioning_model"):
            _make_invoker(
                monkeypatch, RecordingFactory(), provisioning_model="RESERVED"
            )

    def test_boot_disk_type_is_validated_eagerly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="disk_type"):
            _make_invoker(monkeypatch, RecordingFactory(), disk_type="pd-bogus")

    def test_boot_disk_type_must_be_supported_by_the_machine_family(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(
            InvalidConfigurationError,
            match="hyperdisk-balanced.*n2-standard-8",
        ):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                machine_type="n2-standard-8",
                disk_type="hyperdisk-balanced",
            )

    def test_unparseable_machine_type_is_a_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="machine_type.*bogus"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                machine_type="bogus",
            )

    def test_legacy_custom_machine_type_accepts_persistent_disks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            machine_type="custom-8-32768",
            disk_type="pd-balanced",
        )

        assert invoker.to_config()["machine_type"] == "custom-8-32768"

    @pytest.mark.parametrize("model", get_args(ProvisioningModel))
    def test_provisioning_model_literal_values_are_accepted(
        self, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        invoker = _make_invoker(
            monkeypatch, RecordingFactory(), provisioning_model=model
        )
        stored = invoker.to_config()["provisioning_model"]
        assert stored == model
        assert type(stored) is str

    @pytest.mark.parametrize("disk_type", ["pd-standard", "pd-balanced", "pd-ssd"])
    def test_boot_disk_type_literal_values_are_accepted(
        self, monkeypatch: pytest.MonkeyPatch, disk_type: str
    ) -> None:
        invoker = _make_invoker(monkeypatch, RecordingFactory(), disk_type=disk_type)
        stored = invoker.to_config()["disk_type"]
        assert stored == disk_type
        assert type(stored) is str

    @pytest.mark.parametrize(
        "disk_type",
        [
            "hyperdisk-balanced",
            "hyperdisk-balanced-high-availability",
            "hyperdisk-extreme",
        ],
    )
    def test_hyperdisk_types_are_accepted_for_supported_machine_families(
        self, monkeypatch: pytest.MonkeyPatch, disk_type: str
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            machine_type="c4-standard-8",
            disk_type=disk_type,
        )

        assert invoker.to_config()["disk_type"] == disk_type

    def test_runtime_gc_batch_enum_members_persist_as_plain_strings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Untyped callers passing gc-batch enum members stay plain strings.

        The public surface accepts only the workflow-owned ``Literal`` values,
        but Python does not enforce ``Literal`` at runtime: a ``str``-subclass
        gc-batch enum member that reaches the invoker anyway resolves to the
        same enum member the invoker stores privately, and ``to_config()``
        serializes the ``.value`` back to a plain string, so an enum repr can
        never leak into persisted config or a submitted payload.
        """
        overrides: dict[str, Any] = {
            "disk_type": BatchBootDiskType.PD_SSD,
            "provisioning_model": BatchProvisioningModel.SPOT,
        }
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, **overrides)
        stored = invoker.to_config()
        assert stored["disk_type"] == "pd-ssd"
        assert stored["provisioning_model"] == "SPOT"
        assert type(stored["disk_type"]) is str
        assert type(stored["provisioning_model"]) is str

    @pytest.mark.parametrize(
        "field", ["cancellation_timeout_seconds", "poll_interval_seconds"]
    )
    @pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
    def test_intervals_must_be_positive_finite_numbers(
        self, field: str, value: Any
    ) -> None:
        """Values that pass the ``StrictFloat`` type check fail the validator.

        The validator raises :class:`InvalidConfigurationError`, which is
        deliberately not a ``ValueError``, so Pydantic cannot wrap it in a
        ``ValidationError`` and the documented type propagates.
        """
        with pytest.raises(InvalidConfigurationError, match=field):
            GcpBatchExecutionConfig(**{field: value})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field", ["cancellation_timeout_seconds", "poll_interval_seconds"]
    )
    @pytest.mark.parametrize("value", [True, "5", None])
    def test_intervals_reject_non_float_values_before_validation(
        self, field: str, value: Any
    ) -> None:
        """Type errors still raise Pydantic's ``ValidationError``."""
        with pytest.raises(ValidationError, match=field):
            GcpBatchExecutionConfig(**{field: value})  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [0, -4, True, 3.5, "30"])
    def test_boot_disk_size_must_be_a_positive_integer(
        self, monkeypatch: pytest.MonkeyPatch, value: Any
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="disk_size_gb"):
            _make_invoker(monkeypatch, RecordingFactory(), disk_size_gb=value)

    def test_non_bool_use_private_address_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="use_private_address"):
            GcpBatchNetworkConfig(use_private_address="yes")  # type: ignore[arg-type]

    def test_get_network_path_qualifies_the_network_name(self) -> None:
        settings = GcpBatchNetworkConfig(
            network="net",
            subnetwork="sub",
            use_private_address=True,
        )

        assert settings.get_network_path() == "global/networks/net"

    def test_get_subnetwork_path_qualifies_the_subnetwork_name(self) -> None:
        settings = GcpBatchNetworkConfig(
            network="net",
            subnetwork="sub",
            use_private_address=True,
        )

        assert (
            settings.get_subnetwork_path("us-central1")
            == "regions/us-central1/subnetworks/sub"
        )

    def test_network_path_methods_preserve_missing_settings(self) -> None:
        settings = GcpBatchNetworkConfig()

        assert settings.get_network_path() is None
        assert settings.get_subnetwork_path("us-central1") is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"network": "net"},
            {"subnetwork": "sub"},
            {
                "network": "net",
                "subnetwork": "sub",
            },
            {"use_private_address": True},
            {"use_private_address": True, "network": "net"},
        ],
    )
    def test_partial_network_triples_are_rejected(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(InvalidConfigurationError, match="network"):
            GcpBatchNetworkConfig(**kwargs)

    def test_complete_network_triple_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            region="us-central1",
            network_config=GcpBatchNetworkConfig(
                network="net",
                subnetwork="sub",
                use_private_address=True,
            ),
        )
        config = invoker.to_config()
        assert config["network"] == "global/networks/net"
        assert config["subnetwork"] == "regions/us-central1/subnetworks/sub"
        assert config["use_private_address"] is True

    @pytest.mark.parametrize(
        "value",
        [{1: "a"}, {"a": 2}, [("a", "b")]],
    )
    def test_environment_must_map_strings_to_strings(
        self, monkeypatch: pytest.MonkeyPatch, value: Any
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="environment"):
            _make_invoker(monkeypatch, RecordingFactory(), environment=value)

    def test_environment_rejects_embedded_nuls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="environment"):
            _make_invoker(monkeypatch, RecordingFactory(), environment={"A\x00": "1"})
        with pytest.raises(InvalidConfigurationError, match="environment"):
            _make_invoker(monkeypatch, RecordingFactory(), environment={"A": "1\x00"})

    @pytest.mark.parametrize("key", ["INPUT_DIR", "OUTPUT_DIR"])
    def test_environment_rejects_reserved_container_keys(
        self, monkeypatch: pytest.MonkeyPatch, key: str
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match=key):
            _make_invoker(
                monkeypatch, RecordingFactory(), environment={key: "/elsewhere"}
            )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("zones", "us-central1-a"),
        ],
    )
    def test_locations_must_be_sequences(self, field: str, value: Any) -> None:
        """Type errors still raise Pydantic's ``ValidationError``."""
        with pytest.raises(ValidationError, match=field):
            GcpBatchNetworkConfig(**{field: value})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("zones", [""]),
        ],
    )
    def test_locations_must_be_sequences_of_non_empty_strings(
        self, field: str, value: Any
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match=field):
            GcpBatchNetworkConfig(**{field: value})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("zones", ["zones/us-central1-a"]),
        ],
    )
    def test_locations_reject_qualified_prefixes(
        self, field: str, value: list[str]
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="unqualified"):
            GcpBatchNetworkConfig(**{field: value})

    def test_network_config_is_frozen(self) -> None:
        settings = GcpBatchNetworkConfig()
        with pytest.raises(ValidationError, match="frozen"):
            settings.use_private_address = False  # type: ignore[misc]

    def test_no_network_config_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = _make_invoker(monkeypatch, RecordingFactory()).to_config()
        assert config["network"] is None
        assert config["subnetwork"] is None
        assert config["use_private_address"] is False

    @pytest.mark.parametrize(
        ("option", "raw_document"),
        [
            (
                "input_mount",
                {"bucket": "b", "mount_path": "/work", "billing_project": None},
            ),
            ("preemption_restart", {"limit": 1, "provisioning_model": "STANDARD"}),
        ],
    )
    def test_constructor_requires_typed_policies(
        self, monkeypatch: pytest.MonkeyPatch, option: str, raw_document: dict[str, Any]
    ) -> None:
        # These are valid persisted shapes, but the direct constructor takes
        # policy objects rather than decoding a raw document.
        with pytest.raises(InvalidConfigurationError, match=option):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                provisioning_model="SPOT",
                **{option: raw_document},
            )
