"""GcpBatchInvoker config round-trip, isolation, and alias tests.

Stable credential-free serialization, ambient ``GCP_*`` / ``GC_BATCH_*``
isolation, the closed config decoder, workflow-owned ``Literal`` aliases,
and default-image derivation. Every test patches the module-level client
factory seam (usually via ``_make_invoker``), so no test resolves
Application Default Credentials or reaches the network.
"""

from __future__ import annotations

import json
from typing import Any, Callable, get_args
from unittest.mock import MagicMock, patch

import empiroar.workflows.invokers.gcp.constants as constants_module
import pytest
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers import invoker_from_config
from empiroar.workflows.invokers.gcp.instance_selector import InstanceChoice
from empiroar.workflows.invokers.gcp.constants import (
    DEFAULT_BOOT_DISK_SIZE_GB,
    DEFAULT_CANCELLATION_TIMEOUT_SECONDS,
    DEFAULT_EMPIROAR_DOCKER_IMAGE,
    DEFAULT_EMPIROAR_EXECUTABLE,
    DEFAULT_PLACEMENT_GRACE_SECONDS,
    DEFAULT_POLL_INTERVAL_SECONDS,
)
from empiroar.workflows.invokers.gcp.batch import (
    BootDiskType,
    GcpBatchExecutionConfig,
    GcpBatchInputMount,
    GcpBatchInvoker,
    GcpBatchNetworkConfig,
    GcpBatchOverrides,
    GcpBatchPreemptionRestart,
    ProvisioningModel,
)
from empiroar.workflows.invokers.gcp.batch_submit import _gcloud_project
from gc_batch.constants import BatchProvisioningModel
from gc_batch.models.job_request import BatchBootDiskType
from google.auth.exceptions import DefaultCredentialsError

from .support import (
    DOCKER_IMAGE,
    RUN_ID,
    RecordingFactory,
    _digest,
    _make_invoker,
    _overrides,
    _placement,
    _submit,
)


class TestToConfig:
    def test_ambient_project_and_profile_account_are_frozen_before_submission(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = "planned-project"
        account = "planned@example.org"
        calls = {"project": 0, "account": 0}

        def resolve_project() -> str:
            calls["project"] += 1
            return project

        def resolve_account() -> str:
            calls["account"] += 1
            return account

        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            overrides=GcpBatchOverrides(),
            job_profile="all-of-us",
            project_resolver=resolve_project,
            account_resolver=resolve_account,
        )
        config = invoker.to_config()
        assert config["project_id"] == "planned-project"
        assert config["service_account"] == "planned@example.org"
        assert factory.calls == 0

        project = "changed-project"
        account = "changed@example.org"
        _submit(invoker)
        assert factory.configs[0].project_id == config["project_id"]
        assert (
            factory.client.requests[0].config.service_account
            == config["service_account"]
        )
        assert invoker.to_config() == config
        assert calls == {"project": 1, "account": 1}

        restored = GcpBatchInvoker.from_config(config)
        assert restored.to_config() == config
        _submit(restored)
        assert factory.configs[1].project_id == config["project_id"]
        assert (
            factory.client.requests[0].config.service_account
            == config["service_account"]
        )
        assert calls == {"project": 1, "account": 1}

    def test_defaults_and_required_options_are_serialized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(monkeypatch, RecordingFactory())
        assert invoker.to_config() == {
            "type": "GcpBatchInvoker",
            "project_id": "analysis-project",
            "location": "us-central1",
            "machine_type": "n2-standard-8",
            "docker_image": DOCKER_IMAGE,
            "executable": DEFAULT_EMPIROAR_EXECUTABLE,
            "disk_type": "pd-balanced",
            "disk_size_gb": DEFAULT_BOOT_DISK_SIZE_GB,
            "provisioning_model": None,
            "job_profile": None,
            "service_account": None,
            "network": None,
            "subnetwork": None,
            "use_private_address": False,
            "zones": None,
            "logs_bucket": None,
            "logs_billing_project": None,
            "environment": {},
            "cancellation_timeout_seconds": DEFAULT_CANCELLATION_TIMEOUT_SECONDS,
            "poll_interval_seconds": DEFAULT_POLL_INTERVAL_SECONDS,
            "instance_selector": None,
            "placement_grace_seconds": DEFAULT_PLACEMENT_GRACE_SECONDS,
            "use_spot_placement_score": False,
            "spot_placement_algorithm": "max",
        }

    @pytest.mark.parametrize(
        "score_enabled", [False, True], ids=["ordered", "spot-score"]
    )
    def test_full_configuration_round_trips_as_plain_json(
        self, monkeypatch: pytest.MonkeyPatch, score_enabled: bool
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=2),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
                ranker="weighted" if score_enabled else "ordered",
                use_spot_placement_score=score_enabled,
                spot_placement_algorithm="spread" if score_enabled else "max",
            ),
            disk_type="pd-ssd",
            disk_size_gb=100,
            provisioning_model="SPOT",
            job_profile=None,
            region="us-central1",
            network_config=GcpBatchNetworkConfig(
                network="net",
                subnetwork="sub",
                use_private_address=True,
                zones=["us-central1-a"],
            ),
            overrides=_overrides(
                executable="/usr/bin/empiroar",
                service_account="empiroar-batch@analysis-project.iam.gserviceaccount.com",
                logs_billing_project="billing-project",
            ),
            execution_config=GcpBatchExecutionConfig(
                cancellation_timeout_seconds=60,
                poll_interval_seconds=0.5,
            ),
            logs_bucket="analysis-logs/batch",
            environment={"A": "1", "B": "2"},
            placement_grace_seconds=30,
            labels={"team": "etx"},
            job_name_prefix="gwas-chr1",
            input_mount=GcpBatchInputMount(bucket="b/p", billing_project="bp"),
            fallback_to_on_demand=not score_enabled,
            max_walk_passes=None if score_enabled else 4,
            preemption_restart=GcpBatchPreemptionRestart(
                limit=2, provisioning_model="SPOT"
            ),
        )
        config = invoker.to_config()
        assert config == {
            "type": "GcpBatchInvoker",
            "project_id": "analysis-project",
            "location": "us-central1",
            "machine_type": "n2-standard-8",
            "docker_image": DOCKER_IMAGE,
            "executable": "/usr/bin/empiroar",
            "disk_type": "pd-ssd",
            "disk_size_gb": 100,
            "provisioning_model": "SPOT",
            "job_profile": None,
            "service_account": "empiroar-batch@analysis-project.iam.gserviceaccount.com",
            "network": "global/networks/net",
            "subnetwork": "regions/us-central1/subnetworks/sub",
            "use_private_address": True,
            "zones": ["us-central1-a"],
            "logs_bucket": "analysis-logs/batch",
            "logs_billing_project": "billing-project",
            "environment": {"A": "1", "B": "2"},
            "cancellation_timeout_seconds": 60,
            "poll_interval_seconds": 0.5,
            "instance_selector": [
                {"machine_type": "n2-standard-8", "disk_type": "pd-ssd", "weight": 2},
                {"machine_type": "n2-standard-4", "disk_type": "pd-ssd", "weight": 1},
            ],
            "placement_grace_seconds": 30,
            "use_spot_placement_score": score_enabled,
            "spot_placement_algorithm": "spread" if score_enabled else "max",
            "labels": {"team": "etx"},
            "job_name_prefix": "gwas-chr1",
            "input_mount": {
                "bucket": "b/p",
                "mount_path": "/work",
                "billing_project": "bp",
            },
            "preemption_restart": {"limit": 2, "provisioning_model": "SPOT"},
            "max_walk_passes": None if score_enabled else 4,
            **(
                {}
                if score_enabled
                else {"ranker": "ordered", "fallback_to_on_demand": True}
            ),
        }
        restored = invoker_from_config(json.loads(json.dumps(config)))
        assert isinstance(restored, GcpBatchInvoker)
        assert restored.to_config() == config

    def test_to_config_returns_a_fresh_defensive_copy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        environment = {"A": "1"}
        invoker = _make_invoker(
            monkeypatch, RecordingFactory(), environment=environment
        )
        environment["A"] = "mutated-after-construction"
        first: dict[str, Any] = dict(invoker.to_config())
        first["environment"]["A"] = "mutated-by-caller"
        second = invoker.to_config()
        assert second["environment"] == {"A": "1"}
        assert first["environment"] != {
            "A": "1"
        }  # caller mutation took effect on its copy

    def test_to_config_contains_no_client_clock_or_credential_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            clock=lambda: 1.0,
            sleeper=lambda _: None,
            environment={"A": "1"},
        )
        config = invoker.to_config()
        assert "client" not in config
        assert "clock" not in config
        assert "sleeper" not in config
        assert "credentials" not in config
        assert "token" not in config

    def test_equivalent_construction_produces_stable_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        kwargs = {
            "environment": {"A": "1"},
            "region": "us-central1",
            "provisioning_model": "SPOT",
        }
        first = _make_invoker(monkeypatch, RecordingFactory(), **kwargs).to_config()
        second = _make_invoker(monkeypatch, RecordingFactory(), **kwargs).to_config()
        assert first == second


class TestFromConfig:
    def test_the_concrete_decoder_verifies_its_own_discriminator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = dict(_make_invoker(monkeypatch, RecordingFactory()).to_config())
        config["type"] = "SubprocessInvoker"
        with pytest.raises(
            InvalidConfigurationError, match="discriminator of 'GcpBatchInvoker'"
        ):
            GcpBatchInvoker.from_config(config)


class TestFromConfigRejection:
    """The closed decoder rejects malformed configs instead of guessing.

    One parametrized test covers every rejection the strict inverse owes: a
    missing or unknown ``type`` discriminator (a recorded class *path* is
    just another unknown name and is never imported), a missing or unknown
    config field, a flattened network path that is not the exact resource
    shape ``to_config`` emits, a subnetwork recorded for another region,
    and an inconsistent private-network triple. Every case decodes through
    the registry so both the dispatch and the concrete strictness are
    exercised.
    """

    @pytest.mark.parametrize(
        ("mutate", "match"),
        [
            pytest.param(
                lambda config: config.pop("type"),
                "'type' discriminator",
                id="missing-type",
            ),
            pytest.param(
                lambda config: config.__setitem__("type", "SomeOtherInvoker"),
                "unknown invoker type",
                id="unknown-type",
            ),
            pytest.param(
                lambda config: config.__setitem__(
                    "type", "empiroar.workflows.invokers.gcp.batch.GcpBatchInvoker"
                ),
                "unknown invoker type",
                id="recorded-class-path-is-not-a-discriminator",
            ),
            pytest.param(
                lambda config: config.pop("machine_type"),
                "missing required fields",
                id="missing-field",
            ),
            pytest.param(
                lambda config: config.__setitem__("unexpected", "value"),
                "unknown fields",
                id="extra-field",
            ),
            pytest.param(
                lambda config: config.__setitem__("network", "net"),
                "network",
                id="bare-network-name",
            ),
            pytest.param(
                lambda config: config.__setitem__(
                    "subnetwork", "regions/us-east1/subnetworks/sub"
                ),
                "does not belong",
                id="subnetwork-from-another-region",
            ),
            pytest.param(
                lambda config: config.__setitem__("use_private_address", False),
                "use_private_address",
                id="inconsistent-private-network-triple",
            ),
            pytest.param(
                lambda config: config.__setitem__("use_private_address", "yes"),
                "use_private_address",
                id="private-address-must-be-boolean",
            ),
            pytest.param(
                lambda config: config.__setitem__("zones", "us-central1-a"),
                "zones",
                id="zones-must-be-an-array",
            ),
            pytest.param(
                lambda config: config.__setitem__("zones", [1]),
                "zones",
                id="zone-members-must-be-strings",
            ),
        ],
    )
    def test_malformed_configs_are_rejected(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutate: Callable[[dict[str, Any]], object],
        match: str,
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            network_config=GcpBatchNetworkConfig(
                network="net",
                subnetwork="sub",
                use_private_address=True,
            ),
        )
        config = dict(invoker.to_config())
        mutate(config)
        with pytest.raises(InvalidConfigurationError, match=match):
            invoker_from_config(config)


class TestAmbientIsolation:
    def test_ambient_job_profile_override_does_not_change_builtin_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "GC_BATCH_JOB_PROFILES",
            json.dumps(
                {
                    "all-of-us": {
                        "network": "global/networks/hostile",
                        "subnetwork": "regions/us-east1/subnetworks/hostile",
                        "use_private_address": True,
                    }
                }
            ),
        )
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            job_profile="all-of-us",
            account_resolver=lambda: "researcher@example.org",
        )

        _submit(invoker)

        config = factory.client.requests[0].config
        assert config.network == "global/networks/network"
        assert config.subnetwork == "regions/us-central1/subnetworks/subnetwork"

    def test_ambient_gcp_and_gc_batch_variables_never_alter_requests(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GCP_CLOUD_PROJECT", "hostile-project")
        monkeypatch.setenv("GCP_APPLICATION_CREDENTIALS", "/tmp/hostile-key.json")
        monkeypatch.setenv("GC_BATCH_JOB_NAME_PREFIX", "hostile-")
        monkeypatch.setenv("GC_BATCH_CREATED_USING_LABEL", "hostile-tool")
        monkeypatch.setenv("GC_BATCH_RUN_LABEL_KEYS__PREFIX", "hostile-")
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        _submit(invoker)

        request = factory.client.requests[0]
        assert request.job_name == f"{RUN_ID[:12]}-{_digest('cell-1')[:10]}"
        assert request.labels == {
            "empiroar-run-id": RUN_ID,
            "empiroar-step-sha256": _digest("cell-1")[:10],
        }
        client_config = factory.configs[0]
        assert client_config.project_id == "analysis-project"
        assert client_config.location == "us-central1"
        assert client_config.settings.job_name_prefix == "empiroar-"
        assert client_config.settings.created_using_label == "empiroar-workflows"

    def test_ambient_variables_never_enter_serialized_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GCP_CLOUD_PROJECT", "hostile-project")
        monkeypatch.setenv("GCP_APPLICATION_CREDENTIALS", "/tmp/hostile-key.json")
        monkeypatch.setenv("GC_BATCH_JOB_NAME_PREFIX", "hostile-")
        config = _make_invoker(monkeypatch, RecordingFactory()).to_config()
        assert config["project_id"] == "analysis-project"
        json.dumps(config)
        assert "hostile" not in json.dumps(config)


class TestGcloudProjectResolution:
    def test_using_gcp_auth(self) -> None:
        with (
            patch(
                "google.auth.default",
                return_value=(MagicMock(), "adc-project"),
            ),
        ):
            assert _gcloud_project() == "adc-project"

    def test_failed_gcloud_and_unresolvable_adc_yield_none(self) -> None:
        with (
            patch(
                "google.auth.default",
                side_effect=DefaultCredentialsError(),
            ),
        ):
            assert _gcloud_project() is None

    def test_adc_without_a_project_yields_none(self) -> None:
        with (
            patch(
                "google.auth.default",
                return_value=(MagicMock(), None),
            ),
        ):
            assert _gcloud_project() is None


class TestDefaultDockerImage:
    """The default image reference derives from the installed package version.

    PEP 440 development versions carry a ``+g<sha>`` local segment that is
    illegal in a Docker tag, so ``_docker_tag_from_version`` translates
    ``+`` to ``_`` -- a character PEP 440 never uses -- keeping the mapping
    reversible and matching the translated tag CI pushes with every main
    build and release.
    """

    def test_local_version_separator_becomes_an_underscore(self) -> None:
        assert (
            constants_module._docker_tag_from_version("0.2.2.dev8+g89ec6bcc")
            == "0.2.2.dev8_g89ec6bcc"
        )

    def test_release_and_fallback_versions_pass_through_unchanged(self) -> None:
        assert constants_module._docker_tag_from_version("0.2.1") == "0.2.1"
        assert constants_module._docker_tag_from_version("0.0.0") == "0.0.0"

    def test_translation_is_reversible_because_pep440_never_uses_underscores(
        self,
    ) -> None:
        version = "0.2.2.dev8+g89ec6bcc"
        tag = constants_module._docker_tag_from_version(version)
        assert tag.replace("_", "+") == version

    @pytest.mark.parametrize(
        "version",
        [
            "",
            ".hidden",
            "-leading",
            "0.1.0+g89ec6bcc/dirty",
            "0.1.0@89ec6bcc",
            "v" + "a" * 130,
        ],
        ids=[
            "empty",
            "leading-dot",
            "leading-dash",
            "slash",
            "at-sign",
            "overlength",
        ],
    )
    def test_versions_that_cannot_form_a_valid_tag_are_rejected(
        self, version: str
    ) -> None:
        with pytest.raises(InvalidConfigurationError):
            constants_module._docker_tag_from_version(version)

    def test_default_image_translates_the_installed_version(self) -> None:
        assert DEFAULT_EMPIROAR_DOCKER_IMAGE == (
            f"empirico/empiroar:"
            f"{constants_module._docker_tag_from_version(constants_module.__version__)}"
        )

    def test_default_image_tag_is_a_valid_docker_tag(self) -> None:
        tag = DEFAULT_EMPIROAR_DOCKER_IMAGE.rsplit(":", 1)[1]
        assert constants_module._DOCKER_TAG_PATTERN.fullmatch(tag) is not None

    def test_omitted_docker_image_falls_back_to_the_default_reference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            overrides=GcpBatchOverrides(project_id="analysis-project"),
        )
        assert invoker.to_config()["docker_image"] == DEFAULT_EMPIROAR_DOCKER_IMAGE


class TestLiteralAliasAlignment:
    """The workflow-owned ``Literal`` aliases mirror gc-batch's enums exactly.

    gc-batch remains the runtime source of truth for what the Batch API
    accepts, so the aliases are compared against its enum ``.value`` sets --
    member order included -- instead of restated expectations. The public
    constructor annotations stay workflow-owned; the invoker converts to
    gc-batch's enums internally at construction.
    """

    def test_boot_disk_type_alias_matches_gc_batch_enum(self) -> None:
        assert list(get_args(BootDiskType)) == [
            member.value for member in BatchBootDiskType
        ]

    def test_provisioning_model_alias_matches_gc_batch_enum(self) -> None:
        assert list(get_args(ProvisioningModel)) == [
            member.value for member in BatchProvisioningModel
        ]

    def test_public_literals_convert_to_gc_batch_enum_instances(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The invoker stores gc-batch enum members, not plain strings.

        The public ``Literal`` options are converted eagerly at construction
        so every ``BatchJobConfig`` receives already-typed enum members (no
        ``type: ignore`` suppressions), while ``to_config()`` still
        serializes the plain JSON-safe string values.
        """
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            disk_type="pd-ssd",
            provisioning_model="SPOT",
        )
        assert invoker._disk_type is BatchBootDiskType.PD_SSD
        assert invoker._provisioning_model is BatchProvisioningModel.SPOT
        stored = invoker.to_config()
        assert stored["disk_type"] == "pd-ssd"
        assert stored["provisioning_model"] == "SPOT"
        assert type(stored["disk_type"]) is str
        assert type(stored["provisioning_model"]) is str


class TestConstants:
    def test_defaults_match_the_documented_values(self) -> None:
        assert DEFAULT_EMPIROAR_EXECUTABLE == "/usr/local/bin/empiroar"
        assert DEFAULT_BOOT_DISK_SIZE_GB == 30
        assert DEFAULT_CANCELLATION_TIMEOUT_SECONDS == 300.0
        assert DEFAULT_POLL_INTERVAL_SECONDS == 10.0


class TestOptionalConfigRejection:
    @pytest.mark.parametrize(
        "extra",
        [
            {"labels": {"Bad": "x"}},
            {"job_name_prefix": "Bad"},
            {"input_mount": {"bucket": "b"}},
            {"input_mount": "b"},
            {"preemption_restart": {"limit": 1}},
            {"max_walk_passes": 0},
            {"fallback_to_on_demand": "yes"},
            {"ranker": "ordered"},
        ],
        ids=[
            "bad-label",
            "bad-prefix",
            "mount-missing-keys",
            "mount-not-object",
            "restart-missing-keys",
            "zero-passes",
            "non-bool-fallback",
            "ranker-without-pool",
        ],
    )
    def test_malformed_new_fields_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch, extra: dict[str, Any]
    ) -> None:
        config = dict(_make_invoker(monkeypatch, RecordingFactory()).to_config())
        with pytest.raises(InvalidConfigurationError):
            GcpBatchInvoker.from_config({**config, **extra})


class TestLegacyConfig:
    def test_a_frozen_legacy_config_decodes_and_re_emits_unchanged(self) -> None:
        legacy: dict[str, Any] = {
            "type": "GcpBatchInvoker",
            "project_id": "analysis-project",
            "location": "us-central1",
            "machine_type": "n2-standard-8",
            "docker_image": DOCKER_IMAGE,
            "executable": DEFAULT_EMPIROAR_EXECUTABLE,
            "disk_type": "pd-balanced",
            "disk_size_gb": 30,
            "provisioning_model": "SPOT",
            "job_profile": None,
            "service_account": None,
            "network": None,
            "subnetwork": None,
            "use_private_address": False,
            "zones": None,
            "logs_bucket": None,
            "logs_billing_project": None,
            "environment": {},
            "cancellation_timeout_seconds": 300.0,
            "poll_interval_seconds": 10.0,
            "instance_selector": None,
            "placement_grace_seconds": 600,
            "use_spot_placement_score": False,
            "spot_placement_algorithm": "max",
        }
        assert GcpBatchInvoker.from_config(legacy).to_config() == legacy
