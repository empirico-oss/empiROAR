"""GcpBatchInvoker submission, naming, and client-lifecycle tests.

One-task-one-job submission through the ``gc-batch`` client, deterministic
naming and labels, environment merging and conflict rejection (including
the reserved ``INPUT_DIR`` / ``OUTPUT_DIR`` keys), argv-native command
transport, and full/short backend-name preservation. Every test patches
the module-level client factory seam (usually via ``_make_invoker``), so
no test resolves Application Default Credentials or reaches the network.
"""

from __future__ import annotations

import json
import shlex
import uuid
from typing import Any, cast
from unittest.mock import MagicMock, patch

import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
import pytest
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.constants import DEFAULT_EMPIROAR_EXECUTABLE
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInputMount,
    GcpBatchInvoker,
    GcpBatchNetworkConfig,
)
from empiroar.workflows.invokers.gcp.batch_spec import _MAX_JOB_NAME_PREFIX_CHARS
from empiroar.workflows.model import ToolCommand, validate_run_id
from gc_batch.client import GCBatchClient
from gc_batch.constants import BatchProvisioningModel
from gc_batch.models import job_request as job_request_module
from gc_batch.models.job_request import BatchBootDiskType

from .support import (
    RUN_ID,
    FakeJob,
    RecordingFactory,
    _command,
    _context,
    _digest,
    _make_invoker,
    _overrides,
    _submit,
)


class TestSubmissionAndClientLifecycle:
    def test_provisioning_inputs_submit_plain_string_payloads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """gc-batch enum members reach the config; the JSON payload stays plain.

        The invoker converts the workflow-owned ``Literal`` values to
        gc-batch's own enum members and passes them into ``BatchJobConfig``
        directly; the serialized JSON job payload still carries plain
        strings, never an enum repr.
        """
        factory = RecordingFactory()
        _submit(
            _make_invoker(
                monkeypatch,
                factory,
                provisioning_model="SPOT",
                disk_type="pd-ssd",
            )
        )

        config = factory.client.requests[0].config
        assert config.boot_disk_type is BatchBootDiskType.PD_SSD
        assert config.provisioning_model is BatchProvisioningModel.SPOT

        payload = factory.client.requests[0].model_dump(mode="json")
        json.dumps(payload)
        assert payload["config"]["provisioning_model"] == "SPOT"
        assert payload["config"]["boot_disk_type"] == "pd-ssd"
        assert type(payload["config"]["provisioning_model"]) is str
        assert type(payload["config"]["boot_disk_type"]) is str

    @pytest.mark.parametrize(
        ("region", "workspace_region", "expected_region"),
        [
            (None, None, "us-central1"),
            (None, "us-west4", "us-west4"),
            ("us-east1", "us-west4", "us-east1"),
        ],
        ids=["profile-default", "workspace-region", "explicit-override"],
    )
    def test_all_of_us_job_profile_is_applied_to_the_job_request(
        self,
        monkeypatch: pytest.MonkeyPatch,
        region: str | None,
        workspace_region: str | None,
        expected_region: str,
    ) -> None:
        def resolve_region() -> str | None:
            return workspace_region

        monkeypatch.setattr(job_request_module, "get_current_region", resolve_region)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            region=region,
            region_resolver=resolve_region,
            job_profile="all-of-us",
            account_resolver=lambda: "researcher@example.org",
        )

        _submit(invoker)

        config = factory.client.requests[0].config
        assert factory.configs[0].location == expected_region
        assert config.network == "global/networks/network"
        assert config.subnetwork == f"regions/{expected_region}/subnetworks/subnetwork"
        assert config.use_private_address is True
        assert config.regions == [expected_region]
        assert config.service_account == "researcher@example.org"
        assert invoker.to_config()["job_profile"] == "all-of-us"
        assert invoker.to_config()["service_account"] == "researcher@example.org"

    def test_explicit_service_account_beats_profile_gcloud_resolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def resolve_account() -> str:
            nonlocal calls
            calls += 1
            return "researcher@example.org"

        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            job_profile="all-of-us",
            overrides=_overrides(service_account="pipeline@example.org"),
            account_resolver=resolve_account,
        )

        _submit(invoker)
        _submit(invoker, command=_command("cell-2"))

        assert calls == 0
        for request in factory.client.requests:
            assert request.config.service_account == "pipeline@example.org"

    def test_profile_account_is_resolved_at_construction_once_per_invoker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def resolve_account() -> str:
            nonlocal calls
            calls += 1
            return "researcher@example.org"

        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            job_profile="all-of-us",
            account_resolver=resolve_account,
        )
        assert calls == 1
        assert invoker.to_config()["service_account"] == "researcher@example.org"

        _submit(invoker)
        _submit(invoker, command=_command("cell-2"))

        assert calls == 1

    def test_profile_construction_fails_when_gcloud_account_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(RuntimeError, match="authenticated GCP Cloud account"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                job_profile="all-of-us",
                account_resolver=lambda: None,
            )

    def test_one_accepted_step_creates_exactly_one_job_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        _submit(_make_invoker(monkeypatch, factory))
        assert factory.calls == 1
        assert len(factory.client.requests) == 1

    def test_every_step_produces_one_job_with_one_task(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        _submit(invoker, command=_command("cell-a"))
        _submit(invoker, command=_command("cell-b"))
        assert factory.calls == 1
        assert len(factory.client.requests) == 2
        for request in factory.client.requests:
            assert request.config.default_task_count == 1
            assert request.config.default_parallelism == 1

    def test_unqualified_locations_reach_the_final_gcp_job_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_jobs: list[Any] = []

        def factory(config: Any) -> GCBatchClient:
            client = GCBatchClient(config)

            def create_job(*, parent: str, job: Any, job_id: str) -> FakeJob:
                captured_jobs.append(job)
                return FakeJob(f"{parent}/jobs/{job_id}")

            create_job_mock = cast(MagicMock, client.client.create_job)
            create_job_mock.side_effect = create_job
            return client

        with (
            patch("gc_batch.client.batch_v1.BatchServiceClient"),
            patch("gc_batch.batch_logging.cloud_logging.Client"),
        ):
            monkeypatch.setattr(batch_submit_module, "_default_client_factory", factory)
            invoker = GcpBatchInvoker(
                machine_type="n2-standard-8",
                region="us-central1",
                network_config=GcpBatchNetworkConfig(
                    zones=["us-central1-a"],
                ),
                overrides=_overrides(),
            )
            _submit(invoker)

        assert list(captured_jobs[0].allocation_policy.location.allowed_locations) == [
            "zones/us-central1-a",
        ]

    def test_create_job_failures_propagate_and_are_never_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        factory.preset_error = RuntimeError("quota exhausted")
        with pytest.raises(RuntimeError, match="quota exhausted"):
            _submit(invoker)
        assert len(factory.client.requests) == 1

    def test_a_created_job_without_a_name_is_an_infrastructure_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        factory.empty_name = True
        with pytest.raises(RuntimeError, match="name"):
            _submit(invoker)

    def test_validation_failures_precede_client_creation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        with pytest.raises(InvalidConfigurationError):
            _submit(_make_invoker(monkeypatch, factory), command=_command(argv=()))
        assert factory.calls == 0
        with pytest.raises(InvalidConfigurationError):
            _submit(_make_invoker(monkeypatch, factory), command=_command(argv=(1,)))  # type: ignore[arg-type]
        assert factory.calls == 0

    def test_explicit_project_beats_the_project_resolver(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def resolve_project() -> str:
            nonlocal calls
            calls += 1
            return "resolved-project"

        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            overrides=_overrides(),
            project_resolver=resolve_project,
        )
        _submit(invoker)
        assert calls == 0
        assert factory.configs[0].project_id == "analysis-project"

    def test_omitted_project_is_resolved_at_construction_once_per_invoker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = 0

        def resolve_project() -> str:
            nonlocal calls
            calls += 1
            return "resolved-project"

        factory = RecordingFactory()
        monkeypatch.setattr(batch_submit_module, "_default_client_factory", factory)
        monkeypatch.setattr(batch_submit_module, "_gcloud_project", resolve_project)
        invoker = GcpBatchInvoker(
            region="us-central1",
            machine_type="n2-standard-8",
        )
        assert calls == 1
        assert invoker.to_config()["project_id"] == "resolved-project"
        _submit(invoker)
        _submit(invoker, command=_command("cell-2"))
        assert calls == 1
        for config in factory.configs:
            assert config.project_id == "resolved-project"
        assert invoker.to_config()["project_id"] == "resolved-project"

    def test_unresolvable_project_is_an_infrastructure_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        monkeypatch.setattr(batch_submit_module, "_default_client_factory", factory)
        monkeypatch.setattr(batch_submit_module, "_gcloud_project", lambda: None)
        with pytest.raises(RuntimeError, match="project_id"):
            GcpBatchInvoker(
                region="us-central1",
                machine_type="n2-standard-8",
            )
        assert factory.calls == 0


class _CapturingProfileClient:
    """Stand-in for the ``GCBatchClient`` recording submitted job requests."""

    def __init__(self, requests: list[Any], config: Any) -> None:
        self._requests = requests
        self.config = config

    def create_job(self, request: Any) -> FakeJob:
        self._requests.append(request)
        return FakeJob(f"projects/p/locations/l/jobs/{request.job_name}-1")


class TestValidateRunId:
    """The shared 32-lowercase-hex executor run-ID validator."""

    def test_lowercase_uuid_hex_run_id_is_returned_unchanged(self) -> None:
        run_id = uuid.uuid4().hex
        assert validate_run_id(run_id) == run_id

    def test_executor_style_fixed_run_id_is_returned_unchanged(self) -> None:
        assert validate_run_id(RUN_ID) == RUN_ID

    @pytest.mark.parametrize(
        "run_id",
        [
            "0123456789ABCDEF0123456789ABCDEF",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            " 0123456789abcdef0123456789abcdef",
            "0123456789abcdef0123456789abcdef ",
            "0123456789abcdef0123456789abcdef\n",
            "0123456789abcdef0123456789abcd ef",
            None,
            5,
            42.0,
            "run-1",
            "state/0123456789abcdef0123456789abcdef",
            "0123456789abcdef0123456789abcdef.txt",
        ],
        ids=[
            "uppercase",
            "short",
            "overlength",
            "leading-whitespace",
            "trailing-whitespace",
            "trailing-newline",
            "internal-space",
            "none",
            "int",
            "float",
            "legacy-run-id",
            "path-like-prefix",
            "path-like-extension",
        ],
    )
    def test_malformed_run_ids_raise_the_exact_message(self, run_id: object) -> None:
        with pytest.raises(
            InvalidConfigurationError,
            match="^run_id must be exactly 32 lowercase hexadecimal characters$",
        ):
            validate_run_id(run_id)


class TestNamingAndLabels:
    def test_generated_uuid_hex_run_id_is_valid_for_name_and_label(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        run_id = uuid.uuid4().hex

        _submit(_make_invoker(monkeypatch, factory), context=_context(run_id=run_id))

        request = factory.client.requests[0]
        assert request.job_name.startswith(run_id[:12])
        assert request.labels["empiroar-run-id"] == run_id

    def test_base_job_name_combines_run_prefix_and_step_digest(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        _submit(_make_invoker(monkeypatch, factory), command=_command("cell-1"))
        request = factory.client.requests[0]
        assert request.job_name == f"{RUN_ID[:12]}-{_digest('cell-1')[:10]}"

    def test_same_second_submissions_for_different_steps_differ(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, clock=lambda: 1234.5)
        _submit(invoker, command=_command("cell-a"))
        _submit(invoker, command=_command("cell-b"))
        assert (
            factory.client.requests[0].job_name != factory.client.requests[1].job_name
        )

    def test_same_step_names_are_deterministic_across_invokers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first_factory = RecordingFactory()
        second_factory = RecordingFactory()
        _submit(_make_invoker(monkeypatch, first_factory), command=_command("cell-1"))
        _submit(_make_invoker(monkeypatch, second_factory), command=_command("cell-1"))
        assert (
            first_factory.client.requests[0].job_name
            == second_factory.client.requests[0].job_name
        )

    def test_labels_are_stable_and_never_carry_the_raw_step_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        _submit(
            _make_invoker(monkeypatch, factory),
            command=_command("cell-with sensitive/key"),
        )
        request = factory.client.requests[0]
        assert request.labels == {
            "empiroar-run-id": RUN_ID,
            "empiroar-step-sha256": _digest("cell-with sensitive/key")[:10],
        }
        assert "cell-with sensitive/key" not in json.dumps(request.labels)

    @pytest.mark.parametrize(
        "run_id",
        [
            "0123456789ABCDEF0123456789ABCDEF",
            "0123456789ab cdef0123456789abcdef",
            "0123456789abcdef0123456789abcdef0",
            "0123456789abcdef0123456789abcde",
            "run-1",
            "state/0123456789abcdef0123456789abcdef",
        ],
        ids=["uppercase", "spaces", "overlength", "short", "legacy", "path-like"],
    )
    def test_non_executor_run_ids_are_rejected_before_api_call(
        self, monkeypatch: pytest.MonkeyPatch, run_id: str
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        with pytest.raises(
            InvalidConfigurationError,
            match="^run_id must be exactly 32 lowercase hexadecimal characters$",
        ):
            _submit(invoker, context=_context(run_id=run_id))
        assert factory.calls == 0


class TestHandleIdentity:
    def test_backend_id_is_thefull_resource_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        handle = _submit(
            _make_invoker(monkeypatch, factory), command=_command("cell-1")
        )
        base = f"{RUN_ID[:12]}-{_digest('cell-1')[:10]}"
        expected_full = (
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{base}-1780000000"
        )
        assert handle.backend_id == expected_full
        assert handle.process_id is None
        assert handle.full_resource_name == expected_full
        assert handle.short_job_name == f"empiroar-{base}-1780000000"

    def test_submission_time_is_captured_from_the_monotonic_seam(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, clock=lambda: 1234.5)
        handle = _submit(invoker)
        assert handle._submitted_at_seconds() == 1234.5

    def test_foreign_handles_are_rejected_before_any_api_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        with pytest.raises(ValueError, match="owned"):
            invoker.poll(object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="owned"):
            invoker.result(object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="owned"):
            invoker.cancel(object())  # type: ignore[arg-type]
        assert factory.calls == 0

    def test_handles_from_another_invoker_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        own_factory = RecordingFactory()
        foreign_factory = RecordingFactory()
        # The module-level client factory seam points at the factory of the
        # invoker whose client is created next, so own's handle is submitted
        # (and its client built) before the seam is re-pointed at the
        # foreign factory.
        own = _make_invoker(monkeypatch, own_factory)
        handle = _submit(own)
        foreign = _make_invoker(monkeypatch, foreign_factory)
        with pytest.raises(ValueError, match="owned"):
            foreign.poll(handle)
        with pytest.raises(ValueError, match="owned"):
            own.cancel(_submit(foreign), force=True)


class TestEnvironmentMerging:
    def test_static_and_command_environments_merge_into_the_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, environment={"A": "1"})
        _submit(invoker, command=_command(env={"B": "2"}))
        assert factory.client.requests[0].config.user_env_dict == {"A": "1", "B": "2"}

    def test_identical_duplicate_values_are_permitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, environment={"A": "1"})
        _submit(invoker, command=_command(env={"A": "1"}))
        assert factory.client.requests[0].config.user_env_dict == {"A": "1"}

    def test_conflicting_values_are_rejected_before_any_api_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, environment={"A": "1"})
        with pytest.raises(InvalidConfigurationError, match="conflict"):
            _submit(invoker, command=_command(env={"A": "2"}))
        assert factory.calls == 0

    def test_static_environment_is_defensively_copied(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        environment = {"A": "1"}
        invoker = _make_invoker(monkeypatch, factory, environment=environment)
        environment["A"] = "mutated-after-construction"
        _submit(invoker)
        assert factory.client.requests[0].config.user_env_dict == {"A": "1"}

    @pytest.mark.parametrize("key", ["INPUT_DIR", "OUTPUT_DIR"])
    def test_command_environment_cannot_override_reserved_keys(
        self, monkeypatch: pytest.MonkeyPatch, key: str
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        with pytest.raises(InvalidConfigurationError, match=key):
            _submit(invoker, command=_command(env={key: "/elsewhere"}))
        assert factory.calls == 0


class TestArgvTranslation:
    def test_argument_boundaries_are_shell_quoted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        argv = (
            "/usr/local/bin/empiroar",
            "gwas",
            "--output",
            "gs://results/a path with spaces",
            'quo"te$dollar;semi',
            "*.glob?",
            "line\nbreak",
            "",
            "--empty-value=",
        )
        _submit(_make_invoker(monkeypatch, factory), command=_command(argv=argv))
        request = factory.client.requests[0]
        assert request.command == shlex.quote(argv[0])
        assert request.args == shlex.join(argv[1:])
        # The client space-joins command and args into one ``bash -c``
        # string, so a POSIX shell must split the joined string back
        # into exactly the planned argv.
        assert shlex.split(f"{request.command} {request.args}") == list(argv)

    def test_executable_paths_with_spaces_are_shell_quoted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        argv = ("/opt/empiroar tools/empiroar", "gwas", "--output", "gs://r/gwas")
        _submit(_make_invoker(monkeypatch, factory), command=_command(argv=argv))
        request = factory.client.requests[0]
        assert request.command == shlex.quote(argv[0])
        assert shlex.split(f"{request.command} {request.args}") == list(argv)

    def test_request_never_receives_a_caller_supplied_shell_string(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        _submit(_make_invoker(monkeypatch, factory))
        request = factory.client.requests[0]
        assert request.command == "empiroar"
        assert request.args == "gwas --output gs://results/gwas"


class TestCommandAndContextValidation:
    def test_invalid_commands_are_rejected_before_client_creation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        with pytest.raises(InvalidConfigurationError, match="argv"):
            invoker.submit(ToolCommand(step_key="k", argv=(), env={}), _context())
        assert factory.calls == 0

    @pytest.mark.parametrize(
        "tags_argv",
        [
            ("--tags", "<generated runtime tags for a run>"),
            ("--tags", "run-2026,tag with spaces"),
            ("--tags=<generated runtime tags>",),
        ],
        ids=[
            "single-tag-spaces",
            "one-of-several-tags-has-spaces",
            "equals-form-spaces",
        ],
    )
    def test_tags_with_spaces_are_rejected_before_any_api_call(
        self, monkeypatch: pytest.MonkeyPatch, tags_argv: tuple[str, ...]
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        argv = ("empiroar", "gwas", *tags_argv, "--output", "gs://results/gwas")
        with pytest.raises(InvalidConfigurationError, match="tags.*spaces"):
            _submit(invoker, command=_command(argv=argv))
        assert factory.calls == 0

    @pytest.mark.parametrize("missing", ["step_key", "argv", "env"])
    def test_incomplete_structural_commands_are_configuration_errors(
        self, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        attributes = {
            "step_key": "step-a",
            "argv": ("empiroar", "gwas", "--output", "gs://results/gwas"),
            "env": {},
        }
        del attributes[missing]
        command = type("Command", (), attributes)()
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)

        with pytest.raises(InvalidConfigurationError, match=missing):
            invoker.submit(command, _context())  # type: ignore[arg-type]

        assert factory.calls == 0

    def test_structural_command_and_context_values_are_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Command:
            step_key = "step-a"
            argv = ("empiroar", "gwas", "--output", "gs://results/gwas")
            env: dict[str, str] = {}

        class Context:
            run_id = RUN_ID

        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)

        invoker.submit(Command(), Context())  # type: ignore[arg-type]

        assert factory.calls == 1

    def test_context_must_carry_the_executor_run_id_contract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            invoker.submit(_command(), _context(run_id=""))
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            invoker.submit(_command(), _context(run_id=5))  # type: ignore[arg-type]
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            invoker.submit(_command(), object())  # type: ignore[arg-type]
        assert factory.calls == 0


class TestExecutableSurface:
    def test_default_executable_is_the_in_container_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(monkeypatch, RecordingFactory())
        assert invoker.executable == DEFAULT_EMPIROAR_EXECUTABLE
        assert invoker.to_config()["executable"] == DEFAULT_EMPIROAR_EXECUTABLE

    def test_custom_executable_is_preserved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            overrides=_overrides(executable="/opt/bin/empiroar"),
        )
        assert invoker.executable == "/opt/bin/empiroar"
        assert invoker.to_config()["executable"] == "/opt/bin/empiroar"


class TestJobLabels:
    def test_caller_labels_are_merged_with_the_reserved_run_labels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, labels={"etx-dagster-run_id": "abc", "team": "etx"}
        )
        _submit(invoker)
        assert factory.client.requests[0].labels == {
            "etx-dagster-run_id": "abc",
            "team": "etx",
            "empiroar-run-id": RUN_ID,
            "empiroar-step-sha256": _digest("cell-1")[:10],
        }

    def test_unset_labels_leave_requests_and_config_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        _submit(invoker)
        assert set(factory.client.requests[0].labels) == {
            "empiroar-run-id",
            "empiroar-step-sha256",
        }
        assert "labels" not in invoker.to_config()

    @pytest.mark.parametrize(
        "key", ["empiroar-run-id", "empiroar-step-sha256", "created-using"]
    )
    def test_reserved_keys_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch, key: str
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="reserved"):
            _make_invoker(monkeypatch, RecordingFactory(), labels={key: "x"})

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            pytest.param("1leading-digit", "x", id="key-syntax"),
            pytest.param("k" * 64, "x", id="key-length"),
            pytest.param("ok", "has space", id="value-syntax"),
            pytest.param("ok", "v" * 64, id="value-length"),
        ],
    )
    def test_gcp_label_rules_are_enforced(
        self, monkeypatch: pytest.MonkeyPatch, key: str, value: str
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="label"):
            _make_invoker(monkeypatch, RecordingFactory(), labels={key: value})

    def test_empty_value_is_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        factory = RecordingFactory()
        _submit(_make_invoker(monkeypatch, factory, labels={"flag": ""}))
        assert factory.client.requests[0].labels["flag"] == ""

    def test_non_string_values_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="label"):
            _make_invoker(monkeypatch, RecordingFactory(), labels={"k": 1})  # type: ignore[dict-item]

    def test_total_label_count_stays_within_the_gcp_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 64 labels per job, minus the six the invoker and gc-batch write.
        fits = {f"k{index}": "v" for index in range(58)}
        _make_invoker(monkeypatch, RecordingFactory(), labels=fits)
        with pytest.raises(InvalidConfigurationError, match="64"):
            _make_invoker(
                monkeypatch, RecordingFactory(), labels={**fits, "extra": "v"}
            )

    def test_overriding_a_gc_batch_default_label_does_not_count_twice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fits = {f"k{index}": "v" for index in range(58)}
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, labels={**fits, "job-name": "readable"}
        )
        _submit(invoker)
        assert factory.client.requests[0].labels["job-name"] == "readable"


class TestJobNamePrefix:
    def test_prefix_replaces_the_run_id_portion_of_the_base_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, job_name_prefix="gwas-chr1")
        _submit(invoker, command=_command("cell-1"))
        assert (
            factory.client.requests[0].job_name == f"gwas-chr1-{_digest('cell-1')[:10]}"
        )

    def test_unset_prefix_keeps_the_run_id_name_and_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        _submit(invoker, command=_command("cell-1"))
        assert (
            factory.client.requests[0].job_name
            == f"{RUN_ID[:12]}-{_digest('cell-1')[:10]}"
        )
        assert "job_name_prefix" not in invoker.to_config()

    def test_longest_prefix_keeps_the_final_gcp_job_name_within_63_chars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        prefix = "a" * _MAX_JOB_NAME_PREFIX_CHARS
        _submit(_make_invoker(monkeypatch, factory, job_name_prefix=prefix))
        created = factory.client.jobs_by_name
        (name,) = created
        assert len(name) <= 63

    @pytest.mark.parametrize(
        "prefix",
        ["trailing-", "a" * (_MAX_JOB_NAME_PREFIX_CHARS + 1)],
        ids=["syntax", "length"],
    )
    def test_invalid_prefix_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, prefix: str
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="job_name_prefix"):
            _make_invoker(monkeypatch, RecordingFactory(), job_name_prefix=prefix)


class TestInputMount:
    def test_mount_is_forwarded_to_the_batch_job_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            input_mount=GcpBatchInputMount(
                bucket="workspace-bucket/data", billing_project="bill-proj"
            ),
        )
        _submit(invoker)
        config = factory.client.requests[0].config
        assert config.input_bucket == "workspace-bucket/data"
        assert config.input_dir == "/work"
        assert config.input_billing_project == "bill-proj"

    def test_custom_mount_path_is_forwarded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            input_mount=GcpBatchInputMount(bucket="b", mount_path="/data/in"),
        )
        _submit(invoker)
        assert factory.client.requests[0].config.input_dir == "/data/in"

    def test_unset_mount_leaves_the_request_input_fields_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        _submit(invoker)
        assert factory.client.requests[0].config.input_bucket is None
        assert "input_mount" not in invoker.to_config()

    def test_mount_survives_the_all_of_us_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            job_profile="all-of-us",
            account_resolver=lambda: "sa@example.org",
            input_mount=GcpBatchInputMount(
                bucket="workspace-bucket", billing_project="bill-proj"
            ),
        )
        _submit(invoker)
        config = factory.client.requests[0].config
        assert config.input_bucket == "workspace-bucket"
        assert config.input_dir == "/work"
        assert config.input_billing_project == "bill-proj"

    @pytest.mark.parametrize(
        "mount",
        [
            {"bucket": ""},
            {"bucket": "gs://bucket"},
            {"bucket": "bucket", "mount_path": "relative/path"},
            {"bucket": "bucket", "mount_path": ""},
            {"bucket": "bucket", "billing_project": ""},
        ],
        ids=[
            "empty-bucket",
            "gs-scheme",
            "relative-path",
            "empty-path",
            "empty-billing",
        ],
    )
    def test_invalid_mount_is_rejected(self, mount: dict[str, str]) -> None:
        with pytest.raises(InvalidConfigurationError):
            GcpBatchInputMount(**mount)
