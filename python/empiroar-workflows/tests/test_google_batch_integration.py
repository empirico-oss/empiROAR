"""Manually enabled GCP Cloud Batch smoke test.

This module exercises :class:`GcpBatchInvoker` against a real GCP
project: successful submission and terminal observation with log-destination
validation, and cancellation through the real ``CANCELLED`` state. It is
skipped by default, before any Application Default Credentials are resolved
or any network request is issued.

The smoke test is gated on five explicit environment variables; every one
must be set or every live test skips:

- ``EMPIROAR_GC_BATCH_TEST_PROJECT`` — the GCP project id Batch jobs and
  the logs bucket live in.
- ``EMPIROAR_GC_BATCH_TEST_LOCATION`` — one Batch API location
  (e.g. ``us-central1``) where jobs run.
- ``EMPIROAR_GC_BATCH_TEST_DOCKER_IMAGE`` — a full image URI pinned in the
  exact form ``@sha256:<64 lowercase hex characters>``. The image must
  contain the Empiroar executable.
- ``EMPIROAR_GC_BATCH_TEST_SERVICE_ACCOUNT`` — a dedicated least-privilege
  service account email used as the job VM identity; it needs, for the
  ``logs_bucket`` destination below, write access to that bucket path.
- ``EMPIROAR_GC_BATCH_TEST_LOGS_BUCKET`` — the GCS bucket path, without the
  ``gs://`` prefix, that receives Batch job logs (routing logs away from
  Cloud Logging); optional subfolders are allowed.

Two further settings have defaults and may be overridden:
``EMPIROAR_GC_BATCH_TEST_MACHINE_TYPE`` (default ``n2-standard-4``) and
``EMPIROAR_GC_BATCH_TEST_EMPIROAR_EXECUTABLE`` (default
``/usr/local/bin/empiroar``, the in-container executable the success job
runs with ``--version``); their defaults are pinned by the gate-resolution
test below, and the digest-pinned image form is pinned by the gate
rejection test.

The calling process still needs Application Default Credentials with
``batch.jobs.create``, ``batch.jobs.get``, and ``batch.jobs.delete``
permission in the project, plus ``iam.serviceAccounts.actAs`` on the runtime
service account. Run the smoke test with::

    export EMPIROAR_GC_BATCH_TEST_PROJECT=<project>
    export EMPIROAR_GC_BATCH_TEST_LOCATION=us-central1
    export EMPIROAR_GC_BATCH_TEST_DOCKER_IMAGE=<digest-pinned image URI>
    export EMPIROAR_GC_BATCH_TEST_SERVICE_ACCOUNT=<least-privilege SA email>
    export EMPIROAR_GC_BATCH_TEST_LOGS_BUCKET=<bucket[/path]>
    just py-test python/empiroar-workflows/tests/test_gcp_batch_integration.py

As with the other protected integration tests in the repository, the
``integration`` marker classifies these tests but is not what gates them:
the real gate is the environment configuration above, so the ordinary
credential-free suite keeps passing when the marker is never filtered.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

import pytest
from google.cloud import batch_v1
from google.cloud.batch_v1.types import JobStatus

from empiroar.workflows.invokers.gcp.constants import (
    DEFAULT_EMPIROAR_EXECUTABLE,
)
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInvoker,
    GcpBatchPlacement,
    GcpBatchOverrides,
    GcpBatchExecutionConfig,
)
from empiroar.workflows.invokers.gcp.instance_selector import (
    InstanceChoice,
    ResolvedInstance,
)
from empiroar.workflows.model import (
    TERMINAL_INVOCATION_STATUSES,
    InvocationContext,
    InvocationStatus,
    ToolCommand,
)
from empiroar.workflows.tools.gwas.sizing import GwasPhenotypeStrategy

GATE_PROJECT = "EMPIROAR_GC_BATCH_TEST_PROJECT"
GATE_LOCATION = "EMPIROAR_GC_BATCH_TEST_LOCATION"
GATE_DOCKER_IMAGE = "EMPIROAR_GC_BATCH_TEST_DOCKER_IMAGE"
GATE_SERVICE_ACCOUNT = "EMPIROAR_GC_BATCH_TEST_SERVICE_ACCOUNT"
GATE_LOGS_BUCKET = "EMPIROAR_GC_BATCH_TEST_LOGS_BUCKET"
GATE_MACHINE_TYPE = "EMPIROAR_GC_BATCH_TEST_MACHINE_TYPE"
GATE_EMPIROAR_EXECUTABLE = "EMPIROAR_GC_BATCH_TEST_EMPIROAR_EXECUTABLE"

#: Every gate variable that must be configured before a live test runs.
REQUIRED_GATE_VARIABLES: tuple[str, ...] = (
    GATE_PROJECT,
    GATE_LOCATION,
    GATE_DOCKER_IMAGE,
    GATE_SERVICE_ACCOUNT,
    GATE_LOGS_BUCKET,
)

#: Optional settings with defaults, overridable through the environment.
DEFAULT_MACHINE_TYPE: str = "n2-standard-4"

_DIGEST_PINNED_IMAGE = re.compile(r"^.+@sha256:[0-9a-f]{64}$")

#: Maximum wall-clock seconds the success job may take from submission to a
#: terminal state (scheduling plus a trivial ``--version`` execution).
SUBMISSION_DEADLINE_SECONDS: float = 1800.0

#: Cadence of the success-test polling loop.
SUCCESS_POLL_INTERVAL_SECONDS: float = 10.0

#: Seconds the cancellation test's ``/bin/sleep`` would hold the job alive
#: without a cancellation request; the test cancels it almost immediately.
CANCELLATION_HOLD_SECONDS: int = 3600

#: Invoker settings for the cancellation test: a generous bound on the wait
#: between an accepted cancellation request and terminal ``CANCELLED``
#: evidence, and a relaxed poll cadence while waiting.
CANCELLATION_TIMEOUT_SECONDS: float = 600.0
CANCELLATION_POLL_INTERVAL_SECONDS: float = 5.0

#: Names of the live tests that must stay integration-marked and env-gated.
LIVE_TEST_NAMES: tuple[str, ...] = (
    "test_gcp_batch_job_succeeds_and_publishes_the_log_destination",
    "test_gcp_batch_cancellation_reaches_cancelled",
    "test_gcp_batch_pool_smoke_succeeds_on_a_machine_from_the_pool",
    "test_gcp_batch_spot_smoke_ranks_and_cancels_without_waiting_to_place",
    "test_gcp_batch_gwas_phenotype_strategy_submits_the_rewritten_command",
)

_POOL_MACHINES: tuple[str, str] = ("n2-standard-2", "n2-standard-4")


@dataclass(frozen=True)
class GcpBatchTestConfig:
    """Explicitly configured project settings for one live smoke run."""

    project: str
    location: str
    docker_image: str
    service_account: str
    logs_bucket: str
    machine_type: str
    executable: str


def _require_gcp_batch_config() -> GcpBatchTestConfig:
    """Read the gate variables and skip when any required one is missing.

    Pure environment reading: no GCP client exists yet and none is
    constructed, so an unconfigured default run skips before Application
    Default Credentials or any network request are ever attempted.
    """
    missing = [
        name for name in REQUIRED_GATE_VARIABLES if not os.environ.get(name, "").strip()
    ]
    if missing:
        pytest.skip(
            "GCP Cloud Batch smoke test is not configured: set "
            f"{', '.join(missing)} "
            "(see this module's docstring for the full variable list)"
        )
    docker_image = os.environ[GATE_DOCKER_IMAGE].strip()
    if _DIGEST_PINNED_IMAGE.fullmatch(docker_image) is None:
        pytest.skip(f"{GATE_DOCKER_IMAGE} must be pinned as @sha256:<64 lowercase hex>")
    return GcpBatchTestConfig(
        project=os.environ[GATE_PROJECT].strip(),
        location=os.environ[GATE_LOCATION].strip(),
        docker_image=docker_image,
        service_account=os.environ[GATE_SERVICE_ACCOUNT].strip(),
        logs_bucket=os.environ[GATE_LOGS_BUCKET].strip(),
        machine_type=os.environ.get(GATE_MACHINE_TYPE, "").strip()
        or DEFAULT_MACHINE_TYPE,
        executable=os.environ.get(GATE_EMPIROAR_EXECUTABLE, "").strip()
        or DEFAULT_EMPIROAR_EXECUTABLE,
    )


@pytest.fixture
def gcp_batch_config() -> GcpBatchTestConfig:
    """The gate-resolving fixture every live test depends on.

    The skip happens here, before any invoker is constructed, so the live
    tests collect and skip in the ordinary credential-free suite.
    """
    return _require_gcp_batch_config()


def _invoker(
    config: GcpBatchTestConfig,
    **overrides: Any,
) -> GcpBatchInvoker:
    """One invoker on the configured project with the logs bucket routed."""
    return GcpBatchInvoker(
        region=config.location,
        overrides=GcpBatchOverrides(
            project_id=config.project,
            docker_image=config.docker_image,
            executable=config.executable,
            service_account=config.service_account,
        ),
        machine_type=config.machine_type,
        docker_image=config.docker_image,
        executable=config.executable,
        service_account=config.service_account,
        logs_bucket=config.logs_bucket,
        **overrides,
    )


def _context(run_id: str) -> InvocationContext:
    """One identity-only invocation context for a live smoke submission."""
    return InvocationContext(run_id=run_id)


def _await_terminal(
    invoker: GcpBatchInvoker,
    handle: Any,
    deadline_seconds: float = SUBMISSION_DEADLINE_SECONDS,
) -> InvocationStatus:
    """Poll one accepted job until it is terminal or the deadline expires.

    On deadline the job is cancelled best-effort before the test fails so a
    smoke run never leaves a job running unattended.
    """
    result = invoker.result(handle)
    assert result is None, "a freshly submitted job must not be terminal yet"
    deadline = time.monotonic() + deadline_seconds
    last_status: InvocationStatus | None = None
    while True:
        status = invoker.poll(handle)
        if status in TERMINAL_INVOCATION_STATUSES:
            return status
        last_status = status
        if time.monotonic() >= deadline:
            try:
                invoker.cancel(handle, force=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            pytest.fail(
                f"GCP Batch job {handle.backend_id!r} did not reach a "
                f"terminal state within {deadline_seconds} seconds "
                f"(last observed status: {last_status.value if last_status else 'none'})"
            )
        time.sleep(SUCCESS_POLL_INTERVAL_SECONDS)


def _allocation_machine_type(job: batch_v1.Job) -> str:
    """Machine type named on the accepted job's allocation policy."""
    return job.allocation_policy.instances[0].policy.machine_type


def _allocation_provisioning_model(job: batch_v1.Job) -> str:
    """Provisioning model name on the accepted job's allocation policy."""
    model = job.allocation_policy.instances[0].policy.provisioning_model
    return getattr(model, "name", str(model))


def _runnable_command_text(job: batch_v1.Job) -> str:
    """Command text the accepted job will run, from script or container args."""
    runnable = job.task_groups[0].task_spec.runnables[0]
    script = getattr(runnable.script, "text", "") or ""
    if script:
        return script
    commands = list(runnable.container.commands)
    if commands:
        return " ".join(commands)
    return ""


def _read_job(full_name: str) -> batch_v1.Job:
    """Read one accepted job back through the raw Batch API.

    Validates the live job the way the console would: its observed state, the
    correlation labels the invoker attached, and the configured log policy.
    """
    client = batch_v1.BatchServiceClient()
    job = client.get_job(name=full_name)
    return job


def _mark_names(mark_source: Any) -> set[str]:
    """The pytest marker names attached to one collected function."""
    marks = getattr(mark_source, "pytestmark", None)
    if marks is None:
        return set()
    if not isinstance(marks, (list, tuple)):
        marks = (marks,)
    return {mark.name for mark in marks if getattr(mark, "name", None)}


def test_live_gcp_batch_tests_skip_without_gate_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no gate variables the runner skips before ADC or network access.

    This enforces the default behavior of the live tests below in the
    ordinary credential-free suite: resolution raises the skip itself and
    never constructs an invoker or a client.
    """
    for name in REQUIRED_GATE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(pytest.skip.Exception, match="EMPIROAR_GC_BATCH_TEST_"):
        _require_gcp_batch_config()


def test_live_gcp_batch_tests_skip_on_partial_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any single missing gate variable skips; defaults do not fill gaps."""
    for name in REQUIRED_GATE_VARIABLES:
        monkeypatch.setenv(name, "configured")
    monkeypatch.delenv(GATE_SERVICE_ACCOUNT, raising=False)
    with pytest.raises(pytest.skip.Exception, match=GATE_SERVICE_ACCOUNT):
        _require_gcp_batch_config()


def test_complete_gate_configuration_resolves_without_constructing_any_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate resolution is pure environment reading with sane defaults.

    The optional settings default to ``EMPIROAR_GC_BATCH_TEST_MACHINE_TYPE``
    = ``n2-standard-4`` and ``EMPIROAR_GC_BATCH_TEST_EMPIROAR_EXECUTABLE`` =
    ``/usr/local/bin/empiroar``, the in-container executable the success job
    runs with ``--version``.
    """
    for name in REQUIRED_GATE_VARIABLES:
        monkeypatch.setenv(name, name)
    digest_image = "registry.example/empiroar@sha256:" + "a" * 64
    monkeypatch.setenv(GATE_DOCKER_IMAGE, digest_image)
    monkeypatch.delenv(GATE_MACHINE_TYPE, raising=False)
    monkeypatch.delenv(GATE_EMPIROAR_EXECUTABLE, raising=False)

    config = _require_gcp_batch_config()

    assert config.project == GATE_PROJECT
    assert config.location == GATE_LOCATION
    assert config.docker_image == digest_image
    assert config.service_account == GATE_SERVICE_ACCOUNT
    assert config.logs_bucket == GATE_LOGS_BUCKET
    assert config.machine_type == DEFAULT_MACHINE_TYPE
    assert config.executable == DEFAULT_EMPIROAR_EXECUTABLE


@pytest.mark.parametrize(
    "image",
    [
        "registry.example/empiroar:latest",
        "registry.example/empiroar:release-1",
        "registry.example/empiroar@sha256:abc123",
        "registry.example/empiroar@sha256:" + "A" * 64,
    ],
    ids=["latest", "tag", "short-digest", "uppercase-digest"],
)
def test_smoke_gate_rejects_images_without_a_valid_digest_before_client_access(
    monkeypatch: pytest.MonkeyPatch, image: str
) -> None:
    """The docker image must be pinned in the exact form
    ``@sha256:<64 lowercase hex characters>`` and must contain the Empiroar
    executable; the gate rejects any other image form before any client is
    constructed.
    """
    for name in REQUIRED_GATE_VARIABLES:
        monkeypatch.setenv(name, "configured")
    monkeypatch.setenv(GATE_DOCKER_IMAGE, image)

    with pytest.raises(pytest.skip.Exception, match="sha256"):
        _require_gcp_batch_config()


def test_live_gcp_batch_tests_are_marked_integration() -> None:
    """The live smoke tests stay classified ``integration``.

    CI splits on the marker: python-ci runs ``-m "not integration"`` (these
    tests would skip there anyway), and python-integration-tests runs
    ``-m integration``, where the environment gate is still the real skip
    -- the job configures the GCP Batch gate variables only locally.
    """
    for name in LIVE_TEST_NAMES:
        test_function = globals()[name]
        assert "integration" in _mark_names(test_function), (
            f"{name} must be marked integration"
        )


@pytest.mark.integration
def test_gcp_batch_job_succeeds_and_publishes_the_log_destination(
    gcp_batch_config: GcpBatchTestConfig,
) -> None:
    """One trivial job reaches ``SUCCEEDED`` and its logs land in GCS.

    Submission exercises the real lazy ADC client, arg-native command
    transport, deterministic naming and labels. Terminal observation
    exercises the real ``get_job`` state mapping. The log destination is
    validated twice: the persisted step locations project the configured
    ``gs://<logs_bucket>/<job>/`` prefix, and the job's own ``logs_policy``
    records the PATH destination instead of Cloud Logging.
    """
    invoker = _invoker(gcp_batch_config)
    run_id = uuid.uuid4().hex
    handle = invoker.submit(
        ToolCommand(
            step_key="smoke-success",
            argv=(gcp_batch_config.executable, "--version"),
            env={},
        ),
        _context(run_id),
    )
    full_name = handle.backend_id
    assert full_name is not None
    assert full_name.startswith(
        f"projects/{gcp_batch_config.project}/locations/"
        f"{gcp_batch_config.location}/jobs/"
    )
    assert handle.process_id is None

    try:
        status = _await_terminal(invoker, handle)
        assert status is InvocationStatus.SUCCEEDED
        result = invoker.result(handle)
        assert result is not None
        # Task-level exit evidence is available only via the Batch API's
        # runnable-level exit code, which the adapter truthfully omits;
        # success is 0 by the mapping contract.
        assert result.exit_code == 0
        assert result.error is None
        assert result.finished_at is not None
        assert result.backend_id == full_name

        # The log destination projects the configured bucket plus the real
        # accepted job name -- never a local path under the step directory.
        short_name = full_name.rsplit("/", 1)[-1]
        expected_prefix = f"gs://{gcp_batch_config.logs_bucket}/{short_name}/"
        assert result.stdout_location == expected_prefix
        assert result.stderr_location == expected_prefix
        stdout_location = result.stdout_location
        stderr_location = result.stderr_location
        assert stdout_location is not None
        assert stderr_location is not None
        assert not stdout_location.startswith("/")
        assert not stderr_location.startswith("/")

        # The accepted job itself confirms the observed state, the
        # correlation labels, the one-task shape, and the PATH log
        # destination that produced the prefix above.
        job = _read_job(full_name)
        assert job.status.state == JobStatus.State.SUCCEEDED
        assert job.labels["empiroar-run-id"] == run_id
        step_digest = hashlib.sha256(b"smoke-success").hexdigest()
        assert job.labels["empiroar-step-sha256"] == step_digest[:10]
        assert job.task_groups[0].task_count == 1
        assert job.task_groups[0].parallelism == 1
        assert job.logs_policy.destination == batch_v1.LogsPolicy.Destination.PATH
        assert job.logs_policy.logs_path
    finally:
        # Best-effort: a failed smoke run must not leave a live job behind.
        if invoker.result(handle) is None:
            try:
                invoker.cancel(handle, force=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass


@pytest.mark.integration
def test_gcp_batch_cancellation_reaches_cancelled(
    gcp_batch_config: GcpBatchTestConfig,
) -> None:
    """An accepted cancellation request terminates in real ``CANCELLED``.

    The job body would sleep for the better part of an hour, so any prompt
    exit from ``cancel()`` is real backend evidence: the request is issued,
    every non-terminal state is waited through, and the GCP
    ``CANCELLED`` state maps to workflow ``CANCELLED`` because this handle
    owns the accepted request -- never a guess and never a timeout.
    """
    invoker = _invoker(
        gcp_batch_config,
        execution_config=GcpBatchExecutionConfig(
            cancellation_timeout_seconds=CANCELLATION_TIMEOUT_SECONDS,
            poll_interval_seconds=CANCELLATION_POLL_INTERVAL_SECONDS,
        ),
    )
    run_id = uuid.uuid4().hex
    handle = invoker.submit(
        ToolCommand(
            step_key="smoke-cancel",
            argv=("/bin/sleep", str(CANCELLATION_HOLD_SECONDS)),
            env={},
        ),
        _context(run_id),
    )
    full_name = handle.backend_id
    assert full_name is not None
    try:
        invoker.cancel(handle)

        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        assert result.error is None
        assert result.exit_code is None
        assert result.backend_id == full_name

        job = _read_job(full_name)
        assert job.status.state == JobStatus.State.CANCELLED
    finally:
        # Best-effort: on an infrastructure failure the sleep job might
        # still be running; request cancellation again and never leave a
        # live job behind a failed smoke run.
        if invoker.result(handle) is None:
            try:
                invoker.cancel(handle, force=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass


@pytest.mark.integration
def test_gcp_batch_pool_smoke_succeeds_on_a_machine_from_the_pool(
    gcp_batch_config: GcpBatchTestConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A two-member pool places ``empiroar --version`` on one of those types.

    The allocation policy names a pool member, ``backend_id`` is that job
    from submit through success, and the log contains ``placement_pool_ranked``
    and ``placement_landed``.
    """
    caplog.set_level(logging.INFO)
    invoker = _invoker(
        gcp_batch_config,
        machine_type=GcpBatchPlacement(
            instance_selector=(
                InstanceChoice(machine_type=_POOL_MACHINES[0], weight=1),
                InstanceChoice(machine_type=_POOL_MACHINES[1], weight=1),
            )
        ),
    )
    run_id = uuid.uuid4().hex
    handle = invoker.submit(
        ToolCommand(
            step_key="smoke-pool",
            argv=(gcp_batch_config.executable, "--version"),
            env={},
        ),
        _context(run_id),
    )
    submitted_id = handle.backend_id
    assert submitted_id is not None
    try:
        status = _await_terminal(invoker, handle)
        assert status is InvocationStatus.SUCCEEDED
        assert handle.backend_id == submitted_id
        result = invoker.result(handle)
        assert result is not None
        assert result.backend_id == submitted_id

        job = _read_job(submitted_id)
        assert job.status.state == JobStatus.State.SUCCEEDED
        assert _allocation_machine_type(job) in _POOL_MACHINES
        events = {
            record.__dict__.get("event")
            for record in caplog.records
            if record.__dict__.get("event")
        }
        assert "placement_pool_ranked" in events
        assert "placement_landed" in events
    finally:
        if invoker.result(handle) is None:
            try:
                invoker.cancel(handle, force=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass


@pytest.mark.integration
def test_gcp_batch_spot_smoke_ranks_and_cancels_without_waiting_to_place(
    gcp_batch_config: GcpBatchTestConfig,
) -> None:
    """Rank by live ``regionAdvice.capacity``, submit one SPOT job, cancel.

    Does not wait for a SPOT VM to place.
    """
    pool = GcpBatchPlacement(
        instance_selector=(
            InstanceChoice(machine_type=_POOL_MACHINES[0], weight=1),
            InstanceChoice(machine_type=_POOL_MACHINES[1], weight=1),
        ),
        use_spot_placement_score=True,
        spot_placement_algorithm="max",
    )
    invoker = _invoker(
        gcp_batch_config,
        machine_type=pool,
        provisioning_model="SPOT",
        execution_config=GcpBatchExecutionConfig(
            cancellation_timeout_seconds=CANCELLATION_TIMEOUT_SECONDS,
            poll_interval_seconds=CANCELLATION_POLL_INTERVAL_SECONDS,
        ),
    )
    run_id = uuid.uuid4().hex
    command = ToolCommand(
        step_key="smoke-spot",
        argv=("/bin/sleep", str(CANCELLATION_HOLD_SECONDS)),
        env={},
    )
    ranked = invoker.rank_pool(command, _context(run_id))
    assert {instance.machine_type for instance in ranked} <= set(_POOL_MACHINES)
    assert ranked
    handle = invoker.submit(command, _context(run_id))
    full_name = handle.backend_id
    assert full_name is not None
    try:
        job = _read_job(full_name)
        assert _allocation_machine_type(job) in _POOL_MACHINES
        assert "SPOT" in _allocation_provisioning_model(job)
        invoker.cancel(handle)
    finally:
        if invoker.result(handle) is None:
            try:
                invoker.cancel(handle, force=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass


@pytest.mark.integration
def test_gcp_batch_gwas_phenotype_strategy_submits_the_rewritten_command(
    gcp_batch_config: GcpBatchTestConfig,
) -> None:
    """Submit the first ``GwasPhenotypeStrategy`` record and cancel immediately.

    Checks the wire format of the rewritten command, not the sizing math.
    """
    phenotypes = tuple(f"p{index}" for index in range(1, 21))
    planned = ToolCommand(
        step_key="smoke-gwas-strategy",
        argv=(
            gcp_batch_config.executable,
            "gwas",
            "--phenotypes",
            ",".join(phenotypes),
            "--threads",
            "32",
            "--target-chromosomes",
            "22",
        ),
        env={},
    )
    records = GwasPhenotypeStrategy(
        phenotypes_per_core=1,
        min_phenotype_batch_size=1,
        chromosome_modifiers=None,
        min_fallback_vcpus=8,
    ).candidates(
        planned,
        (
            ResolvedInstance(
                machine_type="c4-highcpu-32",
                disk_type="pd-balanced",
                weight=1,
            ),
        ),
    )
    first = records[0]
    invoker = _invoker(
        gcp_batch_config,
        machine_type=_POOL_MACHINES[0],
        execution_config=GcpBatchExecutionConfig(
            cancellation_timeout_seconds=CANCELLATION_TIMEOUT_SECONDS,
            poll_interval_seconds=CANCELLATION_POLL_INTERVAL_SECONDS,
        ),
    )
    run_id = uuid.uuid4().hex
    handle = invoker.submit(first.command, _context(run_id))
    full_name = handle.backend_id
    assert full_name is not None
    try:
        job = _read_job(full_name)
        command_text = _runnable_command_text(job)
        expected_phenotypes = first.command.argv[
            first.command.argv.index("--phenotypes") + 1
        ]
        expected_threads = first.command.argv[first.command.argv.index("--threads") + 1]
        assert expected_phenotypes in command_text
        assert expected_threads in command_text
        invoker.cancel(handle)
    finally:
        if invoker.result(handle) is None:
            try:
                invoker.cancel(handle, force=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
