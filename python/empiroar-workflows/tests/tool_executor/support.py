"""Shared configs, fakes, and helpers for the tool-executor tests.

Pytest does not collect this module. Stage modules import it; they do not
import one another.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from empiroar.core import ConvertConfig, GwasConfig, PcaConfig, WgrConfig
from empiroar.results.results import _TOOL_READERS

import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
from empiroar.workflows.batching import Steps
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchExecutionConfig,
    GcpBatchInvoker,
    GcpBatchOverrides,
)
from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.model import (
    CancellationRequest,
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    StepTransition,
    ToolCommand,
)
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateRepository
from empiroar.workflows.tools.registry import ToolHandle

SUCCEEDED = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)
FAILED_EXIT_7 = InvocationResult(
    status=InvocationStatus.FAILED,
    exit_code=7,
    stdout_location="/data/logs/out.log",
    stderr_location="/data/logs/err.log",
)

#: The bare-config step key: the convert tool's name plus the raw positional
#: index format every tool's unbatched input normalizes to.
SINGLE_STEP_KEY = "convert-00000"


_CHROMOSOMES = ["chr1", "chr2", "chr3"]


def convert_config(**overrides: Any) -> ConvertConfig:
    """A complete generated ``ConvertConfig`` for one PLINK-to-ROAR convert."""
    settings: dict[str, Any] = {
        "output": "/data/out/roar",
        "bed": "/data/cohort.bed",
        "bim": "/data/cohort.bim",
        "fam": "/data/cohort.fam",
        "threads": 1,
    }
    settings.update(overrides)
    return ConvertConfig(**settings)


def gwas_config(**overrides: Any) -> GwasConfig:
    """A complete generated ``GwasConfig`` used as a second concrete type.

    The generic handle accepts any generated config of its own tool; GWAS
    appears here only to prove the exact-type rule and to preview the
    facade-shaped ``Steps`` the GWAS batching facade hands the GWAS
    handle.
    """
    settings: dict[str, Any] = {
        "genetic_data": "/data/genetic.roar",
        "phenotype_data": "/data/phenotypes.parquet",
        "output": "/data/out/gwas",
        "phenotypes": ["height", "bmi"],
        "sample_set": {"alpha": "/data/alpha.samples"},
        "target_chromosomes": ["chr1"],
        "write_mode": "error-if-exists",
    }
    settings.update(overrides)
    return GwasConfig(**settings)


def pca_config(**overrides: Any) -> PcaConfig:
    """A complete generated reader-less ``PcaConfig``."""
    settings: dict[str, Any] = {
        "genetic_data": "/data/genetic.roar",
        "output": "/data/out/pca",
    }
    settings.update(overrides)
    return PcaConfig(**settings)


def wgr_config(**overrides: Any) -> WgrConfig:
    """A complete generated ``WgrConfig`` with one whole training panel.

    The generic handle accepts it exactly like any other generated
    config; WGR appears here to prove that no singleton restriction applies and
    that a second tool's own index keys
    surface verbatim.
    """
    settings: dict[str, Any] = {
        "genetic_data": "/data/genetic.roar",
        "phenotype_data": "/data/phenotypes.parquet",
        "covariate_data": "/data/covariates.parquet",
        "output": "/data/out/wgr",
        "phenotypes": ["trait_q"],
        "target_chromosomes": ["chr1", "chr2"],
        "covariates": ["sex"],
        "sample_set_id": "all_samples",
        "write_mode": "error-if-exists",
        "gram_strategy": "independent",
        "threads": 1,
    }
    settings.update(overrides)
    return WgrConfig(**settings)


def thaw(value: Any) -> Any:
    """Recursively thaw a frozen plan/config value back to plain JSON shape.

    The owned plan freezes lists/tuples into tuples and mappings into
    ``MappingProxyType``; thawing restores the plain-list form the generated
    ``to_dict()``/constructor round trip expects.
    """
    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(item) for item in value]
    return value


def _derived_step_run_id(run_id: str, step_key: str) -> str:
    """The per-step log identity a plan derives from the workflow run id."""
    return f"{run_id}-{hashlib.sha256(step_key.encode()).hexdigest()[:16]}"


def _persisted_step_config(config: Any, run_id: str, step_key: str) -> dict[str, Any]:
    """The owned step config a completed plan persists for one step.

    The caller's config dict with the plan's one durable log identity filled
    in: the value a plan records for a step whose config declares
    no ``run_id`` of its own.
    """
    return {**config.to_dict(), "run_id": _derived_step_run_id(run_id, step_key)}


def keyed_steps(
    *keys: str,
    base: ConvertConfig | None = None,
    patches: Mapping[str, Mapping[str, Any]] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Steps[ConvertConfig]:
    """One facade-shaped ``Steps`` with custom keys over per-key configs.

    Each key receives one config reconstructed from ``base``'s dict with its
    patch applied, mirroring what a batching facade (the GWAS facade)
    hands a tool handle: human-readable keys, complete per-step configs,
    and an owned provenance record. Without patches every key carries the same
    config value, which raw input legally permits.
    """
    values = dict((base or convert_config()).to_dict())
    configs: list[ConvertConfig] = []
    for key in keys:
        merged = dict(values)
        if patches is not None and key in patches:
            merged.update(patches[key])
        configs.append(ConvertConfig(**merged))
    return Steps(
        configs=configs,
        step_keys=list(keys),
        provenance=dict(provenance) if provenance is not None else {},
    )


class RecordingResultsFactory:
    """Records every requested open and returns one stable sentinel.

    ``calls`` keeps every output path as before; ``identities`` records
    the ``(run_id, workflow_run_id)`` pair each call received. The
    keyword parameters default, so the same double still serves the
    reader table (whose entries are called with the output path alone)
    through ``patch_convert_reader``.
    """

    def __init__(self, sentinel: Any = "RESULTS") -> None:
        self.sentinel = sentinel
        self.calls: list[str] = []
        self.identities: list[tuple[str | None, str | None]] = []

    def __call__(
        self,
        output_path: str,
        /,
        *,
        run_id: str | None = None,
        workflow_run_id: str | None = None,
    ) -> Any:
        self.calls.append(output_path)
        self.identities.append((run_id, workflow_run_id))
        return self.sentinel


def patch_convert_reader(
    monkeypatch: pytest.MonkeyPatch,
    sentinel: Any = "RESULTS",
) -> RecordingResultsFactory:
    """Patch the convert reader-table binding with one recording factory.

    ``ToolRun.get_results`` resolves its reader through
    ``open_results(tool, path)``, which consults the closed name-to-reader
    table in ``empiroar.results.results`` at call time; monkeypatching the
    classmethod on the reader class would not reach that table, so the
    table entry itself is the seam.
    """
    recording = RecordingResultsFactory(sentinel)
    assert "convert" in _TOOL_READERS, (
        "the reader table must contain the convert binding this suite patches"
    )
    monkeypatch.setitem(_TOOL_READERS, "convert", recording)
    return recording


@dataclass
class ScriptedStep:
    """Deterministic per-step script for the fake invoker.

    ``poll_sequence`` is consumed one status per poll; the last entry repeats
    once the end is reached (so a long-running child answers RUNNING forever).
    A ``BaseException`` entry is raised from ``poll`` when reached. ``result``
    is returned from ``result()`` once polling observed a terminal status.
    ``submit_error`` raises out of ``submit``. ``cancel_errors`` is consumed
    one exception per graceful (``force=False``) cancel call.
    """

    poll_sequence: tuple[Any, ...] = (InvocationStatus.SUCCEEDED,)
    result: InvocationResult | BaseException | None = SUCCEEDED
    submit_error: BaseException | None = None
    cancel_errors: list[BaseException] = field(default_factory=list)


def step_scripts(**scripts: Any) -> dict[str, ScriptedStep]:
    """Turn plain values into ``ScriptedStep`` objects.

    ``True`` succeeds on the first poll; an ``InvocationResult`` reaches that
    terminal result on the first poll; a ``BaseException`` raises on the
    first poll.
    """
    built: dict[str, ScriptedStep] = {}
    for key, value in scripts.items():
        if isinstance(value, ScriptedStep):
            built[key] = value
        elif value is True:
            built[key] = ScriptedStep(
                poll_sequence=(InvocationStatus.SUCCEEDED,), result=SUCCEEDED
            )
        elif isinstance(value, InvocationResult):
            built[key] = ScriptedStep(poll_sequence=(value.status,), result=value)
        elif isinstance(value, BaseException):
            built[key] = ScriptedStep(poll_sequence=(value,))
        else:
            raise TypeError(f"unsupported script value {value!r}")
    return built


class FakeHandle:
    """Fake-invoker handle exposing only the coordinator-facing identity."""

    __slots__ = ("key", "backend_id", "process_id", "script", "_poll_index")

    def __init__(self, key: str, script: ScriptedStep, sequence: int) -> None:
        self.key = key
        self.script = script
        self.backend_id: str | None = None
        self.process_id: int | None = 20000 + sequence
        self._poll_index = 0

    def _next_poll(self) -> Any:
        if self._poll_index < len(self.script.poll_sequence):
            value = self.script.poll_sequence[self._poll_index]
            self._poll_index += 1
        else:
            value = self.script.poll_sequence[-1]
        return value


class FakeInvoker:
    """Deterministic scripted invoker recording every coordinator interaction.

    Handles are keyed by ``ToolCommand.step_key``; every submitted command
    must have a script or submission raises ``KeyError``. ``max_active``
    records the largest number of live handles observed, and the cancel
    history records per-handle ``force`` flags in call order.
    """

    def __init__(
        self,
        scripts: Mapping[str, ScriptedStep],
        *,
        empiroar_binary: str = "fake-empiroar",
    ) -> None:
        self._binary = empiroar_binary
        self._scripts = dict(scripts)
        self.submissions: list[ToolCommand] = []
        self.invocation_contexts: list[InvocationContext] = []
        self.handles: dict[str, FakeHandle] = {}
        self.cancel_calls: dict[str, list[bool]] = {}
        self._live: set[str] = set()
        self.max_active = 0
        self._sequence = 0

    def submit(self, command: ToolCommand, context: InvocationContext) -> FakeHandle:
        self.submissions.append(command)
        self.invocation_contexts.append(context)
        script = self._scripts[command.step_key]
        if script.submit_error is not None:
            raise script.submit_error
        handle = FakeHandle(command.step_key, script, self._sequence)
        self._sequence += 1
        self.handles[command.step_key] = handle
        self._live.add(command.step_key)
        self.max_active = max(self.max_active, len(self._live))
        return handle

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        fake = self._require_handle(handle)
        answer = fake._next_poll()
        if isinstance(answer, BaseException):
            raise answer
        if answer in (
            InvocationStatus.SUCCEEDED,
            InvocationStatus.FAILED,
            InvocationStatus.CANCELLED,
            InvocationStatus.UNKNOWN,
        ):
            self._live.discard(fake.key)
        return answer

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        fake = self._require_handle(handle)
        result = fake.script.result
        if isinstance(result, BaseException):
            raise result
        return result

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        fake = self._require_handle(handle)
        self.cancel_calls.setdefault(fake.key, []).append(force)
        if not force and fake.script.cancel_errors:
            raise fake.script.cancel_errors.pop(0)
        self._live.discard(fake.key)

    def to_config(self) -> Mapping[str, Any]:
        return {"empiroar_binary": self._binary}

    @property
    def executable(self) -> str:
        """The fake's configured executable, independent of ``to_config``."""
        return self._binary

    def _require_handle(self, handle: InvocationHandle) -> FakeHandle:
        if not isinstance(handle, FakeHandle):
            raise ValueError("handle is not owned by this fake invoker")
        return handle


class _RemoteJobStatus:
    """Stand-in for the GCP ``JobStatus`` surface the batch adapter reads.

    ``_pb`` mirrors the proto-plus wrapper surface the placement walk reads:
    the raw repeated ``status_events`` field, safe to iterate set or unset.
    """

    def __init__(self, state: Any) -> None:
        self.state = state
        self._pb = SimpleNamespace(status_events=[])


class RemoteJob:
    """Minimal GCP-job stand-in driving coordinator-level batch tests.

    ``status.state`` carries the real ``JobStatus.State`` members the batch
    invoker maps; ``name`` and ``update_time`` mirror the proto fields and
    default to ``None`` where a scenario does not need them.
    """

    def __init__(
        self,
        name: str | None = None,
        state: Any = None,
        update_time: Any = None,
    ) -> None:
        self.name = name
        if state is not None:
            self.status = _RemoteJobStatus(state)
        self.update_time = update_time

    def to_json(self, indent: int = 2) -> str:
        """Return the JSON-compatible surface used by submission logging."""
        return json.dumps({"name": self.name}, indent=indent)


class ScriptedRemoteClient:
    """Per-call scripted stand-in for ``GCBatchClient``.

    ``create_job`` builds a deterministic full resource name from the request
    base name (mirroring the client's timestamp suffix), records the
    request, and can raise once exactly one creation has been accepted.
    ``get_job`` consumes ``job_sequence`` one entry per call in call order
    (repeating the last entry once exhausted); a ``BaseException`` entry is
    raised. ``cancel_job`` records every full resource name it receives and
    never raises here: cancellation rejection and timeout evidence are
    covered by the batch invoker's own suite, while these coordinator tests
    pin multi-handle interruption and infrastructure-failure cleanup.
    """

    def __init__(self) -> None:
        self.create_requests: list[Any] = []
        self.get_job_calls = 0
        self.get_job_names: list[str] = []
        self.job_sequence: list[Any] = []
        self.cancel_calls: list[str] = []
        self.fail_create_on_call: int | None = None

    def create_job(self, request: Any) -> RemoteJob:
        self.create_requests.append(request)
        if (
            self.fail_create_on_call is not None
            and len(self.create_requests) == self.fail_create_on_call
        ):
            raise RuntimeError("quota exhausted")
        return RemoteJob(
            name=(
                "projects/analysis-project/locations/us-central1/jobs/"
                f"empiroar-{request.job_name}-1780000000"
            )
        )

    def full_name_for(self, request_index: int) -> str:
        """The accepted full resource name behind one recorded create call."""
        request = self.create_requests[request_index]
        return (
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{request.job_name}-1780000000"
        )

    def get_job(self, job_name: str) -> Any:
        self.get_job_calls += 1
        self.get_job_names.append(job_name)
        if self.get_job_calls <= len(self.job_sequence):
            entry = self.job_sequence[self.get_job_calls - 1]
        else:
            entry = self.job_sequence[-1]
        if isinstance(entry, BaseException):
            raise entry
        return entry

    def cancel_job(self, job_name: str) -> None:
        self.cancel_calls.append(job_name)

    def get_failure_message(self, job: Any) -> str:
        return "remote failure"

    def get_cloud_logging_url(
        self,
        job: Any,
        severity: str = "DEFAULT",
        agent_logs: bool = False,
        custom_label_filters: dict[str, str] | None = None,
    ) -> str:
        return f"https://console.cloud.google.com/logs?severity={severity}"


class ScriptedMonotonicClock:
    """Deterministic monotonic stand-in returning scripted values in order.

    Once the scripted values are exhausted the clock keeps advancing beyond
    the last value, so a deadline-based wait loop can never stall on time
    that fails to pass; each call is counted so tests can pin exactly how
    often the injectable seam is consulted.
    """

    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)
        self._index = -1
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        self._index += 1
        if self._index < len(self._values):
            return self._values[self._index]
        return self._values[-1] + (self._index - len(self._values) + 1)


def make_remote_invoker(
    monkeypatch: pytest.MonkeyPatch,
    client: ScriptedRemoteClient,
    *,
    clock: Callable[[], float],
    sleeper: Callable[[float], None],
) -> GcpBatchInvoker:
    """One real GcpBatchInvoker over the scripted client and time seams.

    ``logs_bucket`` selects the GCS log prefix so no Cloud Logging URL helper
    is consulted for terminal results. The client and time dependencies are
    the batch module's private seams, installed here through ``monkeypatch``
    so the cancellation deadline is deterministic without wall-clock waits
    and every patch is undone at test teardown.
    """
    monkeypatch.setattr(
        batch_submit_module, "_default_client_factory", lambda config: client
    )
    monkeypatch.setattr(batch_submit_module, "_monotonic", clock)
    monkeypatch.setattr(batch_submit_module, "_sleep", sleeper)
    return GcpBatchInvoker(
        region="us-central1",
        overrides=GcpBatchOverrides(
            project_id="analysis-project",
            docker_image=(
                "us-central1-docker.pkg.dev/analysis-project/empiroar-repo/"
                "empiroar:sha-abcdef0123456789"
            ),
        ),
        machine_type="n2-standard-8",
        logs_bucket="coordinator-test-logs",
        execution_config=GcpBatchExecutionConfig(
            cancellation_timeout_seconds=5.0,
            poll_interval_seconds=0.5,
        ),
    )


class RecordingRepository(InMemoryRunStateRepository):
    """In-memory repository recording every state operation it receives.

    ``fail_on_transition`` is consulted before mutation; returning a
    ``BaseException`` raises it instead of applying the transition, modelling
    a persistence failure at that exact state boundary.
    """

    def __init__(
        self,
        *,
        fail_on_transition: Callable[[str, StepTransition], BaseException | None]
        | None = None,
    ) -> None:
        super().__init__()
        self._fail = fail_on_transition
        self.initialize_calls = 0
        self.transitions: list[tuple[str, StepTransition]] = []
        self.reader_calls = 0

    def initialize(self, plan: Any) -> None:
        self.initialize_calls += 1
        super().initialize(plan)

    def transition(self, step_key: str, transition: StepTransition) -> None:
        if self._fail is not None:
            failure = self._fail(step_key, transition)
            if failure is not None:
                raise failure
        self.transitions.append((step_key, transition))
        super().transition(step_key, transition)

    def reader(self) -> Any:
        self.reader_calls += 1
        return super().reader()


class BackendProbe:
    """Counting state backend creating one fresh recording repository per run.

    ``initialize(plan)`` mirrors the production in-memory backend: it
    constructs a fresh :class:`RecordingRepository`, initializes it with the
    owned plan, and returns it without retaining it in any lookup registry.
    The returned repository is the coordinator's sole writable state;
    failure injection stays pinned at repository transitions.
    """

    def __init__(
        self,
        fail_on_transition: Callable[[str, StepTransition], BaseException | None]
        | None = None,
    ) -> None:
        self._fail = fail_on_transition
        self.calls = 0
        self.repositories: list[RecordingRepository] = []

    def initialize(self, plan: Any) -> RecordingRepository:
        self.calls += 1
        repository = RecordingRepository(fail_on_transition=self._fail)
        repository.initialize(plan)
        self.repositories.append(repository)
        return repository

    def get_reader(self, run_id: str) -> None:
        raise FileNotFoundError(
            f"BackendProbe exposes no registry for {run_id!r}; "
            "tests drive it through initialize()"
        )

    def list_run_ids(self) -> tuple[str, ...]:
        """The probe publishes through handed-out repositories only."""
        return ()

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """The probe keeps no registry to durably record requests into."""
        raise FileNotFoundError(
            f"BackendProbe records no cancellation requests for {run_id!r}; "
            "tests drive it through initialize()"
        )

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """No probe-coordinated run is ever awaiting cancellation."""
        return None


def session_for(invoker: Any, state_backend: Any) -> SessionContext:
    """One session with ``invoker`` installed as the session default.

    The composition shape every scheduler test in this suite uses: the
    scripted fake invoker becomes the session-level default invoker, so
    handle ``run``/``submit`` resolve it exactly like a caller-configured
    execution backend and the lazily constructed local subprocess
    fallback is never consulted.
    """
    context = SessionContext(state_backend=state_backend)
    context.set_default_invoker(invoker)
    return context


def handle_for(steps_input: Any, context: SessionContext) -> ToolHandle[Any, Any, Any]:
    """The registry handle matching an input's first config's tool.

    ``run_executor`` accepts any tool's input -- one bare config, a
    homogeneous sequence, or one ``Steps`` collection -- so the handle is
    derived from the first config's own generated ``tool()`` descriptor
    (the same identity source the coordinator persists) with clap
    hyphens mapped to the registry's underscore attribute spelling.
    """
    if isinstance(steps_input, Steps):
        first = steps_input.configs[0]
    elif isinstance(steps_input, Sequence) and not isinstance(
        steps_input, (str, bytes)
    ):
        first = steps_input[0]
    else:
        first = steps_input
    tool = type(first).tool()
    return getattr(context.tools, tool.name.replace("-", "_"))


def run_executor(
    tmp_path: Path,
    steps_input: Any,
    scripts: Mapping[str, ScriptedStep],
    *,
    max_concurrency: int = 1,
    print_progress: bool = False,
    backend: BackendProbe | None = None,
    binary: str = "fake-empiroar",
) -> tuple[Any, FakeInvoker]:
    """Execute a scripted run synchronously through the matching handle.

    ``steps_input`` is exactly what a caller hands a tool handle's
    ``run``: one bare generated config, a homogeneous sequence, or one
    ``Steps`` collection. The handle is the registry attribute whose
    tool matches the input, so the same helper serves every tool.
    """
    invoker = FakeInvoker(scripts, empiroar_binary=binary)
    probe = BackendProbe() if backend is None else backend
    context = session_for(invoker, probe)
    run = handle_for(steps_input, context).run(
        steps_input,
        max_concurrency=max_concurrency,
        print_progress=print_progress,
    )
    return run, invoker
