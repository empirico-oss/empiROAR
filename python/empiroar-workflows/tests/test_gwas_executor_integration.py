"""Real concurrent GWAS integration tests for the workflow public path.

These tests run the complete prototype against the installed Empiroar CLI.
The session's ``gwas`` handle is the only execution path: it resolves
several real ``Popen`` GWAS children into one shared output root (with the
JSON state repository persisting the whole plan) through the GWAS batching
facade's :meth:`GwasBatching.split` steps -- directly and through the
fluent call-first ``(...).batched(...)`` chain -- and through raw
unbatched configs handed to the same handle. The results reader /
read-only ``ToolRun`` reconstructions remain usable before, during, and
after execution.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
from empiroar.core import GwasConfig
from empiroar.results import GwasResults, RoarDataset, WgrResults

from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import InvocationStatus, ToolRunStatus
from empiroar.workflows.runs import ToolRun
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import JsonRunStateBackend
from empiroar.workflows.tools.gwas.gwas import GwasBatching

pytestmark = pytest.mark.integration

_ONE_AXIS_EACH = GwasBatching(
    sample_sets_per_batch=1,
    phenotypes_per_batch=1,
    chroms_per_batch=1,
)


def _require_binary(empiroar_binary: str | None) -> str:
    if empiroar_binary is None:
        pytest.skip("no 'empiroar' executable available on PATH")
    assert empiroar_binary is not None
    return empiroar_binary


class OverlapProbeInvoker(SubprocessInvoker):
    """SubprocessInvoker recording launch identity and concurrency evidence.

    Every submission appends ``(launch time, pid)`` and every
    submit/poll observation counts how many launched children are alive at
    that instant, so the test can prove that real GWAS ``Popen`` children
    overlapped in time without inspecting production internals.
    """

    def __init__(self, empiroar_binary: str, workspace_dir: str | None = None) -> None:
        constructor_arguments: dict[str, Any] = {"empiroar_binary": empiroar_binary}
        if workspace_dir is not None:
            constructor_arguments["workspace_dir"] = workspace_dir
        super().__init__(**constructor_arguments)
        # Sampling runs on the coordinator threads and on the test's sampler
        # thread at once. Without the lock the max is a read-modify-write race
        # that can only lose observations, which would make the overlap
        # assertion flaky in the direction of a false failure.
        self._probe_lock = threading.Lock()
        self.launches: list[tuple[float, int]] = []
        self._launched_pids: list[int] = []
        self._max_observed_alive = 0

    @property
    def max_observed_alive(self) -> int:
        with self._probe_lock:
            return self._max_observed_alive

    def submit(self, command: Any, context: Any) -> Any:
        handle = super().submit(command, context)
        pid = handle.process_id
        assert isinstance(pid, int) and pid > 0
        with self._probe_lock:
            self.launches.append((time.monotonic(), pid))
            self._launched_pids.append(pid)
        self.observe_alive_children()
        return handle

    def poll(self, handle: Any) -> Any:
        self.observe_alive_children()
        return super().poll(handle)

    def observe_alive_children(self) -> int:
        """Sample live launched children now and return the running maximum.

        The liveness syscalls run outside the lock so a sampler thread never
        delays a coordinator's ``submit``.
        """
        with self._probe_lock:
            launched = list(self._launched_pids)
        alive = sum(1 for pid in launched if _pid_alive(pid))
        with self._probe_lock:
            self._max_observed_alive = max(self._max_observed_alive, alive)
            return self._max_observed_alive


def _pid_alive(pid: int) -> bool:
    """True while ``pid`` names a live, non-zombie process."""
    if not psutil.pid_exists(pid):
        return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


@contextlib.contextmanager
def _sample_overlap_while(
    probe: OverlapProbeInvoker, interval: float = 0.002
) -> Iterator[None]:
    """Sample child liveness out of band for the duration of the block.

    Submit and poll ticks alone are too coarse on a fast host, where a GWAS
    child can start and exit between two of them. Sampling from a separate
    thread keeps the observation off the code path under test: the invoker
    must not stall its own launches to make its own assertion pass.
    """
    stop = threading.Event()

    def _sample() -> None:
        while not stop.wait(interval):
            probe.observe_alive_children()

    thread = threading.Thread(target=_sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1.0)


class GatedSubmitInvoker(OverlapProbeInvoker):
    """OverlapProbeInvoker parking each run's real launch behind a test gate.

    While :meth:`hold_submissions` is armed, ``submit`` records that the
    submitting run's coordinator arrived and then waits for an explicit
    :meth:`release_submission` *before* the ``Popen`` launch, so a test can
    deterministically order and attribute which of two concurrently started
    runs reached the shared backend. Gate bookkeeping and the launch
    attribution log are lock-guarded for the two coordinator threads.
    """

    def __init__(self, empiroar_binary: str, workspace_dir: str | None = None) -> None:
        super().__init__(empiroar_binary, workspace_dir=workspace_dir)
        self._lock = threading.Lock()
        self._holding = False
        self._submit_counts: dict[str, int] = {}
        self._gates: dict[tuple[str, int], tuple[threading.Event, threading.Event]] = {}
        self.launch_runs: list[tuple[str, str, int | None]] = []

    def hold_submissions(self) -> None:
        """Park every future launch until its per-run gate is released."""
        with self._lock:
            self._holding = True

    def submit(self, command: Any, context: Any) -> Any:
        gate: tuple[threading.Event, threading.Event] | None = None
        run_id = context.run_id
        with self._lock:
            if self._holding:
                index = self._submit_counts.get(run_id, 0)
                self._submit_counts[run_id] = index + 1
                gate = self._gates.setdefault(
                    (run_id, index), (threading.Event(), threading.Event())
                )
        if gate is not None:
            gate[0].set()
            if not gate[1].wait(timeout=30.0):
                raise AssertionError(
                    f"test never released the submission gate for run {run_id!r}"
                )
        handle = super().submit(command, context)
        with self._lock:
            self.launch_runs.append((run_id, command.step_key, handle.process_id))
        return handle

    def await_submission(self, run_id: str, index: int = 0) -> None:
        """Block until the run's coordinator arrived at its submission gate."""
        with self._lock:
            entered, _release = self._gates.setdefault(
                (run_id, index), (threading.Event(), threading.Event())
            )
        if not entered.wait(timeout=30.0):
            raise AssertionError(f"run {run_id!r} never reached submission {index}")

    def release_submission(self, run_id: str, index: int = 0) -> None:
        """Release one parked launch so the run's real child starts."""
        with self._lock:
            gate = self._gates.get((run_id, index))
        if gate is None or not gate[0].is_set():
            raise AssertionError(f"run {run_id!r} never armed submission {index}")
        gate[1].set()


def _partition_tuples(results: GwasResults) -> set[tuple[str, str, str]]:
    return {
        (
            str(partition["sample_set_id"]),
            str(partition["phenotype_id"]),
            str(partition["chrom"]),
        )
        for partition in results.results.partitions()
    }


def test_real_concurrent_gwas_shared_root_with_active_inspection(
    empiroar_binary: str | None,
    gwas_executor_config: Callable[..., GwasConfig],
    tmp_path: Path,
) -> None:
    """At least two real GWAS children overlap in time and write disjoint
    ``(sample_set_id, phenotype_id, chrom)`` partitions to one root.

    Every expected partition and multiple native metadata/log sidecars stay
    readable through ``GwasResults.from_path``. The composed executor's
    ``start()`` initializes JSON state synchronously, returns an inspectable
    future-backed run while real children are still scheduled, and its
    ``poll_for_completion`` returns that same run at successful completion.
    A separately ``open``ed JSON ``ToolRun`` observes active state and
    constructs the results reader before the run is terminal, then completes
    through durable-state-only polling without a local completion observer.
    """
    binary = _require_binary(empiroar_binary)
    config = gwas_executor_config()  # 2 sample sets x 2 traits x 2 chroms
    probe = OverlapProbeInvoker(binary, workspace_dir=str(tmp_path / "workspace"))
    state_dir = tmp_path / "flow-run-state"
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(state_dir)))
    ctx.set_default_invoker(probe)

    with _sample_overlap_while(probe):
        # Public background path: submit() completes planning and repository
        # initialization synchronously, starts exactly one in-process
        # coordinator thread, and returns an inspectable future-backed run
        # while real GWAS children are still being scheduled.
        run: ToolRun[GwasResults] = ctx.tools.gwas.submit(
            _ONE_AXIS_EACH.split(config),
            max_concurrency=2,
        )
        run_state_dir = state_dir / run.run_id

        # start() initializes the durable document before returning, so a
        # second process can reopen the JSON state immediately without waiting
        # for a submitting thread to publish the marker.
        run_json = run_state_dir / "run.json"
        assert run_json.is_file(), "start() returned before run state was initialized"

        # Load the same JSON state from "another process" (session run
        # discovery) and observe an active snapshot, then construct the
        # results reader while work continues; results are constructed only
        # once both a running step and the (native-created) output root exist,
        # so the reader observes real mid-run state.
        output_root = Path(config.output)
        opened = SessionContext(
            state_backend=JsonRunStateBackend(str(state_dir))
        ).get_run(run.run_id)
        observed_active = False
        mid_run_results: GwasResults | WgrResults | RoarDataset | None = None
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            opened.refresh()
            running = [
                step for step in opened.steps if step.status is InvocationStatus.RUNNING
            ]
            observed_active = observed_active or bool(running)
            if running and output_root.is_dir():
                mid_run_results = opened.get_results()
                assert isinstance(mid_run_results, GwasResults)
                break
            # Surface an early coordinator failure with its original exception
            # instead of waiting out the inspection deadline: timeout=0 gives
            # one observation pass, so a live run raises TimeoutError while a
            # settled exceptional future re-raises the coordinator error.
            try:
                run.poll_for_completion(timeout=0.0, poll_interval=0.01)
            except TimeoutError:
                pass
            else:
                break
            time.sleep(0.05)
        assert observed_active, (
            "a reopened ToolRun never observed a running step: "
            f"status={opened.status}, "
            f"steps={[step.status.value for step in opened.steps]}"
        )
        assert mid_run_results is not None, (
            "the results reader was never constructed while steps were running"
        )

        # Local completion: the returned run waits on its in-process
        # coordinator future plus freshly refreshed durable state, re-raising
        # any coordinator exception, and returns the same run object at
        # successful eight-step completion.
        returned = run.poll_for_completion(timeout=300.0, poll_interval=0.05)
        assert returned is run
        assert run.status is ToolRunStatus.SUCCEEDED
        assert [step.status for step in run.steps] == [InvocationStatus.SUCCEEDED] * 8

        # The reopened run has no in-process completion observer. After the
        # writer has already finished, its durable-only poll completes on the
        # terminal persisted snapshot and returns the same reopened view.
        reopened = opened.poll_for_completion(timeout=60.0, poll_interval=0.05)
        assert reopened is opened
        assert opened.status is ToolRunStatus.SUCCEEDED
        assert [step.status for step in opened.steps] == [
            InvocationStatus.SUCCEEDED
        ] * 8

        # Real Popen children overlapped in time: submit-instant and poll-tick
        # observations witnessed at least two launched GWAS processes alive
        # simultaneously.
        assert len(probe.launches) == 8
        assert probe.max_observed_alive >= 2, (
            "no observation (submit or poll) ever saw two GWAS children alive at once"
        )

        # Every expected Hive partition remains readable through the reader ...
        results = run.get_results()
        expected = {
            (sample_id, phenotype, chrom)
            for sample_id in ("EUR", "AFR")
            for phenotype in ("trait_q", "trait_q2")
            for chrom in ("chr1", "chr2")
        }
        assert _partition_tuples(results) == expected
        assert results.results.count_rows() > 0

        # ... and multiple native metadata/log sidecars coexist under the root.
        output_root = Path(config.output)
        metadata_documents = list((output_root / "metadata").glob("*.jsonl"))
        log_documents = list((output_root / "logs").glob("*.log"))
        assert len(metadata_documents) == 8
        assert len(log_documents) == 8

        # Durable JSON state exists and steps were recorded synchronously.
        assert (run_state_dir / "run.json").is_file()
        assert len(list((run_state_dir / "steps").glob("*.json"))) == 8
        assert not (run_state_dir / "logs").exists()


def test_gwas_handle_runs_fluent_batched_specs_and_a_raw_no_split_config(
    empiroar_binary: str | None,
    gwas_executor_config: Callable[..., GwasConfig],
    tmp_path: Path,
) -> None:
    """The GWAS handle runs a fluent batched spec and a raw config.

    The call-first chain ``ctx.tools.gwas(...).batched(...)``
    delegates to the real ``GwasBatching.split`` -- no
    execution-specific batching keyword: the run plans the batcher's
    human-readable keys, records the
    ``{"strategy": "gwas", "options": ...}`` provenance in the persisted v2
    plan, real concurrent children write every expected partition to one
    shared root, and the durable state reopens with the same keys and
    provenance. The no-split behavior is unchanged through the raw path:
    one bare ``GwasConfig`` handed to the same handle is one unchanged
    analysis under the raw index key with empty provenance.
    """
    binary = _require_binary(empiroar_binary)
    config = gwas_executor_config()  # 2 sample sets x 2 traits x 2 chroms
    steps = _ONE_AXIS_EACH.split(config)
    expected_keys = list(steps.step_keys)
    assert len(expected_keys) == 8
    expected = {
        (sample_id, phenotype, chrom)
        for sample_id in ("EUR", "AFR")
        for phenotype in ("trait_q", "trait_q2")
        for chrom in ("chr1", "chr2")
    }
    expected_provenance: dict[str, Any] = {
        "strategy": "gwas",
        "options": {
            "sample_sets_per_batch": 1,
            "phenotypes_per_batch": 1,
            "chroms_per_batch": 1,
            "fit_batch_to_instance": False,
            "phenotypes_per_core": 1,
            "min_phenotype_batch_size": 1,
            "chromosome_modifiers": None,
            "min_fallback_vcpus": 8,
        },
    }

    state_dir = tmp_path / "facade-run-state"
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(state_dir)))
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(tmp_path / "workspace"),
        )
    )

    # The fluent chain reconstructs the fixture config through the
    # generated to_dict()/constructor round trip -- the same verified
    # round trip the batching algorithm itself relies on -- and stores
    # one validated GwasBatching options model on the frozen spec.
    batched = ctx.tools.gwas(**config.to_dict()).batched(
        sample_sets_per_batch=1,
        phenotypes_per_batch=1,
        chroms_per_batch=1,
    )
    run = ctx.tools.gwas.run(batched, max_concurrency=2)

    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.tool_name == "gwas"
    assert [step.step_key for step in run.steps] == expected_keys
    assert dict(run.provenance) == expected_provenance
    results = run.get_results()
    assert _partition_tuples(results) == expected
    assert results.results.count_rows() > 0

    # The persisted v2 run loads by tool identity with the batcher's keys
    # and provenance intact through the JSON codec round trip.
    reopened = SessionContext(
        state_backend=JsonRunStateBackend(str(state_dir))
    ).get_run(run.run_id)
    assert reopened.status is ToolRunStatus.SUCCEEDED
    assert [step.step_key for step in reopened.steps] == expected_keys
    assert dict(reopened.provenance) == expected_provenance
    assert _partition_tuples(reopened.get_results()) == expected

    # No-split: one raw config, no facade, is one unchanged analysis step
    # under the raw positional index key with the empty raw provenance.
    raw_config = gwas_executor_config(output=str(tmp_path / "gwas-output-raw"))
    raw_run = ctx.tools.gwas.run(raw_config)
    assert raw_run.status is ToolRunStatus.SUCCEEDED
    assert [step.step_key for step in raw_run.steps] == ["gwas-00000"]
    assert dict(raw_run.provenance) == {}
    raw_results = raw_run.get_results()
    assert _partition_tuples(raw_results) == expected
    assert raw_results.results.count_rows() > 0


def test_two_small_configs_share_one_session_and_invoker(
    empiroar_binary: str | None,
    gwas_executor_fixture: Any,
    gwas_executor_config: Callable[..., GwasConfig],
    tmp_path: Path,
) -> None:
    """One session default invoker drives two concurrently submitted configs.

    Both runs share one session-level default invoker -- a single
    gate-equipped :class:`SubprocessInvoker` -- with distinct state
    directories and output roots. The gates order the two real launches
    deterministically: run B is released first and completes completely --
    its own plan, real child, persisted state, and partitions -- while
    run A's coordinator is provably parked before its launch (its step
    stays recorded queued with nothing accepted by the shared backend, and
    the shared invoker's launch log carries only B); run A is then
    released and completes with only its own partitions, proving both runs
    complete independently through the one shared invoker.
    """
    binary = _require_binary(empiroar_binary)
    probe = GatedSubmitInvoker(binary, workspace_dir=str(tmp_path / "workspace"))
    state_dir = tmp_path / "shared-state"
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(state_dir)))
    ctx.set_default_invoker(probe)
    probe.hold_submissions()

    config_a = gwas_executor_config(
        sample_set={"EUR": gwas_executor_fixture.sample_sets["EUR"]},
        phenotypes=["trait_q"],
        target_chromosomes=["chr1"],
        output=str(tmp_path / "outputs" / "run-a"),
    )
    config_b = gwas_executor_config(
        sample_set={"AFR": gwas_executor_fixture.sample_sets["AFR"]},
        phenotypes=["trait_q2"],
        target_chromosomes=["chr2"],
        output=str(tmp_path / "outputs" / "run-b"),
    )
    assert Path(config_a.output) != Path(config_b.output)

    run_a = ctx.tools.gwas.submit(_ONE_AXIS_EACH.split(config_a), max_concurrency=1)
    run_b = ctx.tools.gwas.submit(_ONE_AXIS_EACH.split(config_b), max_concurrency=1)
    assert run_a.run_id != run_b.run_id
    state_a = state_dir / run_a.run_id
    state_b = state_dir / run_b.run_id
    # Deterministic ordering: both coordinators hold at the pre-launch gate
    # of the one shared invoker before any real child is spawned.
    probe.await_submission(run_a.run_id)
    probe.await_submission(run_b.run_id)

    # Release only B: it submits, runs, and completes while A is provably
    # still queued, sharing the invoker without ever reaching its backend.
    probe.release_submission(run_b.run_id)
    returned_b = run_b.poll_for_completion(timeout=300.0, poll_interval=0.05)
    assert returned_b is run_b
    assert run_b.status is ToolRunStatus.SUCCEEDED
    assert [step.status for step in run_b.steps] == [InvocationStatus.SUCCEEDED]
    a_mid = run_a.get_status()
    # A parked before its launch: nothing was accepted by the shared backend,
    # so the authoritative aggregate is still QUEUED with zero submissions.
    assert a_mid["status"] == "queued"
    assert a_mid["step_counts"]["queued"] == 1
    assert a_mid["step_counts"]["submitted"] == 0
    assert probe.launch_runs == [
        (run_b.run_id, run_b.steps[0].step_key, run_b.steps[0].process_id)
    ]

    # B completed alone: only B's partitions exist, readable through B's run.
    results_b = run_b.get_results()
    assert _partition_tuples(results_b) == {("AFR", "trait_q2", "chr2")}
    assert results_b.results.count_rows() > 0

    # Release A: it spawns its own child through the same shared invoker and
    # completes with only its own partitions.
    probe.release_submission(run_a.run_id)
    returned_a = run_a.poll_for_completion(timeout=300.0, poll_interval=0.05)
    assert returned_a is run_a
    assert run_a.status is ToolRunStatus.SUCCEEDED
    assert [step.status for step in run_a.steps] == [InvocationStatus.SUCCEEDED]
    assert len(probe.launches) == 2  # exactly the two shared-invoker children
    assert {run_id for run_id, _key, _pid in probe.launch_runs} == {
        run_a.run_id,
        run_b.run_id,
    }

    results_a = run_a.get_results()
    assert _partition_tuples(results_a) == {("EUR", "trait_q", "chr1")}
    assert results_a.results.count_rows() > 0

    # Each run persisted its own durable state directory.
    assert (state_a / "run.json").is_file()
    assert (state_b / "run.json").is_file()


def test_partial_native_failure_preserves_successful_partitions(
    empiroar_binary: str | None,
    gwas_executor_fixture: Any,
    gwas_executor_config: Callable[..., GwasConfig],
    tmp_path: Path,
) -> None:
    """A partial native failure (one batch's sample-set file is missing)
    preserves the successful partitions and returns a failed run without
    raising.
    """
    binary = _require_binary(empiroar_binary)
    missing_sample_file = tmp_path / "missing-samples.txt"
    config = gwas_executor_config(
        sample_set={
            "EUR": gwas_executor_fixture.sample_sets["EUR"],
            # a per-batch input defect: ordinary native failure for this batch
            "BROKEN": str(missing_sample_file),
        },
        phenotypes=["trait_q"],
        target_chromosomes=["chr1"],
    )
    ctx = SessionContext(
        state_backend=JsonRunStateBackend(str(tmp_path / "partial-failure-state"))
    )
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(tmp_path / "workspace"),
        )
    )
    run = ctx.tools.gwas.run(_ONE_AXIS_EACH.split(config), max_concurrency=1)
    assert run.status is ToolRunStatus.FAILED

    assert len(run.steps) == 2
    failed = [step for step in run.steps if step.status is InvocationStatus.FAILED]
    succeeded = [
        step for step in run.steps if step.status is InvocationStatus.SUCCEEDED
    ]
    assert len(failed) == 1
    assert len(succeeded) == 1
    failing_step = failed[0]
    assert failing_step.exit_code == 1
    assert failing_step.cancelled_at is None
    assert Path(failing_step.stderr_location or "").is_file()
    stderr = Path(failing_step.stderr_location or "").read_text(encoding="utf-8")
    assert "does not exist" in stderr

    # the successful batch's partitions are intact and readable
    results = run.get_results()
    assert _partition_tuples(results) == {("EUR", "trait_q", "chr1")}
    assert results.results.count_rows() > 0


def test_error_if_exists_batches_share_a_root_across_disjoint_partitions(
    empiroar_binary: str | None,
    gwas_executor_fixture: Any,
    gwas_executor_config: Callable[..., GwasConfig],
    tmp_path: Path,
) -> None:
    """Batched ``error-if-exists`` runs share one root when partitions are disjoint.

    Batching keeps the caller's write mode, and the native preflight refuses
    only the ``(sample_set_id, phenotype_id, chrom)`` leaves a run plans to
    write. The two staggered batches here share a sample set and a phenotype
    and split by chromosome, so the second batch's preflight finds the first
    batch's published partition without colliding with it: both batches
    succeed and the run reads both partitions from the shared root.
    """
    binary = _require_binary(empiroar_binary)
    config = gwas_executor_config(
        sample_set={"EUR": gwas_executor_fixture.sample_sets["EUR"]},
        phenotypes=["trait_q"],
        target_chromosomes=["chr1", "chr2"],
        write_mode="error-if-exists",
    )
    ctx = SessionContext(
        state_backend=JsonRunStateBackend(str(tmp_path / "write-mode-state"))
    )
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(tmp_path / "workspace"),
        )
    )
    run = ctx.tools.gwas.run(_ONE_AXIS_EACH.split(config), max_concurrency=1)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [step.status for step in run.steps] == [
        InvocationStatus.SUCCEEDED,
        InvocationStatus.SUCCEEDED,
    ]

    results = run.get_results()
    assert _partition_tuples(results) == {
        ("EUR", "trait_q", "chr1"),
        ("EUR", "trait_q", "chr2"),
    }
    assert results.results.count_rows() > 0


def test_error_if_exists_conflicts_when_two_configs_plan_the_same_leaf(
    empiroar_binary: str | None,
    gwas_executor_fixture: Any,
    gwas_executor_config: Callable[..., GwasConfig],
    tmp_path: Path,
) -> None:
    """A second ``error-if-exists`` config planning a published leaf fails.

    The first config publishes ``(EUR, trait_q, chr1)`` into a shared root. A
    second run whose config plans that same leaf fails at the native
    preflight before any compute, while the published partition survives and
    stays readable.
    """
    binary = _require_binary(empiroar_binary)
    shared_output = str(tmp_path / "gwas-output")
    config = gwas_executor_config(
        sample_set={"EUR": gwas_executor_fixture.sample_sets["EUR"]},
        phenotypes=["trait_q"],
        target_chromosomes=["chr1"],
        write_mode="error-if-exists",
        output=shared_output,
        run_id="gwas-same-leaf-1",
    )
    ctx = SessionContext(
        state_backend=JsonRunStateBackend(str(tmp_path / "write-mode-state"))
    )
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(tmp_path / "workspace"),
        )
    )
    first = ctx.tools.gwas.run(_ONE_AXIS_EACH.split(config), max_concurrency=1)
    assert first.status is ToolRunStatus.SUCCEEDED

    second_config = gwas_executor_config(
        sample_set={"EUR": gwas_executor_fixture.sample_sets["EUR"]},
        phenotypes=["trait_q"],
        target_chromosomes=["chr1"],
        write_mode="error-if-exists",
        output=shared_output,
        run_id="gwas-same-leaf-2",
    )
    second = ctx.tools.gwas.run(_ONE_AXIS_EACH.split(second_config), max_concurrency=1)
    assert second.status is ToolRunStatus.FAILED
    step = second.steps[0]
    assert step.status is InvocationStatus.FAILED
    assert step.exit_code == 1
    stderr = Path(step.stderr_location or "").read_text(encoding="utf-8")
    assert "error-if-exists" in stderr
    assert "already exist" in stderr

    # the first partition survived the conflict and stays readable
    results = first.get_results()
    assert _partition_tuples(results) == {("EUR", "trait_q", "chr1")}
    assert results.results.count_rows() > 0
