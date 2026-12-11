"""Placement strategies and the per-step machine walk.

The walk advances on ``poll``. It never sleeps the grace window on the
scheduling thread; grace is measured with :func:`time.monotonic` via
the module clock ``_monotonic``, which tests patch. Status-event
descriptions are copied out of the job proto before they are joined:
iterating an unset ``status_events`` field blocks in the marshaler.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

from empiroar.core.logs import get_logger
from empiroar.workflows.invokers.gcp.constants import (
    MACHINE_TYPE_ENV_KEY,
    MACHINE_TYPE_TAG_PREFIX,
)
from empiroar.workflows.invokers.gcp.instance_selector import (
    ProvisioningModel,
    ResolvedInstance,
)
from empiroar.workflows.logs import emit_info
from empiroar.workflows.model import ToolCommand

if TYPE_CHECKING:
    # Annotation-only: keeps ``import empiroar.workflows`` free of the
    # GCP SDK import chain (see ``invokers/gcp/batch.py``).
    from google.cloud.batch_v1.types import Job as GcpBatchJob

_logger = get_logger(__name__)


def _monotonic() -> float:
    """The monotonic clock for placement grace. Tests patch this."""
    return time.monotonic()


_ZONE_EXHAUSTION_TOKEN = "RESOURCE_POOL_EXHAUSTED"


class PlacementObservation(Enum):
    """The walk-relevant view of one GCP Batch job observation."""

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    TERMINAL_FAILURE = "terminal_failure"
    SCHEDULED = "scheduled"
    OTHER = "other"


class PlacementDecision(Enum):
    """The one action the walk takes after one observation."""

    STAY = "stay"
    LAND = "land"
    WAIT_EXHAUSTION = "wait_exhaustion"
    ABANDON = "abandon"
    FAIL = "fail"
    EXHAUST = "exhaust"
    KEEP = "keep"


@dataclass(frozen=True, slots=True)
class PlacementCandidate:
    """One already-built command the walk may submit.

    ``command.argv`` is final. ``metadata`` is logged as opaque ``key=value``
    pairs on land; the walk does not interpret the keys. A
    ``provisioning_model`` overrides the invoker's for just this attempt;
    ``None`` keeps the invoker's.
    """

    command: ToolCommand
    instance: ResolvedInstance
    metadata: Mapping[str, str] = field(default_factory=dict)
    provisioning_model: ProvisioningModel | None = None


class PlacementStrategy(Protocol):
    """Turn a ranked machine order into the commands the walk will try."""

    def candidates(
        self,
        command: ToolCommand,
        ranked: Sequence[ResolvedInstance],
    ) -> tuple[PlacementCandidate, ...]:
        """Return one record per attempt, argv already final."""
        ...


_TAGS_FLAG = "--tags"


def _rewrite_tag_list(tags: str, replacement: str) -> str:
    """Replace the machine-type entry inside one comma-joined tag list."""
    return ",".join(
        replacement if tag.startswith(MACHINE_TYPE_TAG_PREFIX) else tag
        for tag in tags.split(",")
    )


def rewrite_machine_type_tag(argv: Sequence[str], machine_type: str) -> tuple[str, ...]:
    """Point every ``gc_batch/machine_type=`` argv tag at ``machine_type``.

    empiroar renders ``--tags`` as one comma-joined value, so the tag is
    matched as a whole token, as an entry of the comma list following
    ``--tags``, and inside the ``--tags=`` form; other tags are kept.

    Args:
        argv: The planned argv.
        machine_type: The machine type the tag must name.

    Returns:
        The rewritten argv, equal to ``argv`` when no tag is present.
    """
    replacement = f"{MACHINE_TYPE_TAG_PREFIX}{machine_type}"
    rewritten: list[str] = []
    after_tags_flag = False
    for token in argv:
        if after_tags_flag:
            rewritten.append(_rewrite_tag_list(token, replacement))
        elif token.startswith(MACHINE_TYPE_TAG_PREFIX):
            rewritten.append(_rewrite_tag_list(token, replacement))
        elif token.startswith(f"{_TAGS_FLAG}="):
            flag, _, value = token.partition("=")
            rewritten.append(f"{flag}={_rewrite_tag_list(value, replacement)}")
        else:
            rewritten.append(token)
        after_tags_flag = token == _TAGS_FLAG
    return tuple(rewritten)


def rewrite_command_machine_type(
    command: ToolCommand, machine_type: str
) -> ToolCommand:
    """Rewrite a ``gc_batch/machine_type`` argv tag or env key when present."""
    argv = rewrite_machine_type_tag(command.argv, machine_type)
    env = dict(command.env)
    rewritten_env = MACHINE_TYPE_ENV_KEY in env
    if rewritten_env:
        env[MACHINE_TYPE_ENV_KEY] = machine_type
    if argv == command.argv and not rewritten_env:
        return command
    return ToolCommand(step_key=command.step_key, argv=argv, env=env)


class DefaultPoolStrategy(PlacementStrategy):
    """One record per ranked machine, same planned argv.

    A ``gc_batch/machine_type=`` tag is rewritten when present. No pool, or
    a pool of one, yields one record.
    """

    def candidates(
        self,
        command: ToolCommand,
        ranked: Sequence[ResolvedInstance],
    ) -> tuple[PlacementCandidate, ...]:
        return tuple(
            PlacementCandidate(
                command=rewrite_command_machine_type(command, instance.machine_type),
                instance=instance,
                metadata={},
            )
            for instance in ranked
        )


def status_event_descriptions(job: GcpBatchJob) -> tuple[str, ...]:
    """Copy status-event descriptions off ``job`` before joining them.

    The raw ``_pb`` repeated field is read because iterating an unset
    ``status_events`` field on the proto-plus wrapper blocks in the
    marshaler; the raw field is safe to iterate set or unset.
    """
    status = job.status
    if status is None:
        return ()
    copied: list[str] = []
    for event in status._pb.status_events:
        if event.description:
            copied.append(str(event.description))
    return tuple(copied)


def is_zone_exhaustion(descriptions: Sequence[str]) -> bool:
    """True when copied status-event text names zone pool exhaustion."""
    return any(_ZONE_EXHAUSTION_TOKEN in description for description in descriptions)


_PREEMPTION_TOKENS = ("Spot Preemption", "exit code 50001")


def is_spot_preemption(descriptions: Sequence[str]) -> bool:
    """True when copied status-event text reports a Spot VM preemption."""
    return any(
        token in description
        for description in descriptions
        for token in _PREEMPTION_TOKENS
    )


def _metadata_suffix(metadata: Mapping[str, str]) -> str:
    if not metadata:
        return ""
    pairs = " ".join(f"{key}={value}" for key, value in metadata.items())
    return f" {pairs}"


class PlacementWalk:
    """Poll-driven walk over already-built placement candidates.

    Grace is measured with :func:`_monotonic`. The walk never sleeps.

    ``max_passes`` bounds how many times the candidate list is tried: after
    the last candidate of a pass is abandoned the walk resets to the first
    one, and ``None`` repeats until the caller stops waiting. ``on_demand``
    is one extra attempt tried once after the final pass; it never repeats.
    """

    def __init__(
        self,
        candidates: Sequence[PlacementCandidate],
        *,
        grace_seconds: int,
        run_id: str,
        step_key: str,
        ranker_name: str,
        max_passes: int | None = 1,
        on_demand: PlacementCandidate | None = None,
        may_restart: bool = False,
    ) -> None:
        if not candidates:
            raise ValueError("placement walk requires at least one candidate")
        if max_passes is not None and max_passes < 1:
            raise ValueError("max_passes must be at least 1 or None")
        self.candidates = tuple(candidates)
        self.on_demand = on_demand
        self.max_passes = max_passes
        self.may_restart = may_restart
        self.grace_seconds = grace_seconds
        self.run_id = run_id
        self.step_key = step_key
        self.ranker_name = ranker_name
        self.index = 0
        self.pass_number = 1
        self.exhaustion_observed_at: float | None = None
        self.waiting_logged = False
        self.finished = False
        self.landed = False
        self.attempt_jobs: list[str] = []
        self.restart_count = 0
        self.reported_backend_id: str | None = None
        self._attempt_machines: list[str] = []
        self._landed_candidate: PlacementCandidate | None = None

    @property
    def current(self) -> PlacementCandidate:
        if self.index < len(self.candidates):
            return self.candidates[self.index]
        assert self.on_demand is not None
        return self.on_demand

    @property
    def candidate_count(self) -> int:
        return len(self.candidates) + (1 if self.on_demand is not None else 0)

    @property
    def may_replace_job(self) -> bool:
        """Whether the submitted job can still be abandoned for another one."""
        return self.candidate_count > 1 or self.max_passes != 1 or self.may_restart

    def note_reported(self, full_name: str) -> None:
        """Remember the job the coordinator was first told is running.

        The coordinator persists that identity once and rejects a different
        one later, so every result for this step, including those of a
        restarted job, must keep reporting it.
        """
        if self.reported_backend_id is None:
            self.reported_backend_id = full_name

    @property
    def attempt_number(self) -> int:
        return self.index + 1

    @property
    def landed_candidate(self) -> PlacementCandidate | None:
        """The candidate whose job the walk stopped on, ``None`` until then.

        Set when the walk lands, keeps a job, or sees its job fail in place,
        and replaced by :meth:`record_restart`; the last value wins across
        replaced jobs, restarts and pass resets. It stays ``None`` when every
        attempt was abandoned.
        """
        return self._landed_candidate

    def _pass_text(self) -> str:
        if self.max_passes == 1:
            return ""
        if self.max_passes is None:
            return f" (pass {self.pass_number})"
        return f" (pass {self.pass_number}/{self.max_passes})"

    def progress_text(self) -> str | None:
        """Attempt fragment while a multi-candidate walk is still placing."""
        if self.finished or not self.may_replace_job:
            return None
        return (
            f"placing attempt {self.attempt_number}/{self.candidate_count} "
            f"on {self.current.instance.machine_type}{self._pass_text()}"
        )

    def record_attempt_job(self, full_name: str) -> None:
        self.attempt_jobs.append(full_name)
        self._attempt_machines.append(self.current.instance.machine_type)
        self.exhaustion_observed_at = None
        self.waiting_logged = False
        log_attempt_started(
            run_id=self.run_id,
            step_key=self.step_key,
            attempt=self.attempt_number,
            total=self.candidate_count,
            machine_type=self.current.instance.machine_type,
            job_name=full_name,
        )

    def record_restart(self, candidate: PlacementCandidate, full_name: str) -> None:
        """Note that a landed job was replaced by a restart of ``candidate``."""
        self.restart_count += 1
        self.attempt_jobs.append(full_name)
        self._attempt_machines.append(candidate.instance.machine_type)
        self._landed_candidate = candidate

    def decide(
        self,
        observation: PlacementObservation,
        descriptions: Sequence[str],
    ) -> PlacementDecision:
        if self.finished:
            return PlacementDecision.STAY
        if observation in (
            PlacementObservation.RUNNING,
            PlacementObservation.SUCCEEDED,
        ):
            return PlacementDecision.LAND
        if observation is PlacementObservation.TERMINAL_FAILURE:
            return PlacementDecision.FAIL
        if observation is PlacementObservation.SCHEDULED and is_zone_exhaustion(
            descriptions
        ):
            now = _monotonic()
            if self.exhaustion_observed_at is None:
                self.exhaustion_observed_at = now
                if not self.waiting_logged:
                    self.waiting_logged = True
                    log_attempt_waiting(
                        run_id=self.run_id,
                        step_key=self.step_key,
                        attempt=self.attempt_number,
                        total=self.candidate_count,
                        grace_seconds=self.grace_seconds,
                    )
                return PlacementDecision.WAIT_EXHAUSTION
            if now - self.exhaustion_observed_at >= self.grace_seconds:
                return PlacementDecision.ABANDON
            return PlacementDecision.STAY
        return PlacementDecision.STAY

    def mark_landed(self, job_name: str) -> None:
        self.finished = True
        self.landed = True
        self._landed_candidate = self.current
        log_landed(
            run_id=self.run_id,
            step_key=self.step_key,
            attempt=self.attempt_number,
            total=self.candidate_count,
            machine_type=self.current.instance.machine_type,
            job_name=job_name,
            metadata=self.current.metadata,
        )

    def mark_kept(self, job_name: str) -> None:
        log_attempt_kept(
            run_id=self.run_id,
            step_key=self.step_key,
            attempt=self.attempt_number,
            total=self.candidate_count,
        )
        self.mark_landed(job_name)

    def mark_settled(self) -> None:
        self.finished = True
        self._landed_candidate = self.current

    def mark_abandoned(self, job_name: str) -> PlacementDecision:
        elapsed = 0
        if self.exhaustion_observed_at is not None:
            elapsed = int(self.grace_seconds)
        log_attempt_abandoned(
            run_id=self.run_id,
            step_key=self.step_key,
            attempt=self.attempt_number,
            total=self.candidate_count,
            elapsed_seconds=elapsed,
            job_name=job_name,
        )
        in_pass = self.index < len(self.candidates)
        if in_pass and self.index < len(self.candidates) - 1:
            self.index += 1
        elif in_pass and (
            self.max_passes is None or self.pass_number < self.max_passes
        ):
            self.pass_number += 1
            self.index = 0
            log_pass_restarted(
                run_id=self.run_id,
                step_key=self.step_key,
                completed=self.pass_number - 1,
                limit=self.max_passes,
            )
        elif in_pass and self.on_demand is not None:
            self.index = len(self.candidates)
            log_on_demand_fallback(
                run_id=self.run_id,
                step_key=self.step_key,
                machine_type=self.on_demand.instance.machine_type,
            )
        else:
            log_exhausted(
                run_id=self.run_id,
                step_key=self.step_key,
                attempts=max(len(self.attempt_jobs), self.candidate_count),
            )
            self.finished = True
            return PlacementDecision.EXHAUST
        self.exhaustion_observed_at = None
        self.waiting_logged = False
        return PlacementDecision.ABANDON

    def exhaust_message(self) -> str:
        attempts = [
            f"{machine} ({job})"
            for machine, job in zip(self._attempt_machines, self.attempt_jobs)
        ]
        # A single-pass walk exhausted by direct calls may not have recorded
        # every candidate; keep naming the ones that never got a job.
        attempts.extend(
            f"{candidate.instance.machine_type} (<unsubmitted>)"
            for candidate in self.candidates[len(attempts) :]
        )
        return f"no machine placed after {len(attempts)} attempts: " + ", ".join(
            attempts
        )


def log_pool_ranked(
    *,
    run_id: str,
    step_key: str,
    ranker_name: str,
    ranked: Sequence[ResolvedInstance],
) -> None:
    if ranked and any(instance.obtainability is not None for instance in ranked):
        listing = ", ".join(
            f"{instance.machine_type} ({instance.obtainability:.2f})"
            for instance in ranked
        )
    else:
        listing = ", ".join(instance.machine_type for instance in ranked)
    emit_info(
        _logger,
        "ranked %s machines by %s: %s",
        len(ranked),
        ranker_name,
        listing,
        extra={
            "event": "placement_pool_ranked",
            "run_id": run_id,
            "step_key": step_key,
            "ranker": ranker_name,
            "machine_type": ranked[0].machine_type if ranked else "",
        },
    )


def log_attempt_started(
    *,
    run_id: str,
    step_key: str,
    attempt: int,
    total: int,
    machine_type: str,
    job_name: str,
) -> None:
    emit_info(
        _logger,
        "attempt %s/%s machine %s job %s",
        attempt,
        total,
        machine_type,
        job_name,
        extra={
            "event": "placement_attempt_started",
            "run_id": run_id,
            "step_key": step_key,
            "machine_type": machine_type,
            "job_name": job_name,
        },
    )


def log_attempt_waiting(
    *,
    run_id: str,
    step_key: str,
    attempt: int,
    total: int,
    grace_seconds: int,
) -> None:
    emit_info(
        _logger,
        "attempt %s/%s scheduled, RESOURCE_POOL_EXHAUSTED, grace %ss",
        attempt,
        total,
        grace_seconds,
        extra={
            "event": "placement_attempt_waiting",
            "run_id": run_id,
            "step_key": step_key,
        },
    )


def log_attempt_abandoned(
    *,
    run_id: str,
    step_key: str,
    attempt: int,
    total: int,
    elapsed_seconds: int,
    job_name: str,
) -> None:
    emit_info(
        _logger,
        "attempt %s/%s abandoned after %ss: RESOURCE_POOL_EXHAUSTED",
        attempt,
        total,
        elapsed_seconds,
        extra={
            "event": "placement_attempt_abandoned",
            "run_id": run_id,
            "step_key": step_key,
            "job_name": job_name,
        },
    )


def log_attempt_kept(
    *,
    run_id: str,
    step_key: str,
    attempt: int,
    total: int,
) -> None:
    emit_info(
        _logger,
        "attempt %s/%s kept: job reached RUNNING during cancel",
        attempt,
        total,
        extra={
            "event": "placement_attempt_kept",
            "run_id": run_id,
            "step_key": step_key,
        },
    )


def log_landed(
    *,
    run_id: str,
    step_key: str,
    attempt: int,
    total: int,
    machine_type: str,
    job_name: str,
    metadata: Mapping[str, str],
) -> None:
    suffix = _metadata_suffix(metadata)
    emit_info(
        _logger,
        "landed attempt %s/%s machine %s job %s%s",
        attempt,
        total,
        machine_type,
        job_name,
        suffix,
        extra={
            "event": "placement_landed",
            "run_id": run_id,
            "step_key": step_key,
            "machine_type": machine_type,
            "job_name": job_name,
        },
    )


def log_exhausted(
    *,
    run_id: str,
    step_key: str,
    attempts: int,
) -> None:
    emit_info(
        _logger,
        "no machine placed after %s attempts",
        attempts,
        extra={
            "event": "placement_exhausted",
            "run_id": run_id,
            "step_key": step_key,
        },
    )


def log_pass_restarted(
    *,
    run_id: str,
    step_key: str,
    completed: int,
    limit: int | None,
) -> None:
    total = "unbounded" if limit is None else str(limit)
    emit_info(
        _logger,
        "pass %s of %s exhausted, restarting from the first candidate",
        completed,
        total,
        extra={
            "event": "placement_pass_restarted",
            "run_id": run_id,
            "step_key": step_key,
        },
    )


def log_on_demand_fallback(
    *,
    run_id: str,
    step_key: str,
    machine_type: str,
) -> None:
    emit_info(
        _logger,
        "all spot attempts exhausted, trying %s on demand once",
        machine_type,
        extra={
            "event": "placement_on_demand_fallback",
            "run_id": run_id,
            "step_key": step_key,
            "machine_type": machine_type,
        },
    )


def log_preemption_restart(
    *,
    run_id: str,
    step_key: str,
    attempt: int,
    limit: int,
    machine_type: str,
    provisioning_model: str,
    job_name: str,
) -> None:
    emit_info(
        _logger,
        "spot preemption: restart %s/%s on %s as %s job %s",
        attempt,
        limit,
        machine_type,
        provisioning_model,
        job_name,
        extra={
            "event": "placement_preemption_restart",
            "run_id": run_id,
            "step_key": step_key,
            "machine_type": machine_type,
            "job_name": job_name,
        },
    )
