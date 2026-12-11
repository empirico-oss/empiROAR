"""GCP Batch poll and placement-walk advancement.

The public ``poll`` method stays on :class:`GcpBatchInvoker`. This module
holds the state mapping and the walk so the invoker module keeps the
class. Poll intervals, the API lock scope, and the one-state-read rule
are unchanged. Diagnostics use the invoker module logger.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from empiroar.workflows.invokers.gcp import batch_submit
from empiroar.workflows.invokers.gcp.batch_submit import (
    _POLL_ACTIONS,
    _PollAction,
    _UNREAD_STATE,
    _bounded_error_message,
    _observation_for_state,
    _warn_unrecognized_state,
)
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE,
    GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE,
    GCP_BATCH_JOB_FAILED_ERROR_TYPE,
    GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE,
    GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE,
)
from empiroar.workflows.invokers.gcp.placement import (
    PlacementCandidate,
    PlacementDecision,
    PlacementObservation,
    PlacementWalk,
    is_spot_preemption,
    log_preemption_restart,
    status_event_descriptions,
)
from empiroar.workflows.model import (
    InvocationContext,
    InvocationError,
    InvocationResult,
    InvocationStatus,
    validate_tool_command,
)
from google.api_core.exceptions import GoogleAPIError, NotFound
from google.cloud.batch_v1.types import Job as GcpBatchJob
from google.cloud.batch_v1.types import JobStatus

if TYPE_CHECKING:
    from gc_batch.client import GCBatchClient

    from empiroar.workflows.invokers.gcp.batch import GcpBatchInvoker
    from empiroar.workflows.invokers.gcp.batch_handle import GcpBatchHandle
    from empiroar.workflows.invokers.interfaces import InvocationHandle


def poll_job(invoker: GcpBatchInvoker, handle: InvocationHandle) -> InvocationStatus:
    """Check the current workflow status of a submitted Batch job.

    Usage:
        ``status = invoker.poll(handle)``

    Args:
        handle: The handle returned by this invoker's ``submit`` method.

    Returns:
        The observed or cached workflow status.

    Raises:
        ValueError: If the handle is not owned by this invoker.
    """
    owned = invoker._require_handle(handle)
    if owned is not owned.current():
        raise ValueError("handle is a stale GCP Batch view; poll the current handle")
    cached = owned.cached_result()
    if cached is not None:
        return cached.status
    client = invoker._get_client()
    # Serialize only the direct get_job call. State interpretation,
    # diagnostics, terminal assembly, and handle mutation stay outside
    # the lock; terminal helper client calls take their own short lock.
    try:
        with invoker._api_lock:
            job = client.get_job(owned.short_job_name)
    except NotFound as error:
        result = not_found_result(invoker, owned, error)
        owned.cache_result(result)
        return result.status
    walk = owned.placement_walk()
    if walk is not None and not walk.finished:
        return advance_walk(invoker, owned, job, client)
    return status_from_job(invoker, owned, job, client)


def status_from_job(
    invoker: GcpBatchInvoker,
    owned: GcpBatchHandle,
    job: GcpBatchJob,
    client: GCBatchClient,
    *,
    state: int | None | object = _UNREAD_STATE,
) -> InvocationStatus:
    if state is _UNREAD_STATE:
        state = batch_submit._read_job_state(job)
    observed: int | None = state if isinstance(state, int) else None
    if observed is None:
        _warn_unrecognized_state(owned.short_job_name, None)
        return InvocationStatus.SUBMITTED
    action = _POLL_ACTIONS.get(observed)
    if action is None or action is _PollAction.DIAGNOSE:
        _warn_unrecognized_state(owned.short_job_name, observed)
        return InvocationStatus.SUBMITTED
    if action is _PollAction.REMAIN_SUBMITTED:
        return InvocationStatus.SUBMITTED
    if action is _PollAction.OBSERVE_RUNNING:
        note_running_reported(owned)
        return InvocationStatus.RUNNING
    # Decide on a restart before any terminal result exists: caching the
    # FAILED result would make the failure permanent.
    if action is _PollAction.FAIL and restart_preempted(invoker, owned, job):
        return InvocationStatus.SUBMITTED
    result = terminal_result(invoker, owned, job, observed, client)
    owned.cache_result(result)
    return result.status


def note_running_reported(owned: GcpBatchHandle) -> None:
    """Remember the first job reported running, the identity results keep."""
    walk = owned.placement_walk()
    if walk is not None:
        walk.note_reported(owned.full_resource_name)


def restart_preempted(
    invoker: GcpBatchInvoker, owned: GcpBatchHandle, job: GcpBatchJob
) -> bool:
    """Resubmit a Spot-preempted step in place of its failed job.

    Publishes the new job on the handle's cell the same way a walk
    replacement does, so the coordinator rebinds through ``current()``.

    Returns:
        True when a restart job was submitted, so the step stays live.
    """
    policy = invoker._preemption_restart
    walk = owned.placement_walk()
    if policy is None or walk is None or owned.was_cancel_requested():
        return False
    landed = walk.landed_candidate
    if landed is None or walk.restart_count >= policy.limit:
        return False
    if invoker._effective_model(landed) not in ("SPOT", "PREEMPTIBLE"):
        return False
    if not is_spot_preemption(status_event_descriptions(job)):
        return False
    restart = PlacementCandidate(
        command=landed.command,
        instance=landed.instance,
        metadata=landed.metadata,
        provisioning_model=policy.provisioning_model,
    )
    try:
        new_full, new_short = invoker._create_job(
            restart.command,
            InvocationContext(run_id=walk.run_id),
            restart.instance,
            restart.provisioning_model,
        )
    except GoogleAPIError as error:
        # Failing the restart must not abort sibling steps: report the
        # original failure and let it become this step's result.
        from empiroar.workflows.invokers.gcp.batch import _logger

        _logger.warning(
            "preemption restart of %s failed to submit (%s); reporting "
            "the original failure",
            owned.short_job_name,
            error,
        )
        return False
    with invoker._handles_lock:
        walk.record_restart(restart, new_full)
        owned.replace_job(new_full, new_short, batch_submit._monotonic())
    log_preemption_restart(
        run_id=walk.run_id,
        step_key=walk.step_key,
        attempt=walk.restart_count,
        limit=policy.limit,
        machine_type=restart.instance.machine_type,
        provisioning_model=policy.provisioning_model,
        job_name=new_full,
    )
    return True


def advance_walk(
    invoker: GcpBatchInvoker,
    owned: GcpBatchHandle,
    job: GcpBatchJob,
    client: GCBatchClient,
) -> InvocationStatus:
    walk = owned.placement_walk()
    if walk is None:
        return status_from_job(invoker, owned, job, client)
    state = batch_submit._read_job_state(job)
    observation = _observation_for_state(state)
    if observation in (
        PlacementObservation.RUNNING,
        PlacementObservation.SUCCEEDED,
        PlacementObservation.TERMINAL_FAILURE,
    ):
        # Exhaustion text is only consulted while the job is scheduled.
        # Landing and failing reuse this one state read so a poll with a
        # walk observes state once, the same as a job with no walk.
        if observation is PlacementObservation.TERMINAL_FAILURE:
            walk.mark_settled()
        else:
            walk.mark_landed(owned.full_resource_name)
        return status_from_job(invoker, owned, job, client, state=state)
    descriptions = (
        status_event_descriptions(job)
        if observation is PlacementObservation.SCHEDULED
        else ()
    )
    decision = walk.decide(observation, descriptions)
    if decision is PlacementDecision.LAND:
        walk.mark_landed(owned.full_resource_name)
        return status_from_job(invoker, owned, job, client)
    if decision is PlacementDecision.FAIL:
        walk.mark_settled()
        return status_from_job(invoker, owned, job, client)
    if decision in (PlacementDecision.STAY, PlacementDecision.WAIT_EXHAUSTION):
        return InvocationStatus.SUBMITTED
    if decision is PlacementDecision.ABANDON:
        return abandon_attempt(invoker, owned, walk, client)
    return InvocationStatus.SUBMITTED


def abandon_attempt(
    invoker: GcpBatchInvoker,
    owned: GcpBatchHandle,
    walk: PlacementWalk,
    client: GCBatchClient,
) -> InvocationStatus:
    full_name = owned.full_resource_name
    with invoker._api_lock:
        client.cancel_job(full_name)
    try:
        with invoker._api_lock:
            job = client.get_job(owned.short_job_name)
    except NotFound:
        job = None
    if job is not None:
        state = batch_submit._read_job_state(job)
        if state == JobStatus.State.RUNNING:
            walk.mark_kept(full_name)
            walk.note_reported(full_name)
            return InvocationStatus.RUNNING
        if state == JobStatus.State.SUCCEEDED:
            walk.mark_kept(full_name)
            return status_from_job(invoker, owned, job, client)
        if state == JobStatus.State.FAILED:
            # A real job failure during cancel is not zone exhaustion.
            # Walking would mask it and start duplicate work.
            walk.mark_settled()
            return status_from_job(invoker, owned, job, client)
    outcome = walk.mark_abandoned(full_name)
    if outcome is PlacementDecision.EXHAUST:
        result = InvocationResult(
            status=InvocationStatus.FAILED,
            backend_id=None,
            error=InvocationError(
                type_name=GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE,
                message=_bounded_error_message(walk.exhaust_message()),
            ),
        )
        owned.cache_result(result)
        return result.status
    next_candidate = walk.current
    validate_tool_command(next_candidate.command)
    context = InvocationContext(run_id=walk.run_id)
    new_full, new_short = invoker._create_job(
        next_candidate.command,
        context,
        next_candidate.instance,
        next_candidate.provisioning_model,
    )
    # replace_job publishes the live view on the cell. The object this
    # poll received is now stale; the coordinator rebinds through
    # current() after poll returns.
    owned.replace_job(new_full, new_short, batch_submit._monotonic())
    walk.record_attempt_job(new_full)
    return InvocationStatus.SUBMITTED


def cancel_job(
    invoker: GcpBatchInvoker, handle: InvocationHandle, *, force: bool = False
) -> None:
    """Request cancellation and wait up to the configured timeout.

    Usage:
        ``invoker.cancel(handle)`` requests a graceful stop;
        ``invoker.cancel(handle, force=True)`` reissues the request.

    Args:
        handle: The handle returned by this invoker's ``submit`` method.
        force: Whether to reissue a previously accepted cancellation request.

    Returns:
        None. Terminal evidence is available from :meth:`result` on
        every normal return.

    Raises:
        ValueError: If the handle is not owned by this invoker.
    """
    owned = invoker._require_handle(handle).current()
    if owned.cached_result() is not None:
        return
    client = invoker._get_client()
    if not owned.was_cancel_requested() or force:
        # Attribution is set only after the request is accepted so a
        # CANCELLED observation maps to this workflow's own cancellation
        # exclusively for an accepted request from this handle. The API
        # lock serializes cancel_job against every other client call.
        with invoker._api_lock:
            client.cancel_job(owned.full_resource_name)
        owned = owned.mark_cancel_requested()
    deadline = batch_submit._monotonic() + invoker._cancellation_timeout_seconds
    while True:
        try:
            with invoker._api_lock:
                job = client.get_job(owned.short_job_name)
        except NotFound as error:
            result = not_found_result(invoker, owned, error)
            owned.cache_result(result)
            return
        state = batch_submit._read_job_state(job)
        action = None if state is None else _POLL_ACTIONS.get(state)
        if state is not None and action in (
            _PollAction.SUCCEED,
            _PollAction.FAIL,
            _PollAction.CANCEL_OR_ANOMALY,
        ):
            # Preserve SUCCEEDED/FAILED races; CANCELLED is ours because
            # attribution was accepted before this wait began.
            result = terminal_result(invoker, owned, job, state, client)
            owned.cache_result(result)
            return
        if action is None or action is _PollAction.DIAGNOSE:
            _warn_unrecognized_state(owned.short_job_name, state)
        # The API lock is released before the clock check and the sleep so
        # one handle's cancellation wait never stalls other handles.
        remaining = deadline - batch_submit._monotonic()
        if remaining <= 0:
            result = cancellation_timeout_result(invoker, owned)
            owned.cache_result(result)
            return
        batch_submit._sleep(min(invoker._poll_interval_seconds, remaining))


def cancellation_timeout_result(
    invoker: GcpBatchInvoker, owned: GcpBatchHandle
) -> InvocationResult:
    """Bounded ``UNKNOWN`` evidence for a job that never became terminal.

    The full backend id and a bounded operator-actionable message are
    cached so the coordinator persists ``unknown`` -- never ``cancelled``
    -- without losing the identity an operator needs to follow up on the
    remote job.
    """
    full_name = owned.full_resource_name
    return InvocationResult(
        status=InvocationStatus.UNKNOWN,
        backend_id=owned.result_backend_id(),
        error=InvocationError(
            type_name=GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE,
            message=_bounded_error_message(
                f"job {full_name} did not reach a terminal state within "
                f"{invoker._cancellation_timeout_seconds} seconds of its "
                "cancellation request; inspect and, if it is still "
                "active, cancel it manually in GCP Cloud Batch"
            ),
        ),
    )


def not_found_result(
    invoker: GcpBatchInvoker, owned: GcpBatchHandle, error: NotFound
) -> InvocationResult:
    """``UNKNOWN`` evidence for a previously accepted job the API lost.

    The full backend id is retained so operators can still address the
    job; the bounded NotFound text is the only API material persisted.
    """
    return InvocationResult(
        status=InvocationStatus.UNKNOWN,
        backend_id=owned.result_backend_id(),
        error=InvocationError(
            type_name=GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE,
            message=_bounded_error_message(str(error)),
        ),
    )


def terminal_result(
    invoker: GcpBatchInvoker,
    owned: GcpBatchHandle,
    job: GcpBatchJob,
    state: int,
    client: GCBatchClient,
) -> InvocationResult:
    """Build one immutable terminal result from observed GCP evidence.

    Task-level exit evidence is not exposed by the Batch API, so only
    success carries ``exit_code=0`` and every other status leaves exit
    code and signal unset. ``job.update_time`` is resource-update evidence,
    not an execution finish time, so it populates ``updated_at`` only.
    The full backend id accompanies every terminal result.
    """
    update_time = getattr(job, "update_time", None)
    updated_at = update_time if isinstance(update_time, datetime) else None
    stdout_location, stderr_location = log_locations(invoker, client, owned, job)
    backend_id = owned.result_backend_id()
    if state == JobStatus.State.SUCCEEDED:
        return InvocationResult(
            status=InvocationStatus.SUCCEEDED,
            backend_id=backend_id,
            exit_code=0,
            updated_at=updated_at,
            stdout_location=stdout_location,
            stderr_location=stderr_location,
        )
    if state == JobStatus.State.FAILED:
        with invoker._api_lock:
            failure_message = client.get_failure_message(job)
        return InvocationResult(
            status=InvocationStatus.FAILED,
            backend_id=backend_id,
            updated_at=updated_at,
            stdout_location=stdout_location,
            stderr_location=stderr_location,
            error=InvocationError(
                type_name=GCP_BATCH_JOB_FAILED_ERROR_TYPE,
                message=_bounded_error_message(failure_message),
            ),
        )
    # CANCELLED: only an accepted cancellation request from this handle
    # makes the GCP cancellation this workflow's own; anything else is
    # an anomaly recorded as unknown evidence.
    if owned.was_cancel_requested():
        return InvocationResult(
            status=InvocationStatus.CANCELLED,
            backend_id=backend_id,
            updated_at=updated_at,
            stdout_location=stdout_location,
            stderr_location=stderr_location,
        )
    return InvocationResult(
        status=InvocationStatus.UNKNOWN,
        backend_id=backend_id,
        updated_at=updated_at,
        stdout_location=stdout_location,
        stderr_location=stderr_location,
        error=InvocationError(
            type_name=GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE,
            message=(
                f"job {owned.short_job_name} reached GCP state "
                "CANCELLED without an accepted cancellation request"
            ),
        ),
    )


def log_locations(
    invoker: GcpBatchInvoker,
    client: GCBatchClient,
    owned: GcpBatchHandle,
    job: GcpBatchJob,
) -> tuple[str | None, str | None]:
    """GCP console URLs or one GCS prefix, never a local claim.

    With Cloud Logging (no ``logs_bucket``) stdout and stderr project
    console query URLs -- stdout at the default severity, stderr at
    ``ERROR``. With ``logs_bucket`` the Batch agent writes to a per-job
    GCS path, so both locations become that ``gs://`` prefix until exact
    objects are exposed.
    """
    if invoker._logs_bucket is not None:
        prefix = f"gs://{invoker._logs_bucket}/{owned.short_job_name}/"
        return prefix, prefix
    with invoker._api_lock:
        stdout = client.get_cloud_logging_url(job)
    with invoker._api_lock:
        stderr = client.get_cloud_logging_url(job, severity="ERROR")
    return stdout, stderr
