"""The frozen view of one submitted GCP Batch job.

The coordinator sees only the :class:`InvocationHandle` identity. A private
cell lets a placement walk replace the live job without changing
:meth:`Invoker.poll`. The public invoker module re-exports
:class:`GcpBatchHandle` so existing imports keep working.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from empiroar.workflows.model import InvocationResult

if TYPE_CHECKING:
    from empiroar.workflows.invokers.gcp.batch import GcpBatchInvoker
    from empiroar.workflows.invokers.gcp.placement import PlacementWalk


class _HandleCell:
    """The one mutable identity for a Batch job's successive frozen views."""

    __slots__ = ("handle",)

    def __init__(self, handle: GcpBatchHandle) -> None:
        self.handle = handle


class GcpBatchHandle:
    """Owned frozen view of one submitted GCP Batch job.

    The coordinator-facing surface is exactly the :class:`InvocationHandle`
    identity: ``backend_id`` carries the full job resource name and
    ``process_id`` is always ``None``. Fields are set only at construction.
    A private cell holds the current view so a walk can replace the job
    without changing :meth:`Invoker.poll`.
    """

    __slots__ = (
        "_invoker",
        "_full_name",
        "_short_name",
        "_submitted_at",
        "_cancel_requested",
        "_result",
        "_walk",
        "_cell",
    )

    def __init__(
        self,
        invoker: GcpBatchInvoker,
        full_name: str,
        short_name: str,
        submitted_at: float,
        *,
        cancel_requested: bool = False,
        result: InvocationResult | None = None,
        walk: PlacementWalk | None = None,
        cell: _HandleCell | None = None,
    ) -> None:
        self._invoker = invoker
        self._full_name = full_name
        self._short_name = short_name
        self._submitted_at = submitted_at
        self._cancel_requested = cancel_requested
        self._result = result
        self._walk = walk
        if cell is None:
            self._cell = _HandleCell(self)
        else:
            self._cell = cell
            cell.handle = self

    def current(self) -> GcpBatchHandle:
        """Return the cell's current view of this job."""
        return self._cell.handle

    @property
    def backend_id(self) -> str | None:
        """The full GCP Batch job resource name of the live attempt."""
        return self._full_name

    @property
    def recorded_backend_id(self) -> str | None:
        """Identity persisted at submit: ``None`` during a multi-candidate walk."""
        walk = self._walk
        if walk is not None and walk.may_replace_job:
            return None
        return self._full_name

    def placement_progress_text(self) -> str | None:
        """Attempt fragment while a multi-candidate walk is still placing."""
        walk = self._walk
        if walk is None:
            return None
        return walk.progress_text()

    @property
    def process_id(self) -> int | None:
        """GCP Batch jobs expose no local OS process id."""
        return None

    # -- invoker-facing accessors --

    def is_owned_by(self, invoker: GcpBatchInvoker) -> bool:
        return self._invoker is invoker

    @property
    def full_resource_name(self) -> str:
        """The full resource path ``cancel_job`` requires."""
        return self._full_name

    @property
    def short_job_name(self) -> str:
        """The short name ``get_job`` requires."""
        return self._short_name

    def result_backend_id(self) -> str:
        """The backend identity every result for this step must carry.

        The coordinator persists the identity it was first told is running
        and rejects a different one later. A restarted step therefore keeps
        reporting that first job; the live job is
        :attr:`full_resource_name`.
        """
        walk = self._walk
        if walk is not None and walk.reported_backend_id is not None:
            return walk.reported_backend_id
        return self._full_name

    def _submitted_at_seconds(self) -> float:
        """The monotonic clock value captured when the job was accepted."""
        return self._submitted_at

    def cached_result(self) -> InvocationResult | None:
        """The one cached terminal result, ``None`` until polling caches one."""
        return self._result

    def _copy(
        self,
        *,
        full_name: str,
        short_name: str,
        submitted_at: float,
        cancel_requested: bool,
        result: InvocationResult | None,
        walk: PlacementWalk | None,
    ) -> GcpBatchHandle:
        return GcpBatchHandle(
            self._invoker,
            full_name,
            short_name,
            submitted_at,
            cancel_requested=cancel_requested,
            result=result,
            walk=walk,
            cell=self._cell,
        )

    def cache_result(self, result: InvocationResult) -> GcpBatchHandle:
        """Cache terminal evidence on this view.

        The job did not change, so callers that still hold this object must
        observe the cache. Publishing a new cell view would make the next
        ``poll`` of this object a stale-handle error.
        """
        self._result = result
        return self

    def mark_cancel_requested(self) -> GcpBatchHandle:
        """Record an accepted cancellation request on this view."""
        self._cancel_requested = True
        return self

    def was_cancel_requested(self) -> bool:
        return self._cancel_requested

    def attach_walk(self, walk: PlacementWalk) -> GcpBatchHandle:
        return self._copy(
            full_name=self._full_name,
            short_name=self._short_name,
            submitted_at=self._submitted_at,
            cancel_requested=self._cancel_requested,
            result=self._result,
            walk=walk,
        )

    def install_walk(self, walk: PlacementWalk) -> None:
        """Attach a walk without publishing a new cell view.

        A one-candidate submit never replaces the job. Callers that kept
        the object ``submit`` returned must still see the walk on that
        same object.
        """
        self._walk = walk

    def placement_walk(self) -> PlacementWalk | None:
        return self._walk

    def replace_job(
        self, full_name: str, short_name: str, submitted_at: float
    ) -> GcpBatchHandle:
        """Return a view of the next live job. Do not cache the abandoned one."""
        return self._copy(
            full_name=full_name,
            short_name=short_name,
            submitted_at=submitted_at,
            cancel_requested=False,
            result=None,
            walk=self._walk,
        )
