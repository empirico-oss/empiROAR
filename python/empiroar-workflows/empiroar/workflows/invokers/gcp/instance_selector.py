"""Machine pool ranking for GCP Cloud Batch placement.

``MachineRanker`` implementations decide the order a placement walk tries
machines. They import neither ``gc_batch`` nor the GCP SDK: disk
validation against ``MachineTypeHelper`` happens in the invoker, and
Compute Engine advice is injected as ``obtainability(machine_types)``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

from pydantic import Field, PositiveInt, StrictStr

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.interfaces import FrozenModel

SpotPlacementAlgorithm = Literal["max", "spread"]

# Pool orderings a ``GcpBatchPlacement`` may select: a weighted random draw
# first, or the pool exactly as configured.
PoolRanker = Literal["weighted", "ordered"]

# Workflow-owned boot disk types for GCP Batch jobs. The values mirror
# gc-batch's ``BatchBootDiskType`` exactly (asserted by the invoker tests via
# ``typing.get_args``) so callers never import a gc-batch enum to type an
# option; the invoker converts accepted values to that enum internally.
BootDiskType = Literal[
    "hyperdisk-balanced",
    "hyperdisk-balanced-high-availability",
    "hyperdisk-extreme",
    "pd-standard",
    "pd-balanced",
    "pd-ssd",
]

# Workflow-owned VM provisioning models for GCP Batch jobs. The values
# mirror gc-batch's ``BatchProvisioningModel`` exactly (asserted by the
# invoker tests via ``typing.get_args``); the invoker converts accepted
# values to that enum internally at construction.
ProvisioningModel = Literal["STANDARD", "SPOT", "PREEMPTIBLE"]

# Compute Engine ``instance_selections`` is a MapField. One named entry;
# ``machine_types`` on that value is the whole pool, in given order.
_ADVICE_SELECTION_KEY = "pool"


class CapacityAdviceRequestFields(TypedDict):
    """The fields :func:`capacity_advice_request_fields` assembles."""

    size: int
    target_shape: str
    provisioning_model: str
    instance_selections: Mapping[str, Mapping[str, Sequence[str]]]


def capacity_advice_request_fields(
    machine_types: Sequence[str],
    provisioning_model: str,
) -> CapacityAdviceRequestFields:
    """Return the fields of one CapacityAdviceRequest.

    ``instance_selections`` is a one-entry mapping, not a list. Passing a
    list to google-cloud-compute 1.55 raises TypeError before any RPC.
    """
    return {
        "size": 1,
        "target_shape": "ANY_SINGLE_ZONE",
        "provisioning_model": provisioning_model,
        "instance_selections": {
            _ADVICE_SELECTION_KEY: {"machine_types": list(machine_types)},
        },
    }


@dataclass(frozen=True, slots=True)
class ResolvedInstance:
    """One ranked machine after disk defaults and obtainability are applied."""

    machine_type: str
    disk_type: BootDiskType
    weight: int
    obtainability: float | None = None


class InstanceChoice(FrozenModel):
    """One weighted machine a placement walk may try.

    ``disk_type`` is optional at construction and defaults to the invoker's
    disk when the pool is installed. ``weight`` must be an integer ``>= 1``.
    """

    machine_type: StrictStr = Field(min_length=1)
    disk_type: BootDiskType | None = None
    weight: PositiveInt = 1


class MachineRanker(Protocol):
    """Decide the order a placement walk tries a pool."""

    def rank(self, pool: Sequence[InstanceChoice]) -> tuple[ResolvedInstance, ...]:
        """Return the pool in try-order, or the configured machine when empty."""
        ...


class WeightedRanker(MachineRanker):
    """Default ranker: a weighted draw first, then the rest in configured order.

    An empty pool returns the configured machine. A single item is that item
    and does not call ``random.choices``. Construction ranks nothing.
    """

    name: str = "weighted"

    def __init__(
        self,
        *,
        configured: ResolvedInstance,
        rng: random.Random | None = None,
    ) -> None:
        self._configured = configured
        self._rng = rng if rng is not None else random.Random()

    def rank(self, pool: Sequence[InstanceChoice]) -> tuple[ResolvedInstance, ...]:
        if not pool:
            return (self._configured,)
        resolved = tuple(self._resolve(choice) for choice in pool)
        if len(resolved) == 1:
            return resolved
        drawn = self._rng.choices(
            range(len(resolved)),
            weights=[choice.weight for choice in resolved],
            k=1,
        )[0]
        first = resolved[drawn]
        rest = tuple(item for index, item in enumerate(resolved) if index != drawn)
        return (first, *rest)

    def _resolve(self, choice: InstanceChoice) -> ResolvedInstance:
        disk = (
            choice.disk_type
            if choice.disk_type is not None
            else self._configured.disk_type
        )
        return ResolvedInstance(
            machine_type=choice.machine_type,
            disk_type=disk,
            weight=choice.weight,
        )


class OrderedRanker(MachineRanker):
    """Deterministic ranker: the pool in its configured order, weights ignored.

    For callers that already ordered the pool by preference. An empty pool
    returns the configured machine.
    """

    name: str = "ordered"

    def __init__(self, *, configured: ResolvedInstance) -> None:
        self._configured = configured

    def rank(self, pool: Sequence[InstanceChoice]) -> tuple[ResolvedInstance, ...]:
        if not pool:
            return (self._configured,)
        return tuple(
            ResolvedInstance(
                machine_type=choice.machine_type,
                disk_type=(
                    choice.disk_type
                    if choice.disk_type is not None
                    else self._configured.disk_type
                ),
                weight=choice.weight,
            )
            for choice in pool
        )


class SpotObtainabilityRanker(MachineRanker):
    """Order a SPOT/PREEMPTIBLE pool by Compute Engine obtainability scores.

    ``max`` draws uniformly among the maximum score, then the rest by score
    descending (configured order breaks remaining ties). ``spread`` draws
    sequentially without replacement, weighted by obtainability. Zero-score
    choices are dropped; if every score is zero the ranker raises before any
    Batch job exists. Advice-API failures propagate; this ranker does not
    fall back to :class:`WeightedRanker`.
    """

    def __init__(
        self,
        *,
        obtainability: Callable[[Sequence[str]], Mapping[str, float]],
        algorithm: SpotPlacementAlgorithm,
        rng: random.Random | None = None,
    ) -> None:
        if algorithm not in ("max", "spread"):
            raise InvalidConfigurationError(
                f"spot_placement_algorithm must be 'max' or 'spread', got {algorithm!r}"
            )
        self._obtainability = obtainability
        self._algorithm: SpotPlacementAlgorithm = algorithm
        self._rng = rng if rng is not None else random.Random()

    @property
    def name(self) -> str:
        return f"spot_{self._algorithm}"

    def rank(self, pool: Sequence[InstanceChoice]) -> tuple[ResolvedInstance, ...]:
        if not pool:
            raise RuntimeError(
                "spot obtainability ranking requires a non-empty instance pool"
            )
        machine_types = tuple(choice.machine_type for choice in pool)
        try:
            scores = self._obtainability(machine_types)
        except Exception as error:
            raise RuntimeError(
                "spot obtainability advice failed; submitting nothing"
            ) from error
        scored: list[tuple[int, InstanceChoice, float]] = []
        for index, choice in enumerate(pool):
            score = float(scores.get(choice.machine_type, 0.0))
            if score > 0.0:
                scored.append((index, choice, score))
        if not scored:
            raise RuntimeError(
                "every machine had a zero obtainability score; submitting nothing"
            )
        if self._algorithm == "max":
            ordered = self._rank_max(scored)
        else:
            ordered = self._rank_spread(scored)
        ranked: list[ResolvedInstance] = []
        for choice, score in ordered:
            if choice.disk_type is None:
                raise InvalidConfigurationError(
                    f"disk_type is required to rank {choice.machine_type}"
                )
            ranked.append(
                ResolvedInstance(
                    machine_type=choice.machine_type,
                    disk_type=choice.disk_type,
                    weight=choice.weight,
                    obtainability=score,
                )
            )
        return tuple(ranked)

    def _rank_max(
        self, scored: Sequence[tuple[int, InstanceChoice, float]]
    ) -> tuple[tuple[InstanceChoice, float], ...]:
        max_score = max(score for _index, _choice, score in scored)
        tied = [
            (index, choice, score)
            for index, choice, score in scored
            if score == max_score
        ]
        drawn = self._rng.choice(range(len(tied)))
        first_index, first_choice, first_score = tied[drawn]
        rest = [
            (index, choice, score)
            for index, choice, score in scored
            if index != first_index
        ]
        rest.sort(key=lambda item: (-item[2], item[0]))
        return (
            (first_choice, first_score),
            *((choice, score) for _index, choice, score in rest),
        )

    def _rank_spread(
        self, scored: Sequence[tuple[int, InstanceChoice, float]]
    ) -> tuple[tuple[InstanceChoice, float], ...]:
        remaining = list(scored)
        ordered: list[tuple[InstanceChoice, float]] = []
        while remaining:
            if len(remaining) == 1:
                _index, choice, score = remaining[0]
                ordered.append((choice, score))
                break
            drawn = self._rng.choices(
                range(len(remaining)),
                weights=[score for _index, _choice, score in remaining],
                k=1,
            )[0]
            _index, choice, score = remaining.pop(drawn)
            ordered.append((choice, score))
        return tuple(ordered)
