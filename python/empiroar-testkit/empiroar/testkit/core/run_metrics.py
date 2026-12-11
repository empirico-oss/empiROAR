"""Combine the run metadata of one materialization into its metrics.

A tool asset may invoke its tool several times -- ``WgrInvocationStrategy`` runs
once per population, so a multi-ancestry asset performs three -- and each call
writes its own metadata sidecar. The metrics attributed to the asset must
describe the whole materialization, so each is combined according to what it
physically measures rather than by one shared rule:

``duration_seconds`` is **summed**. Sub-calls run sequentially
(``InvocationStrategy.invoke`` loops over the configs), so the elapsed cost of
the asset is their total. Reporting one call's duration under-reports by roughly
the call count and cannot see a regression confined to a call that is not the one
sampled. It is also unsafe rather than merely imprecise: ``PerfVsBaseline``
relaxes its tolerance from 15% to 50% once a baseline duration falls below
``DURATION_FLOOR_SECONDS``, so under-reporting can push a baseline under the
floor and slacken the very check meant to catch the regression.

``mem_resident_max_gib`` is **maxed**. It is a high-water mark, and sequential
calls never overlap, so the asset's peak resident set is the largest single peak.
Summing would report a figure the machine never reached and would cross
``MEMORY_FLOOR_GIB`` in the other direction, relaxing the memory tolerance for an
asset that is comfortably inside it.

A sum is only comparable against a sum over the same number of calls, so
``record_count`` travels with the values; ``PerfVsBaseline`` skips rather than
compares when it changes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AggregatedRunMetrics:
    """Metrics for one materialization, combined across its tool calls."""

    duration_seconds: float | None
    mem_resident_max_gib: float | None
    record_count: int


def mem_resident_max_gib_of(metadata: Any) -> float | None:
    """Peak resident memory one run reported, or ``None`` when unprofiled.

    Raises:
        TypeError: The record carries a resource profile of an unrecognized
            shape. Silently reading no value would drop the memory metric from a
            run that did profile itself, which reads as "not measured".
    """
    profile = getattr(metadata, "resource_profile", None)
    if profile is None:
        return None
    if isinstance(profile, Mapping):
        raw = profile.get("mem_resident_max_gib")
    elif hasattr(profile, "mem_resident_max_gib"):
        raw = profile.mem_resident_max_gib
    else:
        msg = f"unexpected resource profile type: {type(profile).__name__}"
        raise TypeError(msg)
    if raw is None:
        return None
    return float(raw)


def aggregate_run_metrics(records: Sequence[Any]) -> AggregatedRunMetrics | None:
    """Combine run-metadata records into the metrics for their materialization.

    Args:
        records: Every run-metadata record the materialization produced, as
            selected by ``select_run_metadata_records``. One record aggregates to
            itself, so single-call assets are unaffected.

    Returns:
        The combined metrics, or ``None`` when there are no records or none
        measured anything. ``duration_seconds`` is ``None`` when any record
        carries no duration (a roar ``metadata.json`` need not): a sum over
        the others would under-report the materialization. The memory peak
        is kept either way, since a max over the profiled calls is still the
        materialization's peak.
    """
    if not records:
        return None
    peaks = [
        peak
        for peak in (mem_resident_max_gib_of(record) for record in records)
        if peak is not None
    ]
    durations = [record.duration_seconds for record in records]
    duration = (
        None if any(d is None for d in durations) else sum(float(d) for d in durations)
    )
    peak = max(peaks) if peaks else None
    if duration is None and peak is None:
        return None
    return AggregatedRunMetrics(
        duration_seconds=duration,
        mem_resident_max_gib=peak,
        record_count=len(records),
    )
