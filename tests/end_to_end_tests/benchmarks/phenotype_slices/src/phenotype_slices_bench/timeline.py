"""Pass, scan and CPU windows from a run's milestones; the window rules are in README.md."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from phenotype_slices_bench.measure import Event, Measurement


MIN_CPU_SAMPLES = 5


def first_event(events: tuple[Event, ...], name: str) -> int | None:
    return next((at for at, event, _ in events if event == name), None)


def scan_cpu_percent(
    events: tuple[Event, ...], cpu: list[tuple[int, float]]
) -> float | None:
    """Mean ``cpu_percent`` between ``scan_start`` and ``scan_done``; ``None`` from
    fewer than ``MIN_CPU_SAMPLES`` samples, where one idle sample dominates."""
    start, end = first_event(events, "scan_start"), first_event(events, "scan_done")
    if start is None or end is None:
        return None
    inside = [value for at, value in cpu if start <= at <= end]
    return sum(inside) / len(inside) if len(inside) >= MIN_CPU_SAMPLES else None


def pass_bounds(events: tuple[Event, ...]) -> list[int]:
    start = first_event(events, "scan_start")
    if start is None:
        return []
    passes_seen: Counter[str] = Counter()
    pass_end: dict[int, int] = {}
    for at, name, sample_set in events:
        if name == "pass_end":
            index = passes_seen[sample_set]
            pass_end[index] = max(pass_end.get(index, at), at)
            passes_seen[sample_set] += 1
    if len(set(passes_seen.values())) > 1:
        return []
    return [start, *(pass_end[index] for index in sorted(pass_end))]


def window_peaks(
    samples: tuple[tuple[int, float], ...], bounds: list[int]
) -> list[float | None]:
    """Peak RSS in each half-open window ``(start, end]`` of consecutive ``bounds``."""
    return [
        max((rss for at, rss in samples if start < at <= end), default=None)
        for start, end in zip(bounds, bounds[1:])
    ]


def read_cpu_series(path: Path) -> list[tuple[int, float]]:
    """``(timestamp_unix_millis, cpu_percent)`` from a ``--resource-profile`` timeseries."""
    table = pq.read_table(path, columns=["timestamp_unix_millis", "cpu_percent"])
    return list(zip(table.column(0).to_pylist(), table.column(1).to_pylist()))


def timeline_metrics(measurement: Measurement, timeseries: Path) -> dict:
    events = measurement.events
    return {
        "scan_cpu_percent": scan_cpu_percent(events, read_cpu_series(timeseries)),
        "pass_peak_mib": window_peaks(measurement.samples, pass_bounds(events)),
    }
