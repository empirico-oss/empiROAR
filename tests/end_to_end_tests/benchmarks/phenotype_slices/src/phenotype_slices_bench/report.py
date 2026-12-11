"""Per-run records, their spread over repeats, and the results file."""

from __future__ import annotations

import platform
import statistics
import subprocess
from collections.abc import Callable
from pathlib import Path

import psutil

from phenotype_slices_bench import counters
from phenotype_slices_bench.digest import sha256_file, tree_sha256
from phenotype_slices_bench.measure import Measurement
from phenotype_slices_bench.timeline import timeline_metrics

TIMING_GATE_METRICS = (
    "score_total_ns",
    "firth_total_ns",
    "firth_null_fit_lookup_or_prepare_ns",
)
GATES: dict[str, float] = {
    "kernel_peak_mib": 5.0,
    "wall_s": 5.0,
    "scan_s": 5.0,
    "score_total_ns": 5.0,
    "firth_total_ns": 5.0,
    "firth_null_fit_lookup_or_prepare_ns": 5.0,
}


def run_record(
    measurement: Measurement, output: Path, log_text: str, timeseries: Path
) -> dict:
    """Everything one run contributes to the results, as plain JSON values."""
    metadata = counters.read_run_metadata(output)
    stats = counters.regression_stats(metadata)
    timing = counters.timing_by_sample_set(log_text)
    missing = counters.sets_missing_timing(metadata, timing)
    if missing:
        raise RuntimeError(
            f"sample sets {missing} ran binary tests but logged no {counters.PREFIX} "
            f"line with EMPIROAR_LOG_LEVEL=DEBUG: see {output}"
        )
    if metadata["status"] != "ok":
        raise RuntimeError(
            f"run status {metadata['status']!r}, error totals "
            f"{metadata.get('error_totals')}: see {output}/metadata"
        )
    record = {
        "git_commit_hash": metadata["git_commit_hash"],
        "status": metadata["status"],
        "error_totals": metadata.get("error_totals"),
        "wall_s": measurement.wall_seconds,
        "scan_s": counters.scan_seconds(log_text),
        "kernel_peak_mib": measurement.kernel_peak_mib,
        "polled_peak_mib": measurement.polled_peak_mib,
        **timeline_metrics(measurement, timeseries),
        "resource_profile": metadata["resource_profile"],
        "regression_stats": stats,
        "phenotype_worker_s": counters.phenotype_worker_seconds(metadata),
        "test_timing": timing,
    }
    if (scheduling := counters.budget_scheduling(metadata)) is not None:
        record["scheduling"] = scheduling
    return record


def spread_pct(values: list[float]) -> float | None:
    """``(max - min) / median`` in percent; ``None`` from fewer than two values."""
    if len(values) < 2:
        return None
    low, high, middle = min(values), max(values), statistics.median(values)
    if low == high:
        return 0.0
    return None if middle == 0 else 100.0 * (high - low) / abs(middle)


REDUCERS: dict[str, Callable[[list[float]], float | None]] = {
    "median": statistics.median,
    "min": min,
    "max": max,
    "spread_pct": spread_pct,
}


def reduce_tree(values: list, reduce: Callable[[list[float]], float | None]):
    """Reduce equally shaped records leaf by leaf; README.md gives the ``None`` rules."""
    if any(value is None for value in values):
        return None
    first = values[0]
    if isinstance(first, dict):
        if any(value.keys() != first.keys() for value in values):
            raise ValueError(f"records differ in keys: {[sorted(v) for v in values]}")
        return {
            key: reduce_tree([value[key] for value in values], reduce) for key in first
        }
    if isinstance(first, list):
        if len({len(value) for value in values}) != 1:
            return None
        return [reduce_tree(list(column), reduce) for column in zip(*values)]
    if isinstance(first, str):
        return first if all(value == first for value in values) else None
    return reduce(values)


def summarize(records: dict[tuple[str, str], list[dict]]) -> list[dict]:
    rows = []
    for (arm, label), runs in records.items():
        row = {"arm": arm, "binary": label, "repeats": len(runs)}
        row.update(
            {name: reduce_tree(runs, reduce) for name, reduce in REDUCERS.items()}
        )
        row["gate_spread"] = {
            metric: gate_spread([gate_value(run, metric) for run in runs])
            for metric in GATES
        }
        row["spread_exceeds_gate"] = {
            metric: None if spread is None else spread > GATES[metric]
            for metric, spread in row["gate_spread"].items()
        }
        rows.append(row)
    return rows


def gate_value(record: dict, metric: str) -> float | None:
    """A gated metric of one run; timing counters are summed over sample sets."""
    if metric not in TIMING_GATE_METRICS:
        return record[metric]
    timing = record["test_timing"]
    return None if timing is None else sum(s[metric] for s in timing.values())


def gate_spread(values: list) -> float | None:
    """The repeat spread a gate compares, in percent of the median."""
    if len(values) < 2 or any(value is None for value in values):
        return None
    return spread_pct(values)


def host(label: str) -> dict:
    """The host, without its nodename: that can be an internal FQDN."""
    return {
        "label": label,
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
        "memory_gib": round(psutil.virtual_memory().total / 1024**3, 1),
    }


def harness(package: Path) -> dict:
    """Source of the harness in ``package``: git commit and dirty flag when it is
    a checkout with git available, and a digest of its ``*.py`` files."""

    def git(*args: str) -> str | None:
        command = ["git", "-C", str(package), *args]
        try:
            done = subprocess.run(command, capture_output=True, text=True)
        except FileNotFoundError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    dirty = None
    if commit is not None:
        dirty = bool(git("status", "--porcelain", "--", "."))
    return {
        "commit": commit,
        "dirty": dirty,
        "src_sha256": tree_sha256(package, "*.py"),
    }


def binary(label: str, path: Path) -> dict:
    version = subprocess.run(
        [str(path), "--version"], capture_output=True, text=True, check=True
    )
    return {
        "label": label,
        "version": version.stdout.strip(),
        "sha256": sha256_file(path),
    }


def format_table(rows: list[dict]) -> str:
    lines = [
        "| arm | binary | n | wall s (spread %) | kernel peak MiB (spread %) "
        "| polled peak MiB (spread %) | spread over gate "
        "| scan CPU % | score ms | firth ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        median, spread = row["median"], row["spread_pct"]
        timing = median["test_timing"] or {}
        lines.append(
            f"| {row['arm']} | {row['binary']} | {row['repeats']} "
            f"| {_fixed(median['wall_s'], 2)} ({_fixed(spread['wall_s'], 1)}) "
            f"| {_fixed(median['kernel_peak_mib'], 0)} ({_fixed(spread['kernel_peak_mib'], 2)}) "
            f"| {_fixed(median['polled_peak_mib'], 0)} ({_fixed(spread['polled_peak_mib'], 2)}) "
            f"| {_over_gate(row['spread_exceeds_gate'])} "
            f"| {_fixed(median['scan_cpu_percent'], 0)} "
            f"| {_fixed(_total_ms(timing, 'score_total_ns'), 1)} "
            f"| {_fixed(_total_ms(timing, 'firth_total_ns'), 1)} |"
        )
    return "\n".join(lines)


def _total_ms(timing: dict[str, dict[str, float]], field: str) -> float | None:
    if not timing:
        return None
    return sum(per_set[field] for per_set in timing.values()) / 1e6


def _over_gate(flags: dict[str, bool | None]) -> str:
    if all(flag is None for flag in flags.values()):
        return "-"
    return ", ".join(metric for metric, flag in flags.items() if flag) or "none"


def _fixed(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"
