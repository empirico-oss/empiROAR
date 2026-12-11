"""What an ``empiroar gwas`` run reports about its own work: the s3a timing line and run metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

PREFIX = "gwas_test_timing"
SAMPLE_SET_KEY = "sample_set"
TIMING_FIELDS = (
    "score_total_ns",
    "score_count",
    "score_preprocessing_sample_filter_ns",
    "score_preprocessing_allele_count_ns",
    "score_null_fit_lookup_or_prepare_ns",
    "score_residualization_ns",
    "score_residualization_bitmap_intersections_ns",
    "score_residualization_master_index_mapping_ns",
    "score_residualization_accumulation_ns",
    "score_residualization_accumulation_het_loop_ns",
    "score_residualization_accumulation_hom_loop_ns",
    "score_residualization_accumulation_missing_loop_ns",
    "score_residualization_accumulation_intercept_pass1_ns",
    "score_residualization_accumulation_intercept_pass2_ns",
    "score_residualization_linear_algebra_ns",
    "score_compute_ns",
    "firth_total_ns",
    "firth_count",
    "firth_null_fit_lookup_or_prepare_ns",
    "fisher_total_ns",
    "fisher_count",
    "fisher_contingency_and_pvalue_ns",
)
BINARY_TEST_FIELDS = (
    "n_score_tests",
    "n_spa_tests",
    "n_firth_regressions",
    "n_fisher_exact",
)
REGRESSION_FIELDS = (*BINARY_TEST_FIELDS, "n_linear_regressions")
MILESTONES = (
    ("phenotypes_loaded", re.compile(r"Loaded \d+ binary \+ \d+ quantitative")),
    ("scan_start", re.compile(r"Processing \d+ variants in")),
    ("chrom_boundary", re.compile(r"Chromosome boundary")),
    ("pass_end", re.compile(rf"\b{PREFIX} {SAMPLE_SET_KEY}=(\S+)")),
    ("scan_done", re.compile(r"Multi-ancestry processing completed in")),
)
_SCAN_DURATION = re.compile(
    r"Multi-ancestry processing completed in ([\d.]+)(ns|µs|ms|s)\b"
)
_SECONDS_PER_UNIT = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0}


def parse_timing_line(line: str) -> tuple[str, dict[str, int]]:
    """``(sample_set, counters)`` from one timing line; a missing key raises."""
    _, found, body = line.partition(f"{PREFIX} ")
    if not found:
        raise ValueError(f"not a {PREFIX} line: {line!r}")
    pairs = dict(token.partition("=")[::2] for token in body.split())
    missing = [key for key in (SAMPLE_SET_KEY, *TIMING_FIELDS) if key not in pairs]
    if missing:
        raise ValueError(f"{PREFIX} line is missing {missing}: {line!r}")
    return pairs[SAMPLE_SET_KEY], {key: int(pairs[key]) for key in TIMING_FIELDS}


def timing_by_sample_set(log_text: str) -> dict[str, dict[str, int]] | None:
    """Per sample set, its pass count and counters summed over passes; ``None`` when none were logged."""
    totals: dict[str, dict[str, int]] = {}
    for line in log_text.splitlines():
        if f"{PREFIX} " not in line:
            continue
        sample_set, counters = parse_timing_line(line)
        entry = totals.setdefault(
            sample_set, dict.fromkeys(("lines", *TIMING_FIELDS), 0)
        )
        entry["lines"] += 1
        for key, value in counters.items():
            entry[key] += value
    return totals or None


def scan_seconds(log_text: str) -> float | None:
    """The scan's in-process duration, from Rust's ``{:.2?}`` ``Duration`` format."""
    match = _SCAN_DURATION.search(log_text)
    return None if match is None else float(match[1]) * _SECONDS_PER_UNIT[match[2]]


def read_run_metadata(output: Path) -> dict:
    paths = sorted((output / "metadata").glob("*.jsonl"))
    if len(paths) != 1:
        raise ValueError(
            f"expected one run-metadata file under {output}, found {paths}"
        )
    return json.loads(paths[0].read_text().splitlines()[-1])


def regression_stats(metadata: dict) -> dict[str, int]:
    """Test counts summed over sample sets; a set without stats raises."""
    totals = dict.fromkeys(REGRESSION_FIELDS, 0)
    for sample_set in metadata["analysis_specific"]["sample_sets"]:
        stats = sample_set["regression_stats"]
        if stats is None:
            raise ValueError(
                f"sample set {sample_set['sample_set_id']} has no regression_stats"
            )
        for key in REGRESSION_FIELDS:
            totals[key] += stats[key]
    return totals


def sets_missing_timing(metadata: dict, timing: dict | None) -> list[str]:
    """Sample sets whose own stats show binary tests but that logged no timing line."""
    return [
        sample_set["sample_set_id"]
        for sample_set in metadata["analysis_specific"]["sample_sets"]
        if any(sample_set["regression_stats"][key] for key in BINARY_TEST_FIELDS)
        and sample_set["sample_set_id"] not in (timing or {})
    ]


def budget_scheduling(metadata: dict) -> dict | None:
    """The run's ``scheduling`` when ``--memory-budget`` chose its width.

    A ``--phenotype-batch-size`` run's is left out, so its record keeps the
    keys of the records already cached under its run key.
    """
    scheduling = metadata["analysis_specific"].get("scheduling")
    if scheduling is None or scheduling["estimated"]["source"] == "explicit":
        return None
    return scheduling


def phenotype_worker_seconds(metadata: dict) -> float | None:
    """Binary phenotype-major worker seconds; ``None`` when no set recorded any."""
    timings = [
        timing["chunk_worker_seconds"]
        for sample_set in metadata["analysis_specific"]["sample_sets"]
        for timing in sample_set.get("phenotype_timings") or ()
    ]
    return sum(timings) if timings else None
