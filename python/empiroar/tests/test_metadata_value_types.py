"""The frozen PyO3 metadata payload records: getters, serde mapping contract.

The persisted metadata value types (``LdReportSummary`` and friends) are
frozen PyO3 value types that own their engine structs, so the Rust serde
implementation is the single field/default authority. Before the PyO3
migration the equivalent dataclass fields were captured verbatim into
``CAPTURED_FIELDS`` below: the table remains the getter-surface contract --
field names, in declaration order, with the same annotations and the same
payload-driven defaults (``parquet_path`` defaulting to ``""``, the report's
pre-QC counters defaulting to ``0``, the prune receipts defaulting to
``""``). The pheno/MR summary projections do not exist; their counts
live on in the MR envelope's ``PairwiseMrCounts`` record and the pheno
envelope's own fields.

Guards here:

- the PyO3 classes parse the *same* representative and older engine payloads
  to the values the captured table demands: every captured field equals its
  payload entry, and an absent field falls back to the captured default,
  including the serde snake_case enum strings, the ``variant_qc`` mapping, the
  chromosome pairs as ``(str, stats)`` tuples, and the clump ``parquet_path``
  default;
- the six metadata records expose serde-backed ``from_dict`` / ``to_dict``
  with canonical wire semantics: ``to_dict()`` is the engine serde shape (a
  fixed point under ``from_dict(to_dict(x))``), defaults may add keys,
  unknown input keys are dropped, mappings and nested records are detached
  snapshots, and integer precision and bool identity survive the conversion;
- the generated ``_empiroar.pyi`` declares each class with the captured
  attribute surface and its own serde constructors;
- the classes are registered frozen value types on the extension module.
"""

import ast
import copy
import json
import pathlib
import subprocess
import sys
from typing import Any

import pytest

from empiroar.core import _empiroar as _ext

_PYI = pathlib.Path(__file__).parent.parent / "empiroar" / "core" / "_empiroar.pyi"

# The pre-migration capture: (field name, annotation, default). A default of
# ``_NO_DEFAULT`` means the field is required. Captured from the deleted
# dataclasses before the PyO3 migration; the table is the behavior contract the
# value types must keep honouring.
_NO_DEFAULT = object()

CAPTURED_FIELDS: dict[str, list[tuple[str, str, Any]]] = {
    "LdChromosomeStats": [
        ("chromosome", "str", _NO_DEFAULT),
        ("qc_pass", "int", _NO_DEFAULT),
        ("pairs_emitted", "int", _NO_DEFAULT),
        ("comparisons", "int", _NO_DEFAULT),
        ("dense_packed_pairs", "int", _NO_DEFAULT),
        ("dense_packed_missing_pairs", "int", _NO_DEFAULT),
        ("bitset_missing_pairs", "int", _NO_DEFAULT),
        ("sparse_pairs", "int", _NO_DEFAULT),
        ("r2_bound_skipped", "int", _NO_DEFAULT),
        ("input", "int", 0),
        ("dropped_qc", "int", 0),
        ("unique_variants", "int", 0),
    ],
    "LdReportSummary": [
        ("window_kb", "int", _NO_DEFAULT),
        ("window_variants", "int", _NO_DEFAULT),
        ("window_r2", "float | None", _NO_DEFAULT),
        ("metrics", "str", _NO_DEFAULT),
        ("dense_fast_path", "str", _NO_DEFAULT),
        ("dense_fast_path_enabled", "bool", _NO_DEFAULT),
        ("pack_mode", "str", _NO_DEFAULT),
        ("sample_count_for_ld", "int", _NO_DEFAULT),
        ("total_pairs", "int", _NO_DEFAULT),
        ("total_comparisons", "int", _NO_DEFAULT),
        ("total_r2_bound_skipped", "int", _NO_DEFAULT),
        ("r2_bound_skip", "str", _NO_DEFAULT),
        ("per_chromosome", "list[LdChromosomeStats]", _NO_DEFAULT),
        ("elapsed_seconds", "float", _NO_DEFAULT),
        ("package_version", "str", _NO_DEFAULT),
        ("index_variants_requested", "int", 0),
        ("index_variants_matched", "int", 0),
        ("index_variants_missing", "list[str]", []),
        ("total_input", "int", 0),
        ("total_dropped_qc", "int", 0),
        ("total_qc_pass", "int", 0),
        ("total_unique_variants", "int", 0),
        ("window_dprime", "float | None", None),
        ("window_dprime_minor", "float | None", None),
        ("window_dprime_signed", "float | None", None),
    ],
    "LdPruneChromosomeStats": [
        ("input", "int", _NO_DEFAULT),
        ("qc_pass", "int", _NO_DEFAULT),
        ("kept", "int", _NO_DEFAULT),
        ("pruned", "int", _NO_DEFAULT),
        ("comparisons", "int", _NO_DEFAULT),
        ("skipped_dead", "int", _NO_DEFAULT),
        ("dense_packed_variants", "int", _NO_DEFAULT),
        ("dense_packed_pairs", "int", _NO_DEFAULT),
        ("dense_packed_missing_pairs", "int", _NO_DEFAULT),
        ("sparse_pairs", "int", _NO_DEFAULT),
        ("miss_bitset_variants", "int", _NO_DEFAULT),
        ("bitset_missing_pairs", "int", _NO_DEFAULT),
        ("rounds", "int", _NO_DEFAULT),
        ("r2_bound_skipped", "int", _NO_DEFAULT),
        # The write receipts (recorded by the engine since the run-metadata
        # refactor): output-root-relative, defaulting to the empty string on
        # older payloads and write-time-skipped chromosomes.
        ("prune_in_path", "str", ""),
        ("prune_out_path", "str", ""),
        ("clusters_path", "str", ""),
    ],
    "LdPruneSampleSetSummary": [
        ("sample_set_id", "str", _NO_DEFAULT),
        ("r2_threshold", "float", _NO_DEFAULT),
        ("window_kb", "int", _NO_DEFAULT),
        ("window_variants", "int", _NO_DEFAULT),
        ("prune_mode", "str", _NO_DEFAULT),
        ("prune_batch_size", "int", _NO_DEFAULT),
        ("prune_prefetch_depth", "int", _NO_DEFAULT),
        ("prune_decode_width", "int", _NO_DEFAULT),
        ("prune_tile_blocks", "int", _NO_DEFAULT),
        ("prune_tile_halo_blocks", "int", _NO_DEFAULT),
        ("prune_wave_blocks", "int", _NO_DEFAULT),
        ("dense_fast_path", "str", _NO_DEFAULT),
        ("dense_fast_path_enabled", "bool", _NO_DEFAULT),
        ("tie_break", "str", _NO_DEFAULT),
        ("source_path", "str", _NO_DEFAULT),
        ("sample_count_for_ld", "int", _NO_DEFAULT),
        ("variant_qc", "dict[str, Any]", _NO_DEFAULT),
        ("total_input", "int", _NO_DEFAULT),
        ("total_qc_pass", "int", _NO_DEFAULT),
        ("total_kept", "int", _NO_DEFAULT),
        ("total_pruned", "int", _NO_DEFAULT),
        ("per_chromosome", "list[tuple[str, LdPruneChromosomeStats]]", _NO_DEFAULT),
        ("elapsed_seconds", "float", _NO_DEFAULT),
        ("description", "str | None", _NO_DEFAULT),
        ("package_version", "str", _NO_DEFAULT),
        ("pruned_at_utc", "str", _NO_DEFAULT),
    ],
    "LdClumpUnitSummary": [
        ("sample_set_id", "str", _NO_DEFAULT),
        ("phenotype_id", "str", _NO_DEFAULT),
        ("clump_p1", "float", _NO_DEFAULT),
        ("clump_p2", "float", _NO_DEFAULT),
        ("clump_r2", "float", _NO_DEFAULT),
        ("clump_kb", "int", _NO_DEFAULT),
        ("clump_mode", "str", _NO_DEFAULT),
        ("sample_count_for_ld", "int", _NO_DEFAULT),
        ("significant_records", "int", _NO_DEFAULT),
        ("panel_matched_variants", "int", _NO_DEFAULT),
        ("working_set_variants", "int", _NO_DEFAULT),
        ("num_clumps", "int", _NO_DEFAULT),
        ("sum_in_window_candidates", "int", _NO_DEFAULT),
        ("num_members", "int", _NO_DEFAULT),
        ("num_unassigned", "int", _NO_DEFAULT),
        ("total_comparisons", "int", _NO_DEFAULT),
        ("r2_bound_skipped", "int", _NO_DEFAULT),
        ("elapsed_seconds", "float", _NO_DEFAULT),
        ("description", "str | None", _NO_DEFAULT),
        ("package_version", "str", _NO_DEFAULT),
        ("clumped_at_utc", "str", _NO_DEFAULT),
        ("parquet_path", "str", ""),
    ],
    "PairwiseMrCounts": [
        ("estimates", "int", 0),
        ("failed_fits", "int", 0),
        ("caveated_fits", "int", 0),
        ("declined", "int", 0),
        ("self_pairs_skipped", "int", 0),
        ("failed_exposures", "int", 0),
        ("exposures_without_instruments", "int", 0),
        ("pairs_abandoned", "int", 0),
    ],
}

# --- Engine-realistic payloads (the serde output of the engine structs) ------
# Rich payloads carry every field the current engine emits; the ``*_OLD`` ones
# omit exactly the fields the capture defaults (older engine builds did not
# emit them), which is where parity of *defaults* is under test.

_REPORT_JSON = """
{
  "window_kb": 250, "window_variants": 1000, "window_r2": 0.2,
  "window_dprime": 0.9, "window_dprime_minor": -0.8,
  "window_dprime_signed": 0.7,
  "metrics": "r2_dprime", "dense_fast_path": "auto",
  "dense_fast_path_enabled": true, "pack_mode": "gated",
  "sample_count_for_ld": 100,
  "total_input": 12, "total_dropped_qc": 2, "total_qc_pass": 10,
  "total_pairs": 3, "total_unique_variants": 9, "total_comparisons": 27,
  "total_r2_bound_skipped": 4, "r2_bound_skip": "exact",
  "index_variants_requested": 2, "index_variants_matched": 1,
  "index_variants_missing": ["rs-missing"],
  "per_chromosome": [
    {"chromosome": "chr1", "input": 12, "qc_pass": 10, "dropped_qc": 2,
     "pairs_emitted": 3, "unique_variants": 9, "comparisons": 27,
     "dense_packed_pairs": 5, "dense_packed_missing_pairs": 2,
     "bitset_missing_pairs": 1, "sparse_pairs": 19, "r2_bound_skipped": 4}
  ],
  "elapsed_seconds": 0.5, "package_version": "0.0.0"
}
"""

_REPORT_OLD_JSON = """
{
  "window_kb": 250, "window_variants": 1000, "window_r2": null,
  "metrics": "r2", "dense_fast_path": "on", "dense_fast_path_enabled": true,
  "pack_mode": "all", "sample_count_for_ld": 50,
  "total_pairs": 1, "total_comparisons": 5, "total_r2_bound_skipped": 0,
  "r2_bound_skip": "off",
  "per_chromosome": [
    {"chromosome": "chr2", "qc_pass": 4, "pairs_emitted": 1,
     "comparisons": 5, "dense_packed_pairs": 0,
     "dense_packed_missing_pairs": 0, "bitset_missing_pairs": 0,
     "sparse_pairs": 5, "r2_bound_skipped": 0}
  ],
  "elapsed_seconds": 0.1, "package_version": "0.0.0"
}
"""

_PRUNE_JSON = """
[{
  "sample_set_id": "all_samples", "r2_threshold": 0.1, "window_kb": 10000,
  "window_variants": 1024, "prune_mode": "approx_mis",
  "prune_batch_size": 8, "prune_prefetch_depth": 4, "prune_decode_width": 2,
  "prune_tile_blocks": 16, "prune_tile_halo_blocks": 2, "prune_wave_blocks": 4,
  "dense_fast_path": "on", "dense_fast_path_enabled": true,
  "tie_break": "maf_then_seq", "source_path": "/g.roar",
  "sample_count_for_ld": 100,
  "variant_qc": {"min_mac": 2, "max_missing": 0.05},
  "total_input": 10, "total_qc_pass": 10, "total_kept": 8, "total_pruned": 2,
  "per_chromosome": [
    ["chr1", {"input": 10, "qc_pass": 10, "kept": 8, "pruned": 2,
              "comparisons": 9, "skipped_dead": 1,
              "dense_packed_variants": 10, "dense_packed_pairs": 4,
              "dense_packed_missing_pairs": 1, "sparse_pairs": 4,
              "miss_bitset_variants": 2, "bitset_missing_pairs": 1,
              "rounds": 3, "r2_bound_skipped": 2}]
  ],
  "elapsed_seconds": 1.0, "description": null, "package_version": "0.0.0",
  "pruned_at_utc": "2024-01-01T00:00:00Z"
},
{
  "sample_set_id": "cohort_a", "r2_threshold": 0.05, "window_kb": 500,
  "window_variants": 64, "prune_mode": "parallel_tiling",
  "prune_batch_size": 1, "prune_prefetch_depth": 1, "prune_decode_width": 1,
  "prune_tile_blocks": 2, "prune_tile_halo_blocks": 1, "prune_wave_blocks": 1,
  "dense_fast_path": "off", "dense_fast_path_enabled": false,
  "tie_break": "maf_then_seq", "source_path": "gs://bucket/g.roar",
  "sample_count_for_ld": 7,
  "variant_qc": {},
  "total_input": 6, "total_qc_pass": 5, "total_kept": 5, "total_pruned": 0,
  "per_chromosome": [],
  "elapsed_seconds": 0.25, "description": "cohort A pruning pass",
  "package_version": "0.0.0", "pruned_at_utc": "2024-01-02T00:00:00Z"
}]
"""

_CLUMP_JSON = """
[{
  "sample_set_id": "all_samples", "phenotype_id": "phen1",
  "clump_p1": 1e-4, "clump_p2": 1e-2, "clump_r2": 0.5, "clump_kb": 250,
  "clump_mode": "greedy", "sample_count_for_ld": 100,
  "significant_records": 6, "panel_matched_variants": 5,
  "working_set_variants": 5, "num_clumps": 2,
  "sum_in_window_candidates": 4, "num_members": 3, "num_unassigned": 1,
  "total_comparisons": 10, "r2_bound_skipped": 2, "elapsed_seconds": 0.2,
  "description": null, "package_version": "0.0.0",
  "clumped_at_utc": "2024-01-01T00:00:00Z",
  "parquet_path": "all_samples__phen1.clumps.parquet"
}]
"""

# An older clump run JSON: no recorded parquet path. The dataclass default
# ("" via _pick) is what the run-scoped reader treats as a recorded-empty
# unit — an empty scoped dataset, never a directory read.
_CLUMP_OLD_JSON = """
[{
  "sample_set_id": "all_samples", "phenotype_id": "phen2",
  "clump_p1": 1e-4, "clump_p2": 1e-2, "clump_r2": 0.5, "clump_kb": 250,
  "clump_mode": "parallel", "sample_count_for_ld": 100,
  "significant_records": 6, "panel_matched_variants": 5,
  "working_set_variants": 5, "num_clumps": 2,
  "sum_in_window_candidates": 4, "num_members": 3, "num_unassigned": 0,
  "total_comparisons": 10, "r2_bound_skipped": 0, "elapsed_seconds": 0.2,
  "description": null, "package_version": "0.0.0",
  "clumped_at_utc": "2023-12-31T00:00:00Z"
}]
"""

# The MR envelope's pair accounting, parsed directly (``analysis_specific.counts``
# is the record; there is no MrSummary projection).
_MR_COUNTS_JSON = """
{"estimates": 12, "failed_fits": 3, "caveated_fits": 1, "declined": 2,
 "self_pairs_skipped": 2, "failed_exposures": 1,
 "exposures_without_instruments": 4, "pairs_abandoned": 5}
"""


# --- Value parity: the payload and its captured defaults, as the value type renders them ---


def _assert_flat_fields(
    value: Any,
    payload: dict[str, Any],
    name: str,
    *,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Every captured field equals its payload entry, or the captured default.

    The capture is the contract, so a value type that drops a field, renames one, or
    changes a default fails here against the same engine payloads.
    """
    for field_name, _annotation, default in CAPTURED_FIELDS[name]:
        if field_name in skip:
            continue
        expected = payload[field_name] if field_name in payload else default
        assert getattr(value, field_name) == expected, f"{name}.{field_name}"


def test_ld_report_summary_from_json_matches_the_capture() -> None:
    for raw in (_REPORT_JSON, _REPORT_OLD_JSON):
        payload = json.loads(raw)
        summary = _ext.LdReportSummary.from_json(raw)
        assert type(summary) is _ext.LdReportSummary
        # `per_chromosome` is the nested-object case, compared below.
        _assert_flat_fields(
            summary, payload, "LdReportSummary", skip=frozenset({"per_chromosome"})
        )
        assert len(summary.per_chromosome) == len(payload["per_chromosome"])
        for chrom_stats, chrom_payload in zip(
            summary.per_chromosome, payload["per_chromosome"], strict=True
        ):
            assert type(chrom_stats) is _ext.LdChromosomeStats
            _assert_flat_fields(chrom_stats, chrom_payload, "LdChromosomeStats")

    # The serde snake_case enum strings survive the conversion, including
    # the non-identical `r2_dprime` (config string `r2,dprime`).
    rich = _ext.LdReportSummary.from_json(_REPORT_JSON)
    assert rich.metrics == "r2_dprime"
    assert rich.dense_fast_path == "auto"
    assert rich.pack_mode == "gated"
    # Older payload defaults: window-dprime gates fall back to None and the
    # pre-QC counters to 0, exactly as the captured dataclass behaved.
    old = _ext.LdReportSummary.from_json(_REPORT_OLD_JSON)
    assert old.window_dprime is None
    assert old.window_dprime_minor is None
    assert old.window_dprime_signed is None
    assert old.total_input == 0
    assert old.total_dropped_qc == 0
    assert old.total_qc_pass == 0
    assert old.total_unique_variants == 0
    assert old.index_variants_requested == 0
    assert old.index_variants_matched == 0
    assert old.index_variants_missing == []
    assert old.per_chromosome[0].input == 0
    assert old.per_chromosome[0].dropped_qc == 0
    assert old.per_chromosome[0].unique_variants == 0


def test_ld_prune_summaries_from_dict_match_the_capture() -> None:
    payload = json.loads(_PRUNE_JSON)
    py_summaries = [_ext.LdPruneSampleSetSummary.from_dict(row) for row in payload]
    assert len(py_summaries) == len(payload) == 2
    for summary, row in zip(py_summaries, payload, strict=True):
        assert type(summary) is _ext.LdPruneSampleSetSummary
        # `per_chromosome` is a (name, stats) tuple list in the value type and
        # a [name, stats] pair array in the payload; `description` is a
        # wrapper-only getter (asserted separately, never a payload field).
        _assert_flat_fields(
            summary,
            row,
            "LdPruneSampleSetSummary",
            skip=frozenset({"per_chromosome", "description"}),
        )
        assert len(summary.per_chromosome) == len(row["per_chromosome"])
        for (chrom_name, chrom_stats), chrom_pair in zip(
            summary.per_chromosome, row["per_chromosome"], strict=True
        ):
            name_payload, stats_payload = chrom_pair
            assert chrom_name == name_payload
            assert type(chrom_stats) is _ext.LdPruneChromosomeStats
            _assert_flat_fields(chrom_stats, stats_payload, "LdPruneChromosomeStats")

    first, second = py_summaries
    # Enum fields carry the serde snake_case spellings, not the config /
    # CLI-flag ones (`approx-mis` -> `approx_mis`).
    assert first.prune_mode == "approx_mis"
    assert second.prune_mode == "parallel_tiling"
    # The resolved QC thresholds stay a plain mapping, and per-chromosome
    # stats stay (name, stats) pairs.
    assert first.variant_qc == {"min_mac": 2, "max_missing": 0.05}
    assert second.variant_qc == {}
    assert isinstance(first.per_chromosome[0], tuple)
    chrom_name, chrom_stats = first.per_chromosome[0]
    assert chrom_name == "chr1"
    assert type(chrom_stats).__name__ == "LdPruneChromosomeStats"
    assert chrom_stats.rounds == 3
    # The payload's rows predate the write receipts; an older mapping
    # without the path keys surfaces the empty-string default on every
    # one of the three (the run-scoped reader treats an all-empty triple
    # as "nothing recorded", never a directory discovery).
    assert chrom_stats.prune_in_path == ""
    assert chrom_stats.prune_out_path == ""
    assert chrom_stats.clusters_path == ""
    # The v2 envelope owns descriptions: a mapping-built record never carries
    # one -- not even from an input key
    # that names it.
    assert first.description is None
    assert second.description is None


def test_ld_clump_summaries_from_dict_match_the_capture() -> None:
    for raw in (_CLUMP_JSON, _CLUMP_OLD_JSON):
        payload = json.loads(raw)
        py_summaries = [_ext.LdClumpUnitSummary.from_dict(row) for row in payload]
        assert len(py_summaries) == len(payload) == 1
        # `description` is wrapper-only: the payloads carry null and the
        # getter stays None.
        _assert_flat_fields(
            py_summaries[0],
            payload[0],
            "LdClumpUnitSummary",
        )

    # The recorded parquet path (the field LdClumpResults.from_run reads to
    # load back exactly one run's units) and its default for older runs.
    recorded = _ext.LdClumpUnitSummary.from_dict(json.loads(_CLUMP_JSON)[0])
    assert recorded.parquet_path == "all_samples__phen1.clumps.parquet"
    older = _ext.LdClumpUnitSummary.from_dict(json.loads(_CLUMP_OLD_JSON)[0])
    assert older.parquet_path == ""
    assert recorded.clump_mode == "greedy"
    assert older.clump_mode == "parallel"


def test_pairwise_mr_counts_from_json_matches_the_capture() -> None:
    payload = json.loads(_MR_COUNTS_JSON)
    py_counts = _ext.PairwiseMrCounts.from_json(_MR_COUNTS_JSON)
    assert type(py_counts) is _ext.PairwiseMrCounts
    _assert_flat_fields(py_counts, payload, "PairwiseMrCounts")
    assert py_counts.pairs_abandoned == 5
    assert py_counts.exposures_without_instruments == 4


def test_pairwise_mr_counts_from_json_defaults_absent_tallies() -> None:
    counts = _ext.PairwiseMrCounts.from_json("{}")

    _assert_flat_fields(counts, {}, "PairwiseMrCounts")


# --- from_dict / to_dict: the serde mapping contract -------------------------


def _report_payload() -> dict[str, Any]:
    return json.loads(_REPORT_JSON)


def _prune_payload() -> dict[str, Any]:
    return json.loads(_PRUNE_JSON)[0]


def _clump_payload() -> dict[str, Any]:
    return json.loads(_CLUMP_JSON)[0]


def _counts_payload() -> dict[str, Any]:
    return json.loads(_MR_COUNTS_JSON)


# One payload per record class that owns the from_dict/to_dict contract: the
# six metadata records (the pheno/MR *summary* projections are not among
# them; their envelopes persist the richer fields).
_RECORD_PAYLOADS: dict[str, Any] = {
    "LdChromosomeStats": lambda: _report_payload()["per_chromosome"][0],
    "LdReportSummary": _report_payload,
    "LdPruneChromosomeStats": lambda: _prune_payload()["per_chromosome"][0][1],
    "LdPruneSampleSetSummary": _prune_payload,
    "LdClumpUnitSummary": _clump_payload,
    "PairwiseMrCounts": _counts_payload,
}


@pytest.mark.parametrize("name", sorted(_RECORD_PAYLOADS))
def test_from_dict_to_dict_round_trips_canonically(name: str) -> None:
    """``to_dict()`` is the canonical serde wire shape, not an input echo.

    The canonical shape is a fixed point: rebuilding from it and serializing
    again reproduces the same mapping, unknown input keys do not survive, and
    every returned value is a JSON-compatible plain Python object.
    """
    cls = getattr(_ext, name)
    payload = _RECORD_PAYLOADS[name]()

    record = cls.from_dict(payload)
    assert type(record) is cls
    wire = record.to_dict()
    assert isinstance(wire, dict)
    assert cls.from_dict(wire).to_dict() == wire

    # Unknown keys are ignored (the engine serde's forward compatibility) and
    # never echoed into the canonical output.
    noisy = {**payload, "a_future_engine_field": 42}
    rebuilt = cls.from_dict(noisy)
    assert "a_future_engine_field" not in rebuilt.to_dict()
    assert rebuilt.to_dict() == wire


def test_from_dict_and_from_json_share_deserialization() -> None:
    """The two entry points are the same engine serde parse."""
    report = _ext.LdReportSummary.from_dict(_report_payload())
    assert report.to_dict() == _ext.LdReportSummary.from_json(_REPORT_JSON).to_dict()
    counts = _ext.PairwiseMrCounts.from_dict(_counts_payload())
    assert (
        counts.to_dict() == _ext.PairwiseMrCounts.from_json(_MR_COUNTS_JSON).to_dict()
    )


def test_to_dict_is_the_canonical_serde_wire_shape() -> None:
    report = _ext.LdReportSummary.from_dict(_report_payload())
    wire = report.to_dict()

    # Enum spellings are the serde spellings.
    assert wire["metrics"] == "r2_dprime"
    assert wire["pack_mode"] == "gated"
    # Engine-only wire fields survive even without an individual getter.
    assert wire["skipped_partitions"] == 0
    assert not hasattr(report, "skipped_partitions")
    # Nested chromosome rows serialize as JSON objects, key for key.
    assert wire["per_chromosome"][0]["chromosome"] == "chr1"
    assert wire["per_chromosome"][0]["unique_variants"] == 9

    # Defaults may add keys the older payloads omitted: the canonical output
    # of an old payload carries the engine defaults explicitly.
    old = _ext.LdReportSummary.from_dict(json.loads(_REPORT_OLD_JSON))
    old_wire = old.to_dict()
    assert old_wire["skipped_partitions"] == 0
    assert old_wire["total_input"] == 0
    assert old_wire["total_dropped_qc"] == 0
    assert old_wire["total_qc_pass"] == 0
    assert old_wire["total_unique_variants"] == 0
    assert old_wire["index_variants_requested"] == 0
    assert old_wire["index_variants_missing"] == []
    assert old_wire["window_dprime"] is None
    assert old_wire["per_chromosome"][0]["input"] == 0
    assert old_wire["per_chromosome"][0]["dropped_qc"] == 0
    assert old_wire["per_chromosome"][0]["unique_variants"] == 0


def test_prune_per_chromosome_serializes_as_pair_arrays() -> None:
    prune = _ext.LdPruneSampleSetSummary.from_dict(_prune_payload())
    wire = prune.to_dict()

    # The engine owns ``Vec<(String, ChromosomeStats)>``: the wire shape is
    # two-element arrays, while the Python getter keeps exposing nested
    # native records as (str, stats) tuples.
    (pair,) = wire["per_chromosome"]
    assert isinstance(pair, list)
    assert pair[0] == "chr1"
    assert pair[1]["kept"] == 8

    name, stats = prune.per_chromosome[0]
    assert name == "chr1"
    assert type(stats) is _ext.LdPruneChromosomeStats
    assert stats.kept == 8
    assert isinstance(prune.per_chromosome[0], tuple)


def test_prune_payload_missing_variant_qc_defaults_to_empty() -> None:
    """Older prune payloads predate the required-in-Rust ``variant_qc``.

    The engine struct carries a serde default for it, so those payloads load
    with an empty ``{}`` -- and the canonical output carries the defaulted key.
    """
    payload = _prune_payload()
    del payload["variant_qc"]

    prune = _ext.LdPruneSampleSetSummary.from_dict(payload)

    assert prune.variant_qc == {}
    assert prune.to_dict()["variant_qc"] == {}


@pytest.mark.parametrize("name", sorted(_RECORD_PAYLOADS))
def test_to_dict_and_mapping_getters_are_detached(name: str) -> None:
    """Mutating a returned mapping must never reach the stored engine value."""
    record = getattr(_ext, name).from_dict(_RECORD_PAYLOADS[name]())
    wire = record.to_dict()
    original = copy.deepcopy(wire)

    # Corrupt every nesting level of the returned snapshot.
    _corrupt(wire)
    assert record.to_dict() == original


def _corrupt(value: Any) -> None:
    """Recursively mutate a returned snapshot in place."""
    if isinstance(value, dict):
        for key in list(value):
            if isinstance(value[key], int | float | str) and not isinstance(
                value[key], bool
            ):
                value[key] = 999
            else:
                _corrupt(value[key])
        value["__injected__"] = 1
    elif isinstance(value, list):
        for item in value:
            _corrupt(item)


def test_variant_qc_getter_returns_a_detached_snapshot() -> None:
    prune = _ext.LdPruneSampleSetSummary.from_dict(_prune_payload())

    qc = prune.variant_qc
    qc["min_mac"] = 999

    assert prune.variant_qc == {"min_mac": 2, "max_missing": 0.05}
    assert prune.to_dict()["variant_qc"] == {"min_mac": 2, "max_missing": 0.05}


def test_nested_records_are_detached_snapshots() -> None:
    """Nested wrappers and tuples are rebuilt from the owned engine value.

    Two accesses never alias one Python object, so a caller cannot reach the
    stored value through a held reference.
    """
    report = _ext.LdReportSummary.from_dict(_report_payload())
    assert report.per_chromosome[0] is not report.per_chromosome[0]

    prune = _ext.LdPruneSampleSetSummary.from_dict(_prune_payload())
    first = prune.per_chromosome
    second = prune.per_chromosome
    assert first[0] is not second[0]
    assert first[0][1] is not second[0][1]


def test_from_dict_rejects_malformed_mappings() -> None:
    """Required fields stay required; the ValueError names the engine type."""
    with pytest.raises(ValueError, match="LdReportSummary"):
        _ext.LdReportSummary.from_dict({"window_kb": 250})
    with pytest.raises(ValueError, match="LdChromosomeStats"):
        _ext.LdChromosomeStats.from_dict({"qc_pass": 1})
    with pytest.raises(ValueError, match="ChromosomeStats"):
        _ext.LdPruneChromosomeStats.from_dict({"input": 1})
    with pytest.raises(ValueError, match="SampleSetSummary"):
        _ext.LdPruneSampleSetSummary.from_dict({"sample_set_id": "x"})
    with pytest.raises(ValueError, match="ClumpUnitSummary"):
        _ext.LdClumpUnitSummary.from_dict({"phenotype_id": "phen1"})
    with pytest.raises(ValueError, match="CausalCounts"):
        _ext.PairwiseMrCounts.from_dict({"estimates": "many"})
    # Malformed JSON reaches the same engine serde parse as from_dict.
    with pytest.raises(ValueError, match="LdReportSummary"):
        _ext.LdReportSummary.from_json("{not json")


def test_from_dict_rejects_non_mappings() -> None:
    with pytest.raises(ValueError, match="mapping"):
        _ext.PairwiseMrCounts.from_dict([{"estimates": 1}])
    with pytest.raises(ValueError, match="mapping"):
        _ext.LdReportSummary.from_dict("not a mapping")


def test_from_dict_rejects_unsupported_values() -> None:
    """Values outside JSON-compatible Python fail with a useful error."""
    payload = _report_payload()
    payload["package_version"] = object()

    with pytest.raises(ValueError, match="object"):
        _ext.LdReportSummary.from_dict(payload)

    with pytest.raises(ValueError, match="key"):
        _ext.PairwiseMrCounts.from_dict({1: 2})


def test_from_dict_rejects_self_referential_collections_safely() -> None:
    """A cycle must surface as a ValueError, never a native stack overflow.

    The bridge's value walk recurses in Rust (no Python frame per level), so
    Python's own recursion limit never fires: unguarded, a self-referential
    collection overflows the native stack and aborts the process. The
    reproduction therefore runs in a subprocess -- the child must exit
    through a Python exception (return code 1 with a ValueError naming the
    nesting), not die on a signal (negative return code, the bug).
    """
    program = (
        "from empiroar.core import _empiroar as _ext\n"
        "cyclic = {}\n"
        'cyclic["self"] = cyclic\n'
        "_ext.PairwiseMrCounts.from_dict(cyclic)\n"
    )
    completed = subprocess.run(  # noqa: S603 - fixed argv, our own interpreter
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1, (
        "the cycle must fail as a Python exception, not a process abort: "
        f"returncode={completed.returncode}, stderr={completed.stderr!r}"
    )
    assert "ValueError" in completed.stderr
    assert "nesting" in completed.stderr


def test_from_dict_rejects_self_referential_dict_and_list() -> None:
    """Cycles in either collection kind raise a useful ValueError."""
    cyclic_dict: dict[str, Any] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(ValueError, match="nesting"):
        _ext.PairwiseMrCounts.from_dict(cyclic_dict)

    cyclic_list: list[Any] = []
    cyclic_list.append(cyclic_list)
    with pytest.raises(ValueError, match="nesting"):
        _ext.LdReportSummary.from_dict({"index_variants_missing": cyclic_list})


def test_from_dict_bounds_absurd_but_finite_nesting() -> None:
    """Nesting deeper than any engine payload is rejected, not walked.

    The real records bottom out at six levels (a prune sample set's
    per-chromosome pair arrays); a finite structure far beyond that bound
    still gets the same useful rejection instead of walking toward the
    stack limit.
    """
    deep: list[Any] = []
    cursor = deep
    for _ in range(200):
        nested: list[Any] = []
        cursor.append(nested)
        cursor = nested

    with pytest.raises(ValueError, match="nesting"):
        _ext.PairwiseMrCounts.from_dict({"estimates": deep})


def test_from_dict_preserves_integer_precision_and_bool_identity() -> None:
    payload = _counts_payload()
    # usize/u64 counters survive exactly...
    payload["estimates"] = 2**64 - 1
    counts = _ext.PairwiseMrCounts.from_dict(payload)
    assert counts.estimates == 2**64 - 1
    assert counts.to_dict()["estimates"] == 2**64 - 1

    # ...and integers beyond the JSON numeric range are rejected rather than
    # truncated or coerced to a float.
    with pytest.raises(ValueError, match="integer"):
        _ext.PairwiseMrCounts.from_dict({"estimates": 2**64})

    # A bool is not an int: counters reject one, bool fields accept one.
    with pytest.raises(ValueError, match="CausalCounts"):
        _ext.PairwiseMrCounts.from_dict({"estimates": True})

    report = _report_payload()
    report["dense_fast_path_enabled"] = False
    assert _ext.LdReportSummary.from_dict(report).dense_fast_path_enabled is False
    with pytest.raises(ValueError, match="LdReportSummary"):
        wrong_types = _report_payload()
        wrong_types["dense_fast_path_enabled"] = 2
        _ext.LdReportSummary.from_dict(wrong_types)


def test_from_dict_rejects_non_finite_floats() -> None:
    """Canonical JSON cannot carry NaN or infinities."""
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        payload = _report_payload()
        payload["window_r2"] = non_finite
        with pytest.raises(ValueError, match="float"):
            _ext.LdReportSummary.from_dict(payload)


def test_from_dict_accepts_generic_mappings() -> None:
    """Any Mapping with string keys works, not only plain dicts."""
    from collections import ChainMap, UserDict
    from types import MappingProxyType

    for wrap in (
        UserDict,
        MappingProxyType,
        lambda mapping: ChainMap({}, mapping),
    ):
        record = _ext.PairwiseMrCounts.from_dict(wrap(_counts_payload()))
        assert record.estimates == 12
        assert record.pairs_abandoned == 5


def test_from_dict_accepts_tuples_as_arrays() -> None:
    """The getter shape feeds back through the mapping factory.

    ``per_chromosome`` serializes as two-element arrays but surfaces as
    (name, stats) tuples; both spellings must deserialize.
    """
    prune = _ext.LdPruneSampleSetSummary.from_dict(_prune_payload())
    wire = prune.to_dict()
    wire["per_chromosome"] = [tuple(pair) for pair in wire["per_chromosome"]]

    rebuilt = _ext.LdPruneSampleSetSummary.from_dict(wire)

    assert rebuilt.to_dict() == prune.to_dict()


# --- Registration and immutability ------------------------------------------


@pytest.mark.parametrize("name", sorted(CAPTURED_FIELDS))
def test_metadata_value_types_are_registered_frozen_and_local(name: str) -> None:
    cls = getattr(_ext, name)
    assert cls.__name__ == name
    assert cls.__module__ == "empiroar.core._empiroar"

    # Value types: an instance carries no attribute dict and accepts no
    # attribute writes (checked on one representative instance; frozen is a
    # class-level property of the pyclass declaration).
    summary = _ext.LdReportSummary.from_json(_REPORT_OLD_JSON)
    with pytest.raises(AttributeError):
        summary.window_kb = 99  # type: ignore[misc]
    with pytest.raises(AttributeError):
        summary.unexpected = 1  # type: ignore[misc]


# --- Stub surface: the generated .pyi declares the captured fields ------------


def _stub_class_annotations(name: str) -> list[tuple[str, str]]:
    """Ordered (attribute, annotation) pairs the stub declares for `name`.

    Only class-level annotated assignments are collected, so `from_json` and
    friends (function definitions) do not pollute the field surface.
    """
    tree = ast.parse(_PYI.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            pairs = []
            for statement in node.body:
                if isinstance(statement, ast.AnnAssign) and isinstance(
                    statement.target, ast.Name
                ):
                    pairs.append(
                        (statement.target.id, ast.unparse(statement.annotation))
                    )
            return pairs
    pytest.fail(f"_empiroar.pyi does not declare class {name}")


@pytest.mark.parametrize("name", sorted(CAPTURED_FIELDS))
def test_stub_declares_the_captured_field_surface(name: str) -> None:
    """Every generated stub attribute matches the capture: name, order, type."""
    assert _stub_class_annotations(name) == [
        (field_name, annotation)
        for field_name, annotation, _default in CAPTURED_FIELDS[name]
    ]


def test_stub_declares_the_engine_payload_constructors() -> None:
    """Each captured record class declares its own serde constructors in the stub.

    Method names must be found on the class itself, not anywhere in the stub,
    so an unrelated class cannot satisfy a record's contract.
    """
    tree = ast.parse(_PYI.read_text())

    def _stub_class_methods(name: str) -> set[str]:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == name:
                return {
                    statement.name
                    for statement in node.body
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
        pytest.fail(f"_empiroar.pyi does not declare class {name}")

    # The surviving mapping/serialization surface of the six records: every
    # captured class carries the from_dict/to_dict pair.
    for name in sorted(CAPTURED_FIELDS):
        methods = _stub_class_methods(name)
        assert {"from_dict", "to_dict"} <= methods, name
    # The from_json conveniences exist only where the engine payload is a
    # single top-level JSON document.
    for name in ("LdReportSummary", "PairwiseMrCounts"):
        assert "from_json" in _stub_class_methods(name), name
