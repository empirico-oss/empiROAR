import re

import pytest

from phenotype_slices_bench.counters import (
    parse_timing_line,
    scan_seconds,
    timing_by_sample_set,
)

# The s3a timing line, in format_test_timing_line's field order.
LINE = (
    "[2026-11-23 21:13:06][DEBUG] gwas_test_timing sample_set=pop0 "
    "score_total_ns=101 score_count=102 "
    "score_preprocessing_sample_filter_ns=103 "
    "score_preprocessing_allele_count_ns=104 "
    "score_null_fit_lookup_or_prepare_ns=105 score_residualization_ns=106 "
    "score_residualization_bitmap_intersections_ns=107 "
    "score_residualization_master_index_mapping_ns=108 "
    "score_residualization_accumulation_ns=109 "
    "score_residualization_accumulation_het_loop_ns=110 "
    "score_residualization_accumulation_hom_loop_ns=111 "
    "score_residualization_accumulation_missing_loop_ns=112 "
    "score_residualization_accumulation_intercept_pass1_ns=113 "
    "score_residualization_accumulation_intercept_pass2_ns=114 "
    "score_residualization_linear_algebra_ns=115 score_compute_ns=116 "
    "firth_total_ns=117 firth_count=118 firth_null_fit_lookup_or_prepare_ns=119 "
    "fisher_total_ns=120 fisher_count=121 fisher_contingency_and_pvalue_ns=122"
)
FIELDS = re.findall(r"(\w+)=\d+", LINE.partition("sample_set=pop0 ")[2])
VALUES = dict(zip(FIELDS, range(101, 123)))


def test_a_timing_line_yields_every_field() -> None:
    sample_set, counters = parse_timing_line(LINE)
    assert sample_set == "pop0"
    assert list(counters) == FIELDS
    assert counters == VALUES


def test_a_timing_line_missing_any_field_raises() -> None:
    for field in FIELDS:
        truncated = re.sub(rf" {field}=\d+", "", LINE)
        with pytest.raises(ValueError, match=rf"missing \['{field}'\]"):
            parse_timing_line(truncated)


def test_the_scan_duration_is_read_in_every_duration_unit() -> None:
    for text, seconds in (("534.23ms", 0.53423), ("1.01s", 1.01), ("12.50µs", 1.25e-5)):
        log = (
            f"[..][INFO] Multi-ancestry processing completed in {text} (8 total results"
        )
        assert scan_seconds(log) == pytest.approx(seconds)
    assert scan_seconds("GWAS completed: 8 results in 1.00s") is None


def test_counters_are_kept_per_sample_set_and_summed_over_passes() -> None:
    other_set = LINE.replace("sample_set=pop0", "sample_set=pop1")
    totals = timing_by_sample_set(f"{LINE}\n{other_set}\nunrelated\n{LINE}\n")
    assert totals == {
        "pop0": {"lines": 2, **{field: 2 * value for field, value in VALUES.items()}},
        "pop1": {"lines": 1, **VALUES},
    }
    assert timing_by_sample_set("no timing here\n") is None
