"""Parsing a real result document into the typed dataclasses.

Every assertion here reads a value out of a document the built extension actually
returned, so what is being checked is that this package's field names are the
extension's field names -- the thing that breaks silently when either side is
edited alone.
"""

from __future__ import annotations

import json

import pytest

from empiroar.simulation import (
    AlleleLabelling,
    SimulateCohortResult,
    SimulationResultError,
)


def parsed(document: str) -> SimulateCohortResult:
    return SimulateCohortResult.from_json(json.loads(document))


def test_the_dataset_to_read_is_the_masked_one_when_a_mask_ran(
    result_document: str,
) -> None:
    """``dataset_path`` exists so a caller never has to branch on whether pass three
    ran. The captured run masked, so it must be the mask's output and not the
    ingest's -- which is the mistake a caller reading ``ingest.output_path``
    would make.
    """
    result = parsed(result_document)
    assert result.dataset_path == "/work/masked.roar"
    assert result.ingest.output_path == "/work/cohort.roar"
    assert result.missingness is not None
    assert result.missingness.output_path == result.dataset_path


def test_the_three_passes_agree_on_the_cohort_they_describe(
    result_document: str,
) -> None:
    """One plan drives every pass, so the individual count and the row count are the
    same figure throughout. A wrapper that mis-parsed a nested pass would most
    likely show up here first, as two passes disagreeing about a cohort that
    cannot have changed between them.
    """
    result = parsed(result_document)
    assert result.individuals == 6
    assert result.ingest.individuals == 6
    assert result.reference is not None
    assert result.reference.individuals == 6
    assert result.missingness is not None
    assert result.missingness.individuals == 6
    assert result.ingest.rows_planned == result.ingest.rows_written
    assert result.missingness.rows_written == result.ingest.rows_written


def test_the_alt_major_draw_is_reported_as_swapped_rows(result_document: str) -> None:
    """The reference tally and the alignment report are two views of one decision:
    the positions pass one wrote alt-major are the rows pass two stored swapped.
    Tying them together is what makes the parse of either one meaningful.
    """
    result = parsed(result_document)
    assert result.reference is not None
    assert result.ingest.alignment is not None
    swapped = result.ingest.alignment.kept_by_status["Swapped"]
    assert swapped == result.reference.tally.alt_major_positions
    assert result.ingest.alignment.total_kept == result.ingest.rows_written
    assert result.ingest.alignment.total_skipped == 0


def test_a_realised_alt_major_fraction_can_fall_short_of_the_requested_one(
    result_document: str,
) -> None:
    """The requested fraction is per row and the realised one is per position, and
    the captured run asked for 0.5 and realised 0.3125. Reporting only the request
    would make a caller believe a figure the run did not produce.
    """
    result = parsed(result_document)
    assert result.reference is not None
    assert result.reference.policy.alt_major_fraction == 0.5
    assert result.reference.realised_alt_major_fraction == pytest.approx(0.3125)
    assert result.reference.tally.selected == 5
    assert result.reference.tally.declined_wide_alt == 0


def test_the_reference_tier_is_carried_through_the_mask(result_document: str) -> None:
    """The mask rewrites a dataset without re-deriving its coding, so
    ``reference_used`` and ``minor_allele_encoded`` must arrive at the output
    unchanged. A masked Tier B dataset that claimed Tier C would be read with the
    wrong allele orientation.
    """
    result = parsed(result_document)
    assert result.ingest.reference_used is True
    assert result.missingness is not None
    assert result.missingness.reference_used == result.ingest.reference_used
    assert result.missingness.minor_allele_encoded == result.ingest.minor_allele_encoded


def test_the_combined_missing_probability_is_reported_not_just_the_two_rates(
    result_document: str,
) -> None:
    """``genotype_probability`` is ``1 - (1 - variant)(1 - sample)``, and it is the
    figure a realised missing rate should be compared against; comparing against
    ``variant_rate`` alone would look like a 45% overshoot on the captured run.
    """
    result = parsed(result_document)
    assert result.missingness is not None
    step = result.missingness
    assert step.variant_rate == pytest.approx(0.1)
    assert step.sample_rate == pytest.approx(0.05)
    assert step.genotype_probability == pytest.approx(1.0 - (1.0 - 0.1) * (1.0 - 0.05))


def test_the_policy_that_produced_the_plan_comes_back_as_a_typed_enum(
    result_document: str,
) -> None:
    """The result echoes the policy so a report is self-describing. Parsing the
    labelling mode back to the enum, rather than leaving it a string, is what makes
    a value the extension invented a failure rather than something a caller compares
    against the wrong literal.
    """
    result = parsed(result_document)
    plan = result.plans[0]
    assert plan.policy.allele_labelling is AlleleLabelling.RELABEL_NON_NUCLEOTIDE
    assert plan.policy.alt_major_seed == 42
    assert result.reference is not None
    assert result.reference.chroms[0].fingerprint == plan.fingerprint


def test_an_unknown_allele_labelling_is_a_failure_rather_than_a_string(
    result_document: str,
) -> None:
    """A mode this package does not know means the extension's vocabulary moved.
    Accepting it as an opaque string would let a caller's ``is`` comparison against
    every known member silently be false.
    """
    document = json.loads(result_document)
    document["plans"][0]["policy"]["allele_labelling"] = "keep-everything"
    with pytest.raises(SimulationResultError) as raised:
        SimulateCohortResult.from_json(document)
    assert "plans[0].policy.allele_labelling" in str(raised.value)
    assert "keep-everything" in str(raised.value)


def test_a_clean_run_reports_no_irregularities(result_document: str) -> None:
    """``is_clean`` deliberately ignores multiallelic splitting, which is specified
    behaviour rather than a loss of information, and counts only sites that moved
    or were dropped. Mirrors ``RunIrregularities::is_clean``.
    """
    result = parsed(result_document)
    assert result.irregularities.is_clean
    assert result.irregularities.bumped_sites == 0
    assert result.irregularities.gap_count == 0
    assert result.plans[0].irregularities.positions.bumped_sites == 0
    assert result.plans[0].irregularities.gaps.count == 0


def test_every_step_the_extension_timed_survives_parsing_in_order(
    result_document: str,
) -> None:
    """Timings are recorded in execution order and prefixed with the pass that
    recorded them, and steps nest: ``ingest.write_chroms`` is wall-clock time for
    the parallel fan-out and ``ingest.write_chrom.chr1`` is one chromosome inside
    it. Preserving order and duplicates is what keeps the breakdown attributable.
    """
    result = parsed(result_document)
    names = [timing.step for timing in result.timings.steps]
    assert names[:2] == ["load_trees", "plan"]
    assert "reference.write_reference" in names
    assert "ingest.write_chroms" in names
    assert "missingness.commit_metadata" in names
    fan_out = result.timings.seconds_for("ingest.write_chroms")
    chrom = result.timings.seconds_for("ingest.write_chrom.chr1")
    assert fan_out is not None and chrom is not None
    assert chrom <= fan_out
    assert result.timings.seconds_for("no-such-step") is None
    assert result.total_seconds >= fan_out


def test_the_plan_is_built_once_and_shared_by_the_passes(
    result_document: str,
) -> None:
    """The orchestrator's whole reason to exist: the reference pass and the ingest
    are handed the same plan, so their fingerprints are equal by construction
    rather than by a check that happened to pass.
    """
    result = parsed(result_document)
    assert result.reference is not None
    fingerprints = {
        result.plans[0].fingerprint,
        result.reference.chroms[0].fingerprint,
        result.ingest.plans[0].fingerprint,
    }
    assert len(fingerprints) == 1
    assert result.timings.seconds_for("load_trees") is not None
    assert result.timings.seconds_for("ingest.load_trees") is None


def test_a_pass_that_did_not_run_parses_as_absent_rather_than_empty(
    result_document: str,
) -> None:
    """A run with no reference and no mask is a Tier C run, and its two optional
    passes arrive as JSON nulls rather than as omitted keys. Parsing them to
    ``None`` -- and not to a zero-filled result -- is what keeps
    ``reference is None`` a usable test for "this dataset has no reference", and
    ``dataset_path`` then has to be the ingest's own output.
    """
    document = json.loads(result_document)
    document["reference"] = None
    document["missingness"] = None
    document["dataset_path"] = document["ingest"]["output_path"]
    result = SimulateCohortResult.from_json(document)
    assert result.reference is None
    assert result.missingness is None
    assert result.dataset_path == result.ingest.output_path
    assert result.plans[0].chrom == "chr1"
