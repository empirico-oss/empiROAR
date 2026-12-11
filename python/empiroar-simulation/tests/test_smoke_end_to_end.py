"""The one test that runs the real pipeline on a real tree sequence.

msprime authors a tiny ancestry, the extension turns it into a
reference-aligned, partly-masked ROAR dataset, and this package parses the report
back. ``test_config_contract.py`` proves only that the two sides agree about the
shape of a config; this is what proves a run produces the dataset it claims to.

Skipped rather than failed when msprime is absent. The extra does not install
it, so default ``just py-test`` skips this test on purpose.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from empiroar.simulation import (
    AlleleLabelling,
    MissingnessStep,
    PlanPolicy,
    SimulateCohortConfig,
    SingleChrom,
    WriteTuning,
    simulate_cohort_to_roar,
)

msprime = pytest.importorskip(
    "msprime", reason="msprime is not part of the simulation extra"
)

SAMPLES = 6
SEQUENCE_LENGTH = 20_000.0
# msprime's default effective population size is 1, which gives a coalescent so
# shallow that no mutation lands and the run is correctly refused with
# "no chromosome has any row to write". A diploid-human-scale Ne is what makes
# the fixture produce variants at all.
POPULATION_SIZE = 10_000


@pytest.fixture(scope="module")
def trees_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny coalescent with mutations, written to a ``.trees`` file.

    Deliberately small and fully seeded: the point is to exercise the decode path
    and the report, not to produce a realistic cohort. ``discrete_genome=False``
    puts sites at fractional positions, which is what makes ``pos =
    round(site.position)`` and its collision bump reachable at all -- on a
    discrete genome every position is already an integer and the rounding rule
    would never be exercised. These seeds put 313 sites at 310 distinct rounded
    positions, so three of them must be bumped.
    """
    ancestry = msprime.sim_ancestry(
        samples=SAMPLES,
        ploidy=2,
        sequence_length=SEQUENCE_LENGTH,
        recombination_rate=1e-8,
        population_size=POPULATION_SIZE,
        random_seed=17,
    )
    mutated = msprime.sim_mutations(
        ancestry, rate=1e-7, random_seed=23, discrete_genome=False
    )
    path = tmp_path_factory.mktemp("trees") / "cohort.trees"
    mutated.dump(str(path))
    return path


def test_a_simulated_cohort_becomes_a_masked_reference_aligned_dataset(
    trees_path: Path, tmp_path: Path
) -> None:
    """All three passes, one plan, through the real process boundary.

    Asserts the invariants that only a real run can establish: the plan the
    reference pass used is the plan the ingest used (equal fingerprints, which is
    the divergence check the ingest would have failed on), the dataset to read is
    the masked one, and the rows survive from plan to mask without loss.
    """
    output = tmp_path / "cohort.roar"
    masked = tmp_path / "masked.roar"
    config = SimulateCohortConfig(
        trees_path=str(trees_path),
        output_path=str(output),
        chroms=SingleChrom("chr1"),
        policy=PlanPolicy(
            allele_labelling=AlleleLabelling.RELABEL_NON_NUCLEOTIDE,
            # High enough that the swapped branch of the alignment path is taken
            # on a cohort this small; the default 0.01 would leave it untested.
            alt_major_fraction=0.5,
            alt_major_seed=42,
        ),
        reference_fasta=str(tmp_path / "ref.fasta"),
        missingness=MissingnessStep(
            output_path=str(masked), variant_rate=0.1, sample_rate=0.05, seed=99
        ),
        tuning=WriteTuning(threads=2),
        description="python wrapper smoke test",
    )

    result = simulate_cohort_to_roar(config)

    assert result.trees_path == str(trees_path)
    assert result.dataset_path == str(masked)
    assert result.individuals == SAMPLES
    assert masked.is_dir()

    reference = result.reference
    assert reference is not None
    assert Path(reference.fasta_path).is_file()
    assert Path(reference.fai_path).is_file()
    assert Path(reference.report_path).is_file()

    plan = result.plans[0]
    assert plan.chrom == "chr1"
    assert plan.rows > 0
    assert plan.individuals == SAMPLES
    assert reference.chroms[0].fingerprint == plan.fingerprint
    assert result.ingest.plans[0].fingerprint == plan.fingerprint

    assert result.ingest.rows_written == plan.rows
    assert result.ingest.reference_used is True

    # Fractional site positions collide once rounded, and the run is only correct
    # if the collisions were bumped rather than dropped or written out of order.
    # The seeds fix the count, so a bump rule that changed shows up here.
    assert result.irregularities.bumped_sites == 3
    assert result.irregularities.max_bump_bp >= 1
    assert not result.irregularities.is_clean, "bumped sites are an irregularity"

    mask = result.missingness
    assert mask is not None
    assert mask.rows_written == result.ingest.rows_written
    assert mask.reference_used == result.ingest.reference_used
    assert mask.minor_allele_encoded == result.ingest.minor_allele_encoded


def test_a_high_alt_major_fraction_actually_produces_swapped_rows(
    trees_path: Path, tmp_path: Path
) -> None:
    """Why the reference pass exists at all.

    Aligning against a reference that always agrees with the tree sequence's own
    REF would leave the swap branch of the alignment path dead: every row would
    come back ``Aligned`` and a wrapper could not tell a working alignment from a
    no-op. Asking for half the positions alt-major makes at least one genuinely
    swapped row a requirement of the run, and the counts must still add up to
    every input row.
    """
    config = SimulateCohortConfig(
        trees_path=str(trees_path),
        output_path=str(tmp_path / "swapped.roar"),
        policy=PlanPolicy(alt_major_fraction=0.9, alt_major_seed=7),
        reference_fasta=str(tmp_path / "ref.fasta"),
    )

    result = simulate_cohort_to_roar(config)

    alignment = result.ingest.alignment
    assert alignment is not None
    assert alignment.kept_by_status.get("Swapped", 0) > 0
    assert alignment.total_kept + alignment.total_skipped == alignment.total_input
    assert alignment.total_kept == result.ingest.rows_written
    assert result.reference is not None
    assert result.reference.tally.alt_major_positions > 0


def test_the_extension_reports_its_own_step_timings(
    trees_path: Path, tmp_path: Path
) -> None:
    """Timings come from ``std::time::Instant`` inside Rust, not from a clock around
    the call, so they exclude the JSON round trip and the GIL handover.
    That is the whole reason they are reported at all, and it means the sum of the
    steps is below the total rather than equal to it -- steps nest.
    """
    config = SimulateCohortConfig(
        trees_path=str(trees_path),
        output_path=str(tmp_path / "timed.roar"),
    )

    result = simulate_cohort_to_roar(config)

    steps = {timing.step for timing in result.timings.steps}
    assert {"load_trees", "plan"} <= steps
    assert result.timings.seconds_for("load_trees") is not None
    assert result.total_seconds > 0.0
    assert result.reference is None, "no reference_fasta means no reference pass"
    assert result.missingness is None, "no missingness step means no mask pass"
    assert result.dataset_path == result.ingest.output_path
