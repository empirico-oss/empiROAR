"""The missingness planter names every required role and leaves the source matrix alone."""

from __future__ import annotations

from plant import GenotypeMatrix, plant
from missingness_plant import (
    BINARY_CALLED_FLOOR,
    CALLED_GENOTYPE_FLOOR,
    MISSINGNESS_N_SAMPLES,
    PHENOTYPE_RATES,
    WGR_COMPARED_TRAITS,
    plant_genotype_missingness,
    plant_phenotype_masks,
)


def _matrix() -> GenotypeMatrix:
    """Two chromosomes, one causal site, and enough background sites to host every role."""
    n = 200
    sample_ids = tuple(f"s{index:04d}" for index in range(n))
    chroms = []
    positions = []
    dosages = []
    for site in range(16):
        chroms.append("chr1" if site < 8 else "chr2")
        positions.append(1000 + site)
        row = []
        for sample in range(n):
            # Site 4 has MAC 10: five heterozygotes, the rest reference.
            if site == 4 and sample < 5:
                row.append(1)
            elif site == 4:
                row.append(0)
            else:
                row.append((sample + site) % 3)
        dosages.append(tuple(row))
    roles = tuple("causal" if site == 0 else "background" for site in range(16))
    return GenotypeMatrix(
        sample_ids=sample_ids,
        chroms=tuple(chroms),
        positions=tuple(positions),
        refs=tuple("A" for _ in range(16)),
        alts=tuple("C" for _ in range(16)),
        dosages=tuple(dosages),
        roles=roles,
        reference_swapped=tuple(False for _ in range(16)),
        causal_index=0,
    )


def test_planted_roles_cover_both_chromosomes_and_the_named_edges() -> None:
    matrix = _matrix()
    before = matrix.dosages
    cohort = plant(matrix, noise_scale=0.0)
    masked, manifest = plant_genotype_missingness(matrix, case_labels=cohort.binary)

    assert matrix.dosages == before
    roles = set(masked.roles)
    for role in (
        "spread",
        "heavy",
        "rare",
        "differential_cases",
        "differential_controls",
        "called_monomorphic",
        "cases_all_missing",
        "half_cohort",
        "causal",
    ):
        assert role in roles
    assert manifest["n_sites_with_missing"] >= 8
    assert {site["chrom"] for site in manifest["sites"]} == {"chr1", "chr2"}

    by_role = {site["role"]: site for site in manifest["sites"]}
    assert by_role["called_monomorphic"]["called_alt_copies"] == 0
    assert by_role["cases_all_missing"]["missing_in_cases"] == cohort.case_count
    assert by_role["half_cohort"]["missing_in_first_half"] == 0
    assert by_role["causal"]["n_missing"] > 0
    assert by_role["rare"]["called_mac"] >= 5

    masks = plant_phenotype_masks(
        matrix.n_samples,
        causal_missing=set(by_role["causal"]["missing_samples"]),
        causal_variant_id=manifest["causal_variant_id"],
    )
    assert set(masks.missing) == set(PHENOTYPE_RATES)
    assert masks.correlated_trait == "bt2"
    assert set(masks.missing["bt2"]) & set(by_role["causal"]["missing_samples"])
    # The hand matrix is already under the leave-one-out switch. The
    # correlation adds causal misses only up to the trait's own draw.
    assert matrix.n_samples < BINARY_CALLED_FLOOR
    assert set(masks.missing["bt2"]) & set(by_role["causal"]["missing_samples"])


def test_binary_mask_on_a_large_cohort_stays_above_the_leave_one_out_switch() -> None:
    """A 25,000-sample cohort must not land on the 5,000-called boundary.

    REGENIE switches a binary step 1 to leave-one-out below 5,000 called
    samples. The correlated mask adds causal genotype misses without
    dropping the trait below that line.
    """
    n_samples = MISSINGNESS_N_SAMPLES
    causal_missing = set(range(6000))
    masks = plant_phenotype_masks(
        n_samples,
        causal_missing=causal_missing,
        causal_variant_id="chr1:1:A:C",
    )
    for trait in (*WGR_COMPARED_TRAITS, "bt2"):
        called = n_samples - len(masks.missing[trait])
        assert called > BINARY_CALLED_FLOOR, f"{trait} called {called}"
    # The own draw stays, and added misses are causal genotype misses.
    assert masks.missing["bt2"] & causal_missing
    assert len(masks.missing["bt2"] - causal_missing) > 0


def test_genotype_mask_on_a_large_cohort_keeps_called_genotypes_above_the_floor() -> (
    None
):
    """Every site on the 25,000-sample cohort keeps more than 5,000 called genotypes.

    A 30% mask on 5,200 samples drops a site under REGENIE's 5-fold default.
    The cap is what stops that on the missingness snapshot. The 200-sample
    hand matrix is below the floor, so this is the path that exercises it.
    """
    n = MISSINGNESS_N_SAMPLES
    sample_ids = tuple(f"s{index:04d}" for index in range(n))
    matrix = GenotypeMatrix(
        sample_ids=sample_ids,
        chroms=tuple("chr1" if site < 8 else "chr2" for site in range(16)),
        positions=tuple(1000 * (site + 1) for site in range(16)),
        refs=tuple("A" for _ in range(16)),
        alts=tuple("C" for _ in range(16)),
        dosages=tuple(
            tuple(
                1
                if site == 7 and sample < 40
                else (1 if (site + sample) % 5 == 0 else 0)
                for sample in range(n)
            )
            for site in range(16)
        ),
        roles=tuple("causal" if site == 4 else "background" for site in range(16)),
        reference_swapped=tuple(False for _ in range(16)),
        causal_index=4,
    )
    cohort = plant(matrix, noise_scale=0.0)
    masked, manifest = plant_genotype_missingness(matrix, case_labels=cohort.binary)
    for row in masked.dosages:
        called = sum(dosage is not None for dosage in row)
        assert called > CALLED_GENOTYPE_FLOOR, f"called {called}"
    assert manifest["n_sites_with_missing"] >= 8
