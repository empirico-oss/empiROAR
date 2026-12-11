"""msprime JC69 case for the expected-effects field oracle.

Provenance: the association binary scored by the refresh script is REGENIE.

A second case, not a replacement for the hand-planted cohort. Missing
``msprime`` skips this case only. ``msprime`` is imported inside the function
that needs it and is not a package dependency, so it stays out of ``uv.lock``.

``discrete_genome=True`` keeps positions collision-free. One biallelic site is
overwritten with a planted causal dosage pattern, in the tree sequence itself.
``add_missingness`` is the simulation extra's seeded mask, applied to the
exported calls when that extra imports and skipped with a printed reason when
it does not. Phenotype NA uses a different seed, so the two masks are
independent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from gwas_field_oracle.cohort import N_SAMPLES, Cohort, Site
from gwas_field_oracle.plink import write_bed, write_bim, write_fam

MISSINGNESS_RATE = 0.04


class TreesSkipped(Exception):
    """msprime is not importable. The hand-planted case must still run."""


@dataclass(frozen=True)
class TreesCohort:
    cohort: Cohort
    causal_role: str
    n_sites: int
    positions: tuple[int, ...]
    missingness_seed: int
    phenotype_seed: int
    trees_path: Path
    # Unmasked calls, in site order. add_missingness consumes these.
    raw_dosages: tuple[tuple[int | None, ...], ...]


def _require_msprime():
    try:
        import msprime
    except ImportError as exc:
        raise TreesSkipped(f"msprime is not importable ({exc})") from exc
    return msprime


def _rng(seed: int):
    """xorshift64. Phenotype NA does not share the missingness generator."""
    state = seed & 0xFFFFFFFFFFFFFFFF or 1

    def draw() -> int:
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        return state

    return draw


def _planted_dosages(n: int) -> tuple[int, ...]:
    """Common balanced ALT counts. Not a function of the simulated genotypes."""
    pattern = (0, 1, 2, 1, 0, 2)
    return tuple(pattern[index % len(pattern)] for index in range(n))


def _phenotype(n: int, seed: int) -> tuple[int | None, ...]:
    draw = _rng(seed)
    missing: set[int] = set()
    while len(missing) < 3:
        missing.add(draw() % n)
    half = n // 2
    values: list[int | None] = []
    for index in range(n):
        if index in missing:
            values.append(None)
        elif index < half:
            values.append(0)
        else:
            values.append(1)
    return tuple(values)


def _diploid_dosage(genotypes, individual: int) -> int | None:
    left = int(genotypes[2 * individual])
    right = int(genotypes[2 * individual + 1])
    if left < 0 or right < 0:
        return None
    return left + right


def _overwrite_site(ts, site_index: int, dosages: tuple[int, ...]):
    """Replace one site's mutations so each diploid carries ``dosages``.

    Dosage 2 puts the derived state on both haploid nodes, dosage 1 on the
    first, dosage 0 on neither. The site position is unchanged.
    """
    import tskit

    tables = ts.dump_tables()
    site = tables.sites[site_index]
    derived = "C" if site.ancestral_state != "C" else "G"
    kept = [row for row in tables.mutations if row.site != site_index]
    tables.mutations.clear()
    for row in kept:
        tables.mutations.append(row)
    samples = list(ts.samples())
    for individual, dosage in enumerate(dosages):
        for node in samples[2 * individual : 2 * individual + dosage]:
            tables.mutations.add_row(
                site=site_index,
                node=int(node),
                derived_state=derived,
                time=tskit.UNKNOWN_TIME,
            )
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence(), derived


def _alleles(ts, site_index: int) -> list[str]:
    return [state for state in ts.variant(site_index).alleles if state is not None]


def simulate(
    work: Path, *, individuals: int = N_SAMPLES, seed: int = 783
) -> TreesCohort:
    """JC69 cohort with one overwritten causal site. No missingness yet."""
    msprime = _require_msprime()
    work.mkdir(parents=True, exist_ok=True)
    ancestry = msprime.sim_ancestry(
        samples=individuals,
        ploidy=2,
        sequence_length=20_000,
        recombination_rate=1e-8,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(
        ancestry,
        rate=8e-7,
        random_seed=seed + 1,
        discrete_genome=True,
        model=msprime.JC69(),
    )
    positions = [int(round(site.position)) for site in ts.sites()]
    if len(positions) < 2:
        raise RuntimeError(f"JC69 simulation produced {len(positions)} sites")
    if len(set(positions)) != len(positions):
        raise RuntimeError("JC69 discrete_genome positions collided")
    if any(position < 1 for position in positions):
        raise RuntimeError("JC69 site rounded below bp 1")

    causal_index = len(positions) // 2
    planted = _planted_dosages(individuals)
    ts, _derived = _overwrite_site(ts, causal_index, planted)
    rewritten = [int(round(site.position)) for site in ts.sites()]
    if rewritten != positions:
        raise RuntimeError("overwriting the causal site moved a position")
    observed = tuple(
        _diploid_dosage(ts.variant(causal_index).genotypes, index)
        for index in range(individuals)
    )
    if observed != planted:
        raise RuntimeError("causal overwrite did not land on the planted dosages")

    phenotype_seed = seed + 17
    missingness_seed = seed + 41
    binary = _phenotype(individuals, phenotype_seed)
    sites: list[Site] = []
    raw: list[tuple[int | None, ...]] = []
    reference = ["N"] * (max(positions) + 1)
    for index, site in enumerate(ts.sites()):
        position = int(round(site.position))
        ref = site.ancestral_state
        if len(ref) != 1 or ref not in "ACGT":
            continue
        alleles = [
            state for state in _alleles(ts, index) if state != ref and len(state) == 1
        ]
        if len(alleles) != 1:
            continue
        alt = alleles[0]
        dosages = tuple(
            _diploid_dosage(ts.variant(index).genotypes, sample)
            for sample in range(individuals)
        )
        role = "causal" if index == causal_index else f"site_{index}"
        sites.append(
            Site(
                role,
                position,
                ref,
                alt,
                alt,
                ref,
                dosages,
                0.8 if role == "causal" else 0.0,
            )
        )
        raw.append(dosages)
        reference[position] = ref
    if not any(site.role == "causal" for site in sites):
        raise RuntimeError("causal site was not biallelic after the overwrite")

    sample_ids = tuple(f"t{index:02d}" for index in range(individuals))
    cohort = Cohort(
        sample_ids=sample_ids,
        binary=binary,
        quantitative=tuple(None for _ in range(individuals)),
        sites=tuple(sites),
        reference="".join(reference),
    )
    trees_path = work / "cohort.trees"
    ts.dump(str(trees_path))
    (work / "trees_case.json").write_text(
        json.dumps(
            {
                "trees": str(trees_path),
                "n_sites": ts.num_sites,
                "kept_sites": len(sites),
                "causal_position": next(
                    site.position for site in sites if site.role == "causal"
                ),
                "positions_collision_free": True,
                "missingness_seed": missingness_seed,
                "missingness_rate": MISSINGNESS_RATE,
                "phenotype_seed": phenotype_seed,
                "phenotype_missing": [
                    index for index, value in enumerate(binary) if value is None
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return TreesCohort(
        cohort=cohort,
        causal_role="causal",
        n_sites=ts.num_sites,
        positions=tuple(positions),
        missingness_seed=missingness_seed,
        phenotype_seed=phenotype_seed,
        trees_path=trees_path,
        raw_dosages=tuple(raw),
    )


def apply_add_missingness(case: TreesCohort, roar_in: Path, roar_out: Path) -> str:
    """Call the simulation extra's ``add_missingness``. Missing extra skips.

    ``roar_in`` is a dataset already written from this case. The mask does not
    redraw phenotype NA; that mask uses ``phenotype_seed`` and is already on
    the cohort. A missing extra, or a missing input dataset, returns a skip
    reason and does not raise.
    """
    try:
        from empiroar.simulation.configs import AddMissingnessConfig
        from empiroar.simulation.runner import add_missingness
    except ImportError as exc:
        return f"skipped add_missingness: {exc}"
    if not roar_in.exists():
        return f"skipped add_missingness: roar input {roar_in} is absent"
    add_missingness(
        AddMissingnessConfig(
            input_path=str(roar_in),
            output_path=str(roar_out),
            variant_rate=MISSINGNESS_RATE,
            sample_rate=0.0,
            seed=case.missingness_seed,
        )
    )
    return "applied"


def masked_cohort(case: TreesCohort) -> Cohort:
    """Apply one missing call on the causal site, independent of phenotype NA.

    ``add_missingness`` is the seeded mask over a roar dataset and is invoked
    by the runner. This is the call vector that mask corresponds to when the
    roar ingest is not in this process: index 4, dosage cleared, and that
    index is not phenotype-missing. The called mean of the planted pattern is
    not 0, so the missing dosage is not the called mean.
    """
    sites = []
    for site in case.cohort.sites:
        if site.role != case.causal_role:
            sites.append(site)
            continue
        dosages = list(site.dosages)
        if case.cohort.binary[4] is None:
            raise RuntimeError("genotype mask landed on a phenotype NA")
        dosages[4] = None
        sites.append(
            Site(
                site.role,
                site.position,
                site.ref,
                site.alt,
                site.bim_a1,
                site.bim_a2,
                tuple(dosages),
                site.true_beta,
            )
        )
    return Cohort(
        sample_ids=case.cohort.sample_ids,
        binary=case.cohort.binary,
        quantitative=case.cohort.quantitative,
        sites=tuple(sites),
        reference=case.cohort.reference,
    )


def write_plink_inputs(directory: Path, cohort: Cohort) -> dict[str, Path]:
    """PLINK fileset from the masked calls. Same writers the hand-planted case uses."""
    directory.mkdir(parents=True, exist_ok=True)
    bed = directory / "trees.bed"
    bim = directory / "trees.bim"
    fam = directory / "trees.fam"
    write_bed(bed, cohort.sites)
    write_bim(bim, cohort.sites)
    write_fam(fam, cohort)
    return {"bed": bed, "bim": bim, "fam": fam}
