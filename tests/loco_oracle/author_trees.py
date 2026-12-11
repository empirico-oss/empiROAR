"""Author the checked-in ``.trees`` fixture.

msprime is imported only in this file. It is not a package dependency and it
is not added to ``uv.lock``. A missing import exits non-zero. CI does not run
this script; it reads ``fixtures/cohort.trees``.

The tree is two chromosomes of a collision-free JC69 cohort, 5,200 diploids,
about 20 biallelic sites. One site is overwritten so the causal ALT dosage is
a balanced 0/1/2 pattern rather than whatever the coalescent drew. Missingness
and the reference swap are not written into the tree: the simulation extra
applies both when ``genotype_source.py`` refreshes the ROAR dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from constants import (
    CHROMS,
    FIXTURE_TREES_NAME,
    N_SAMPLES,
    TARGET_VARIANTS,
    TREES_SEED,
)

# Two contigs laid end to end. The split is a ChromSpec, not two files.
CHROM_SPAN = 50_000
SEQUENCE_LENGTH = CHROM_SPAN * len(CHROMS)
# 5,200 diploids over 100 kb at the human rate produce well under one site.
# This rate lands a few dozen discrete JC69 sites; the author then keeps
# TARGET_VARIANTS of the biallelic ones, split across the two chromosomes.
MUTATION_RATE = 2.5e-8
RECOMBINATION_RATE = 1e-8
POPULATION_SIZE = 10_000

HERE = Path(__file__).resolve().parent
DEFAULT_TREES = HERE / "fixtures" / FIXTURE_TREES_NAME


class AuthorFailed(RuntimeError):
    """The tree could not be written. The refresh must exit non-zero."""


def _require_msprime():
    try:
        import msprime
    except ImportError as exc:
        raise AuthorFailed(
            "msprime is not importable. Install it in the process that refreshes "
            "the tree (pip install msprime). Do not add it to uv.lock. "
            f"Import error: {exc}"
        ) from exc
    return msprime


def _diploid_dosage(genotypes, individual: int) -> int | None:
    left = int(genotypes[2 * individual])
    right = int(genotypes[2 * individual + 1])
    if left < 0 or right < 0:
        return None
    return left + right


def _planted_causal(n: int) -> tuple[int, ...]:
    """Balanced ALT counts. Not a function of the simulated genotypes."""
    pattern = (0, 1, 2, 1, 0, 2, 0, 1)
    return tuple(pattern[index % len(pattern)] for index in range(n))


def _keep_sites(ts, keep: list[int]):
    """Drop every site that is not in ``keep``. Order is the kept site order."""
    import tskit

    tables = ts.dump_tables()
    kept_sites = list(tables.sites)
    kept_mutations = list(tables.mutations)
    tables.sites.clear()
    tables.mutations.clear()
    remap = {old: new for new, old in enumerate(keep)}
    for old in keep:
        tables.sites.append(kept_sites[old])
    for row in kept_mutations:
        new_site = remap.get(row.site)
        if new_site is None:
            continue
        tables.mutations.append(row.replace(site=new_site, parent=tskit.NULL))
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def _overwrite_site(ts, site_index: int, dosages: tuple[int, ...]):
    """Replace one site's mutations so each diploid carries ``dosages``.

    Dosage 2 puts the derived state on both haploid nodes, dosage 1 on the
    lower node id, dosage 0 on neither. The site position is unchanged.
    """
    import tskit

    tables = ts.dump_tables()
    site = tables.sites[site_index]
    derived = "C" if site.ancestral_state != "C" else "G"
    kept = [row for row in tables.mutations if row.site != site_index]
    tables.mutations.clear()
    for row in kept:
        # The copied parent id refers to the pre-clear table. Recompute it
        # after the new rows are appended; leaving it makes sort refuse a
        # mutation whose parent is itself.
        tables.mutations.append(row.replace(parent=tskit.NULL))
    samples = sorted(int(node) for node in ts.samples())
    for individual, dosage in enumerate(dosages):
        pair = samples[2 * individual : 2 * individual + 2]
        for node in pair[:dosage]:
            tables.mutations.add_row(
                site=site_index,
                node=int(node),
                derived_state=derived,
                time=tskit.UNKNOWN_TIME,
            )
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def _variants(ts) -> list:
    """tskit 1.0 dropped ``TreeSequence.variant(index)``. ``variants()`` remains."""
    variant = getattr(ts, "variant", None)
    if variant is not None:
        return [variant(index) for index in range(ts.num_sites)]
    return list(ts.variants())


def _biallelic_indices(ts, variants: list) -> list[int]:
    keep: list[int] = []
    for index, site in enumerate(ts.sites()):
        ancestral = site.ancestral_state
        if len(ancestral) != 1 or ancestral not in "ACGT":
            continue
        alleles = [
            state
            for state in variants[index].alleles
            if state is not None
            and state != ancestral
            and len(state) == 1
            and state in "ACGT"
        ]
        if len(alleles) == 1:
            keep.append(index)
    return keep


def causal_position(path: Path) -> int:
    """Position of the overwritten causal site. The author prints it; the
    fixture also stores it beside the tree so the dosage reader can name the
    site after missingness has punched holes in the planted pattern.
    """
    sidecar = path.with_name(path.name + ".causal_pos")
    if not sidecar.is_file():
        raise AuthorFailed(f"causal position sidecar missing: {sidecar}")
    return int(sidecar.read_text(encoding="utf-8").strip())


def author(path: Path, *, seed: int = TREES_SEED, n_samples: int = N_SAMPLES) -> Path:
    """Write a two-chromosome JC69 tree sequence. Raises if msprime is absent.

    ``n_samples`` defaults to the shared LOCO cohort. The missingness snapshot
    authors its own tree at 25,000 so a site can be 30% missing and still have
    more than 5,000 called genotypes. That tree is not ``fixtures/cohort.trees``.
    """
    msprime = _require_msprime()
    path.parent.mkdir(parents=True, exist_ok=True)
    ancestry = msprime.sim_ancestry(
        samples=n_samples,
        ploidy=2,
        sequence_length=SEQUENCE_LENGTH,
        recombination_rate=RECOMBINATION_RATE,
        population_size=POPULATION_SIZE,
        random_seed=seed,
        discrete_genome=True,
    )
    mutated = msprime.sim_mutations(
        ancestry,
        rate=MUTATION_RATE,
        random_seed=seed + 1,
        discrete_genome=True,
        model=msprime.JC69(),
    )
    positions = [round(site.position) for site in mutated.sites()]
    # A site that rounds to bp 0 cannot be a PLINK position. Drop it. The
    # 5,200-sample draw does not produce one; the 25,000-sample draw can.
    keep_positions = [
        index for index, position in enumerate(positions) if position >= 1
    ]
    if len(keep_positions) != len(positions):
        mutated = _keep_sites(mutated, keep_positions)
        positions = [round(site.position) for site in mutated.sites()]
    if any(position < 1 for position in positions):
        raise AuthorFailed(f"a site rounded below bp 1: {positions}")
    if len(set(positions)) != len(positions):
        raise AuthorFailed("discrete_genome positions collided; refusing the fixture")
    variants = _variants(mutated)
    biallelic = _biallelic_indices(mutated, variants)
    if len(biallelic) < TARGET_VARIANTS - 6:
        raise AuthorFailed(
            f"JC69 produced {len(biallelic)} biallelic sites, wanted about {TARGET_VARIANTS}"
        )
    per_chrom = {chrom: 0 for chrom in CHROMS}
    for index in biallelic:
        position = positions[index]
        chrom = CHROMS[0] if position < CHROM_SPAN else CHROMS[1]
        per_chrom[chrom] += 1
    short = [chrom for chrom, count in per_chrom.items() if count < 12]
    if short:
        raise AuthorFailed(
            f"chromosome(s) {short} have fewer than 12 biallelic sites: {per_chrom}. "
            "Raise MUTATION_RATE; do not check in a cohort with no block boundary."
        )

    # Ten biallelic sites per chromosome, evenly spaced. Ten is BLOCK_SIZE,
    # and the kept count must exceed it, so each chromosome keeps 12 when
    # the draw allows and never fewer than 11.
    per_chrom_keep = 12
    chr1 = [index for index in biallelic if positions[index] < CHROM_SPAN]
    chr2 = [index for index in biallelic if positions[index] >= CHROM_SPAN]
    chosen: list[int] = []
    for pool in (chr1, chr2):
        if len(pool) < per_chrom_keep:
            raise AuthorFailed(f"need {per_chrom_keep} sites, pool has {len(pool)}")
        step = len(pool) / per_chrom_keep
        chosen.extend(pool[int(index * step)] for index in range(per_chrom_keep))
    chosen = sorted(set(chosen))
    if len(chosen) != 2 * per_chrom_keep:
        raise AuthorFailed(f"site subset collapsed to {len(chosen)} sites")
    thinned = _keep_sites(mutated, chosen)
    # Causal site is the median kept site on chromosome 1.
    causal = per_chrom_keep // 2
    planted = _planted_causal(n_samples)
    rewritten = _overwrite_site(thinned, causal, planted)
    causal_variant = _variants(rewritten)[causal]
    observed = tuple(
        _diploid_dosage(causal_variant.genotypes, index) for index in range(n_samples)
    )
    if observed != planted:
        raise AuthorFailed("causal overwrite did not land on the planted dosages")
    rewritten.dump(str(path))
    causal_pos = round(rewritten.site(causal).position)
    path.with_name(path.name + ".causal_pos").write_text(
        f"{causal_pos}\n", encoding="utf-8"
    )
    print(
        f"wrote {path} individuals={rewritten.num_individuals} "
        f"sites={rewritten.num_sites} drawn_biallelic={len(biallelic)} "
        f"kept={rewritten.num_sites} per_chrom_drawn={per_chrom} causal_site={causal}"
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_TREES)
    parser.add_argument("--seed", type=int, default=TREES_SEED)
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    args = parser.parse_args(argv)
    try:
        author(args.out, seed=args.seed, n_samples=args.samples)
    except AuthorFailed as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
