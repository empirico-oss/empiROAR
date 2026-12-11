"""Building the `.trees` fixtures, and proving each family is safe to compare.

# The position policy, and the two families it forces

tskit site positions are `f64`. empiroar's trees reader projects them with
`round`, and when two sites land on the same base pair it bumps the later one to
the next free bp (`crates/empiroar-trees/src/plan/positions.rs`). That rule
is order-dependent, and `tskit.TreeSequence.write_vcf`'s `position_transform` is
a pure function of the position array, so the VCF side cannot reproduce it.

That leaves two fixture families, and a fixture belongs to exactly one:

* **collision-free**, where rounding is *injective* so the bump never fires and
  the two paths agree on positions by construction. `discrete_genome=True` gives
  that for free -- msprime places every site on an integer and collapses
  repeated draws onto one site -- but a fixture that silently collided would
  make the oracle line up the wrong rows and pass anyway, so
  :func:`assert_positions_are_injective` recomputes the projection and raises.
* **collision-heavy**, where `discrete_genome=False` puts sites on fractional
  positions and many round onto an occupied bp. The bump rule is then the thing
  under test, the two sides' position columns genuinely differ, and the
  comparison is keyed on site order instead. A fixture that stopped colliding
  would degrade into a slower copy of the first family, so
  :func:`assert_positions_collide` raises on one that does not.

Both families are validated by :func:`assert_sites_are_comparable` first, which
covers the ways a fixture stops testing what it claims to whichever family it is
in.

# Why a nucleotide mutation model

A binary mutation model -- `msprime.BinaryMutationModel`, and what the legacy
`msprime.mutate` gives by default -- produces the allele states `"0"` and
`"1"`. Such a site has no reference base, so the two sides cannot agree about
it: empiroar's `AlleleLabelling::RelabelNonNucleotide` rewrites the states onto
`A`/`C`/`G`/`T`, while `write_vcf` emits `0` and `1` verbatim, and the
disagreement about REF and ALT would have nothing to do with genotypes.
`msprime.JC69()` produces nucleotide states directly. It is named explicitly
rather than left to `sim_mutations`' own default -- which is the same model --
because it is a fixture invariant here, not a convenience, and
:func:`assert_sites_are_comparable` refuses a fixture that ever produced another
kind of state, so neither side is ever asked to invent a label.

The ingest takes empiroar's default, `AlleleLabelling::RequireNucleotide`, which
refuses a non-nucleotide state rather than relabelling it. The check here is
still not redundant: it fails while the fixture is being *built*, naming the
mutation model, instead of surfacing as an ingest failure one layer down.

# Reversions, and the one site shape neither side can be compared over

A mutation whose derived state equals its site's ancestral state is a
*reversion*: it returns a lineage to the REF rather than naming a new allele.
tskit reuses allele index 0 for such a state, so `variant.alleles` never lists
it and `write_vcf` calls the haplotypes below it `0`. empiroar's trees reader
agrees -- it plans no row for a reversion and the decode's last-write-wins rule
leaves those haplotypes off the row of the mutation the reversion undid -- so a
reverting site is an ordinary comparable site, and `reverting_mutations` is the
case built to reach one.

A site that reverts *in full* is the exception, and it is excluded rather than
handled. Both paths are right about it and they still cannot be compared: the
trees reader drops it, because nothing segregates there, while tskit writes it
as a legal-but-monomorphic `ALT=.` record that `convert --from vcf` refuses
outright ("ALT is empty, so there is no alternate allele to store"). The
reference side of this oracle therefore cannot be built at all over such a
fixture, so :func:`assert_sites_are_comparable` refuses one at build time and
names why. The zero-row site is covered by `crates/empiroar-trees`'s own tests
(`reverting_mutation_cohort`), which have no VCF in the loop.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import msprime
import numpy as np
import tskit

# `DEFAULT_SAMPLE_ID_PREFIX` and `SAMPLE_ID_MIN_DIGITS` in
# `crates/empiroar-trees/src/plan/ploidy.rs`.
SAMPLE_ID_PREFIX = "tsk_"
SAMPLE_ID_DIGITS = 6

# `planning::DEFAULT_CHROM`, which the trees reader canonicalises to.
CHROM = "chr1"

# `crates/empiroar-trees/src/plan/positions.rs`: bp 0 is not addressable, so
# a site below this would be clamped on the trees side and left alone on the VCF
# side. No fixture is allowed to place one.
MIN_BP = 1

# The states `is_nucleotide_state` in `crates/empiroar-trees/src/plan/policy.rs`
# passes through untouched. Anything else is refused by the reader's default
# policy, and relabelled only under the opt-in `--trees-allele-labelling
# relabel-non-nucleotide`, which no case here passes.
NUCLEOTIDES = frozenset("ACGT")


@dataclass(frozen=True)
class SiteRows:
    """One site's contribution to a dataset: where it rounds to, and its rows.

    The `(ref, alt)` pairs are sorted rather than left in the site's own order,
    because the two paths order a multiallelic site's ALTs differently -- the
    trees reader by derived-state bytes, the VCF path by the ALT column -- and
    that permutation carries no meaning.
    """

    rounded_position: int
    alleles: tuple[tuple[str, str], ...]
    #: Individuals tskit reports as isolated *at this site*, from
    #: `variant.genotypes < 0`. Per site rather than per fixture: an ancestry gap
    #: over part of the coordinate space isolates a sample at some sites and not
    #: others, and a unioned expectation would pass a reader that spread one
    #: site's missingness across the chromosome.
    isolated_columns: frozenset[int] = frozenset()
    #: Mutations here whose derived state is the site's ancestral state. tskit
    #: reuses allele index 0 for such a state, so a reversion is invisible in
    #: :attr:`alleles` by construction -- which is the point, and also why a
    #: case that means to exercise one has to count the mutations to find out.
    reverting_mutations: int = 0


@dataclass(frozen=True)
class Fixture:
    """A written `.trees` file plus everything the checks need to know about it."""

    trees_path: str
    #: Column-ordered sample ids, as the trees reader generates them.
    sample_ids: list[str]
    #: The site table's rows, in site order. Derived from tskit's own allele
    #: lists, not from either ingest path.
    sites: tuple[SiteRows, ...]

    @property
    def isolated_columns(self) -> frozenset[int]:
        """Every individual tskit calls isolated anywhere in this fixture.

        A union over :attr:`sites`, and only used to assert that a fixture named
        for isolation actually contains one. The per-site sets are what the
        comparison checks against.
        """
        return frozenset().union(*(site.isolated_columns for site in self.sites))

    @property
    def reverting_sites(self) -> int:
        """Sites carrying at least one mutation back to the ancestral state.

        Reported per case rather than only asserted, on the same terms as
        :attr:`colliding_sites`: a fixture that merely reverts *less* is then visible instead of silent.
        """
        return sum(1 for site in self.sites if site.reverting_mutations)

    @property
    def positions(self) -> list[int]:
        """Base pairs `round` gives the sites, in site order.

        What the trees reader emits only in the collision-free family: a
        colliding site is bumped past the value here.
        """
        return [site.rounded_position for site in self.sites]

    @property
    def expected_keys(self) -> set[tuple[str, int, str, str]]:
        """`(chrom, pos, ref, alt)` rows the site table implies, ignoring order.

        Only meaningful where rounding is injective; a colliding fixture has
        sites the key collapses together, which is why that family compares
        :attr:`sites` in order instead.
        """
        return {
            (CHROM, site.rounded_position, ref, alt)
            for site in self.sites
            for ref, alt in site.alleles
        }

    @property
    def row_count(self) -> int:
        return sum(len(site.alleles) for site in self.sites)

    @property
    def colliding_sites(self) -> int:
        """Sites whose rounded bp an earlier site already took.

        A lower bound on how often the reader's bump rule fires rather than the
        count itself: a bumped site can push a later, non-colliding one off its
        own bp too. Read as "this fixture reaches the rule at all".
        """
        positions = self.positions
        return len(positions) - len(set(positions))


def sample_ids_for(individual_count: int) -> list[str]:
    return [
        f"{SAMPLE_ID_PREFIX}{index:0{SAMPLE_ID_DIGITS}d}"
        for index in range(individual_count)
    ]


def assert_sites_are_comparable(ts: tskit.TreeSequence) -> None:
    """Fail loudly unless this tree sequence is safe to compare in either family.

    Three ways a fixture quietly stops testing what it claims to, none of them
    about collisions: a position that rounds below 1 (the trees side clamps and
    `write_vcf` refuses), a site that implies no ROAR row, and an allele state
    that is not a single nucleotide (which the trees reader refuses under its
    default policy, and would relabel under the other, while `write_vcf` emits
    verbatim either way — so the two sides could never agree about REF and ALT).
    """
    positions = np.array([site.position for site in ts.sites()], dtype=np.float64)
    if positions.size == 0:
        raise AssertionError("fixture has no sites, so it would compare nothing")

    rounded = np.round(positions).astype(np.int64)
    if rounded.min() < MIN_BP:
        offenders = positions[rounded < MIN_BP]
        raise AssertionError(
            f"{offenders.size} site(s) round below bp {MIN_BP} (first at {offenders[0]}); "
            "the trees reader clamps those to bp 1 and write_vcf refuses to write bp 0 at "
            "all, so this fixture is not comparable in either family"
        )

    # Sites implying no row, whether because they carry no mutation or because
    # every mutation they carry reverts to the ancestral state. Both paths are
    # right to emit nothing, and neither family can be built over one anyway:
    # tskit writes an `ALT=.` record that `convert --from vcf` refuses outright,
    # so the reference side of the comparison never exists. See the module
    # docstring; the zero-row site itself is covered in `crates/empiroar-trees`.
    rowless = [
        int(variant.site.id) for variant in ts.variants() if not _alts_of(variant)
    ]
    if rowless:
        raise AssertionError(
            f"sites {rowless[:3]} imply no ROAR row — they carry no mutation, or every "
            "mutation they carry reverts to the ancestral state. The trees reader drops "
            "such a site, but tskit writes it as a monomorphic `ALT=.` record that "
            "`convert --from vcf` refuses, so no reference dataset can be built to "
            "compare against"
        )

    for variant in ts.variants():
        for state in variant.alleles:
            if state is not None and state not in NUCLEOTIDES:
                raise AssertionError(
                    f"the site at {variant.site.position} carries allele state {state!r}, "
                    "which is not a single nucleotide; the trees reader's default labelling "
                    "policy would rewrite the whole site onto A/C/G/T and write_vcf would "
                    "not, so the two sides would disagree about REF and ALT"
                )


def assert_positions_are_injective(ts: tskit.TreeSequence) -> None:
    """Refuse a fixture whose sites share a rounded base pair.

    The collision-free family's whole premise: with no collision the bump rule
    never fires, so both paths put a site on the same bp and the rows can be
    compared by position.
    """
    rounded = np.round(
        np.array([site.position for site in ts.sites()], dtype=np.float64)
    ).astype(np.int64)
    unique, counts = np.unique(rounded, return_counts=True)
    if unique.size != rounded.size:
        collided = unique[counts > 1][:3].tolist()
        raise AssertionError(
            f"{rounded.size - unique.size} site(s) share a rounded base pair (first at "
            f"{collided}); the trees reader would bump them and position_transform cannot, "
            "so this fixture must not be used in the collision-free family"
        )


def assert_positions_collide(ts: tskit.TreeSequence) -> None:
    """Refuse a fixture whose sites do *not* share a rounded base pair.

    The mirror of :func:`assert_positions_are_injective`, and the reason the
    collision-heavy family cannot silently become a second, slower copy of the
    collision-free one: a fixture that stopped colliding would still pass every
    check below while exercising none of the bump rule.
    """
    rounded = np.round(
        np.array([site.position for site in ts.sites()], dtype=np.float64)
    ).astype(np.int64)
    if np.unique(rounded).size == rounded.size:
        raise AssertionError(
            f"none of the {rounded.size} site(s) share a rounded base pair, so the bump rule "
            "never fires and this fixture tests nothing the collision-free family does not"
        )


def _alts_of(variant: tskit.Variant) -> list[str]:
    """The derived states this site actually segregates, in tskit's own order.

    `alleles[0]` is the ancestral state. The `!= ref` filter is not defensive
    padding: tskit reuses index 0 for a derived state equal to the ancestral
    one, so it can never appear later in the list — but a *reversion* is exactly
    that state, and writing the filter is what says so in one place.
    """
    return [
        state
        for state in variant.alleles[1:]
        if state is not None and state != variant.alleles[0]
    ]


def sites_of(ts: tskit.TreeSequence) -> tuple[SiteRows, ...]:
    """The rows a site table implies, read from tskit's own allele lists.

    A third opinion, independent of both ingest paths: `variant.alleles[0]` is
    the ancestral state and the rest are the derived states actually reachable,
    which is what each path splits into rows.

    The isolated columns come out of the same pass, from `variant.genotypes < 0`
    -- tskit's own answer under its default `isolated_as_missing=True`. Both
    ingest paths must now reproduce it, so it is an expectation rather than a
    tolerance, and reading it per site is what keeps it exact.

    Reverting mutations come out of the mutation table rather than the allele
    list, because the allele list is precisely where they do not appear.
    """
    node_to_individual = {
        int(node): int(ts.node(int(node)).individual) for node in ts.samples()
    }
    ordered = [int(node) for node in ts.samples()]
    sites: list[SiteRows] = []
    for variant in ts.variants():
        ref = variant.alleles[0]
        alleles = tuple(sorted((ref, alt) for alt in _alts_of(variant)))
        isolated = frozenset(
            node_to_individual[ordered[int(index)]]
            for index in np.flatnonzero(variant.genotypes < 0)
        )
        reverting = sum(
            1
            for mutation in variant.site.mutations
            if mutation.derived_state == variant.site.ancestral_state
        )
        sites.append(
            SiteRows(int(round(variant.site.position)), alleles, isolated, reverting)
        )
    return tuple(sites)


def finish_collision_free(ts: tskit.TreeSequence, path: str) -> Fixture:
    """Validate a collision-free fixture, write it, and describe it."""
    assert_sites_are_comparable(ts)
    assert_positions_are_injective(ts)
    return _write(ts, path)


def finish_collision_heavy(ts: tskit.TreeSequence, path: str) -> Fixture:
    """Validate a collision-heavy fixture, write it, and describe it.

    An isolated individual is accepted here. The trees reader emits
    `isolated_as_missing`, so there is no tolerance anywhere and both families
    compare `missings` exactly *and* against tskit's own per-site answer. A
    collision-heavy fixture with an ancestry gap is simply checked; no refusal
    is needed.
    """
    assert_sites_are_comparable(ts)
    assert_positions_collide(ts)
    return _write(ts, path)


def _write(ts: tskit.TreeSequence, path: str) -> Fixture:
    ts.dump(path)
    return Fixture(
        trees_path=path,
        sample_ids=sample_ids_for(ts.num_individuals),
        sites=sites_of(ts),
    )


def coalescent(
    individuals: int,
    sequence_length: int,
    mutation_rate: float,
    seed: int,
    recombination_rate: float = 1e-8,
) -> tskit.TreeSequence:
    """A plain diploid coalescent cohort with nucleotide mutations.

    `discrete_genome=True` puts every site on an integer coordinate and
    collapses repeated draws onto one site, which is what makes rounding
    injective. See :func:`fractional_coalescent` for the other family.
    """
    return msprime.sim_mutations(
        ancestry_of(individuals, sequence_length, seed, recombination_rate),
        rate=mutation_rate,
        random_seed=seed + 1,
        discrete_genome=True,
        model=msprime.JC69(),
    )


def fractional_coalescent(
    individuals: int,
    sequence_length: int,
    mutation_rate: float,
    seed: int,
    first_mutable_bp: float,
    recombination_rate: float = 1e-8,
) -> tskit.TreeSequence:
    """A cohort whose sites land on fractional coordinates, and so collide.

    `discrete_genome=False` is infinite-sites: every mutation gets its own `f64`
    coordinate, so with more sites than base pairs many of them round onto a bp
    an earlier site already took.

    The mutation rate is zero below `first_mutable_bp` rather than uniform over
    the whole coordinate space. A site below coordinate 0.5 rounds to bp 0,
    which the trees reader clamps to 1 and `write_vcf` refuses outright -- at
    this site density that is near-certain rather than a remote edge case, and
    excluding the region is deterministic where choosing a seed that happens to
    miss it is not.
    """
    rate_map = msprime.RateMap(
        position=[0.0, first_mutable_bp, float(sequence_length)],
        rate=[0.0, mutation_rate],
    )
    return msprime.sim_mutations(
        ancestry_of(individuals, sequence_length, seed, recombination_rate),
        rate=rate_map,
        random_seed=seed + 1,
        discrete_genome=False,
        model=msprime.JC69(),
    )


def ancestry_of(
    individuals: int, sequence_length: int, seed: int, recombination_rate: float
) -> tskit.TreeSequence:
    """A fully coalesced diploid cohort, which by construction isolates nobody."""
    return msprime.sim_ancestry(
        samples=individuals,
        ploidy=2,
        sequence_length=sequence_length,
        recombination_rate=recombination_rate,
        random_seed=seed,
    )


@dataclass(frozen=True)
class SiteSpec:
    """One hand-placed site: `mutations` is `(node, derived state)` in table order.

    `position` is a coordinate rather than a base pair: the collision-heavy
    family places sites at fractions of one so that they round together.
    """

    position: float
    ancestral: str
    mutations: tuple[tuple[int, str], ...]


def with_sites(ts: tskit.TreeSequence, sites: list[SiteSpec]) -> tskit.TreeSequence:
    """Replace a tree sequence's site and mutation tables with hand-placed ones.

    Hand-placed rather than simulated because the shapes that matter here -- a
    third allele, a mutation nested under another -- appear in a coalescent
    simulation only at rates that make the fixture large and the case dependent
    on a seed. `compute_mutation_parents` derives the nesting relation from the
    topology, so a spec cannot claim a parent the tree does not support.
    """
    tables = ts.dump_tables()
    tables.sites.clear()
    tables.mutations.clear()
    for spec in sites:
        site_id = tables.sites.add_row(
            position=spec.position, ancestral_state=spec.ancestral
        )
        for node, derived in spec.mutations:
            tables.mutations.add_row(
                site=site_id, node=node, derived_state=derived, time=tskit.UNKNOWN_TIME
            )
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def disjoint_subtree_nodes(ts: tskit.TreeSequence, count: int) -> list[int]:
    """`count` nodes whose subtrees share no sample, largest first.

    Pairwise disjoint is the property a multiallelic fixture needs: mutations on
    nodes where one is below the other are a *nested* site, which is a different
    case with a different expected answer.
    """
    tree = ts.first()
    frontier = [int(tree.root)]
    while len(frontier) < count:
        expandable = [node for node in frontier if tree.children(node)]
        if not expandable:
            raise AssertionError(
                f"the fixture's tree has fewer than {count} disjoint subtrees"
            )
        target = max(expandable, key=tree.num_samples)
        frontier.remove(target)
        frontier.extend(int(child) for child in tree.children(target))
    carrying = [node for node in frontier if tree.num_samples(node) >= 1]
    if len(carrying) < count:
        raise AssertionError(
            f"only {len(carrying)} of the disjoint subtrees hold samples"
        )
    return sorted(carrying, key=tree.num_samples, reverse=True)[:count]


def nested_node_pair(ts: tskit.TreeSequence) -> tuple[int, int]:
    """`(outer, inner)` with `inner` strictly below `outer`, splitting samples three ways.

    Chosen to maximise the smallest of the three resulting groups -- inner ALT,
    outer ALT, ancestral -- so that the override rule is visible in the
    genotypes. A pair where the inner subtree is the whole of the outer one
    would leave the outer ALT with no carriers at all, and a reader that got the
    override backwards would still produce the same row.
    """
    tree = ts.first()
    total = tree.num_samples(tree.root)
    best: tuple[int, int, int] = (0, -1, -1)
    for outer in tree.nodes():
        for inner in tree.children(outer):
            groups = (
                tree.num_samples(inner),
                tree.num_samples(outer) - tree.num_samples(inner),
                total - tree.num_samples(outer),
            )
            if min(groups) > best[0]:
                best = (min(groups), int(outer), int(inner))
    if best[0] == 0:
        raise AssertionError(
            "the fixture has no nesting that splits the samples three ways"
        )
    return best[1], best[2]


def add_isolated_individual(ts: tskit.TreeSequence) -> tskit.TreeSequence:
    """Append a diploid individual with no edges, so tskit calls it missing everywhere."""
    tables = ts.dump_tables()
    individual = tables.individuals.add_row()
    for _ in range(2):
        tables.nodes.add_row(
            flags=tskit.NODE_IS_SAMPLE, time=0.0, individual=individual
        )
    tables.sort()
    return tables.tree_sequence()


def write_vcf(ts_path: str, vcf_path: str, sample_ids: list[str]) -> None:
    """Write the reference VCF with tskit's own writer.

    `position_transform=np.round` is the stateless half of the projection the
    trees reader applies. tskit writes the transformed value straight into `POS`
    -- it adds no 1-based offset of its own -- so in the collision-free family,
    where :func:`assert_positions_are_injective` has established the bump rule
    never fires, the two position columns are directly comparable. In the
    collision-heavy family they are not, and cannot be made so: the transform is
    a pure function of the position array and the bump depends on what was
    emitted before. That family compares by site order instead.

    `individual_names` restates the ids the trees reader generates rather than
    letting tskit default to `tsk_0`. That is a rename, not a reordering: the
    names are supplied in individual-table order, which is the order the trees
    reader assigns columns in, and any disagreement about that order still shows
    up as a genotype mismatch.
    """
    ts = tskit.load(ts_path)
    with open(vcf_path, "w", encoding="utf-8") as handle:
        ts.write_vcf(
            handle,
            contig_id=CHROM,
            individual_names=sample_ids,
            position_transform=np.round,
            isolated_as_missing=True,
        )


def build(name: str, workdir: str) -> Fixture:
    """The fixture named by a case, written under `workdir`."""
    path = os.path.join(workdir, f"{name}.trees")
    return _BUILDERS[name](path)


def _biallelic_snv(path: str) -> Fixture:
    return finish_collision_free(coalescent(8, 50_000, 2e-4, seed=7), path)


def _singleton(path: str) -> Fixture:
    """A cohort wide enough and mutated lightly enough to be singleton-dominated."""
    ts = coalescent(24, 100_000, 2e-5, seed=21)
    counts = [int(np.sum(variant.genotypes == 1)) for variant in ts.variants()]
    if 1 not in counts:
        raise AssertionError(
            f"the singleton fixture produced no allele count of 1 (minimum {min(counts)}); "
            "it is not exercising the case it is named for"
        )
    return finish_collision_free(ts, path)


def _multiallelic(path: str) -> Fixture:
    base = coalescent(8, 20_000, 1e-5, seed=31, recombination_rate=0.0)
    first, second, third = disjoint_subtree_nodes(base, 3)
    ts = with_sites(
        base,
        [
            SiteSpec(1_000, "A", ((first, "C"), (second, "G"))),
            SiteSpec(2_000, "T", ((first, "A"), (second, "C"), (third, "G"))),
        ],
    )
    _require_alt_counts(ts, {2, 3})
    return finish_collision_free(ts, path)


def _nested_mutations(path: str) -> Fixture:
    """A mutation on a branch below another mutation at the same site.

    The haplotypes under the inner mutation must be counted on the inner ALT's
    row only. A reader that unions each mutation's subtree instead inflates the
    outer row, which stays biallelic and plausible -- which is why this case is
    here rather than left to the coalescent to produce by chance.
    """
    base = coalescent(8, 20_000, 1e-5, seed=41, recombination_rate=0.0)
    outer, inner = nested_node_pair(base)
    ts = with_sites(base, [SiteSpec(1_500, "A", ((outer, "C"), (inner, "G")))])
    if ts.tables.mutations.parent[1] != 0:
        raise AssertionError(
            "the second mutation is not nested under the first, so this fixture does not "
            "exercise the override rule"
        )
    _require_alt_counts(ts, {2})
    return finish_collision_free(ts, path)


def _reverting_mutations(path: str) -> Fixture:
    """A cohort mutated hard enough that some lineages mutate back to their REF.

    A reversion names no new allele: tskit reuses allele index 0 for it, so the
    site stays biallelic, `write_vcf` calls every haplotype below the reversion
    `0`, and the trees reader must produce exactly that — no ALT for the
    reversion, and the reverted haplotypes *off* the row of the mutation it
    undid. Refusing such a site outright would fail the whole ingest on the
    first one; see the README.

    Simulated rather than hand-placed, unlike `multiallelic` and
    `nested_mutations`. Reversions are what an ordinary JC69 run produces by
    itself once `discrete_genome=True` lets two mutations share an integer
    coordinate, and the case is worth more if it reaches them that way: at the
    human rate over a whole genome there are hundreds of thousands of them, so
    what has to be shown is that the everyday regime hits the shape, not that it
    can be constructed. The rate here is an order of magnitude above
    `biallelic_snv`'s so that one small fixture gets there; the guard below is
    what keeps that a fact rather than a hope.
    """
    fixture = finish_collision_free(coalescent(8, 20_000, 2e-3, seed=13), path)
    if not fixture.reverting_sites:
        raise AssertionError(
            f"none of the reverting fixture's {len(fixture.sites)} site(s) carries a "
            "mutation back to its ancestral state, so it is not exercising the case it "
            "is named for"
        )
    return fixture


def _missing_heavy(path: str) -> Fixture:
    """A cohort with one individual that has no ancestry at all.

    tskit calls such an individual isolated, `write_vcf` emits `.|.` for it at
    every site, and the trees reader emits a ROAR missing call for it. The case
    exists because the reader must not call it hom-ref instead — a genotype
    nothing in the tree sequence supports — so this is the fixture that proves
    both paths agree with tskit. See the README.
    """
    ts = add_isolated_individual(coalescent(6, 20_000, 3e-4, seed=51))
    fixture = finish_collision_free(ts, path)
    if not fixture.isolated_columns:
        raise AssertionError("the missing-heavy fixture has no isolated individual")
    return fixture


def _dense_collisions(path: str) -> Fixture:
    """More sites than base pairs, so a large fraction of them round together.

    The coordinate space is deliberately smaller than the site count. That is
    the regime `positions.rs` says is the normal case at production scale --
    "tens of millions of sites over a coordinate space of comparable size" --
    reproduced at a size an oracle can compare row by row.
    """
    return finish_collision_heavy(
        fractional_coalescent(6, 400, 1.5e-1, seed=7, first_mutable_bp=20.0), path
    )


def _collision_multiallelic(path: str) -> Fixture:
    """Colliding sites where one of them carries three ALTs.

    A multiallelic site is the case where the two orderings the comparison has
    to reconcile meet: the site occupies several rows, the two paths order those
    rows differently, and the bump rule has moved the site off the bp the VCF
    side put it on. The derived states are listed out of sorted order on purpose
    so the reader's byte ordering and the ALT column genuinely disagree.

    The last two sites round onto a bp the bump chain has already reached, so
    they exercise the rule's "next *free* bp" clause rather than a single
    displacement.
    """
    base = coalescent(8, 20_000, 1e-5, seed=61, recombination_rate=0.0)
    first, second, third = disjoint_subtree_nodes(base, 3)
    ts = with_sites(
        base,
        [
            SiteSpec(1_000.2, "A", ((first, "C"),)),
            SiteSpec(1_000.4, "T", ((second, "G"), (first, "A"))),
            SiteSpec(1_001.1, "C", ((second, "T"), (third, "A"), (first, "G"))),
            SiteSpec(1_001.4, "G", ((third, "C"),)),
        ],
    )
    _require_alt_counts(ts, {1, 2, 3})
    return finish_collision_heavy(ts, path)


def _require_alt_counts(ts: tskit.TreeSequence, expected: set[int]) -> None:
    observed = {len(variant.alleles) - 1 for variant in ts.variants()}
    if observed != expected:
        raise AssertionError(
            f"fixture has ALT counts {sorted(observed)}, expected {sorted(expected)}"
        )


_BUILDERS = {
    "biallelic_snv": _biallelic_snv,
    "singleton": _singleton,
    "multiallelic": _multiallelic,
    "nested_mutations": _nested_mutations,
    "reverting_mutations": _reverting_mutations,
    "missing_heavy": _missing_heavy,
    "dense_collisions": _dense_collisions,
    "collision_multiallelic": _collision_multiallelic,
}
